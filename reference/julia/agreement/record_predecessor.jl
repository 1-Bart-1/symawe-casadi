# SPDX-License-Identifier: MPL-2.0
# States that the equilibrium finder of pull request 510 of SymbolicAWEModels.jl finds on
# this repository's VortexStepMethod, for `tests/test_crosswind.py` and
# `tests/test_agreement.py`. The project is this folder's with SymbolicAWEModels at the head
# of that pull request, commit 2b18d38716c55d3b94f033f8311a6b5c83539ac6, in place of the
# commit pinned here.
#
#   julia --project=<that project> reference/julia/agreement/record_predecessor.jl \
#       <data folder of V3Kite.jl> [out_dir]

include("recording.jl")
include("../aero_mesh.jl")
include(joinpath(pkgdir(SymbolicAWEModels), "test", "util.jl"))
using SymbolicAWEModels: KernelBackend

const INPUT = joinpath(@__DIR__, "v3")
const OUT_DIR = joinpath(@__DIR__, "..", "..", "..", "tests", "data", "agreement")
const GROUND = "39"
# elevation [deg] and wind [m/s] of the V3 kite at rest
const POSES = ((30.0, 10.0), (40.0, 15.51), (50.0, 15.51), (55.0, 15.51), (60.0, 15.4),
               (65.0, 15.51), (70.0, 12.0), (70.0, 15.51), (70.0, 20.0), (75.0, 15.51))
const PAST_STALL = (70.0, 15.51, :stalled)

"The V3 kite of `v3/`, turning about its ground point, its aerodynamics from `v3kite_data`."
function v3_kite(v3kite_data)
    set_data_path(v3kite_data)
    set = Settings(joinpath(v3kite_data, "system_psm.yaml"))
    vsm_set = VortexStepMethod.VSMSettings(joinpath(v3kite_data, "vsm_settings.yaml");
                                           data_prefix=false)
    only(vsm_set.wings).geometry_file = joinpath(v3kite_data, "cfd_aero_geometry.yaml")
    system = KiteGeometry.load_structure(joinpath(INPUT, "structure.yml"))
    base = findfirst(point -> string(point.name) == GROUND, system.points)
    about_ground = Transform(; name=:kite, elevation=0.0, azimuth=0.0, heading=0.0,
        base_pos=zeros(3), base_point=base, body=1, bodies=[1],
        points=setdiff(eachindex(system.points), base))
    aero = Dict(only(system.wings).name => ContinuousAero())
    return SymbolicAWEModel(set, system; transforms=[about_ground], vsm_set, aero,
                            backend=KernelBackend())
end

"The two-plate kite of points as the tests of the pull request fly it: its loads held."
function plate_kite()
    system, set, vsm_set, transforms = load_2plate_sys("2plate_kite")
    data = joinpath(mktempdir(), "2plate_kite")
    cp(joinpath(pkgdir(SymbolicAWEModels), "data", "2plate_kite"), data)
    chmod(data, 0o755; recursive=true)
    set_data_path(data)
    return SymbolicAWEModel(set, system; transforms, vsm_set, backend=KernelBackend())
end

"Place `sam` at `elevation` and `heading` [deg] in a wind of `wind` [m/s], winches braked."
function place_at!(sam, elevation, wind; heading=0.0, azimuth_vel=0.0)
    sam.set.use_wind_vec = true
    sam.set.wind_vec = [wind, 0.0, 0.0]
    transform = only(sam.transforms)
    transform.elevation, transform.heading = deg2rad(elevation), deg2rad(heading)
    transform.azimuth = transform.elevation_vel = transform.turn_rate = 0.0
    transform.azimuth_vel = 0.0
    place!(sam)
    init!(sam; prn=false)
    transform.azimuth_vel = azimuth_vel  # where the search for a flight starts
    foreach(i -> set_run_value!(sam, :winches, i, :brake, 1.0),
            eachindex(sam.definition.winches))
    return sam
end

tether_force(sam) =
    maximum(run_value(sam, :segments, i, :force)
            for i in eachindex(sam.definition.segments))
air_load(sam) = norm(run_value(sam, :wings, 1, :aero_force_b))

"The tether force [N] the finder converges to at every pose and branch, printed as a table."
function rest_table(sam)
    for (elevation, wind) in POSES, branch in (:stalled, :attached)
        found = find_equilibrium!(place_at!(sam, elevation, wind); branch, max_rounds=40)
        println(elevation, " deg  ", wind, " m/s  ", branch, "  ",
                found.converged ? round(tether_force(sam); digits=1) : "not converged")
    end
end

"The state the stalled search ends in where the circulation of one shape is not unique."
function past_stall(sam)
    elevation, wind, branch = PAST_STALL
    found = find_equilibrium!(place_at!(sam, elevation, wind); branch, max_rounds=40)
    found.converged || error("the search past stall did not converge")
    return Dict("points" => names_of(sam, :points),
        "pos" => values_of(sam, :points, :pos_w),
        "pulley_len" => values_of(sam, :pulleys, :len), "wind" => wind,
        "aero_force" => air_load(sam), "tether_force" => tether_force(sam))
end

"What the run `sam` holds of its loads now, with the wind it is in."
held(sam) = merge(state(sam), Dict{String, Any}("wind_ground" => collect(sam.set.wind_vec),
    "outputs" => Dict{String, Any}("tension" => values_of(sam, :segments, :force),
        (string(load) => values_of(sam, :wings, load)
         for load in (:aero_force_b, :aero_moment_b))...)))

"The two-plate kite found at rest at two elevations and flying across the wind."
function plate_states(sam)
    log = Any[]
    for elevation in (35.0, 50.0)
        find_equilibrium!(place_at!(sam, elevation, 15.51); branch=:attached).converged ||
            error("no state at rest at $elevation deg")
        push!(log, held(sam))
    end
    place_at!(sam, 30.0, 10.0; heading=90.0, azimuth_vel=-1.3)
    find_equilibrium!(sam; flying=true, branch=:attached).converged ||
        error("no state flying across the wind")
    push!(log, held(sam))
    solver = sam.aero[1].vsm_solver
    return Dict("structure" => KiteGeometry.structure_document(sam.definition),
        "settings" => settings(sam), "log" => log,
        "conditions" => Dict("aero_mode" => "direct", "mesh" => aero_mesh(sam),
            "profile_law" => Int(sam.set.profile_law), "g" => sam.set.g_earth,
            "winch_brake" => ones(length(sam.definition.winches))),
        "names" => Dict(string(kind) => names_of(sam, kind)
            for kind in (:points, :segments, :bodies, :spanwise_stations, :winches)),
        "vortex" => Dict("rtol" => solver.rtol, "relaxation" => solver.relaxation_factor,
            "core_fraction" => solver.core_radius_fraction,
            "max_iterations" => solver.max_iterations))
end

function main(v3kite_data, out_dir=OUT_DIR)
    write_recording(joinpath(out_dir, "predecessor_direct.json.gz"),
                    plate_states(plate_kite()))
    v3 = v3_kite(v3kite_data)
    rest_table(v3)
    write_recording(joinpath(out_dir, "v3_past_stall.json.gz"), past_stall(v3))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
