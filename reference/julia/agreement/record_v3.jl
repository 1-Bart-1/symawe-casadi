# SPDX-License-Identifier: MPL-2.0
# Flies the V3 kite of `tests/data/v3` on SymbolicAWEModels.jl through the steering ramp that
# `reference/julia/fly_v3.jl` logged, from the state and on the tape lengths of that log, with
# the circulation solved by this repository's VortexStepMethod, for `tests/test_agreement.py`.
#
#   julia --project=reference/julia/agreement reference/julia/agreement/record_v3.jl \
#       <data folder of V3Kite.jl> [out_file]

include("recording.jl")
include("../aero_mesh.jl")

const RUN = joinpath(@__DIR__, "..", "..", "..", "tests", "data", "v3")
const OUT_FILE = joinpath(@__DIR__, "..", "..", "..", "tests", "data", "agreement", "v3.json.gz")
const DT = 0.05             # [s]
const TOLERANCE = 1e-9      # of the integrator, absolute and relative
const VSM_TOLERANCE = 1e-11 # of the circulation, relative
const VSM_MIN_WIND = 0.5    # [m/s] below this apparent wind the circulation is kept
const FRAME = 10            # steps between the states that are kept
const STATE = ((:points, :pos_w, "pos"), (:points, :vel_w, "vel"), (:pulleys, :len, "pulley_len"),
               (:pulleys, :vel, "pulley_vel"), (:tethers, :len, "tether_len"),
               (:winches, :vel, "winch_vel"))

read_json(path) = JSON.parse(read(pipeline(`gzip -dc $path`), String))

"The V3 kite of the run, its aerodynamics read from the `v3kite_data` folder of V3Kite.jl."
function v3_kite(v3kite_data, conditions)
    data = mktempdir()
    cp(joinpath(RUN, "v3_settings.yml"), joinpath(data, "settings.yaml"))
    write(joinpath(data, "system.yaml"), "system:\n    sim_settings: \"settings.yaml\"\n")
    set_data_path(data)
    set = Settings("system.yaml")
    set.wind_vec = conditions["wind_ground"]
    set.abs_tol = set.rel_tol = TOLERANCE
    vsm_set = VortexStepMethod.VSMSettings(joinpath(v3kite_data, "vsm_settings.yaml");
                                           data_prefix=false)
    only(vsm_set.wings).geometry_file = joinpath(v3kite_data, "cfd_aero_geometry.yaml")
    vsm_set.solver_settings.rtol = VSM_TOLERANCE
    vsm_set.solver_settings.max_iterations = 20_000
    system = from_yaml(read(joinpath(RUN, "v3_structure.yml"), String))
    aero = Dict(only(system.wings).name => ContinuousAero())
    return SymbolicAWEModel(set, system; vsm_set, aero), vsm_set.solver_settings
end

"Put `sam` in the state of the log `entry`, its winch braked, on the rest lengths logged."
function put_state!(sam, entry, solver)
    for (collection, quantity, key) in STATE, (i, value) in enumerate(entry[key])
        set_run_value!(sam, collection, i, quantity, value)
    end
    SAM.fit_body_frames!(sam)
    SAM.reinit!(sam, sam.prob, solver; prn=false)
    set_run_value!(sam, :winches, 1, :brake, 1.0)
    for (i, rest_length) in enumerate(entry["rest_length"])
        run_value(sam, :segments, i, :rest_length) == rest_length ||
            set_run_value!(sam, :segments, i, :rest_length, rest_length)
    end
    SAM.update_run_state!(sam.prob, sam.integrator, sam)
end

"The state of `sam` after `step`, its response, and the wake it flies the next step on."
frame(sam, step) = merge(state(sam), response(sam), Dict(
    "step" => step, "induced_vel" => collect.(eachcol(sam.aero[1].v_ind)),
    "chord_weight" => copy(sam.aero[1].chord_weight)))

function main(v3kite_data, out_file=OUT_FILE)
    conditions = read_json(joinpath(RUN, "v3_conditions.json.gz"))
    logged = read_json(joinpath(RUN, "v3_flight.json.gz"))
    sam, solver = v3_kite(v3kite_data, conditions)
    init!(sam; prn=false)
    put_state!(sam, logged[1], sam.integrator.alg)
    lengths = [entry["rest_length"] for entry in logged]
    pulled = findall(i -> any(row -> row[i] != lengths[1][i], lengths), eachindex(lengths[1]))
    mesh = aero_mesh(sam)
    frames = [frame(sam, 0)]
    for step in 1:length(logged)-1
        for i in pulled
            set_run_value!(sam, :segments, i, :rest_length, lengths[step+1][i])
        end
        next_step!(sam; set_values=[0.0], dt=DT, vsm_interval=1, vsm_min_wind=VSM_MIN_WIND)
        step % FRAME == 0 && push!(frames, frame(sam, step))
    end
    write_recording(out_file, Dict(
        "structure" => KiteGeometry.structure_document(sam.definition),
        "settings" => settings(sam),
        "conditions" => Dict("wind_ground" => collect(sam.set.wind_vec),
            "profile_law" => Int(sam.set.profile_law), "g" => sam.set.g_earth,
            "winch_brake" => [1.0], "aero_mode" => "continuous", "mesh" => mesh),
        "vortex" => Dict("rtol" => solver.rtol, "relaxation" => solver.relaxation_factor,
                         "core_fraction" => solver.core_radius_fraction,
                         "max_iterations" => solver.max_iterations),
        "dt" => DT, "tolerance" => TOLERANCE, "rest_length" => lengths[1],
        "pulled" => Dict("segments" => pulled .- 1,
                         "rest_length" => [row[pulled] for row in lengths]),
        "frames" => frames))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
