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
const INPUT = joinpath(@__DIR__, "v3")
const OUT_FILE = joinpath(@__DIR__, "..", "..", "..", "tests", "data", "agreement", "v3.json.gz")
const DT = 0.05             # [s]
const TOLERANCE = 1e-9      # of the integrator, absolute and relative
const VSM_TOLERANCE = 1e-11 # of the circulation, relative
const VSM_MIN_WIND = 0.5    # [m/s] below this apparent wind the circulation is kept
const FRAME = 20            # steps between the states that are kept whole
const RAMP = (60, 100)      # steps of the steering ramp, all kept
const STATE = ((:points, :pos_w, "pos"), (:points, :vel_w, "vel"), (:pulleys, :len, "pulley_len"),
               (:pulleys, :vel, "pulley_vel"), (:tethers, :len, "tether_len"),
               (:winches, :vel, "winch_vel"))

read_json(path) = JSON.parse(read(pipeline(`gzip -dc $path`), String))

"""The V3 kite of the run as `v3/` holds it for SymbolicAWEModels.jl, flying about its winch as
V3Kite.jl places it, its aerodynamics read from the `v3kite_data` folder of V3Kite.jl."""
function v3_kite(v3kite_data, conditions)
    data = mktempdir()
    cp(joinpath(INPUT, "settings.yaml"), joinpath(data, "settings.yaml"))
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
    system = from_yaml(read(joinpath(INPUT, "structure.yml"), String))
    aero = Dict(only(system.wings).name => ContinuousAero())
    about_winch = Transform(; name=:kite, elevation=0.0, azimuth=0.0, heading=0.0,
        base_pos=zeros(3), base_point=only(system.winches).winch_point, body=1,
        points=collect(eachindex(system.points)), bodies=[1])
    sam = SymbolicAWEModel(set, system; vsm_set, aero, transforms=[about_winch])
    return sam, vsm_set.solver_settings
end

"Give the body of every wing of points the frame and the velocity of its reference points."
function fit_bodies!(sam)
    SAM.fit_body_frames!(sam)
    for wing in eachindex(sam.definition.wings)
        origin = SAM.wing_origin(sam, wing)
        isnothing(origin) || set_run_value!(sam, :bodies, wing_body(sam, wing), :vel_w,
            sum(weight * run_value(sam, :points, point, :vel_w) for (point, weight) in origin))
    end
end

"Put `sam` in the state of the log `entry`, its winch braked, on the rest lengths logged."
function put_state!(sam, entry, solver)
    for (collection, quantity, key) in STATE, (i, value) in enumerate(entry[key])
        set_run_value!(sam, collection, i, quantity, value)
    end
    fit_bodies!(sam)
    SAM.reinit!(sam, sam.prob, solver; prn=false)
    set_run_value!(sam, :winches, 1, :brake, 1.0)
    for (i, rest_length) in enumerate(entry["rest_length"])
        run_value(sam, :segments, i, :rest_length) == rest_length ||
            set_run_value!(sam, :segments, i, :rest_length, rest_length)
    end
    SAM.update_run_state!(sam.prob, sam.integrator, sam)
end

"The wake `sam` flies its next step on."
wake(sam) = Dict{String, Any}("induced_vel" => collect.(eachcol(sam.aero[1].v_ind)),
                              "chord_weight" => copy(sam.aero[1].chord_weight))

"""What is kept of `sam` after `step`: the positions, the rest lengths and tensions of the
segments and the wake, and where the step is one of `FRAME` the whole state and its response."""
function entry(sam, step)
    now = merge(wake(sam), Dict{String, Any}("step" => step,
        "pos" => values_of(sam, :points, :pos_w),
        "rest_length" => values_of(sam, :segments, :rest_length),
        "tension" => values_of(sam, :segments, :force)))
    return step % FRAME == 0 ? merge(now, state(sam), response(sam)) : now
end

"The segments of `sam` whose rest length is its own to set: of no tether and over no pulley."
free_segments(sam) = [i for i in eachindex(sam.definition.segments)
    if sam.topology.segment_tethers[i] == 0 && sam.topology.segment_pulleys[i][1] == 0]

"""Fly `sam` through the `steps` of the `logged` flight on the lengths its tapes had there,
adding the entry after each to `log`."""
function fly!(log, sam, logged, steps)
    for step in steps
        for i in free_segments(sam)
            set_run_value!(sam, :segments, i, :rest_length, logged[step+1]["rest_length"][i])
        end
        next_step!(sam; set_values=[0.0], dt=DT, vsm_interval=1, vsm_min_wind=VSM_MIN_WIND)
        push!(log, entry(sam, step))
    end
    return log
end

"""The recording of the flight `log` of `sam`, which is back at its start: every step of `RAMP`,
else every `FRAME`th, the lengths of its tapes after every step, and the sections that its
VortexStepMethod wing has at the start, on which the wake logged there was solved."""
function recording(sam, solver, log)
    kept = [now for now in log if now["step"] % FRAME == 0 || RAMP[1] <= now["step"] <= RAMP[2]]
    tapes = [i for i in free_segments(sam)
             if any(now -> now["rest_length"][i] != log[1]["rest_length"][i], log)]
    return Dict(
        "structure" => KiteGeometry.structure_document(sam.definition),
        "settings" => settings(sam),
        "conditions" => Dict("wind_ground" => collect(sam.set.wind_vec),
            "profile_law" => Int(sam.set.profile_law), "g" => sam.set.g_earth,
            "winch_brake" => [1.0], "aero_mode" => "continuous", "mesh" => aero_mesh(sam)),
        "vortex" => Dict("rtol" => solver.rtol, "relaxation" => solver.relaxation_factor,
                         "core_fraction" => solver.core_radius_fraction,
                         "max_iterations" => solver.max_iterations),
        "names" => Dict(kind => names_of(sam, Symbol(kind))
                        for kind in ("bodies", "spanwise_stations")),
        "wake_sections" => section_maps(SAM.build_section_interp(sam.aero[1].vsm_wing)...),
        "tapes" => Dict("segments" => tapes .- 1,
                        "rest_length" => [now["rest_length"][tapes] for now in log]),
        "dt" => DT, "tolerance" => TOLERANCE, "log" => kept)
end

function main(v3kite_data, out_file=OUT_FILE)
    conditions = read_json(joinpath(RUN, "v3_conditions.json.gz"))
    logged = read_json(joinpath(RUN, "v3_flight.json.gz"))
    sam, solver = v3_kite(v3kite_data, conditions)
    init!(sam; prn=false)
    log = fly!([entry(sam, 0)], sam, logged, 1:length(logged)-1)
    put_state!(sam, logged[1], sam.integrator.alg)
    write_recording(out_file, recording(sam, solver, log))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
