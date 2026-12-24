# SPDX-License-Identifier: MPL-2.0
# Flies the V3 kite on SymbolicAWEModels.jl and writes what the Python model needs to fly
# the same kite on the same inputs: the structure document, the settings file, the run's
# conditions and aerodynamic mesh, the settled start, and the flight it is compared against.
# scripts/convert_settings.py makes the first two of kite_utils_structure.yml and
# kite_utils_settings.yml, whose depower tape is segment 88, 0.2 m to 5.2 m long.
#
# It also times the run: the model build (cold, or from the model cache), the first step and
# the flight, on the backend named, with the VSM re-solved every step or, with `frozen`,
# never after the start, at the integrator tolerance given, on V3Kite's numerical Jacobian
# or on the backend's `analytic` one.
#
#   julia --project=reference/julia reference/julia/fly_v3.jl [out_dir] [monolith|kernel] \
#       [cold|cached] [every|frozen] [tolerance] [numerical|analytic]

const PROCESS_START = (wall=time(), cpu=ccall(:clock, Clong, ()) / 1e6)
using V3Kite, SymbolicAWEModels, KiteGeometry, VortexStepMethod, LinearAlgebra, JSON
using OrderedCollections, YAML

const OUT_DIR = get(ARGS, 1, joinpath(@__DIR__, "..", "data"))
const BACKEND = get(ARGS, 2, "monolith")
const COLD = get(ARGS, 3, "cached") == "cold"
const VSM_INTERVAL = get(ARGS, 4, "") == "frozen" ? 0 : 1
const PROJECT = "system_psm.yaml"
const TETHER_LENGTH = 262.0     # [m]
const ELEVATION = 70.0          # [deg]
const V_WIND = 7.6              # [m/s]
const STEERING = 0.1            # [-] held after the ramp
const DEPOWER = 0.25            # [-]
const RAMP = (3.0, 5.0)         # [s] start and end of the steering ramp
const SIM_TIME = 20.0           # [s]
const DT = 0.05                 # [s]
const TOLERANCE = parse(Float64, get(ARGS, 5, "1e-6"))  # integrator abs and rel tolerance
const ANALYTIC_JACOBIAN = get(ARGS, 6, "numerical") == "analytic"
const STEERING_TAPES = ("steering_right", "power", "steering_left")
const VSM_MIN_WIND = 0.5        # [m/s] below this apparent wind the VSM is not re-solved

"CPU seconds of this process, all threads."
cpu_time() = ccall(:clock, Clong, ()) / 1e6

"`f()`, its wall-clock and its CPU seconds."
function timed(f)
    wall, cpu = time(), cpu_time()
    result = f()
    return result, (wall=time() - wall, cpu=cpu_time() - cpu)
end

function settled_model()
    kite_set = load_kite(PROJECT)
    kite_set.aero_mode = ContinuousAero()
    kite_set.backend = parse_backend(BACKEND)
    ANALYTIC_JACOBIAN && (kite_set.analytic_jacobian = true)
    config = V3SettleConfig(project=PROJECT, kite_set=kite_set, v_wind=V_WIND,
        tether_length=TETHER_LENGTH, dt=DT, num_steps=80, num_substeps=1, decay_steps=30,
        body_start_damping=[0.0, 0.0, 40.0], start_depower=DEPOWER * 100 + 10,
        course_correction_mode=:heading, course_correction_gain=0.05)
    el = deg2rad(ELEVATION)
    sam, _, failed = settle_wing(config;
        position=TETHER_LENGTH .* [cos(el), 0.0, sin(el)], velocity=zeros(3), heading=0.0,
        steering=0.0, depower=DEPOWER, wind_vec=[V_WIND, 0.0, 0.0], remake_model=COLD)
    failed && error("settling failed")
    set_run_value!(sam, :winches, 1, :brake, true)
    sam.integrator.opts.abstol = TOLERANCE
    sam.integrator.opts.reltol = TOLERANCE
    return sam, kite_set
end

const COUNT = Dict(:points => :points, :segments => :segments, :pulleys => :pulleys,
                   :tethers => :tethers, :winches => :winches)

"Every value of `quantity` over `collection`, as plain vectors."
values_of(sam, collection, quantity) =
    [collect(run_value(sam, collection, i, quantity))
     for i in eachindex(getproperty(sam.definition, collection))]

"The run's state: what the Python model's state and inputs are made of, and the VSM
solution the next step flies on."
function state(sam)
    return Dict(
        "induced_vel" => [collect(column) for column in eachcol(sam.aero[1].v_ind)],
        "chord_weight" => copy(sam.aero[1].chord_weight),
        "pos" => values_of(sam, :points, :pos_w), "vel" => values_of(sam, :points, :vel_w),
        "rest_length" => values_of(sam, :segments, :rest_length),
        "tension" => values_of(sam, :segments, :force),
        "pulley_len" => values_of(sam, :pulleys, :len),
        "pulley_vel" => values_of(sam, :pulleys, :vel),
        "tether_len" => values_of(sam, :tethers, :len),
        "winch_vel" => values_of(sam, :winches, :vel))
end

"The ContinuousAero mesh of the first wing: strut points, refined sections and polars."
function aero_mesh(sam)
    mode = sam.aero[1]
    SymbolicAWEModels.flow_curvature_enabled(mode) &&
        error("the comparison assumes no flow curvature term")
    names = [p.name for p in sam.definition.points]
    strut = Dict{Tuple{Int, Symbol}, String}()
    for i in SymbolicAWEModels.wing_points(sam, 1)
        entry = get(mode.point_to_vsm_point, i, nothing)
        entry === nothing || (strut[entry] = string(names[i]))
    end
    n_struts = Int(mode.vsm_wing.n_unrefined_sections)
    alpha = deg2rad.([-90:1.0:-21; -20:0.05:40; 41:1.0:90])
    panels = mode.vsm_aero.panels
    polar(f) = [[f(panel, a) for a in alpha] for panel in panels]
    return Dict(
        "strut_le" => [strut[(s, :LE)] for s in 1:n_struts],
        "strut_te" => [strut[(s, :TE)] for s in 1:n_struts],
        "strut_left" => mode.section_left_strut .- 1,
        "strut_weight" => mode.section_left_weight,
        "le_offset_b" => collect(eachcol(mode.section_le_offset)),
        "te_offset_b" => collect(eachcol(mode.section_te_offset)),
        "inflow_le_frac" => 1 - SymbolicAWEModels.COLLOCATION_CHORD_FRAC,
        "chord_weight" => mode.chord_weight,
        "spanwise_b" => collect(mode.vsm_wing.spanwise_direction),
        "force_scale" => 1 + mode.aero_scale_chord,
        "spanwise_panel_distribution" => string(mode.vsm_wing.spanwise_distribution),
        "billowing_percentage" => mode.vsm_wing.billowing_percentage,
        "alpha" => alpha,
        "cl" => polar(VortexStepMethod.calculate_cl),
        "cd" => polar(VortexStepMethod.calculate_cd),
        "cm" => polar(VortexStepMethod.calculate_cm))
end

"One step of the manoeuvre at `time`, the VSM re-solved after it unless frozen."
function step!(sam, kite_set, time)
    steering = STEERING * clamp((time - RAMP[1]) / (RAMP[2] - RAMP[1]), 0, 1)
    set_steering!(sam, steering, kite_set.geom)
    set_depower!(sam, DEPOWER, steering, kite_set.geom)
    sim_step!(sam; set_values=[0.0], dt=DT, vsm_interval=VSM_INTERVAL,
              vsm_min_wind=VSM_MIN_WIND) ||
        error("unstable step at t = $time s")
    return steering
end

"""Fly the open-loop manoeuvre from the settled `sam`, logging the state every step.
Returns the log, the time of the first step and the time and count of all the others."""
function fly!(sam, kite_set)
    log = [merge(state(sam), Dict("time" => 0.0, "steering" => 0.0))]
    n_steps = round(Int, SIM_TIME / DT)
    steering, first_step = timed(() -> step!(sam, kite_set, DT))
    push!(log, merge(state(sam), Dict("time" => DT, "steering" => steering)))
    rest = (wall=0.0, cpu=0.0)
    for k in 2:n_steps
        steering, elapsed = timed(() -> step!(sam, kite_set, k * DT))
        rest = (wall=rest.wall + elapsed.wall, cpu=rest.cpu + elapsed.cpu)
        push!(log, merge(state(sam), Dict("time" => k * DT, "steering" => steering)))
    end
    return log, first_step, merge(rest, (count=n_steps - 1,))
end

"The integrator's method, tolerances and its counts of steps and evaluations so far."
function solver_of(sam)
    stats = sam.integrator.stats
    return Dict("method" => string(nameof(typeof(sam.integrator.alg))),
        "abstol" => sam.integrator.opts.abstol, "reltol" => sam.integrator.opts.reltol,
        "steps" => stats.naccept + stats.nreject, "rhs" => stats.nf,
        "jacobian" => stats.njacs, "factorizations" => stats.nw)
end

"Write V3Kite's settings with what this run changes of them."
function write_settings(path)
    settings = YAML.load_file(joinpath(V3Kite.v3_data_path(), "sim_settings_v3kite.yaml");
                              dicttype=OrderedDict{String,Any})
    delete!(settings, "initial")    # the structure is written where the run placed it
    merge!(settings["system"], Dict("sim_time" => SIM_TIME, "sample_freq" => 1 / DT))
    merge!(settings["solver"], Dict("abs_tol" => TOLERANCE, "rel_tol" => TOLERANCE))
    merge!(settings["environment"],
           Dict("wind_vec" => [V_WIND, 0.0, 0.0], "use_wind_vec" => true))
    YAML.write_file(path, settings)
end

function main(out_dir)
    loaded = (wall=time() - PROCESS_START.wall, cpu=cpu_time() - PROCESS_START.cpu)
    mkpath(out_dir)
    (sam, kite_set), build = timed(settled_model)
    write(joinpath(out_dir, "kite_utils_structure.yml"), to_yaml(sam.definition))
    write_settings(joinpath(out_dir, "kite_utils_settings.yml"))
    env = sam.set
    conditions = Dict("wind_ground" => [V_WIND, 0.0, 0.0],
        "profile_law" => Int(env.profile_law),
        "h_ref" => env.h_ref, "alpha" => env.alpha, "z0" => env.z0, "rho_0" => env.rho_0,
        "g" => env.g_earth, "dt" => DT, "tolerance" => TOLERANCE,
        "winch_brake" => [run_value(sam, :winches, i, :brake)
                          for i in eachindex(sam.definition.winches)])
    open(joinpath(out_dir, "v3_conditions.json"), "w") do io
        JSON.print(io, merge(conditions, Dict("mesh" => aero_mesh(sam))))
    end
    log, first_step, rest = fly!(sam, kite_set)
    open(joinpath(out_dir, "v3_flight.json"), "w") do io
        JSON.print(io, log)
    end
    timing = Dict("backend" => BACKEND, "cold" => COLD, "vsm_interval" => VSM_INTERVAL,
        "analytic_jacobian" => ANALYTIC_JACOBIAN,
        "load_packages" => loaded, "build" => build,
        "first_step" => first_step, "other_steps" => rest, "solver" => solver_of(sam),
        "states" => length(sam.integrator.u), "threads" => Threads.nthreads())
    suffix = (COLD ? "cold" : "cached") * (VSM_INTERVAL == 0 ? "_frozen" : "") *
             (ANALYTIC_JACOBIAN ? "_analytic" : "")
    open(joinpath(out_dir, "v3_timing_$(BACKEND)_$(suffix).json"), "w") do io
        JSON.print(io, timing)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(OUT_DIR)
end
