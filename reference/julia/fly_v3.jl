# SPDX-License-Identifier: MPL-2.0
# Flies the V3 kite on SymbolicAWEModels.jl and writes what the Python model needs to fly
# the same kite on the same inputs: the structure document, the settings file, the run's
# conditions and aerodynamic mesh, the settled start, and the flight it is compared against.
#
#   julia --project=reference/julia reference/julia/fly_v3.jl [out_dir]

using V3Kite, SymbolicAWEModels, KiteGeometry, VortexStepMethod, LinearAlgebra, JSON

const OUT_DIR = get(ARGS, 1, joinpath(@__DIR__, "..", "data"))
const PROJECT = "system_psm.yaml"
const TETHER_LENGTH = 262.0     # [m]
const ELEVATION = 70.0          # [deg]
const V_WIND = 7.6              # [m/s]
const STEERING = 0.1            # [-] held after the ramp
const DEPOWER = 0.25            # [-]
const RAMP = (3.0, 5.0)         # [s] start and end of the steering ramp
const SIM_TIME = 20.0           # [s]
const DT = 0.05                 # [s]
const TOLERANCE = 1e-6          # integrator abs and rel tolerance in flight
const STEERING_TAPES = ("steering_right", "power", "steering_left")

function settled_model()
    kite_set = load_kite(PROJECT)
    kite_set.aero_mode = ContinuousAero()
    config = V3SettleConfig(project=PROJECT, kite_set=kite_set, v_wind=V_WIND,
        tether_length=TETHER_LENGTH, dt=DT, num_steps=80, num_substeps=1, decay_steps=30,
        body_start_damping=[0.0, 0.0, 40.0], start_depower=DEPOWER * 100 + 10,
        course_correction_mode=:heading, course_correction_gain=0.05)
    el = deg2rad(ELEVATION)
    sam, _, failed = settle_wing(config;
        position=TETHER_LENGTH .* [cos(el), 0.0, sin(el)], velocity=zeros(3), heading=0.0,
        steering=0.0, depower=DEPOWER, wind_vec=[V_WIND, 0.0, 0.0])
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

"The run's state: what the Python model's state and inputs are made of."
function state(sam)
    return Dict(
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
        "alpha" => alpha,
        "cl" => polar(VortexStepMethod.calculate_cl),
        "cd" => polar(VortexStepMethod.calculate_cd),
        "cm" => polar(VortexStepMethod.calculate_cm))
end

"Fly the open-loop manoeuvre from the settled `sam`, logging the state every step."
function fly!(sam, kite_set)
    log = [merge(state(sam), Dict("time" => 0.0, "steering" => 0.0))]
    for k in 1:round(Int, SIM_TIME / DT)
        time = k * DT
        steering = STEERING * clamp((time - RAMP[1]) / (RAMP[2] - RAMP[1]), 0, 1)
        set_steering!(sam, steering, kite_set.geom)
        set_depower!(sam, DEPOWER, steering, kite_set.geom)
        sim_step!(sam; set_values=[0.0], dt=DT, vsm_interval=0, vsm_min_wind=Inf)
        push!(log, merge(state(sam), Dict("time" => time, "steering" => steering)))
    end
    return log
end

function main(out_dir)
    mkpath(out_dir)
    sam, kite_set = settled_model()
    write(joinpath(out_dir, "v3_structure.yml"), to_yaml(sam.definition))
    cp(joinpath(V3Kite.v3_data_path(), "sim_settings_v3kite.yaml"),
       joinpath(out_dir, "v3_settings.yml"); force=true)
    env = sam.set
    conditions = Dict("wind_ground" => [V_WIND, 0.0, 0.0],
        "profile_law" => Int(env.profile_law),
        "h_ref" => env.h_ref, "alpha" => env.alpha, "z0" => env.z0, "rho_0" => env.rho_0,
        "g" => env.g_earth, "dt" => DT, "tolerance" => TOLERANCE,
        "winch_brake" => [run_value(sam, :winches, i, :brake)
                          for i in eachindex(sam.definition.winches)],
        "induced_vel" => collect(eachcol(sam.aero[1].v_ind)))
    open(joinpath(out_dir, "v3_conditions.json"), "w") do io
        JSON.print(io, merge(conditions, Dict("mesh" => aero_mesh(sam))))
    end
    log = fly!(sam, kite_set)
    open(joinpath(out_dir, "v3_flight.json"), "w") do io
        JSON.print(io, log)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(OUT_DIR)
end
