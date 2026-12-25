# SPDX-License-Identifier: MPL-2.0
# Records from SymbolicAWEModels.jl the rates and forces at one state and a short flight of
# a small kite with every aerodynamic mode and every component, for
# `tests/test_agreement.py`.
#
#   julia --project=reference/julia/agreement reference/julia/agreement/record_modes.jl \
#       [out_dir] [case ...]

include("recording.jl")
include("../aero_mesh.jl")
include(joinpath(pkgdir(SymbolicAWEModels), "test", "util.jl"))
include(joinpath(pkgdir(SymbolicAWEModels), "test", "pressure_fixture.jl"))

const OUT_DIR = joinpath(@__DIR__, "..", "..", "..", "tests", "data", "agreement")
const DT = 0.05             # [s]
const N_STEPS = 20
const TOLERANCE = 1e-10     # of the integrator, absolute and relative
const VSM_TOLERANCE = 1e-13 # of the circulation, relative
const WIND = [15.0, 2.0, 1.0]
const WARM_UP = 10          # steps from rest to the state that is compared

"""The two-plate kite of SymbolicAWEModels.jl as `aero` flies it in `wind`: a kite of
points, or a `rigid` one whose stations twist unless `held`, `damped` as its file has it or
by what is the same here and there."""
function two_plate_kite(aero; rigid=false, held=false, billowing=true, curvature=false,
                        wind=WIND, damped=false, more...)
    data = joinpath(mktempdir(), "2plate_kite")
    cp(joinpath(pkgdir(SymbolicAWEModels), "data", "2plate_kite"), data)
    chmod(data, 0o755; recursive=true)
    write_pressure_fixture(data)
    untie_contour(joinpath(data, "airfoils", "1.dat"))
    set_data_path(data)
    set = Settings("system.yaml")
    set.use_wind_vec = true
    set.wind_vec = wind
    vsm_set = VortexStepMethod.VSMSettings(joinpath(data, "vsm_settings.yaml");
                                           data_prefix=false)
    vsm_set.solver_settings.rtol = VSM_TOLERANCE
    vsm_set.solver_settings.max_iterations = 20_000
    vsm_set.solver_settings.flow_curvature = curvature
    if billowing
        only(vsm_set.wings).spanwise_panel_distribution = VortexStepMethod.BILLOWING
        only(vsm_set.wings).billowing_percentage = 8.0
    end
    layout = rigid ? "rigid" : "particle"
    system, transforms =
        load_authoring(joinpath(data, "$(layout)_structural_geometry.yaml");
                       name="agreement_$layout", set)
    rigid && !damped && undamp!(system, set)
    held && foreach(station -> station.model.type = "STATIC", system.spanwise_stations)
    return SymbolicAWEModel(set, system; transforms, vsm_set, aero=Dict(:main_wing => aero),
                            more...)
end

"""Take from `system` and its settings `set` the damping and drag in which a rigid wing here
and in SymbolicAWEModels.jl differ. There a point of a rigid wing has no velocity, so a
line that ends on a station is damped and dragged as if that end stood still, and the
points damped against the wing's frame are slowed otherwise than its equation gives."""
function undamp!(system, set)
    on_stations = Set(point for station in system.spanwise_stations
                      for point in station.points)
    for segment in system.segments
        any(in(on_stations), segment.points) && (segment.model.damping_per_stiffness = 0.0)
    end
    set.cd_tether = 0.0
    foreach(point -> point.model.body_frame_damping = 0.0, system.points)
    foreach(body -> body.model.angular_damping = 0.0, system.bodies)
end

"""Write into the rows of the stations of `sam` the chord and the span axis that it takes
from the sections of its wing, where a row gives none."""
function author_station_axes!(sam)
    for (i, station) in enumerate(sam.definition.spanwise_stations)
        chord = run_value(sam, :spanwise_stations, i, :chord)
        (isnothing(station.model.chord) && !iszero(chord)) || continue
        station.model.chord = collect(chord)
        station.model.y_airf = collect(run_value(sam, :spanwise_stations, i, :y_airf))
    end
end

"Whether the first wing of `sam` is a rigid body."
is_rigid(sam) = sam.definition.wings[1].model.dynamics_type == "RIGID_DYNAMICS"

"""Move the two nodes of the contour at `path` that lie at mid-chord a hundredth of the
chord forward: midway between the two points of a strut, rounding says which one such a
node loads."""
untie_contour(path) = write(path, replace(read(path, String), "\n0.5 " => "\n0.49 "))

"Bring `sam` to a state in motion, at the tolerance of the recording."
function started(sam)
    sam.set.abs_tol = sam.set.rel_tol = TOLERANCE
    init!(sam; prn=false)
    foreach(_ -> next_step!(sam; dt=DT, vsm_interval=1), 1:WARM_UP)
    return sam
end

"The settings of the small systems without a wing, in `wind`."
function small_settings(wind=zeros(3))
    set_data_path(joinpath(pkgdir(SymbolicAWEModels), "data", "2plate_kite"))
    set = Settings("system.yaml")
    set.use_wind_vec = true
    set.wind_vec = wind
    return set
end

small_run(name, set; parts...) =
    SymbolicAWEModel(set, system_definition("agreement_$name", set; parts...))

"""A mass on two lines in series, the upper one of a linear and the lower one of the
nonlinear law `force` of `strain`, swinging and stretching in the wind."""
function hung_mass()
    set = small_settings([8.0, 3.0, 0.0])
    strain = [-0.05, 0.0, 0.01, 0.02, 0.05, 0.2]
    law = SAM.LinearInterpolation([-5.0, 0.0, 60.0, 90.0, 150.0, 300.0], strain)
    points = [Point(; name=:top, pos_ENU=[0.0, 0.0, 0.0], fixed=true),
              Point(; name=:knot, pos_ENU=[0.3, 0.0, -2.05], extra_mass=0.2),
              Point(; name=:mass, pos_ENU=[0.1, 0.4, -4.12], extra_mass=5.0)]
    line(name, ends, unit_stiffness) = KiteGeometry.line_segment(name, ends, set;
        diameter=0.004, rest_length=2.0, density=724.0, unit_stiffness,
        model=SegmentSpring(; unit_damping=40.0))
    segments = [line(:linear, (:top, :knot), 4000.0), line(:nonlinear, (:knot, :mass), law)]
    return small_run("nonlinear_segment", set; points, segments)
end

"A mass reeled in on a winch with the `dynamics` given."
function reeled_mass(name, dynamics)
    set = small_settings([4.0, 1.0, 0.0])
    points = [Point(; name=:ground, pos_ENU=[0.0, 0.0, 100.0], fixed=true),
              Point(; name=:mass, pos_ENU=[2.0, 1.0, 51.0], extra_mass=20.0)]
    segments = [KiteGeometry.line_segment(:line, (:ground, :mass), set; diameter=0.004,
        rest_length=49.0, unit_stiffness=5e4, density=724.0,
        model=SegmentSpring(; unit_damping=500.0))]
    tethers = [Tether(; name=:tether, segments=[:line])]
    winches = [Winch(; name=:winch, tethers=[:tether], winch_point=:ground,
                     model=WinchModel(; dynamics))]
    return small_run(name, set; points, segments, tethers, winches)
end

"A body on the end of a tube of `model`, the other end held, bent and twisted by its load."
function loaded_tube(name, model)
    set = small_settings()
    inertia = Matrix(Diagonal([0.01, 0.02, 0.03]))
    held = Body(; name=:held, pos_ENU=zeros(3), extra_mass=1.0, extra_inertia_KA=inertia,
                fixed=true)
    tip = Body(; name=:tip, pos_ENU=[1.0, 0.0, 0.0], extra_mass=1.0,
               extra_inertia_KA=inertia, model=BodyModel(; angular_damping=0.05))
    materials = [Material(; name=:breukels2011, law="breukels2011",
                          parameters=KiteGeometry.tube_law_parameters(:breukels2011))]
    tubes = [Tube(; name=:tube, bodies=(:held, :tip), diameter=0.15, pressure=3e4,
                  material=:breukels2011, model)]
    # a structure document has a point
    points = [Point(; name=:ground, pos_ENU=zeros(3), fixed=true)]
    sam = small_run(name, set; points, bodies=[held, tip], tubes, materials)
    return sam
end

const TIP_FORCE = [5.0, 8.0, 12.0]      # [N], world frame
const TIP_MOMENT = [6.0, 1.0, -2.0]     # [N m], body frame
const RIGIDITIES = (; EA=1e4, GA=1500.0, GJ=50.0, EIy=100.0, EIz=80.0, shear_coeff=5 / 6,
                    damping=0.05)
const SPRINGS = (; stiffness_axial=1e4, stiffness_shear=3e3, stiffness_torsion=50.0,
                 stiffness_bending=80.0, damping=0.05, anchor_a=[0.5, 0.0, 0.0],
                 anchor_b=[-0.5, 0.0, 0.0])

tube_radius_and_pressure() = (0.075, 0.3)   # [m], [bar]

"""Rigidities of a tube that softens as Breukels' curves do, its bending by the law of
`bending`."""
function softening(bending)
    radius, pressure = tube_radius_and_pressure()
    law = bending(radius, pressure)
    return (; RIGIDITIES..., GJ=SAM.tube_torsion_law(radius, pressure), EIy=law, EIz=law)
end

const TUBES = Dict(
    "timoshenko" => TimoshenkoTubeModel{SAM.ForceLaws}(; RIGIDITIES...),
    "timoshenko_energy" => TimoshenkoTubeModel{SAM.StrainEnergy}(; RIGIDITIES...),
    "elastic" => ElasticTubeModel{SAM.ForceLaws}(; SPRINGS...),
    "elastic_energy" => ElasticTubeModel{SAM.StrainEnergy}(; SPRINGS...),
    "breukels" => TimoshenkoTubeModel{SAM.ForceLaws}(; softening(SAM.tube_bending_law)...),
    "saturating" => TimoshenkoTubeModel{SAM.StrainEnergy}(;
        softening(SAM.tube_saturating_bending_law)...))

"Every kite: its aerodynamics in SymbolicAWEModels.jl and the conditions of this library."
const KITES = Dict(
    "none" => () -> (two_plate_kite(AeroNone()), Dict("aero_mode" => "none")),
    "continuous" => () -> (two_plate_kite(ContinuousAero()),
                           Dict("aero_mode" => "continuous")),
    "direct" => () -> (two_plate_kite(AeroDirect()), Dict("aero_mode" => "direct")),
    "direct_split" => () -> (two_plate_kite(AeroDirect(); billowing=false),
                             Dict("aero_mode" => "direct")),
    "pressure" => () -> (two_plate_kite(AeroPressure(); billowing=false),
                         Dict("aero_mode" => "pressure")),
    "live_polars" => () -> (two_plate_kite(AeroPressure(; live_polars=true);
        billowing=false), Dict("aero_mode" => "pressure")),
    "wagner" => () -> unsteady_kite(; wagner=true),
    "apparent_mass" => () -> unsteady_kite(; apparent_mass=0.7),
    "flow_curvature" => () -> (two_plate_kite(ContinuousAero(); curvature=true),
        Dict("aero_mode" => "continuous", "unsteady" => Dict("flow_curvature" => true))),
    "rigid_none" => () -> (two_plate_kite(AeroNone(); rigid=true, held=true),
                           Dict("aero_mode" => "none")),
    "rigid_direct" => () -> (two_plate_kite(AeroDirect(); rigid=true, held=true,
        billowing=false), Dict("aero_mode" => "direct")),
    "rigid_linearized" => () -> (two_plate_kite(AeroLinearized(); rigid=true, held=true,
        billowing=false), Dict("aero_mode" => "linearized")),
    "rigid_twisting" => () -> (two_plate_kite(AeroLinearized(); rigid=true,
        billowing=false), Dict("aero_mode" => "linearized")),
    "plate" => () -> (plate_kite(), Dict("aero_mode" => "plate")))

unsteady_kite(; terms...) = (
    two_plate_kite(ContinuousAero(; unsteady=UnsteadyAero(; terms...))),
    Dict("aero_mode" => "continuous",
         "unsteady" => Dict(string(k) => v for (k, v) in terms)))

"The four-point kite of SymbolicAWEModels.jl's tests, its aerodynamics that of plates."
function plate_kite()
    set, system, transforms = build_plate_kite(mktempdir())
    return SymbolicAWEModel(set, system; transforms)
end

"What this library needs to make the system of `sam` and what `log` it is compared with."
recording_of(sam, log, conditions; more...) = Dict(
    "structure" => KiteGeometry.structure_document(sam.definition),
    "settings" => settings(sam),
    "conditions" => merge(Dict("wind_ground" => collect(sam.set.wind_vec),
        "profile_law" => Int(sam.set.profile_law), "g" => sam.set.g_earth,
        "winch_brake" => [run_value(sam, :winches, i, :brake)
                          for i in eachindex(sam.definition.winches)]), conditions),
    "dt" => DT, "tolerance" => TOLERANCE,
    "names" => Dict(string(kind) => names_of(sam, kind)
        for kind in (:points, :segments, :bodies, :spanwise_stations, :winches)),
    "log" => log, (string(k) => v for (k, v) in pairs(more))...)

"How the first wing of `sam` solves its circulation."
function vortex_settings(sam)
    solver = sam.aero[1].vsm_solver
    return Dict("rtol" => solver.rtol, "relaxation" => solver.relaxation_factor,
                "core_fraction" => solver.core_radius_fraction,
                "max_iterations" => solver.max_iterations)
end

function record_kite(case)
    sam, given = KITES[case]()
    conditions = Dict{String, Any}(given)
    more = Dict{Symbol, Any}()
    if sam.aero[1] isa SAM.AbstractVSMAero
        conditions["mesh"] = aero_mesh(sam)
        sam.aero[1] isa AeroPressure &&
            (conditions["mesh"]["surface"] = strut_surfaces(sam))
        more[:vortex] = vortex_settings(sam)
    end
    started(sam) # the mesh above is the one of the kite as built, as its structure is
    log = recorded_flight(sam, N_STEPS, DT; solved=is_rigid(sam))
    # what is held follows the motion at the last solve only: at rest it is the panels' own
    (is_rigid(sam) || sam.aero[1] isa Union{AeroDirect, AeroPressure}) &&
        (more[:halted] = merge(state(halt!(sam)), response(sam)))
    is_rigid(sam) && author_station_axes!(sam)
    return recording_of(sam, log, conditions; more...)
end

function record_tube(case)
    sam = loaded_tube("tube_$case", TUBES[case])
    sam.set.abs_tol = sam.set.rel_tol = TOLERANCE
    init!(sam; prn=false)
    set_run_value!(sam, :bodies, :tip, :ext_force_w, TIP_FORCE)
    set_run_value!(sam, :bodies, :tip, :ext_moment_b, TIP_MOMENT)
    foreach(_ -> next_step!(sam; dt=DT, vsm_interval=0), 1:2)
    log = recorded_flight(sam, N_STEPS, DT)
    softens = case in ("breukels", "saturating")
    softens && foreach(unset_rigidity_laws!, sam.definition.tubes)
    recorded = recording_of(sam, log, Dict{String, Any}(); tip_force=TIP_FORCE,
                            tip_moment=TIP_MOMENT)
    softens && name_tube_laws!(recorded["structure"]["tubes"], "breukels", case)
    return recorded
end

"Leave unset the rigidities of `tube` that are laws, which a document cannot hold."
function unset_rigidity_laws!(tube)
    for rigidity in (:GJ, :EIy, :EIz)
        getproperty(tube.model, rigidity) isa SAM.TubeRigidityLaw &&
            setproperty!(tube.model, rigidity, nothing)
    end
end

"""Name in the table `tubes` of a document the laws that the tubes soften by in `torsion`
and in `bending`, as this library reads them."""
function name_tube_laws!(tubes, torsion, bending)
    append!(tubes["headers"], ["torsion_law", "bending_law"])
    append!(tubes["units"], ["-", "-"])
    foreach(row -> append!(row, [torsion, bending]), tubes["data"])
end

const WINCHES = Dict("torque_winch" => (() -> TorqueWinch(), [3.0]),
    "cascaded_winch" => (() -> CascadedLengthWinch(; v_max=2.0, position_gain=4.0,
                                                   velocity_gain=100.0), [48.0]))

function record_winch(case)
    dynamics, control = WINCHES[case]
    sam = reeled_mass(case, dynamics())
    sam.set.abs_tol = sam.set.rel_tol = TOLERANCE
    init!(sam; prn=false)
    foreach(_ -> next_step!(sam; set_values=control, dt=DT, vsm_interval=0), 1:2)
    return recording_of(sam, recorded_flight(sam, N_STEPS, DT, control),
                        Dict{String, Any}(); control)
end

function record_segment()
    sam = hung_mass()
    sam.set.abs_tol = sam.set.rel_tol = TOLERANCE
    init!(sam; prn=false)
    log = recorded_flight(sam, N_STEPS, DT)
    foreach(tabulate_strain_law!, sam.definition.materials)
    return recording_of(sam, log, Dict{String, Any}())
end

"""Give a `material` whose stiffness is an interpolation of force over strain those numbers
under the law that this library reads them by, which a document can hold."""
function tabulate_strain_law!(material)
    haskey(material.parameters, "unit_stiffness") || return
    law = pop!(material.parameters, "unit_stiffness")
    material.law = "force_over_strain"
    merge!(material.parameters, Dict("strain" => collect(law.t), "force" => collect(law.u)))
end

"The two-plate kite at rest under its own wind, its pose held."
function record_equilibrium()
    sam = two_plate_kite(ContinuousAero(); backend=KernelBackend())
    sam.set.abs_tol = sam.set.rel_tol = TOLERANCE
    init!(sam; prn=false)
    start = state(sam)
    mesh = aero_mesh(sam)
    found = find_equilibrium!(sam; rtol=1e-9, max_rounds=100)
    return recording_of(sam, [start, state(sam)],
        Dict("aero_mode" => "continuous", "mesh" => mesh); moment=found.moment,
        residual=found.residual, converged=found.converged)
end

const STEADY_WIND = [15.51, 0.0, 0.0] # of the data of SymbolicAWEModels.jl
const STEADY_DT = 0.2                 # [s]
const SETTLING = [2.0, 18.0]          # [s] flown before each entry of the log

"""The rigid two-plate kite, damped as its file has it, after `find_steady_state!` as called
without arguments and then flown on in the same way until it rests."""
function record_steady()
    sam = two_plate_kite(AeroLinearized(); rigid=true, billowing=false, damped=true,
                         wind=STEADY_WIND)
    conditions = Dict{String, Any}("aero_mode" => "linearized", "mesh" => aero_mesh(sam))
    vortex = vortex_settings(sam)
    sam.set.abs_tol = sam.set.rel_tol = TOLERANCE
    init!(sam; prn=false)
    log = [state(sam)]
    for duration in SETTLING
        find_steady_state!(sam; t=duration, dt=STEADY_DT)
        push!(log, merge(state(sam), response(sam)))
    end
    author_station_axes!(sam)
    return recording_of(sam, log, conditions; vortex, dt=STEADY_DT, settling=SETTLING)
end

const CASES = merge(Dict(name => () -> record_kite(name) for name in keys(KITES)),
    Dict("tube_$name" => () -> record_tube(name) for name in keys(TUBES)),
    Dict(name => () -> record_winch(name) for name in keys(WINCHES)),
    Dict("nonlinear_segment" => record_segment, "equilibrium" => record_equilibrium,
         "rigid_steady" => record_steady))

function main(out_dir=OUT_DIR, cases...)
    for case in (isempty(cases) ? sort!(collect(keys(CASES))) : cases)
        write_recording(joinpath(out_dir, "$case.json.gz"), CASES[case]())
        println(case)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
