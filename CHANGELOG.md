# Changelog

## Unreleased

### Added

- `segment_stretch_stats`: the largest and mean stretch of the segments in tension, a pulley's two as one line. `tube_mass`: the mass of a tube's fabric from its areal density.
- Tubes of springs: `torsion_law` and `bending_law` as a map of numbers soften the springs about the axes with their angles, and `split_tubes` makes a row of stiffer springs of one.
- A file that KiteGeometry.jl places a kite from is refused as one that is not placed; `docs/interface.md` says which document is read.
- `p.wing_drag_frac` scales the drag of a rigid wing that holds its forces (`aero_mode: direct`) too. `scripts/convert_settings.py` shares the kite's mass out as KiteGeometry.jl does, also where the file has bodies that are not the wing's.
- No wind: in no flow at all a wing's loads and their derivatives are zero, not NaN, and below half of `run.min_wind`, so below 0.25 m/s of mean inflow, a wing of any mode has no wake. It has all of it from `run.min_wind` on, 0.5 m/s as in SymbolicAWEModels.jl, and between the two a share that rises smoothly, so that the loads have no jump there: on the V3 the switch at 0.5 m/s changed the force of the air by a fifth. `find_equilibrium` balances a kite hanging in still air.
- `wing_columns`: which columns of the fields of panels, sections, struts and pairs are those of a wing. `effective_alpha` holds the angle the polars are read at for every wing where any lags or has flow curvature.
- Several wings in one system, each with its own frame, aero mode, live polars, circulation, outputs, damping frame and held pose in `find_equilibrium`: `system.wings`, a `mesh` for each in the conditions, the columns `wing_idx` of points and `wing` of bodies. A wing needs no winch: its outputs are taken about the winch its lines lead to, else a fixed point, else the origin.
- A C++ library with a C interface, `include/symawe_casadi.h`, and a Python (`symawe_casadi`) and a Julia (`SymAWECasADi`) package on it. The component equations are written in CasADi and compiled with their Jacobians when the library is built; opening a structure document then needs neither CasADi nor a compiler.
- `Model`: segment, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body and inflated Timoshenko tube as one model x' = f(x, p). `evaluate` gives any of its quantities by name, `fly` steps it with the Rosenbrock method Rodas5P on its sparse Jacobian, `find_equilibrium` solves for the state at rest or flying crosswind, and `copy` gives every thread its own.
- `add_mesh`, `read_system` and `read_project`: the aerodynamic mesh of a wing from its aerodynamic geometry, polars and VortexStepMethod settings, or from an `.obj` file, so that no kite needs another package for it. A mesh in the conditions still wins.
- A rigid wing's `com`, `unit_inertia`, reference points, `aero_z_offset` and `aero_scale_chord`, and its inertia from an `.obj` file or its points' masses where none is given.
- `read_system`, `System`: the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, rigid bodies, tubes and the points riding them included, with a run's wind, brakes and aerodynamic mesh; `split_lines` and `split_tubes` refine it, `write` gives it back as a document, its wing and the columns of other packages included, and `remove_wing` takes the wing off.
- `schema/`: awesIO's structure schema, the columns this library adds to it and the settings it reads. Every document is held to them, with all that is wrong with it in one message.
- `Model.run`: tolerances, sample rate and duration from the settings, which `start`, `step`, `fly` and `simulate` take where a call gives none.
- `scripts/convert_settings.py`: a KiteUtils.jl settings file and its structure document as the two files this library reads.
- `Model.linearize`: the sparse derivatives of the state's rate to the state and to the parameters, the response of the wing's circulation included.
- `VortexSettings`: with it a `Model` solves the wing's circulation itself, by the Vortex-Step-Method, wherever it is evaluated and at the start of every step.
- Laws of one's own: a winch law, a line law, a tube law or the law of the air on a rigid wing written as a kernel outside the library, compiled with `add_compiled_kernels` of the CMake package `symawe_casadi`, which the wheel and the library archive hold (`cmake_dir()`), into a library of the user's own and loaded with `load_laws` (`symawe_add_laws` in C), is named in the structure document like the library's own, under `model` of a winch's `dynamics`, as the `law` of a line's material, as a tube's `model`, as a rigid wing's `aero_mode` or as the `panel_law` of a wing of panels. Its own numbers stand beside the name and are parameters of the model, as `v_max`, `position_gain` and `velocity_gain` of the `CascadedLengthWinch` are; an input whose rate the kernel gives is a state of the law in the model's state. `examples/own_laws` is a library to copy.
- `add_compiled_kernels`: a CMake function that compiles kernels written outside the library, for systems that are not kites; `scripts/kernel_mwe` does so for a chain of point masses.
- Parameters in flight: wind, loads, masses, damping, stiffness, brakes, constraints and the data of winches, pulleys, bodies, tubes and wings are `p.*` fields with a named column per component.
- Constraints and loads: `fix_static`, `fix_sphere`, external forces and moments, apparent mass, damping against the world and the wing, pulley brakes, winches of set speed, of cascaded length control and of several tethers, wind per point.
- Outputs: elevation, azimuth, heading, course, their rates, angle of attack, side slip and loads of the wing, stretched length and force of tethers, winch forces; `linearize` differentiates any of them.
- `place`, `reposition`: a system or a state turned to an elevation, azimuth and heading, with angular rates.
- Tubes: two bending stiffnesses, anchors, spring tubes, strain-energy forms, and the Breukels, Comer-Levy and saturating laws.
- Rigid wings with stations of static or dynamic twist, and flat-plate aerodynamics.
- `aero_mode: direct` holds the panels' forces over a step; `unsteady` adds Wagner's lag, entrained air and flow curvature.
- Flaps: stations of type KINEMATIC, and polars over the angle of attack and their deflection.
- `aero_mode: pressure` spreads the panels' forces over the chord as the pressure on the sections is.
- `use_live_polars`: polars and pressure from NeuralFoil for the sections as the ribs bend them.
- `aero_mode: linearized`: a rigid wing by coefficients linear over each step.
- Segments that follow a table of force over strain.
- `find_equilibrium` with the kite's pose held, at rest or flying crosswind on a great circle or in a turn, its speed, course, sideslip and steering moment found with the shape; `steer`, which applies that moment; `start(warm=True)`; and `find_steady_state`.
- `check_run`, `simulate`, `save_state`, `load_state`, `read_project`, `project_file`.
- `keep_log`: a model keeps the time, the state and any fields after every step of its flight, in a `Log` that `save` and `load_log` keep as a JSON file both packages read. `Model.flight_time` is the time of the flight.
- `run.aero_interval`, `run.aero_keep_last` and `run.min_wind`, from the `solver` block of the settings: a wing solved every so many steps or no more, a failed solve that keeps the last one with a warning, and the least wind a wing has a wake in. Warnings of a flight are `FlightWarning`s, `symawe_warnings` in C.
- `VortexSettings`: `loop` (relaxed, Anderson, Newton), `viscosity` (the artificial viscosity past stall, with its derivatives), `elliptic_start` and `lifting_line`; `VortexSettings(of=system)` reads them from the `solver_settings` of the wing's VortexStepMethod settings.
- Live polars warn once of a section the network does not trust and once of a wing solved outside the sampled angles (`p.live_drift`); `check_live_polar` compares the polar a panel flies by with another solver, XFoil in Julia after `using Xfoil`; and the `airfoil` block of the VortexStepMethod settings gives their `live_offsets`, `n_crit`, `xtr_upper` and `xtr_lower`.
- `simulate` checks its run as `check_run` does and warns of what is suspicious, a rigid wing without stations among it; a structure with a point that is fixed and on a body is refused.
- Per point `aero_force` and `drag_force`, per station `aero_moment` and `tether_moment`, as fields and as properties.
- `save_flight`, `load_flight`: a flight goes on from a file as it would have without it, to the last bit, the wing's circulation and a lagged solve included.
- A step that fails leaves the flight where it began; `fly` and `simulate` raise `FlightFailed` with the states flown until then, and the log keeps them.
- Numbers in place: `model.system.segments[1].unit_stiffness = 5e4` changes the number that the next step reads, for every state, parameter and constant of every component, and reads what the model works out; on a system it is the number the next model is built from. `step(dt)` and `fly(n, dt)` go by the model's own numbers.
- `ODEProblem(model, tspan)`, a package extension for the solvers of OrdinaryDiffEq, and `Model.right_hand_side` for those of scipy: the rate and its Jacobian on a fixed sparse pattern, the circulation held between refreshes or solved at every call.
- `aero_solve`: a model solves what a step holds of the aerodynamics at the start of the step before it (`lagged`) and on a thread of its own while that step is flown (`threaded`), with the same flight to the last bit either way; `snapshot_aero`, `solve_aero` and `use_aero` do the same by a worker of the caller.
- Julia: `step!` is the one of CommonSolve.jl, so that the package is used together with the solvers of SciML.
- A wing without a `dynamics_type` is a rigid body, as in SymbolicAWEModels.jl. Without an `aero_mode` it flies `continuous`, the better model, and not `direct` or `linearized` as there.
- `scripts/profile_v3.py`, `reference/julia/profile_v3.jl`, `scripts/plot_profile.py`: where the CPU time of a V3 step goes on each side.

- `vsm/`: the Vortex-Step-Method as a package of its own, one compiled solver with directional derivatives behind the Python package `VSM` and the Julia package `VortexStepMethod`. They take the place of awegroup's Vortex-Step-Method 2.3.0 and of VortexStepMethod.jl 6.3.1 under the same names, calls and defaults; `vsm/README.md` lists the numbers that change. The solver gives first and second derivatives of every result in directions the caller chooses, which is how the Julia package answers `ForwardDiff`; a repeated `solve!` allocates nothing.
- The solver package is faster than those it replaces: a `solve!` in Julia takes 0.3 to 0.6 of the time of 6.3.1 from a cold start and 0.4 to 0.85 from a warm one, a solve of the V3 kite in Python 12 ms against 94 ms; `vsm/examples/bench_solve.jl` measures it. The drag in the Trefftz plane is found when a solution's `drag_induced_trefftz` is read, and a default loop that fails tries again with a relaxation factor that is stable, which lets a plate spaced by the cosine converge.
- In that library: NeuralFoil, class-shape fits, shrink-wrapped contours and section pressures, which need none of the Python packages they came from.
- In that library too: polar tables (CSV, Arrow, matrices over deflection), contours and section pressures read from files, and an `.obj` surface cut into sections along its span, with the centre and inertia of its mass. `perpendicular_sections` of the Julia package calls it and gives the same sections to 4e-15 m, 15 to 22 times faster on the two `.obj` files of `vsm/data`; where a trailing-edge node lies on the chord line to rounding, it may be first instead of last in the closed outline.
- Workflows that test the C++, Python and Julia sides and check the licence of every file.
- Releases with one compiled library per platform, built with BinaryBuilder.jl (`bin/build_libraries`, recipes `deps/build_tarballs.jl` and `vsm/deps/build_tarballs.jl`), the same bytes from the same sources, inside the Python wheels and loaded by the Julia packages through `symawe_casadi_jll` and `vortex_step_method_jll`, so that installing a release compiles nothing.
- `uv.lock` and `Manifest-v<version>.toml.default` pin every dependency; `bin/install` installs from the latter.
- Plots in the Julia package, in an extension that loads with MakieControlPlots: `plot_geometry` of a system or a state, `plot_flight` and `plot_flight!` of a flight's path and outputs over time, `plot_wing` of the wing's solution along its span, `plot_sphere_trajectory`, `plot_body_frame`, `replay` and `record_flight`. With several wings every wing is drawn, and `plot_wing` and `plot_body_frame` take the `wing`. The package itself loads no plotting library.
- `ends`, `System.ends` in Python and `symawe_ends` in C: the points that each segment joins and the bodies of each tube.

### Changed

- Both packages are under LGPL-3.0-only; the solver package keeps the MIT notices of the packages it carries over.
- `parameters` returns the parameters as the model now has them; `symawe_parameters` takes the place of `symawe_initial_parameters`.
- The settings hold the simulation and its start only. Mass, line drag, winch data and plate polars stand in the structure document, and `p.cd_tether` has a column per segment.
- The columns `init_stretched_length`, `init_tether_force` and `init_stretch_frac` of tethers place them.
- A document that names a body, point, segment or material it does not define is refused, as is an unknown name of a model, law or mode.
- A line follows the law that its material names, `linear` or `force_over_strain`, where the presence of `strain` in the material's parameters decided before; a material of another law that no loaded library has is refused for a line.

### Fixed

- A call gives the same bits in every process. Eigen cut its matrix products into blocks by the cache sizes of the core a process started on, so on a processor with performance and efficiency cores `linearize` and `find_equilibrium`, and the solver package's `anderson` loop on a wing of 300 panels, gave one of two results by chance: the V3's speed found flying crosswind differed by 5e-11 m/s, two kites found together by up to 2e-4 m/s. The blocks now have the same fixed sizes on every machine, which changes results in their last digits where the caches were larger.
- A segment pulls and damps over its rest length, as SymbolicAWEModels.jl now has it, and no longer over its present length.
- `scripts/convert_settings.py` writes `temp_ref: 0` for KiteUtils.jl settings that give no temperature, which is what KiteUtils.jl flies in; left out, this library's 15 degC made the air 5.2 % thinner and every air load that much smaller.
- A panel's chordwise axis is the part of its chord square to its span, as its normal already was and as VortexStepMethod.jl has both. On a swept or billowed panel it leaned along the span, which moved the forces that `aero_mode: pressure` spreads over the chord (the wing's moment was 20 to 38 % from that of SymbolicAWEModels.jl on a kite of two plates, now the wing's force 1 mm along the chord) and turned the angle that Wagner's lag follows (the force 0.2 to 0.8 % off, now equal). The forces of the other modes do not use that axis.
- A panel of the kite model has its chord across its span and its drag along the flow of its section, as the solver package has them. The chord was the mean length of the two section chords and the drag square to the wing's span, 8 to 10 % of the force at swept tip panels.
- A model that solves the circulation of a wing of points lays the sections over the struts as they are and puts the forces on them, held as `p.le_offset` and `p.te_offset`. The offsets of the sections from the struts were those of the kite as built, up to 8 cm from where the V3 kite's circulation was solved. A mesh in the conditions must name its `spanwise_panel_distribution`, the law they are laid by; `UNCHANGED` keeps them as given.
- A winch reels the tether its document names, with the friction its `dynamics` give; both were guessed before.
- A pulley's segment that is also a one-segment tether follows the pulley, as in SymbolicAWEModels.jl. It was held at the tether's length, which changes the V3 beam kite's motion.
