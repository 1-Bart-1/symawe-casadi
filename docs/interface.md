# What the library offers

The C header `include/symawe_casadi.h` is the reference; the C++, Python and Julia packages call it and add nothing of their own but file reading and arrays. Python's arrays hold one row per point, segment or panel, Julia's one column.

A call gives the same bits whenever it is repeated with the same build of the library: in another process and on another core of the machine, a processor with two kinds of cores included. Matrix products are summed in blocks of fixed sizes, not of the cache sizes of the core a process starts on.

In C++, `include/symawe_casadi.hpp` has the classes `System`, `Component`, `Model` and `Log`, whose functions bear the names of the C functions below without `symawe_`: `Model::find_equilibrium` for `symawe_find_equilibrium`. Arrays are `std::vector`, matrices a `Table` of columns, and what the library refuses is thrown as `Error`. The header asks for a compiler of C++20, not the one that the library is built with. In a CMake project, `find_package(symawe_casadi REQUIRED COMPONENTS library)` gives the target `symawe_casadi::symawe_casadi` where `CMAKE_PREFIX_PATH` names the folder that a release's library archive is unpacked in; `examples/cpp` is such a project.

| what | C | Python | Julia |
|---|---|---|---|
| read a kite system | `symawe_read_system` | `read_system`, `System` | `read_system`, `System` |
| let documents name laws of one's own, built with the CMake package | `symawe_add_laws`, `find_package(symawe_casadi)` | `load_laws`, `cmake_dir` | `load_laws`, `cmake_dir` |
| read the one a project file names, or another of its files | `symawe_project_file` | `read_project`, `project_file` | `read_project`, `project_file` |
| give its wing an aerodynamic mesh from files | `symawe_add_mesh`, `symawe_add_project_mesh` | `System.add_mesh`, `read_system`, `read_project` | `add_mesh!`, `read_system`, `read_project` |
| refine it | `symawe_split_lines`, `symawe_split_tubes` | `System.split_lines`, `split_tubes` | `split_lines!`, `split_tubes!` |
| fly its wings by live polars | `symawe_use_live_polars` | `System.use_live_polars` | `use_live_polars!` |
| turn it to an elevation, azimuth and heading | `symawe_place` | `System.place` | `place!` |
| write it, with its wing or without | `symawe_write_system`, `symawe_remove_wing` | `System.document`, `write`, `remove_wing` | `write_system`, `remove_wing!` |
| names of its components | `symawe_count`, `symawe_name` | `System.names` | `component_names` |
| what its segments, tubes and faces join | `symawe_ends` | `System.ends` | `ends` |
| the centre line of every tube between its bodies | `symawe_tube_lines` | `System.tube_lines` | `tube_lines` |
| numbers of a system or of a model, read and changed where they are | `symawe_find_property`, `symawe_property_name`, `symawe_model_system` | `System.segments[...]`, `Model.system` | `system.segments[...]`, `model.system`, `property_names` |
| assemble a model, copy it | `symawe_build_model`, `symawe_copy_model` | `Model`, `Model.copy` | `Model`, `copy` |
| how a model is flown | `symawe_run` | `Model.run` | `model.run` |
| when a step solves the aerodynamics it holds | `symawe_set_aero_solve`, `symawe_aero_solve_of` | `Model.aero_solve` | `model.aero_solve` |
| that solve by a worker of the caller | `symawe_n_solved`, `symawe_snapshot_aero`, `symawe_solve_aero`, `symawe_use_aero` | `Model.snapshot_aero`, `solve_aero`, `use_aero` | `snapshot_aero!`, `solve_aero!`, `use_aero!` |
| settings of the circulation, and those of a wing's VortexStepMethod settings | `symawe_vortex_settings`, `symawe_default_vortex_settings`, `symawe_vortex_settings_of` | `VortexSettings`, `VortexSettings(of=system)` | `VortexSettings`, `VortexSettings(system)` |
| state as given; state and parameters as they now are | `symawe_initial_state`; `symawe_present_state`, `symawe_parameters` | `Model.state`; `present_state`, `parameters` | `state`; `present_state`, `parameters` |
| a part of either by name | `symawe_field_shape` | `Model.part`, `shape` | `part` |
| the component of a column | `symawe_column_name` | `Model.names`, `row` | `column_names`, `part` with a name |
| the columns of a wing's panels, sections, struts or pairs | `symawe_wing_columns` | `Model.wing_columns` | `wing_columns` |
| the model's quantities | `symawe_field_name`, `symawe_free_points` | `Model.fields`, `free_points` | `fields`, `free_points` |
| evaluate them | `symawe_evaluate`, `symawe_read_field` | `Model.evaluate`, `rate` | `evaluate`, `rate` |
| linearize its rate, or other quantities | `symawe_linearize` | `Model.linearize` | `linearize` |
| quasi-steady state, at rest or flying crosswind | `symawe_find_equilibrium`, `symawe_default_equilibrium_settings` | `Model.find_equilibrium` | `find_equilibrium`, `Equilibrium` |
| external loads that steer the kite | `symawe_steer` | `Model.steer` | `steer` |
| state after flying with the winches braked, the aerodynamics solved at every step | `symawe_find_steady_state` | `Model.find_steady_state` | `find_steady_state` |
| turn a state as a system | `symawe_reposition` | `Model.reposition` | `reposition` |
| the frame of a body along a line | `symawe_frame_quaternion` | `frame_quaternion`, `frame_quaternion_xy` | `frame_quaternion`, `frame_quaternion_xy` |
| rigidities and softening of an inflated tube | `symawe_tube_stiffness`, `symawe_tube_law`, `symawe_tube_law_moment`, `symawe_breukels_tip_force`, `symawe_breukels_collapse` | `tube_rigidities`, `tube_torsion_law`, `tube_bending_law`, `TubeLaw`, `breukels_tip_force`, `breukels_collapse_deflection` | the same, `law_moment`, `law_map` |
| the polar of a wing of flat plates | `symawe_plate_polar` | `create_plate_interpolations` | `create_plate_interpolations` |
| the definitions of the documents | `symawe_definition` | `documents.definition` | |
| a settings file of KiteUtils.jl as the files read here | `symawe_convert_settings` | `symawe-convert-settings`, `convert_settings.convert` | `convert_settings` |
| check a state and parameters before a run | `symawe_check_run` | `Model.check_run` | `check_run` |
| how far its segments are stretched | `symawe_segment_stretch_stats` | `Model.segment_stretch_stats` | `segment_stretch_stats` |
| fly under the winches' holding torque, put back at intervals | `symawe_simulate` | `Model.simulate` | `simulate!` |
| keep a state and parameters on file | `symawe_write_state`, `symawe_read_state` | `Model.save_state`, `load_state` | `save_state`, `load_state` |
| fly | `symawe_start`, `symawe_fly` | `Model.start`, `step`, `fly` | `start!`, `step!`, `fly!` |
| the time of a flight, and the steps of one that failed | `symawe_flight_time`, `symawe_steps_flown`, `symawe_n_stored` | `Model.flight_time`, `FlightFailed.states` | `model.flight_time`, `FlightFailed` |
| keep a log of a flight, on file too | `symawe_keep_log`, `symawe_log_of`, `symawe_log_*`, `symawe_write_log`, `symawe_read_log`, `symawe_free_log` | `Model.keep_log`, `Model.log`, `Log`, `Log.save`, `load_log` | `keep_log!`, `model.log`, `Log`, `save_log`, `load_log` |
| that log as the `SysLog` of KiteUtils.jl and its Arrow file | none | none | with KiteUtils: `keep_log!(model, SysLog)`, `SysLog(model, log)`, `save_log`, `load_log(SysLog, path)` |
| go on with a flight from a file | `symawe_write_flight`, `symawe_read_flight` | `Model.save_flight`, `load_flight` | `save_flight`, `load_flight!` |
| its rate and sparse Jacobian for a solver of others | `symawe_rate`, `symawe_refresh`, `symawe_jacobian_pattern`, `symawe_jacobian` | `Model.right_hand_side` | `ODEProblem`, `rate!`, `refresh!`, `jacobian_prototype`, `jacobian!` |
| what a flight took | `symawe_flight_statistics`, `symawe_set_timed` | `Model.statistics`, `time` | `statistics`, `set_timed!` |
| what went wrong | `symawe_last_error` | raises `LibraryError` | throws |
| what a flight warns of | `symawe_warnings` | `FlightWarning` | `@warn` |
| a live polar against another solver | `symawe_check_live_polar`, `symawe_live_contour`, `symawe_live_coefficients` | `Model.check_live_polar` | `check_live_polar` |
| plots of a kite, a flight and a wing's solution | | | `plot_geometry`, `plot_flight`, `plot_flight!`, `plot_wing`, `plot_sphere_trajectory`, `plot_body_frame`, `replay`, `record_flight` |

## State and parameters

The state `x` holds these fields one after the other, and `d.*` holds the rate of each under the same name:

| field | per | meaning |
|---|---|---|
| `x.pos`, `x.vel` | free point | position [m] and velocity [m/s], world frame (east, north, up) |
| `x.pulley_len`, `x.pulley_vel` | pulley | rest length [m] of its first segment, and its rate |
| `x.tether_len` | tether | rest length [m] |
| `x.winch_vel` | winch | reel-out speed [m/s] |
| `x.wake_lag` | wing, with Wagner's lag | the two states that the circulation lags by |
| `x.station_twist`, `x.station_twist_vel` | turning station | twist [rad], nose up, and its rate |
| `x.body_pos`, `x.body_vel`, `x.body_quat`, `x.body_omega` | rigid body | pose and motion: body-to-world rotation scalar first, angular velocity [rad/s] in the body frame |

The parameters `p`, held over each step, are the model's inputs. They start at what the system gives, one column per component, and may be changed between steps:

| fields | per | meaning |
|---|---|---|
| `p.wind_ground`, `p.g` | system | wind [m/s] at the reference height, gravity [m/s²] |
| `p.wind`, `p.wing_wind` | point, wing | wind [m/s] of its own, with `wind_field: per_point` only |
| `p.extra_mass`, `p.apparent_mass` | point | mass [kg] besides its segments', and mass that resists acceleration but has no weight |
| `p.area`, `p.drag_coeff` | point | drag area [m²] and its coefficient |
| `p.damping_b`, `p.damping_w` | point | damping [1/s] per axis against the frame following the wing and against the world |
| `p.external_force` | point | force [N], world frame |
| `p.fix_static`, `p.fix_sphere` | point | 1 holds it where it is, or on the sphere about the origin that it is on |
| `p.rest_length`, `p.diameter`, `p.density` | segment | rest length [m], without effect on a pulley's or tether's segment, diameter [m] and density [kg/m³] |
| `p.cd_tether` | segment | drag coefficient, on its diameter times its length |
| `p.friction_coeff` | segment | friction coefficient of a segment that sags, on its circumference times its length |
| `p.unit_stiffness`, `p.unit_damping` | segment | stiffness [N] and damping [N s] of a metre |
| `p.compression_frac`, `p.compression_damping_frac` | segment | the share of each that a slack segment keeps |
| `p.face_rest_lengths`, `p.face_stiffness`, `p.face_poisson_ratio`, `p.face_damping`, `p.face_areal_density` | face of fabric | its three sides as it is cut [m], Young's modulus times thickness [N/m], Poisson's ratio, viscosity times thickness [N s/m] and mass per area [kg/m²] |
| `p.pulley_length`, `p.pulley_efficiency`, `p.pulley_damping`, `p.pulley_friction_epsilon`, `p.pulley_brake` | pulley | rope length [m], losses, and 1 to hold the rope |
| `p.torque`, `p.winch_set_length` | winch | motor torque [N m], or the length [m] a cascaded winch goes to |
| `p.winch_drum_radius`, `p.winch_gear_ratio`, `p.winch_inertia`, `p.winch_coulomb_friction`, `p.winch_viscous_friction`, `p.winch_friction_epsilon` | winch | the drum, its gears and their friction |
| `p.winch_brake`, `p.winch_speed_controlled` | winch | 1 holds it, or lets it run on at its speed |
| `p.winch_v_max`, `p.winch_position_gain`, `p.winch_velocity_gain` | winch | the control of a cascaded winch, the own numbers of its law, where a winch follows it |
| `p.body_mass`, `p.body_inertia`, `p.body_com_offset`, `p.body_apparent_mass` | body | mass [kg], inertia [kg m²] about the centre of mass (xx, yy, zz, xy, xz, yz), and where that centre is [m], body frame |
| `p.body_external_force`, `p.body_external_force_b`, `p.body_external_moment_b` | body | force [N], world and body frame, and moment [N m], body frame |
| `p.body_angular_damping`, `p.body_damping_b`, `p.body_damping_w` | body | damping [1/s] per axis of its turning and of its motion |
| `p.body_fix_static`, `p.body_fix_sphere` | body | as of a point |
| `p.tube_axial_stiffness`, `p.tube_shear_stiffness`, `p.tube_torsion_stiffness`, `p.tube_bending_stiffness_y`, `p.tube_bending_stiffness_z`, `p.tube_damping` | tube | rigidities (EA, GA, GJ, EIy, EIz) or spring stiffnesses, and damping [s] over stiffness |
| `p.station_twist`, `p.station_moment_frac`, `p.station_damping`, `p.station_stiffness`, `p.station_mass`, `p.station_area` | station | twist [rad] of one that does not turn, place along the chord its moment is taken about, damping [1/s] and stiffness [N m/rad] of its turning, mass [kg] that turns besides its points', and area [m²] of its plate |
| `p.wing_drag_corr`, `p.wing_drag_frac` | wing | factors on the drag of its plates and on that of a rigid wing that is linearized or holds its forces. A wing that holds its forces keeps this share of the drag of each panel's force, the part along that panel's inflow, where it acts, so that the moment is that of the forces left and the wing moves alike wherever its frame has its origin. A linearized wing scales the drag coefficient of the whole and leaves the moment coefficients, as SymbolicAWEModels.jl does in both modes |
| `p.flap_rest_angle` | flap | angle [rad] its deflection is counted from, at first the one the system is placed at |
| `p.wing_wind_disturbance` | wing | wind [m/s] on top of that at its origin, in its outputs |
| `p.wing_wagner_gains`, `p.wing_wagner_rates`, `p.mean_chordwise`, `p.mean_normal`, `p.mean_chord` | wing, with Wagner's lag | A and b of the indicial function, and the mean axes and chord [m] its angle of attack is taken with |
| `p.held_force_le`, `p.held_force_te` | strut, with held forces | force [N] at its edges, wing body frame; the model sets these itself, as all below |
| `p.held_force_b`, `p.held_moment_b`, `p.held_station_moment` | wing, wing, station, of a rigid wing with held forces | force [N] and moment [N m] of the air on the wing about its origin, wing body frame, and its moment [N m] on a station about the station's span |
| `p.held_traction`, `p.held_traction_moment`, `p.held_residual_arm` | point of a panel, panel, panel, with `aero_mode: pressure` | force [N] of the pressure and friction, its moment [N m] and the arm [m] of what it lacks to the panel's force, wing body frame |
| `p.aero_inputs`, `p.aero_coefficients`, `p.aero_jacobian` | of a linearized wing | angle of attack, side slip, turn rates and station twists; lift, drag, side force, moments and station moments there; and the derivatives of these to each input in turn |
| `p.live_alpha`, `p.live_polars`, `p.live_confidence` | panel, with live polars | angle of attack [rad] the polar was sampled about, its lift, drag and moment coefficients at the `live_offsets` from it, 9, 17, 33 or 65 of each, the least of these that takes the offsets of every live wing, with the last repeated where fewer are sampled, and the network's confidence in them, from 0 to 1 |
| `p.live_drift` | with live polars | how far the solved angle of attack of a panel is from the one its polar was sampled about, over the reach of the samples to their nearer side: of each wing the largest of its panels |
| `p.live_traction`, `p.live_pattern` | point of a panel, panel, with live polars | what the pressure on the bent sections adds up to |
| `p.le_offset`, `p.te_offset` | section | where the leading and the trailing edge of a section are from the line between its struts' [m], wing body frame; found with the circulation where the model solves it, unless the wing is rigid or its mesh `UNCHANGED` |
| `p.induced_vel`, `p.chord_weight`, `p.induced_gap` | panel | the wake's velocity [m/s] at the panel's control point, wing body frame, the share of the panel's first section in its chord line, and the wake's velocity [m/s] at the panel's aerodynamic centre less that at its control point, by which the angle that turns the panel's forces differs from its angle of attack (zero without `correct_aoa`); without effect where the model solves the circulation itself |
| `p.leg_force` | section | the force on the section's leg from the bound vortex to the trailing edge over the air's density [m^4/s^2], wing body frame (zero without `leg_force`); it loads the wings whose settings have `leg_force` as the model is built, and is without effect where the model solves the circulation itself |

Other fields to `evaluate` include, per point, `pos`, `vel`, `wind`, `rho`, `mass`, `force`, of which `aero_force` is the wing's aerodynamic force on it and `drag_force` its own drag with half that of each of its segments, and `acc`; per segment, `tension`, `length` and `rest_length`; per face of fabric, `face_tension`, the lower and the higher principal membrane force [N/m] as [below](#fabric); per tether, `stretched_length` and `tether_force`; per winch, `winch_force`, `winch_friction` and `holding_torque`; per panel, `alpha`, `le_b`, `te_b` and `inflow_b`; per station, `station_angle`, `station_moment`, the `station_aero_moment` and the `station_tether_moment` that add up to it, the one of the air and the other of all else that loads its points, `station_mass` and `station_acc`; per flap, `flap_deflection`; and of the wing, `wing_pos`, `wing_vel`, `wing_acc`, `axes`, `omega_b`, `elevation`, `azimuth` and `distance` with their `_vel` and `_acc`, `heading`, `course`, `turn_rate`, `turn_acc`, `apparent_wind_b`, `angle_of_attack`, `side_slip`, `aero_force_b` and `aero_moment_b`. `Model.fields` lists all.

The fields `c.*` are further numbers that may change between steps, to which `linearize` takes no derivative and which are not part of `p`: `c.profile_law`, `c.h_ref`, `c.alpha`, `c.z0`, `c.rho_0`, `c.temp_ref` and `c.height_ground` of the air; `c.fixed_pos` of fixed points and `c.anchor`, `c.tube_frac` and `c.tube_offset` of riding ones; `c.has_drag` and `c.has_spring` of segments; `c.tube_rest_length`, `c.tube_shear_coeff`, `c.tube_anchor_a` and `c.tube_anchor_b`; `c.station_leading_edge`, `c.station_chord` and `c.station_spanwise`; `c.flap_axis`, `c.flap_chord_a` and `c.flap_chord_b`; `c.wing_force_scale`, `c.wing_inflow_le_frac` and `c.wing_turned_by_stations`. They are changed through `Model.system`.

## Numbers in place

`model.system.segments["kcu"].unit_stiffness = 5e4` changes the number that the next step reads, in the model's own memory: nothing is built again and nothing is copied. A component is found by its index, from 0 in Python and from 1 in Julia, or by its name, among the `points`, `segments`, `faces`, `pulleys`, `tethers`, `winches`, `bodies`, `tubes`, `stations` and `flaps`; the `environment` is one, the `wings` are a list, and the `wing` is the first of them. A vector reads as an array over the same memory, so `model.system.points[0].pos[2] += 1` works too, and it keeps the model alive.

- The parameters `p.*` and constants `c.*` above are properties under their names without the prefix and the kind: `p.winch_drum_radius` is `winches[...].drum_radius`. So is the state: `pos` and `vel` of free points, `first_length` and `vel` of pulleys, `length` of tethers, `vel` of winches, `pos`, `vel`, `quat` and `omega_b` of bodies, `twist` and `twist_vel` of turning stations, and the wing's `wake_lag`. A quaternion is to be of unit length.
- What the model works out from them is read the same way, at the state the flight is at, with the circulation solved there: `tension`, `length` and `wind` of segments; `tension` of faces; `acc`, `force`, `aero_force`, `drag_force`, `mass`, `rho` and `wind` of points; `moment`, `aero_moment` and `tether_moment` of stations; `total_mass`, `acc` and loads of bodies; the wing's `elevation`, `heading`, `angle_of_attack`, `aero_force_b` and more. It cannot be set. `property_names` lists all of a kind.
- Setting what cannot change is refused with the reason: names and connections, laws and tables, and any number that has no effect on this model, such as the `rest_length` of a tether's segment, which follows the tether's `length`.
- `step`, `fly` and `start` go by the model's own numbers where no parameters or state are given. A call that is given `p` or `x` goes by those and leaves the model's own alone, but for the constants `c.*`, which it shares. `parameters` returns a copy of the parameters as they now are. Copies of a model have numbers of their own.
- On a `System` the same properties are the numbers that its next model is built from. What follows from how it is placed is NaN there until it is given: a tube's `rest_length`, a flap's `rest_angle` and a winch's `set_length`. Python refuses to change a system as a whole while arrays over its numbers are in use, Julia to use such arrays afterwards.
- A tube keeps its shape at rest where its anchors change in a model. The entrained air of `unsteady` is part of the points' `apparent_mass` once a model is built.

The numbers that SymbolicAWEModels.jl lets one change on `sam.sys_struct` are called here:

| there | here |
|---|---|
| `points[k].pos_w`, `vel_w`, `wind_vec`, `anchor_b` or `pos_b`, `beam_frac`, `beam_offset_b` | `points[k].pos`, `vel`, `wind`, `anchor`, `tube_frac`, `tube_offset` |
| `points[k].ext_force_w`, `body_frame_damping`, `world_frame_damping` | `points[k].external_force`, `damping_b`, `damping_w` |
| `segments[k].l0` | `segments[k].rest_length` |
| `pulleys[k].sum_len`, `len` | `pulleys[k].length`, `first_length` |
| `tethers[k].len` | `tethers[k].length` |
| `winches[k].set_value` | `winches[k].torque`, or `set_length` with a length controller |
| `winches[k].viscous_coefficient`, `inertia_total`, `init_vel` | `winches[k].viscous_friction`, `inertia`, `vel` |
| `tubes[k].EA`, `GA`, `GJ`, `EIy`, `EIz` | `tubes[k].axial_stiffness`, `shear_stiffness`, `torsion_stiffness`, `bending_stiffness_y`, `bending_stiffness_z` |
| `stations[k].le_pos`, `y_airf`, `flap_axis`, `flap_chord_refs`, `flap_rest_delta` | `stations[k].leading_edge`, `spanwise`, `flaps[k].axis`, `chord_a` and `chord_b`, `rest_angle` |
| `wing.aero_scale_chord`, `wind_disturb`, `group_points_moment` | `wing.force_scale`, which is 1 plus that, `wind_disturbance`, `turned_by_stations` |
| `set.wind_vec`, `g_earth`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0` | `environment.wind_ground`, `g`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0` |
| `set.cd_tether` | `segments[k].cd_tether`, of each line |

## Solvers of others

`Model.right_hand_side` in Python gives `rate(t, x)` and `jacobian(t, x)` as scipy's `solve_ivp` takes them. In Julia, with SciMLBase or OrdinaryDiffEq loaded, `ODEProblem(model, tspan)` is the flight from the state the model is at, with its sparse Jacobian:

```julia
using OrdinaryDiffEqRosenbrock, SymAWECasADi
flown = solve(ODEProblem(model, (0.0, 10.0)), Rodas5P())
```

The model is the problem's `p`, so that a callback changes its numbers in place: `integrator.p.system.winches[1].torque = 20.0`. What a step of the library holds, the wing's circulation above all, is found anew every `refresh_every` seconds, 0.05 unless given, or at every call where that is 0; `right_hand_side(solved=True)` likewise in Python, where `refresh(x)` finds it anew. With the circulation held neither function allocates. Solved at every call it is as exact as `rtol` of the `VortexSettings`, which must then lie well below the solver's tolerance.

The rate of a quaternion draws it back to unit length, so it needs no projection.

On the V3 kite over 2 s of the logged flight, the circulation refreshed every 0.05 s, `Rodas5P` of OrdinaryDiffEq and that of the library (`run.solver`) end 7e-6 m apart at tolerances of 1e-4 and 1.5e-7 m apart at 1e-6. On a loaded machine the solver of OrdinaryDiffEq took 0.57 s and 0.50 s per simulated second at those tolerances, the smallest of three runs each, and the library's own 0.09 s and 0.38 s.

## Plots

The Julia package draws a kite, its flights and its wing's solution once MakieControlPlots is loaded, with a backend of Makie: GLMakie for a window, CairoMakie for files. Without it the package loads no plotting library, and the functions have no methods. Each returns a figure of Makie, which `CairoMakie.save("kite.png", figure)` writes. With several wings every wing is drawn. MakieControlPlots and the backends both export `plot` and `save`, so these two are written with their module.

```julia
using CairoMakie, MakieControlPlots, SymAWECasADi
model = Model(read_project("system.yaml"); vortex=VortexSettings())
states = simulate!(model, nothing, nothing)
plot_geometry(model, states[:, end]; radius=12, tension=true)
plot_flight(model, states; outputs=["elevation", "tension" => ["kcu"], "winch_force"])
plot_wing(model, states[:, end])
replay(model, states; speed=2, follow=1)
```

| function | draws |
|---|---|
| `plot_geometry(model, x, p)`, `plot_geometry(system)` | the system in three dimensions: points, segments, bodies, fabric, tubes along their centre lines as their bodies turn them, the wings' panels and the force of the air on each. `tension` colours the segments by their tension [N] and fabric by its higher principal membrane force [N/m], `frames` adds the axes of every wing and body, `radius` [m] keeps only what is that near the wings' panels in view, and `follow`, a wing's number or name, draws all in that wing's frame, so that the view goes with it |
| `plot_geometry(models, states, ps)` | the first of several models so, and of the others, pale, the points, segments, sides of fabric and tubes, each at its own state |
| `MakieControlPlots.plot(model)`, `MakieControlPlots.plot(models)` | `plot_geometry` of a model, or of several, in their own states |
| `plot!(model, x, p)`, `plot!(models, states, ps)` | the figure that `plot_geometry` made of the model, or of the first of the models, again at another state |
| `plot_flight(model, states, p)` | the path of every wing, or of a `point`, and each of the `outputs` over time on an axis of its own: any field by name, or `field => names` for some of its components; a vector gives a line for each of x, y and z, and angles are in degrees. `plot_flight!(figure, ...)` adds a second flight to compare, each under its `label` |
| `MakieControlPlots.plot(model, states, p)`, `MakieControlPlots.plot(models, flights; labels)` | `plot_flight` of a flight, or of the first model's with those of the others added |
| `plot_wing(model, x, p; wing)` | of the `wing` of a number or name, else of every wing under its name, along the span, for every panel: angle of attack, the lift coefficient of its polar there, the circulation that gives this lift on its chord in its flow, and the force of the air |
| `plot_sphere_trajectory(model, states, p)` | where each wing is seen from the point it flies about, on the unit sphere; a list of flights is drawn together |
| `plot_body_frame(model, x, p; wing, dir)` | the leading and trailing edge of the `wing`, the first by default, and its struts' ends in its own frame, from the `:front`, the `:side` or the `:top`, with `extra_points` such as measured ones over them |
| `replay(model, states, p)`, `replay(models, flights, ps)` | the figure of `plot_geometry` with a slider through the flight, or through those of several models together, and buttons that step it and play or pause it: `speed` times as fast as flown, at once with `autoplay`, again from its end with `loop` |
| `record_flight(path, model, states, p)`, `record_flight(path, models, flights, ps)` | the same as a film, an `.mp4` or a `.gif` |

In a window the segment or body under the mouse is named, a segment with the points at its ends; a click keeps it in view, and a click beside all of them the whole again. A flight is seen as it goes by `plot!(model)` after each of its steps:

```julia
figure = plot_geometry(start!(model); follow=1)
for step in 1:1000
    step!(model)
    plot!(model)
end
```

A state `x` and parameters `p` left out are the model's own, and `p` may be a matrix with a column for every state of a flight. `ends(system, "segments")` gives the two points that each segment joins, `ends(system, "tubes")` the two bodies of each tube and `ends(system, "faces")` the three corners of each face of fabric, by index, which is what the drawing of a system goes by.

## Aerodynamics on another core

What a step holds of the wing's aerodynamics, the circulation above all, is solved at the start of that step. Where one flight is to use two cores, `aero_solve` of a model moves that solve to a thread of the model's own:

| `aero_solve` | a step goes by the solve from | solved |
|---|---|---|
| `now`, the default | the state it starts at | at its start |
| `lagged` | the state and the numbers that the step before it started with | at its start, on the stepping thread |
| `threaded` | the same | on the model's thread, while the step before is flown |

```python
model = Model(system, vortex, aero_solve="threaded")  # or model.aero_solve = "threaded"
```

```julia
model = Model(system; vortex, aero_solve=:threaded)  # or model.aero_solve = :threaded
```

In C it is `symawe_set_aero_solve`. The lag is what changes the flight, the thread only when it is computed: `lagged` and `threaded` give the same states to the last bit, so a flight on two cores can be repeated on one. One option holds both because a thread without the lag would have the step wait for it.

- A step that has none before it goes by a solve at its own state, which it waits for, and the step after it goes by that solve as well: the first step after `start` (so also after `reposition`, whose state a flight is started at), after `refresh` and after a change of `aero_solve`.
- A number changed in place between two steps, or parameters given to a step, act on that step at once and on the solve that the step after it goes by: every solve is used exactly one step after the state and the numbers it started from.
- An error of a solve is thrown, as it is, by the step that would have gone by it; the step after that begins anew.
- The thread is created by the first step that needs it and joined when the model is freed or `aero_solve` changes; a copy has its own and goes on as the model it was copied from would, also when it is copied while a solve runs. The solve reads a snapshot of the state and the numbers and works in memory of its own; the step reads only what a finished solve found.
- Reading what the model works out, evaluating and linearizing solve where they are, as before.

On the V3 kite of `tests/data/v3` (steps of 0.05 s, the logged flight from 2.75 s on for 10 s, up to 17 m/s), the lagged flight leaves the unlagged one by 0.09 m of the kite's position after 5 s and 0.21 m at most through the logged steering ramp (turning at up to 0.50 rad/s), with tether forces at most 1.5 N of up to 194 N apart; steered 2.5 times as hard (0.81 rad/s) by 0.29 m and 6.4 N of up to 545 N. The solve is 2.6 ms of the 19 ms of CPU time that a step of this kite takes, so that is what a free second core saves per step: the stepping thread's own CPU time fell from 18.4 to 16.1 ms (smallest of 7 alternating runs of 100 steps; medians 19.6 and 19.5 ms), and `lagged` alone took 19.1 ms (median 21.5 ms). It was measured on a machine without a free core (20 cores, load 70), where the wall time per step was 25.1, 29.3 and 23.9 ms at the least and 33, 40 and 44 ms in the median for `now`, `lagged` and `threaded`: there the thread gains nothing.

A worker of the caller does the same where the library is to start no thread: `snapshot_aero` takes the state the flight is at and the model's own numbers, `solve_aero` solves there and may run on another thread while the model steps, and `use_aero` hands its result to the next step.

## What steps a flight

`run.solver`, `solver: solver` in the settings file, picks the method that steps a flight. It may be changed at any time and counts from the next step on, which begins without the history of the steps before.

```python
model.run.solver = "Rodas5P"  # or "Euler", or "BDF", the default
```

```julia
model.run.solver = :Rodas5P  # or :Euler, or :BDF, the default
```

In C it is `symawe_run(model)->solver = SYMAWE_SOLVER_RODAS5P`.

| `run.solver` | method | choose it for |
|---|---|---|
| `BDF` | backward differentiation formulas of order one to five: many cheap steps on a Jacobian that serves for several of them | most flights, long lines above all |
| `Rodas5P` | a Rosenbrock method of order five: fewer steps, each with a Jacobian and a factorization of its own | calls of a few milliseconds that each solve the circulation, single inflated tubes, motions that are hardly damped |
| `Euler` | implicit Euler steps of `run.fixed_step`, 2.5 ms unless changed, corrected so that they hardly damp slow motions | flights that are watched live or steered by hand, kites with beams above all |

The tolerances bound the error of a step of Rodas5P, and a tenth of them that of BDF, so that both end about as close to the true course at the same tolerances. Euler steps go by none. BDF ends the V3 kite, after 2 s of the logged flight, within 2e-5 m of a solution at 1e-10 at tolerances of 1e-4, and within 2e-7 m at 1e-6.

BDF goes on from its steps before, so a flight started anew at a state it reached goes on alike to the tolerances and not to the last bit, which `save_flight` is for. Every new solve of the circulation is a jump that shortens its steps after it: calls of a few milliseconds fly faster by BDF with an `aero_interval` that solves it every 0.05 s or so. Under BDF a fast motion that is hardly damped rings on at about the tolerance; `find_steady_state` keeps it to orders one and two, under which that dies out.

Euler steps are for a live simulation: their size stays, so the frames of a flight take more nearly the same time. What steps of 2.5 ms add to a motion's own damping, as a share of the critical one, is 0.003 % at 1 Hz, 0.2 % at 4 Hz and 5.5 % at 16 Hz, where implicit Euler steps without the correction add 0.8, 3 and 12 %. A step that has no solution is halved, and grows back. Built for WebAssembly and run in Node.js, 1 s of steered flight in frames of 20 ms takes, on one core of a machine shared with others (smallest time of each frame over 9 runs):

| | BDF at 1e-3 | Euler | largest error of a point by Euler, after 1 s |
|---|---|---|---|
| V3 of points | 0.27 s, slowest frame 9.1 ms | 0.24 s, 8.6 ms | 6 cm |
| V3 with inflated tubes as beams | 0.71 s, slowest frame 30 ms | 0.38 s, 13.3 ms | 2 cm |

The error grows with the flight: after 8 s of it, turning, the kite is 0.5 to 1 m from where BDF has it, so results that are to be compared are better flown by BDF. An `aero_interval` of 3 takes the two flights to 0.12 and 0.29 s.

## How often and how the wing is solved

`run` of a model says when a step solves, whatever `aero_solve` is, and the `solver` block of the settings file gives it its first values:

| `run.` | | default |
|---|---|---|
| `aero_interval` | steps from one solve to the next, as `vsm_interval` of SymbolicAWEModels.jl; 0 solves no more, so that the flight goes on in the wake and with the held forces of the last solve; `find_steady_state` solves at every step whatever it is, as `find_steady_state!` there | 1 |
| `aero_keep_last` | a step whose solve fails goes by the last solve that did not, and the flight warns of it once, as `vsm_warn_on_fail`; without, the step fails | off |
| `min_wind` | mean apparent wind [m/s] from which on a wing has all of its wake; below half of it the wing has none, and no forces where it holds them over a step, and in between a share that rises smoothly | 0.5 |

The first step of a flight always solves. Between solves a step takes the numbers of the last one, also where its parameters are given; with `lagged` or `threaded` the solve for a step that is due one starts a step before it, as with an interval of 1. `refresh` solves at once, whatever the interval. A flight warns of each kind of thing once: in Python as a `FlightWarning` when `step`, `fly` or `simulate` return, in Julia by `@warn`, in C by `symawe_warnings`.

How the circulation is solved is in `VortexSettings`, whose one home on file is the `solver_settings` block of the wing's VortexStepMethod settings, the file that `add_mesh` and `read_project` lay its panels by. `VortexSettings(of=system)` (`VortexSettings(system)` in Julia) gives what that block says, for the model to be built with, and takes any setting given over it. With several wings it is the block of the first that has a mesh, and `wing=` names another by its place, from 0 in Python and from 1 in Julia. A model takes one `VortexSettings` for all its wings or a list of one for each wing of the system in turn, as in `Model(system, [VortexSettings(of=system, wing=k) for k in range(2)])`, and each wing's circulation is then solved as its own say; in C, `symawe_build_model` takes their number.

| `solver_settings` | `VortexSettings` | |
|---|---|---|
| `relaxation_factor`, `rtol`, `max_iterations`, `core_radius_fraction` | `relaxation`, `rtol`, `max_iterations`, `core_fraction` | the factor of each update of the relaxed loop, `null` or 0 for 0.8 of the largest that is stable in attached flow; the change to stop at; the iterations of the relaxed and the accelerated loop; the core radius of a bound vortex over its length |
| `tol_reference_error` | `smallest_circulation` | the least circulation [m^2/s] that the change is compared with |
| `stagnation_patience`, `stagnation_rtol` | `patience`, `improvement` | a loop stops where the change has not fallen by this share in so many iterations; 0 for never |
| `solver_type`: `LOOP`, `ANDERSON`, `NONLIN` | `loop`: 0, 1, 2 | relaxed fixed-point iteration, the same accelerated, Newton's method |
| `anderson_depth`, `anderson_beta`, `anderson_fallback_to_base` | `anderson_depth`, `anderson_mixing`, `anderson_falls_back` | the updates that the accelerated loop mixes, the share of the mixed update it takes, and whether the relaxed loop follows where it fails |
| `newton_max_iterations`, `newton_pseudo_time_step`, `newton_fallback_to_base` | `newton_iterations`, `pseudo_time_step`, `newton_falls_back` | the iterations of Newton's method, its pseudo time step where it stalls, and whether the relaxed loop follows where it fails |
| | `atol` | the change of the circulation [m^2/s], 1e-5, that Newton's method may stop at as well, on top of `rtol` of the largest; no key of the file, as in VortexStepMethod.jl |
| `is_with_artificial_viscosity`, `artificial_viscosity_factor` | `viscosity` | the smoothing along the span past stall of Li, Gaunaa, Pirrung and Lonbaek; 0 for none |
| `type_initial_gamma_distribution`: `ZEROS`, `ELLIPTIC` | `elliptic_start` | what a solve from no circulation starts from |
| `use_gamma_prev`, or `use_gamme_prev` where that is not given | `from_last` | whether a solve starts from the circulation of the last one; without, every solve of a flight starts from none |
| `aerodynamic_model_type`: `VSM`, `LLT` | `lifting_line` | the flow at the control points, or at the aerodynamic centres by the trailed vortices alone |
| `correct_aoa` | `correct_aoa` | the forces turned by the angle of attack at the aerodynamic centres, in what the bound vortex being curved, swept or cut by oblique ribs induces there as well, in place of the one at the control points; the circulation and the coefficients stay those of the control points, and a lifting line has it so already |
| `is_with_attached_trailed_force` | `leg_force` | the Kutta-Joukowski force on the vortices' legs from the bound vortex to the trailing edge (Gaunaa, Li and Pirrung 2026): the leg at a section carries the difference of the circulations beside it, in the mean of the inflows beside it and what the wake induces where the control points lie along it. The solve gives it over the air's density as `p.leg_force`, and it loads the section's leading and trailing edge from that share of the chord, three quarters or on a lifting line one quarter; with `aero_mode: pressure` the surfaces of the panels beside the section take it |
| `is_with_viscous_drag_correction`, `mu` | `span_friction` | the dynamic viscosity of the air [Pa s], 1.81e-5 where `mu` is not given, with which the flow along the span adds to the friction of every panel (Gaunaa et al. 2024), as drag and as a force along the span, both on the quarter chord; 0 for none. A wing is wired with it only where it is above 0 as the model is built |

The loops are those of the solver package, one definition for both, and so is the reader of the block: every key of the solver package's settings acts on a kite's solve or is refused by name where the file is read, with a key that the package does not know. The loops follow one another as in VortexStepMethod.jl 6.3.1: the accelerated loop and Newton's method run with a relaxation of 0.03 whatever `relaxation_factor` is, and a relaxed loop that does not converge runs once more from where it began, with half the relaxation or, where that is less, 0.8 of the largest that is stable in attached flow. What a loop finds counts only where it is physical, every panel inducing less than the inflow it meets; a solve that ends elsewhere fails and says so. `density` and `mu` give the Reynolds number of an `airfoil` block's polars, and `mu` the friction of the flow along the span, and nothing else, the air of a flight being the atmosphere's; `n_panels` must be the sum of the wings'. Refused when `true` are `calc_only_f_and_gamma` (a model works out every field it is asked for) and `flow_curvature` (a wing has it by `unsteady` of its row in the structure); refused whatever they say are `artificial_damping`, `k2` and `k4`, which the artificial viscosity replaced. The derivatives of a solve, which `linearize`, `find_equilibrium` and a `solved` right-hand side use, are those of the solution whatever the loop, the artificial viscosity included, also where its weights follow a flap's deflection.

## Structure file

The structure is a YAML or JSON document as awesIO's `structure_schema.yml` defines it: tables of `headers`, `units` and rows of `data`. `schema/structure_schema.yml` is that file, and `schema/structure_columns.yml` declares the columns that this library reads besides, each with its unit, values and default. The library is built with both and holds every document to them. It refuses one with all that is wrong with it, such as `segments row 1 (tether_1) points names kcu2, which is not there in points`.

Beyond the schema it also refuses a name that is taken twice, a reference to a row that is not there, an `n_points` or `connectivity_sha` of another structure, and a filled column that neither file declares. With `strict` false such a column is let be. An empty cell (`null`) of an optional column takes the default.

The length a tether is placed at, `init_stretched_length`, and its `init_tether_force` or `init_stretch_frac` there are applied as the document is read: what hangs from the tether's free end moves with it.

The document is a placed kite. The files that V3Kite.jl keeps of its kites are not: they are what KiteGeometry.jl places a kite from, with `variables`, `transforms`, design positions (`pos_cad`, `pos` of bodies), rows by index, `n_segments` of a line and the `type` of a point, and no units or metadata. KiteGeometry.jl reads those, places the kite, divides its lines and writes the structure document with `to_yaml`; that document is what this library reads, and such a file itself is refused as one that is not placed. `reference/julia/fly_v3.jl` and `reference/julia/beam_structure.jl` write `tests/data/v3/v3_structure.yml` and `v3_beam_structure.yml` that way. Of what a placed document says of placing, `init_stretched_length`, `init_tether_force` and `init_stretch_frac` of a tether are read, as above.

`write_system` gives the document back as the system is placed and split, with the columns and blocks of others as they were. A rope whose sides over a pulley are of several segments has them in the column `sides` of `pulleys`.

## Settings file

The settings say what is simulated and from where. `schema/settings_schema.yml` declares every key; only `wind_vec` has no default.

```yaml
system:
  sim_time: 60.0 # [s]
  sample_freq: 20 # [Hz]
  g_earth: 9.81 # [m/s^2]
solver:
  abs_tol: 1.0e-6
  rel_tol: 1.0e-6
  aero_interval: 1 # steps from one solve of the wing's aerodynamics to the next; 0 for no more
  aero_keep_last: false # whether a failed solve keeps the last one, with a warning
  min_wind: 0.5 # apparent wind from which on a wing has all of its wake [m/s]
  solver: BDF # or Rodas5P or Euler
  fixed_step: 0.0025 # of the solver Euler [s]
initial: # what is left out stays as the structure has it
  l_tethers: [250.0] # length the tethers of each winch are placed at [m]
  elevations: [70.0] # of the kite, seen from its winch or its fixed tether end [deg]
  v_reel_outs: [0.0] # of each winch [m/s]
  depowers: [25.0] # [%], for segments with depower_lengths
lines: # see Lines below
  tether_segments: 6 # of each tether that a winch reels; as the structure has it where unset
  bridle_segments: 1 # that each other line becomes, the two sides of a rope over a pulley too
  sag: false # whether segments bend and go slack smoothly, their drag integrated along them
environment:
  wind_vec: [7.6, 0.0, 0.0] # at the reference height, east, north and up [m/s]
  wind_field: profile # or per_point
  profile_law: 3 # 0 constant, 1 exponential, 2 logarithmic, 3 exponential-logarithmic
  h_ref: 6.0 # reference height [m]
  alpha: 0.08163 # exponent of the exponential profile
  z0: 0.0002 # surface roughness [m]
  rho_0: 1.225 # density of the air at sea level [kg/m^3]
  temp_ref: 15.0 # [degC]
  height_gnd: 0.0 # height of the ground station above sea level [m]
```

A model starts with these values. Wind, gravity and rest lengths are parameters, and `run` holds `abs_tol`, `rel_tol`, `sample_freq`, `sim_time`, `aero_interval`, `aero_keep_last`, `min_wind`, `solver` and `fixed_step`, which `start`, `step`, `fly` and `simulate` take where a call gives none.

A key of a KiteUtils.jl settings file that is not among these is refused with where it belongs now. The library makes both files of such a settings file and its structure, and tells what it moved and dropped: `symawe_convert_settings` in C, in Python `convert_settings.convert` on the two texts and the command `symawe-convert-settings` of the wheel, `python -m symawe_casadi.convert_settings`, on files, in Julia `convert_settings` on the two texts or on four paths. What is told is a line `section key: what` per key in C and for the command, a dictionary by `(section, key)` in Python and pairs `(section, key) => what` in Julia.

## Lines

A segment's `material` gives its `density` and either a `youngs_modulus` or a law of its own: `force` [N] at each of two or more rising `strain`s, linear between them and beyond. `p.unit_stiffness` and the compression fractions have no effect on a segment with such a law; its damping is `unit_damping` over the rest length.

The `lines` of the [settings file](#settings-file) say how finely the lines outside the wing are modelled. `tether_segments` must be a multiple of the segments the structure gives the tether. The new points lie evenly on each line, those of a tether with its `body_frame_damping`, and the parts are named after it: `line_1`, `line_2`. Where a program sets the rest length of a line, such as a steering tape, it gives each part its share. A document that `write_system` writes holds the parts as lines, so settings with `bridle_segments` split them again.

Without `sag` a segment is a straight spring, which keeps its `compression_frac` of stiffness when it is slack, and its drag is that of the wind at its middle, half on each end, as SymbolicAWEModels.jl has it. With `sag` each segment is a line that hangs as a parabola under the air and its weight, in balance at every instant, without states of its own:

- Its tension T follows from the strain ε of its chord, its stiffness EA and the load F across it: T² (T − EA ε) = EA (1 + ε) F² / 24. Taut, that is the straight spring; slack, the line pulls by its load alone and never pushes, so `p.compression_frac` and `p.compression_damping_frac` have no effect, and its damping fades out as it goes slack and at most cancels the pull.
- Its drag is ½ ρ d (`drag_coeff` |vₙ| vₙ + π `friction_coeff` |vₜ| vₜ) per metre, of the wind vₙ across and vₜ along it, as equations 9.6 and 9.7 of [Poland's thesis](https://doi.org/10.4233/uuid:09296015-51b1-4148-bce5-97d92485ca32) have it. It is integrated along the segment from the wind at its ends and its middle, and each end bears its share by leverage. A slack line bows with the wind, so it bears the share (chord / rest length)² of that.

One segment of 8 m and 2.5 mm in a wind of 20 m/s across pulls within 1 % of a line of forty while its ends are at most 1 % nearer than its length, within 4 % at 5 % and within 10 % at 20 %. It leaves out the line's own sideways motion: thrown from slack to taut, its peak pull is 5 % above that of a line of 24 segments, and that of three segments 2 %. So split a line whose slowest mode matters, such as a main tether. Segments with a law of their own stay straight, and rods, which are segments with a `compression_frac` of 1, stay straight and whole. A tether, or a side of a rope over a pulley, shares its length evenly over its segments, so one that has both rods and lines is refused where it would be split.

## Fabric

The `canopy_model` of a wing says what its `canopy_faces` are. With `membrane` they are fabric: each a flat triangle between three points that bears tension only. With `none`, the default, they are kept in the document and bear and weigh nothing, so that the canopy is the segments between its points, also where the wing names a `canopy_material`, as the files of SymbolicAWEModels.jl do. `system.faces` are the faces that bear load, empty without a membrane, and a document written back always states the model.

The `canopy_material` of a membrane is of the law `membrane`, whose `membrane_stiffness` is Young's modulus times the thickness [N/m] and whose `areal_density` [kg/m²] each face shares among its corners as mass. A face of four corners is refused: split it in two.

A face has one strain all over, Green's, from the sides it is cut to: `rest_lengths` [m], from the first point to the second, the second to the third and the third to the first, or the sides as the points are placed where the column is unset. Its forces are the gradient of a strain energy per area at rest, which has three states by the principal strains e1 ≥ e2 and Poisson's ratio ν, `poisson_ratio`, 0.3 unless given:

| state | where | energy per area |
|---|---|---|
| taut | e2 + ν e1 ≥ 0 | that of plane stress, E t / (2 (1 - ν²)) ((e1 + e2)² - 2 (1 - ν) e1 e2) |
| wrinkled | else, e1 > 0 | E t e1² / 2: the fabric pulls along e1 and wrinkles across it |
| slack | else | none |

A wrinkled or slack face keeps 1e-4 of its taut energy besides, so that its points stay held. `damping` [N s/m], the fabric's viscosity times its thickness, resists the rate of the strain in every state. The fabric bears no pressure of its own: the air loads the points.

`system.faces` have `rest_lengths`, `stiffness`, `poisson_ratio`, `damping` and `areal_density` to read and set, and `tension`, the lower and the higher principal membrane force [N/m]. That is the force that goes with Green's strain (second Piola-Kirchhoff). Fabric stretched to λ times its length pulls with λ times as much per metre of its width as cut, which is the number to compare with a measurement or a strength. `write_system` writes the sides they are cut to, so that a kite written as it has deformed is read back with the same fabric, and `poisson_ratio` and `damping`. A `stiffness` or `areal_density` set on a face is not written: both belong to the material in the document, which stays as it was read.

## Rigid wings, stations and plates

A wing is a rigid body unless its `dynamics_type` is `PARTICLE_DYNAMICS`, as in SymbolicAWEModels.jl. A wing whose row and conditions name no `aero_mode` flies `continuous`, its panels' forces following the motion within a step, which neither depends on the step nor leaves a term out of the derivatives. SymbolicAWEModels.jl holds them over a step for a wing of points (`direct`) and linearizes a rigid wing (`linearized`): a file that is to fly here as it does there names its mode. It is the `body` it names, and its points ride on that body. `angular_damping` [1/s] damps the body per axis: that of the body's own row, where that gives none that of the wing's row, and with neither 150 1/s about the span, as in SymbolicAWEModels.jl. A system written back names it in the body's row.

The wing's row may say more of that body, in the frame of its `pos_ENU` and `Q_KA2ENU`, by default the body's, which the wing's aerodynamic geometry is drawn in too:

| column | meaning |
|---|---|
| `com` | centre of mass [m]; without it that of the body's row |
| `unit_inertia` | inertia [m²] about that centre for each kilogram of the body's mass, three rows or the numbers xx, yy, zz, xy, xz, yz. Without it the body's `extra_inertia_KA` counts, then that of the surface of an `.obj` file, which gives the centre too, then that of the masses of the points on the wing |
| `origin_idx`, `z_ref_points`, `y_ref_points` | where all three are given, the points whose places give the body's frame, in which its state is; its mass stays where it is |
| `aero_scale_chord` | the panels' forces are 1 plus this times as large; of a wing of points too |
| `aero_z_offset` | how far [m] the panels lie above the geometry, along the body's z; their forces act on points of no mass added that far above the stations' (`<point>_aero`) |
| `principal_frame_method` | `EIGEN_DECOMP` or `Y_ROTATION`, without effect: the equations take the whole inertia and need no principal axes |

A row of the table `spanwise_stations` is a section of such a wing: its `points` turn about its leading edge as one, `STATIC` at its `twist` or `DYNAMIC` by the loads on them, with the `moment_frac`, `damping` and `stiffness` it gives. `chord` and `y_airf` give its chord and span, else the line through its points does. With `group_points_moment: false` the points' twist does not add to the moment on the body. A segment between two points of the stations of a rigid wing is a part of that wing and bears no force: its `c.has_spring` is 0.

With `aero_mode: plate` every station is a flat plate at its one point, with a `chord` and an `area` [m²]. Its coefficients come from the wing's `plate_polar`, a map of the lists `cl` over `alpha_cl` [deg] and `cd` over `alpha_cd`, and the wing's `drag_corr` scales its drag. The wing's `aero_force_b` and `aero_moment_b` are the plates' loads, as of a wing of any other mode.

With `aero_mode: linearized` a rigid wing is loaded as a whole. Its lift, drag, side force and moment coefficients, and the moment coefficient of every station, are linear in the angle of attack, the side slip, the turn rates and the stations' twists about the state each step starts at, where the wing is solved as if its stations did not turn, as in SymbolicAWEModels.jl. The loads follow these and the dynamic pressure within the step.

## Flaps

A row of `spanwise_stations` of `type: KINEMATIC` on a wing of points is a flap. Its angle is that at the middle one of the three points `flap_points`, about the `flap_axis` in the wing's frame, or that between the two bodies `flap_bodies`, about the `flap_axis` in the first one's frame and between the `flap_chord_refs` in each one's own. The deflection is this angle less the one at rest, positive where the trailing edge turns right-handed about the axis: down, for an axis along +y.

A mesh with a list `delta` [rad] has polars over the angle of attack and the deflection: `cl`, `cd` and `cm` then hold, for every panel and angle of attack, a list over `delta`. Each panel reads them at the deflection of the flap nearest to it along the span.

## Several wings

A system may have several rows of `wings`. A station and a canopy face name theirs in the column `wing`, a point may in `wing_idx`, and a body may in `wing`. Each wing has its own frame, aerodynamics, circulation and outputs: a field of a wing, such as `elevation` or `aero_force_b`, has a row for each, and the fields of panels, sections and struts hold those of all wings, one wing after the other, as do `p.induced_vel` and `p.chord_weight`; `wing_columns` says which are those of a wing. The wings do not induce velocity on each other.

A free point with `body_frame_damping` is damped against the frame of its own wing, or of the one wing it hangs from: the wing reached over segments, faces of fabric and free points that are not held, as in SymbolicAWEModels.jl. One that hangs from none, or from several, is refused. The frame is at the wing's origin and moves with it, turns as the origin goes about the wing's base point and with the wing's heading, and stretches with the origin's distance from the base; it does not pitch or roll with the wing. A rigid wing's is at its origin too, where SymbolicAWEModels.jl has it at the body's centre of mass. A body is damped against the wing it names, else the wing it is the body of, else the only wing; with several wings and none named it is damped in its own axes against the ground.

A wing's `elevation`, `azimuth` and the other outputs are taken about the point of the winch that its lines lead to, else about the fixed point they lead to, else about the origin. So a kite on a fixed tether end needs no winch. A transform of `place` and `reposition` turns the first wing unless its `body` names another, and `write` gives every wing back where it stands.

Each wing has its own `aero_mode`, and `use_live_polars` gives live polars to every wing that flies by the pressure on its surface. `find_equilibrium` holds the pose of every wing's kite about the point that wing flies about, or about the `base_point` named, and a flying kite turns about its own: what moves belongs to the kite of the wing nearest to it along segments, bodies and tubes, not through a point that is held. It returns an `Equilibrium` for each wing, and `steer` takes the `wing` it turns. A plate's angle of attack is the field `plate_alpha`.

## The mesh of a wing from its files

Where the conditions give no `mesh`, a wing that flies by panels gets one from an `aero_geometry` and `vsm_settings`: those named to `read_system` or `add_mesh`, or in the project file. A given mesh wins, so a recorded flight is replayed on its own. The `aero_geometry` wins over the `geometry_file` or `obj_file` of the settings, which is looked for relative to these and then beside them.

An aerodynamic geometry in YAML has a table `wing_sections`, with `airfoil_id` and the edges `LE_x` to `TE_z` [m], and a table `wing_airfoils`, whose rows give the `type` of an airfoil and, in `info_dict`, the first of these that is there:

| in `info_dict` or `type` | polars |
|---|---|
| `cl_coeffs`, `cd_coeffs`, `cm_coeffs` | polynomials in the angle of attack in degrees, up to stall at 20 degrees |
| `breukels_regression` with `t`, `kappa` | the same, from the tube's diameter and the camber over the chord |
| `neuralfoil` with `dat_file_path` | NeuralFoil's, and the pressure, over the `alpha_range` [first, last, step] at the `reynolds` of the table; `model_size` and `n_crit` choose the network |
| `masure_regression` with `t`, `eta`, `kappa`, `delta` [deg], `lambda` and `phi` (0.65) | those of [LeadingFoil.jl](https://github.com/OpenSourceAWE/LeadingFoil.jl), and the pressure, over the same angles at the same `reynolds`. Below -10 and above 22 degrees, where the pressure is not trained, it is that at these angles. It learned from `t` of 0.03 to 0.12, `eta` of 0.08 to 0.4, `kappa` of 0.04 to 0.16 and of `t`/2 to 2.5 `t`, `delta` of -8 to 0, `lambda` of 0.1 to 0.4, `phi` of 0.65 and Reynolds numbers of 1e6 to 2e7; `check_run` and a simulation warn of a wing with an airfoil far outside them |
| `inviscid` | a lift of 2π per radian and no drag |
| `cl_file_path`, `cd_file_path`, `cm_file_path` | three matrices over angle of attack and deflection |
| `polar_file_path` or `csv_file_path` | a table with the columns `alpha`, `cl`, `cd`, `cm` and any `delta`, in degrees, as CSV or uncompressed Arrow |

With `dat_file`, `cp_file` and `cf_file` an airfoil from polar files also has the pressure and friction that `aero_mode: pressure` spreads and that `use_live_polars` starts from. The friction of `neuralfoil` and `masure_regression` airfoils is that of a flat plate at the `reynolds` of the table, since neither network gives it; it only places the friction along the chord, as the drag of the panel is that of the polar.

Of the settings a wing takes the entry of `wings` at its own place, or the first where there are fewer: `n_panels`, `spanwise_panel_distribution` (`LINEAR`, `COSINE`, `SPLIT_PROVIDED`, `BILLOWING` with `billowing_percentage`, or `UNCHANGED`), `use_prior_polar`, `crease_frac`, and the blocks `airfoil` and `mesh`.

A wing of points has a strut at each station, from its foremost to its rearmost point, and stations run from +y to -y. The panels are laid between the struts as the structure places them, and each edge of a panel moves with the two struts beside it. A model that solves the circulation lays them again on the struts as they are whenever it does, so that the bulge of a `BILLOWING` canopy turns and stretches with its struts and the forces act on the sections the circulation was solved on; between two solves, and where the circulation is given, the edges keep their offsets from the struts in the wing's frame. If the geometry has as many sections as there are struts, each strut has the airfoil of its section. If it has others, or with `use_prior_polar: true`, the airfoils are laid over the span as the geometry has them; without that setting other numbers are refused. A rigid wing has its panels where the geometry has them.

An `.obj` file, with x aft, y along the span and z up unless `mesh` gives a `rotation`, is cut into a section at every edge of a panel, or into `n_sections` that panels are laid between. NeuralFoil gives each its polars, over the angles of `airfoil`, and its pressure.

## Pressure on a wing's surface

With `aero_mode: pressure` the force of every panel is spread over the chord. The mesh gives the `surface` of each strut's section: angles `alpha` [rad], the contour nodes `x` and `y` in chords, and the pressure and friction coefficients `cp` and `cf` of each node at each angle. With a list `delta` every number is a list over it. A node loads the point nearest along the chord on each of the two ribs beside its panel, a rib being the points of the station that has the strut's edges. The rest of the panel's force and moment is added so that both are kept. The pattern is held over each step and the forces follow the flow.

`use_live_polars` replaces the tables of such a wing by a NeuralFoil network, whose files both packages carry. At the start of every step, as wherever the model is evaluated, the points of each rib bend its section by how far they have moved off the line between its edges, and polars and pressure are sampled anew for the bent sections. It needs `VortexSettings`. `linearize` leaves the sampled polars and pressure as they are, so it lacks the stiffness that a change of camber gives. The `airfoil` block of the wing's VortexStepMethod settings says how they are sampled: at the angles `live_offsets` [deg] about each panel's own, 2 to 65 that ascend from below to above zero and every 3 degrees from -12 to 12 unless given, and with the transition of `n_crit`, `xtr_upper` and `xtr_lower`, which the tables of a `neuralfoil` airfoil take as well.

A flight warns once for each wing, by its name, where `p.live_confidence` of a panel falls below 0.5, which says that its section has left the shapes the network was trained on, and once where its `p.live_drift` passes 1, where a panel is solved beyond its last sample and flies that sample's value. The confidence is the network's opinion of the shape, not of its answer, so `check_live_polar` compares the answer: it solves the wing in the model's state and hands the bent section of one panel, the one given or the least trusted, to another solver with its Reynolds number and transition, marched from zero to the panel's angle of attack in steps of a degree, and returns the lift, drag and moment coefficient that the panel flies by next to the solver's, at the nearest angle that one solved. In Julia the solver is XFoil after `using Xfoil`, or a `reference` that is given; in Python the `reference` is given, a function of the section and the angles that returns a row of the three coefficients for each angle and NaN where it has none. In C, `symawe_check_live_polar`, `symawe_live_contour` and `symawe_live_coefficients` give the section and the live polar to compare with.

## Tubes

A row of the table `tubes` joins two `bodies`, from `anchor_a` to `anchor_b` [m] in their frames, by the element its `model` names:

| `model` | law | rigidities |
|---|---|---|
| `timoshenko` (default) | corotational Timoshenko beam | `EA`, `GA`, `GJ`, `EIy`, `EIz`, `shear_coeff` |
| `timoshenko_energy` | the same beam as the gradient of a strain energy, which large rotations keep | the same |
| `elastic` | four springs on the ends' relative motion | `stiffness_axial`, `stiffness_shear`, `stiffness_torsion`, `stiffness_bending` |
| `elastic_energy` | the same springs as the gradient of their energy | the same |

With a `material`, `diameter` and `pressure` a Timoshenko tube takes the rigidities it is not given from Breukels' fits, or from its fabric's `membrane_stiffness` [N/m]. Its `torsion_law` (`linear`, `breukels`) and `bending_law` (`linear`, `breukels`, `saturating`, `comer_levy`) say how it softens as it deforms; either may also be a map of a `softening` (`arctangent`, `exponential`, `power`) with its `limit` [N m] and, for `power`, its `knee`, `exponent` and `knee_slope`. The springs of an `elastic` tube about its axes soften by such a map too, with their angles [rad]. `split_tubes` makes of a tube of springs a row of them, each as many times stiffer, which with ever more parts bends as a beam of the rigidities EA, GA, GJ and EI that are its stiffnesses times its length. `tube_mass(radius, length, areal_density)` is the mass of a tube's fabric, for the bodies at its ends.

## Laws of one's own

A winch's `dynamics` name its law under `model`, a line's material names one as its `law`, a tube its `model`, a rigid wing its `aero_mode` and any wing of panels the `panel_law` of its `aero_mode`. Each name stands for a kernel, the library's own or one compiled elsewhere: write the kernel in CasADi as `kernels/` does, compile it with `add_compiled_kernels` into a shared library of your own, and list it there as `symawe_laws`, by kind and name. `examples/own_laws` is such a library, to copy. It is built with the CMake package `symawe_casadi`, which the Python wheel and the library archive of the Julia package hold, so that no checkout is needed: `find_package(symawe_casadi)` gives `add_compiled_kernels` and the target `symawe_casadi::laws`, and CMake finds or downloads CasADi for it. `cmake_dir()` of the Python or the Julia package is the folder to find it in, as is `cmake` of a checkout; the archive unpacked under a prefix is found by `CMAKE_PREFIX_PATH`, and gives the library itself as `symawe_casadi::symawe_casadi` besides. The library of laws links nothing of this one.

```bash
cmake -S examples/own_laws -B build/own_laws \
    -Dsymawe_casadi_DIR=$(python -c "import symawe_casadi; print(symawe_casadi.cmake_dir())")
cmake --build build/own_laws
```

```python
from symawe_casadi import load_laws
load_laws("build/own_laws/libown_laws.so")    # Julia: load_laws(path); C: symawe_add_laws(symawe_laws)
```

A document read afterwards may name these laws, and a model of it flies, linearizes and is balanced on them as on the library's own. One that names a law no loaded library has is refused with the laws there are.

| kind | named by | a model gives the kernel | and takes |
|---|---|---|---|
| `winch` | `model` of the winch's `dynamics` | `pull` (3) [N] of its tethers on its point and its size `force`, `reel_vel` [m/s], `length` [m], the mean of its tethers', `torque` [N m] and `set_length` [m] as set, `friction` and `holding_torque` [N m] | `acc` [m/s^2] of reeling out |
| `line` | `law` of the segment's material | `strain`, `rest_length` [m] | `force` [N], elastic; damping, drag and mass stay the segment's |
| `aero` | `aero_mode` of a rigid wing, a name or a map with the name under `mode` | `inflow_b` (3) [m/s], the air past the wing in its frame, its angle of attack `alpha` and side slip `beta` [rad], `rho` [kg/m^3], `omega_b` (3) [rad/s], `axes` (9), the rotation from the wing's frame to the world by columns | `force_b` [N] and `moment_b` [N m] about the origin of the wing's body, in its frame; they are the wing's `aero_force_b` and `aero_moment_b` |
| `panel` | `panel_law` in the map of a wing's `aero_mode` whose `mode` is `continuous`, `direct` or `linearized` | for every panel of the wing its corners `le_1`, `te_1`, `le_2`, `te_2` (3) [m] in the wing's frame and `chord_weight`, the `inflow` (3) [m/s] it meets and the `induced_vel` (3) of the wing's circulation, with the `induced_gap` (3) from there to the panel's aerodynamic centre, `rho`, the angle of attack `alpha` [rad], `polar_lines` (6), the value at zero and the slope of the lift, drag and moment coefficients of the library's polars there, `deficiency` [rad] and `inflow_gap` (3) [m/s] where the wing lags or its flow curves; as constant `force_scale` | `force_le`, `force_te` (3) [N] on the panel's leading and trailing edge, in the wing's frame, which go to the wing's points as its mode says, held over a step with `direct`, and twist the stations of a rigid wing |
| `tube` | `model` of the tube, a name or a map with the name under `model` | `pos_a`, `vel_a`, `quat_a`, `omega_b_a` and the same of `_b`, the bodies' states; as constants `rest_length`, `axes`, `rest_rot_a`, `rest_rot_b`, `rest_rotation`, `rest_origin_offset` of how it was placed | `force_a`, `force_b` [N] on the bodies and `moment_a`, `moment_b` [N m] about their origins |

A kernel reads only what it declares. An input that is none of these is first a number that its kind of component holds, by the name after the prefix in the table of parameters (`drum_radius`, `inertia`, `brake`; `diameter`, `unit_damping`; `axial_stiffness`, `damping`; `drag_frac`) or the environment's (`g`, `wind_ground`), and else the law's own: the document gives it beside the law's name, in the winch's `dynamics`, the material's `parameters` (with the line's `density`), the tube's `model` or the wing's `aero_mode`, where a panel law's are the wing's, one for all its panels, as a number or a list of as many as the kernel declares. The model holds it as `p.winch_<name>`, `p.<name>`, `p.tube_<name>` or `p.wing_<name>` with a column per component, `c.` for a constant of the kernel, so it is a property of the component by that name, changes in place and has its derivative like any other. `dir` of a component in Python and `propertynames` in Julia list them after what every component of the kind has, for the law that this one follows (`symawe_own_property_name` in C). A number the law needs and the document lacks is refused, and so is one it does not read.

A law may have states of its own: an input of its own for which the kernel has an output of that name and `_rate`, its rate, is a state. The model holds it as `x.winch_<name>`, `x.<name>`, `x.tube_<name>` or `x.wing_<name>` after its other states, with a column for each component that follows such a law. It starts as the document gives it beside the law's name, at zero where it does not; it is a property of the component, is differentiated by `linearize`, saved with a state, and `find_equilibrium` moves it to where its rate is zero for the pose it finds. `LaggedWinch` of the example is a winch whose motor torque lags.

A kernel that lacks an output of its kind, reads a given quantity at another size or is compiled without its Jacobian is refused when it is added, as is a name that another kernel has. The library's own laws are entries of the same list: `TorqueWinch`, `CascadedLengthWinch`, `force_over_strain`, `timoshenko`, `timoshenko_energy`, `elastic`, `elastic_energy`; the library's own aero modes are not laws. An `aero` law loads a rigid wing as a whole and leaves the twist of its stations alone; a `panel` law loads a wing of points or a rigid one panel by panel, with the mesh, the circulation and the mode of the library, and has no state.

## Conditions

The third document of `read_system` holds what belongs to a run instead of the structure, every key optional:

| key | meaning |
|---|---|
| `wind_ground`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0` | wind [m/s] at the reference height, its profile, and the air's density |
| `wind_field` | `profile`, or `per_point` for a wind of each point's own |
| `g` | gravity [m/s²] |
| `winch_brake` | whether each winch is held |
| `mesh` | the wing's aerodynamic mesh, or a list of one for each wing, with `delta` its polars over the flaps' deflection, with `surface` the pressure on its struts' sections, which must name in `spanwise_panel_distribution` (with `billowing_percentage`) the law by which a wing of points lays its sections again whenever its circulation is solved; with `UNCHANGED` they keep the offsets from the struts that the mesh gives. A rigid wing's stay in its body under any law |
| `aero_mode` | `continuous`: the panels' forces follow the motion; `direct`: they are held in the wing's frame over each step; `pressure`: each is spread over the chord as the pressure is; `linearized`: a rigid wing's coefficients are linear over each step; `plate`: a plate at every station; `none`. A wing may give its own in a column of this name. Without either it is `continuous`, the better model, where SymbolicAWEModels.jl has `direct` for a wing of points and `linearized` for a rigid one. The forces `direct` holds are those of `continuous` at the start of the step: each panel in the apparent wind at three quarters of its chord, between the two struts beside it, and in the air's density at its height. `AeroDirect` of SymbolicAWEModels.jl takes the wind at the middle of the nearest strut and the density at the wing's origin, so the two agree at rest and differ in motion, by 6 to 31 % of the wing's force on a kite of two plates that pitches |
| `unsteady` | a map of what the wing's motion adds: `wagner`, whether its circulation lags its angle of attack, with `wagner_gains` and `wagner_rates`; `apparent_mass`, the share of the air its panels carry along as flat plates that is added to its points; `flow_curvature`, whether a pitching section has the moment of a curved flow |

Where a wing lags, a state starts in the steady flow of the system's own wind. For another wind or motion, evaluate `steady_lag` there and put it in `x.wake_lag`.

## Balance and runs

`find_equilibrium` finds a quasi-steady state by Newton's method on the derivatives of the whole model, the response of the wing's circulation included, damped where a step would not lower what is out of balance:

- **At rest**, by default. The kite's pose, its elevation, azimuth and heading, is held about the point it flies about, and its shape settles under the loads of that shape. The result gives the `moment` that holding takes.
- **Flying**, with `flying`. The kite, its bridle and its tether turn about the base as one piece, with the centripetal load of that on every part. The velocity is found with the shape: the one at which the kite would not speed up along the sphere, on a great circle or in a turn at `turn_rate` about the tether. What holds the pose is then a moment about the tether alone, the `steering_moment`. The search starts from the velocity in the state given, such as `reposition` with `update_vel` gives it, and needs one that flies nose first.
- **In balance by itself**, without `hold_pose`: a line that hangs, or a kite that has turned to where nothing needs to hold it.

The tethers keep their lengths, so a winch that is free to reel is refused where a pose is held. Damping against the ground is off during the search, and a wing that lags is in its steady flow.

A state found is one to fly on from: `start` with `warm` keeps the circulation it was found with, and `steer` at every step applies the `steering_moment` that holds the heading, as loads shared over the kite by inertia.

```python
x = model.reposition(model.state(), dict(elevation=33, azimuth=0, heading=90, azimuth_vel=-5), update_vel=True)
x, found = model.find_equilibrium(x, p, flying=True)
model.start(x, warm=True)
for _ in range(100):
    x = model.step(model.steer(x, p, found.steering_moment), 0.01)
```

A pose need not have a state that keeps the kite loaded: beyond some elevation a kite at rest overflies its lift and collapses, and the search ends without having `converged`. In a mean inflow below half of `run.min_wind`, which is 0.5 m/s unless the settings say otherwise, a wing has no wake: its panels are loaded by their polars alone, and a wing that holds its forces has none. From `run.min_wind` on it has all of it, as in SymbolicAWEModels.jl, which has none below. Between the two the share of the wake, of the induced velocity and of what a wing holds, rises smoothly from none to all, so that the loads and their derivatives have no jump at either speed. In no flow at all the loads and their derivatives are zero, so a kite hanging in still air is balanced as any other. Near stall one shape in one wind can have several circulations. Each solve of the search follows on from the last, the first from the circulation the model holds. With `branch` the first starts from the circulation of the wing as given, at 5 degrees angle of attack for `attached` and 20 for `stalled`, and so does one more where the search has found balance, from which it goes on to the state it returns, so that this depends little on where the search began. A circulation solved anew from the branch in every state would jump between two solutions near stall, and no search settles on a jump.

`simulate` puts every winch under the torque that holds it plus the one given, for the `sim_time` of `run` where none is. `check_run` refuses numbers that are not finite and masses, inertias, lengths and radii that are not positive, and sides of fabric that close no triangle, all in one message, and returns what is only suspicious: a negative extra mass or damping, a very small inertia, a drag-carrying line of an odd diameter, no stiffness, a rigid wing with panels and no stations. `simulate` runs the same check first: it refuses what `check_run` refuses and warns of what is suspicious. A point that is fixed and on a body is refused where the structure is read. One that rides a tube of springs is not, as it is in SymbolicAWEModels.jl: here it rides the straight line between the tube's ends.

## Keeping a flight

`keep_log` begins a log that the model keeps as it flies, whoever steps it: after every step the time, the state and the fields named, or without names every property that a model works out, the forces, tensions, angles and loads of `model.system`. Each is as it is at the new state with what the step held, the circulation above all, so a log costs one pass over the model's equations per step and no solve. `start` and `simulate` begin a flight at time 0 with an empty log.

```python
log = model.keep_log("tension", "angle_of_attack")
model.start(x)
model.fly(500)
log.time, log.states, log["tension"]  # (steps,), (steps, states), (steps, segments, 1)
log.save("flight.json")
load_log("flight.json")["tension"]
```

A log file is JSON that holds every number as it is, with the names of the components of each field, written and read by the library, so that neither Python nor Julia needs a package for it and both read the same file.

The viewers of KiteUtils.jl read its Arrow `SysLog`. With KiteUtils loaded the Julia package turns a log into one, a `SysState` per step filled as SymbolicAWEModels.jl fills it, and writes and reads the Arrow file:

```julia
using KiteUtils, SymAWECasADi
log = keep_log!(model, SysLog)  # the fields a SysLog is filled from
start!(model)
fly!(model, 500)
syslog = SysLog(model, log; name="flight")
save_log("flight.arrow", syslog)
load_log(SysLog, "flight.arrow")
```

Its positions hold the points, then the four corners of every panel, then a frame for each wing and each rigid body, whose quaternions and turn rates are the orientations. The circulation of the panels, the set torque of the winches and what a controller would log stay zero. Python has no such writer.

A step that fails, because no step size meets the tolerances or, by Euler steps, has a solution, because 100000 step sizes tried do not bring it to its end, as where the rate jumps wherever the state goes, or because a solve of the circulation does not converge, leaves the flight where that step began, and the log with the steps before it. `fly` and `simulate` raise `FlightFailed`, which says why and holds the states flown until then.

`save_flight` writes where a flight is: the file of `save_state`, which `load_state` reads too, with the constants, the time, the solver, its fixed step and its history, the tolerances, the wing's circulation, and the solve that a lagged step awaits. A model of the same system that loads it, in another process or on another day, flies on to the last bit as the one that wrote it would have. The file of a simulation's flight holds the holding torque as it last filtered it as well, and `simulate` with `go_on` goes on with the model's flight, given the parameters and the torques of the steps to come: the steps it flies, the times it puts the kite back and the log are those of one call with all the steps.

A project file names a system's files relative to itself: `sim_settings` and `structural_geometry`, and `aero_geometry` and `vsm_settings` for its aerodynamic mesh, all of which `read_project` reads. `project_file` finds these and any others.
