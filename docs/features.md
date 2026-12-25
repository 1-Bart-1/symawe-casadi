# Features

What the packages here offer beside those they replace: SymbolicAWEModels.jl (SAM), VortexStepMethod.jl 6.3.1 and the Python package VSM 2.3.0. The kite library is the Python package `symawe_casadi` and the Julia package `SymAWECasADi`; the solver package under `vsm/` is `VSM` in Python and `VortexStepMethod` in Julia. Each row names what answers a feature here and a test that shows it, as `file::test`; a `::test` without a file is in the file named before it. Tests of the kite library are in `tests/` (Python) and `test/` (Julia), those of the solver package in `vsm/tests` (Python) and `vsm/test` (Julia). What is missing or weaker is listed at the end. `docs/interface.md` describes every call named here.

## Kite: files

| Feature | In SAM | Here | Test |
|---|---|---|---|
| Read an awesIO structure document | `load_structure`, `from_yaml` | `read_system`, `System` | `tests/test_documents.py::test_a_document_that_awesio_accepts_is_read` |
| Refuse what awesIO's schema refuses, with all that is wrong at once | through KiteGeometry.jl | `schema/structure_schema.yml` is awesIO's own, checked in C++ | `tests/test_documents.py::test_a_document_that_awesio_refuses_is_refused_with_what_is_wrong`, `::test_every_problem_of_a_document_is_told_at_once` |
| Columns beyond awesIO, each with unit, values and default | registered models | `schema/structure_columns.yml` | `tests/test_documents.py::test_what_a_row_leaves_out_is_as_the_schema_says` |
| Keep what other programs put in a document | yes | kept on writing; `strict=False` reads it | `tests/test_documents.py::test_what_others_put_in_a_document_is_kept` |
| Settings file: tolerances, sample rate, duration, wind, air, gravity | KiteUtils settings | `schema/settings_schema.yml`, `Model.run` | `tests/test_documents.py::test_a_run_is_as_the_settings_say_until_it_is_changed`, `::test_every_setting_changes_the_model` |
| Starting state in the settings: tether length, elevation, reel-out speed, depower | KiteUtils settings | `initial:` `l_tethers`, `elevations`, `v_reel_outs`, `depowers` | `tests/test_documents.py::test_the_settings_give_the_start` |
| An old settings key says where it belongs now | none | refused with the place | `tests/test_documents.py::test_settings_that_are_none_are_refused_with_where_they_belong` |
| Convert a KiteUtils settings file | none | the command `symawe-convert-settings` of the wheel, `symawe_casadi.convert_settings` | `tests/test_documents.py::test_settings_of_kiteutils_are_converted_without_a_loss_untold`, `::test_the_command_of_the_package_converts_files_as_the_function_does` |
| The definitions of the documents | files of KiteGeometry.jl | `symawe_definition`, `symawe_casadi.documents.definition`: the schemas the library is built with | `tests/test_documents.py::test_the_library_gives_the_definitions_of_its_documents` |
| Project file naming the other files | yes | `read_project`, `project_file` | `tests/test_run.py::test_a_project_names_the_files_of_its_system` |
| Tethers placed by length, tension or stretch | `init_stretched_length`, `init_tether_force`, `init_stretch_frac` | the same columns | `tests/test_documents.py::test_a_tether_starts_at_the_length_and_tension_it_is_given` |
| Write a system back, wing included | `to_yaml` | `System.write` | `tests/test_documents.py::test_a_wing_is_written_where_it_was_placed`, `tests/test_system.py::test_placed_v3_beam_kite_reads_back_as_written` |
| Several wings in one document | several rows of `wings` | `System.wings`, the columns `wing_idx` of points and `wing` of bodies, stations and faces, a list of `mesh` in the conditions | `tests/test_wings.py::test_a_system_of_a_rigid_wing_with_stations_and_a_wing_with_flaps_reads_back_as_written`, `::test_the_two_kites_on_file_are_the_unlike_ones_and_say_which_panels_are_whose` |
| A file that KiteGeometry.jl places a kite from | read through KiteGeometry.jl | refused as one that is not placed, with what to do; the document KiteGeometry.jl writes is read | `tests/test_system.py::test_a_document_that_kitegeometry_wrote_is_read_and_a_file_it_places_from_is_not` |
| Aerodynamic mesh of a wing from its geometry, polars and solver settings | `create_vsm_wing` and section matching | `add_mesh`, or `read_system(aero_geometry=, vsm_settings=)` | `tests/test_mesh.py::test_the_mesh_of_the_v3_kite_from_its_files_is_that_of_symbolicawemodels` |
| Wing from an `.obj` surface: sections, polars, mass and inertia | yes | the same | `tests/test_mesh.py::test_an_obj_file_gives_the_panels_and_polars_of_its_slices`, `::test_an_obj_file_gives_a_rigid_wing_the_mass_of_its_surface` |
| Rigid wing's `com`, `unit_inertia`, reference points | yes | the same | `tests/test_mesh.py::test_the_centre_and_inertia_in_the_wings_row_are_those_of_its_body` |
| `aero_scale_chord`, `aero_z_offset` | yes | the same | `tests/test_mesh.py::test_the_aerodynamic_scale_and_offset_act_on_the_panels` |
| Place a kite by elevation, azimuth, heading, chained | `Transform` | `System.place` | `tests/test_transforms.py::test_a_transform_can_turn_about_what_another_turns` |
| Put a flying kite back, with rates | `reposition!` | `Model.reposition` | `tests/test_transforms.py::test_a_repositioned_wing_moves_at_the_rates_it_is_given` |
| Move a fixed point with the kite it is put back with | `reposition!` | `Model.reposition`: a fixed point among the `points` of a transform moves in the model's own memory | `tests/test_transforms.py::test_a_fixed_point_that_a_transform_names_is_moved_where_the_model_holds_it` |
| The frame of a body along a line | `frame_quaternion`, `frame_quaternion_xy` | the same | `tests/test_transforms.py::test_the_frame_along_a_line_has_its_other_axis_toward_the_reference` |
| Refine lines and tubes | when authored | `split_lines`, `split_tubes` | `tests/test_model.py::test_split_line_keeps_its_mass_and_stiffness`, `tests/test_tubes.py::test_split_cantilever_bends_as_one_built_that_fine` |
| Build a model | symbolic, compiled and cached per kite | no compilation per kite | `tests/test_model.py::test_flight_settles_in_the_state_at_rest` |

## Kite: components

| Feature | In SAM | Here | Test |
|---|---|---|---|
| Lines: stiffness and damping over the rest length, slack fractions | yes | yes | `tests/test_segments.py::test_a_line_pulls_by_its_law_of_strain_and_damps_per_rest_length`, `tests/test_model.py::test_hanging_line_carries_the_weight_below_each_segment` |
| Line drag and mass | yes | yes | `tests/test_model.py::test_crosswind_drag_blows_the_line_downwind` |
| Line force as a law of strain | a Julia function | a table in the material, `law: force_over_strain`, or a law of one's own | `tests/test_segments.py::test_a_mass_hangs_where_the_law_gives_its_weight` |
| How far the segments are stretched | `segment_stretch_stats` | `segment_stretch_stats` | `tests/test_parameters.py::test_the_stretch_of_the_segments_in_tension_counts_a_pulley_as_one_line` |
| Pulleys with losses and a brake | yes | yes | `tests/test_parameters.py::test_a_parameter_set_in_flight_acts_as_the_document_that_gives_it` |
| Winch by torque, friction, several tethers | `TorqueWinch` | the same | `tests/test_winches.py::test_a_winch_reels_all_its_tethers_and_feels_the_sum_of_their_pulls` |
| Winch by length control | `CascadedLengthWinch` | the same | `tests/test_winches.py::test_a_length_controlled_winch_reels_to_its_set_length_at_its_speed_limit` |
| Holding torque | `calc_steady_torque` | `holding_torque` | `tests/test_winches.py::test_the_holding_torque_keeps_a_winch_at_rest` |
| A kite on a fixed tether end, without a winch | yes | the wing's outputs, `initial: elevations` and `find_equilibrium` go about the winch its lines lead to, else the fixed point, else the origin | `tests/test_wings.py::test_a_kite_on_a_fixed_tether_end_flies_as_on_a_braked_winch`, `::test_a_kite_on_a_fixed_tether_end_is_raised_and_held_about_that_end` |
| Points: loads, dampings, apparent mass, constraints | yes | yes | `tests/test_motion.py::test_a_point_on_its_sphere_moves_only_along_its_radial`, `::test_world_damping_slows_each_axis_at_its_rate` |
| Damping against the frame of the wing a point hangs from | by connectivity | by connectivity; a body against the wing it names | `tests/test_wings.py::test_a_damped_point_that_hangs_from_no_wing_or_from_two_is_refused`, `::test_a_body_is_damped_against_the_wing_it_names` |
| Rigid bodies with riding points | principal axes | full inertia tensor | `tests/test_bodies.py::test_a_body_made_of_points_moves_as_one_given_their_mass_centre_and_inertia` |
| Timoshenko tubes with two bending rigidities and anchors | yes | yes | `tests/test_tube_models.py::test_a_tube_bends_about_each_axis_with_its_own_rigidity` |
| Spring tubes, and both kinds from a strain energy | yes | yes | `tests/test_tube_models.py::test_an_undamped_tube_with_a_strain_energy_keeps_its_energy_at_large_rotations` |
| Spring tubes that soften and are split | yes | `torsion_law` and `bending_law` as a map of numbers, `split_tubes` | `tests/test_tube_models.py::test_the_springs_of_a_tube_soften_with_their_angles_by_their_laws`, `::test_a_split_tube_of_springs_is_a_row_of_stiffer_ones` |
| Softening: Breukels, saturating, Comer-Levy | yes | by name, with numbers of one's own | `tests/test_tube_models.py::test_a_wrinkled_tube_bends_by_the_section_of_comer_and_levy` |
| The laws of a tube as functions | `tube_linear_rigidities`, `tube_torsion_law`, `tube_bending_law`, `tube_saturating_bending_law`, `comer_levy_bending_law`, `breukels_tip_force`, `breukels_collapse_deflection` | `tube_rigidities`, `tube_torsion_law`, `tube_bending_law` with its `law`, `breukels_tip_force`, `breukels_collapse_deflection`: what the reader gives a tube of that radius and pressure [Pa], a `TubeLaw` to evaluate | `tests/test_tube_models.py::test_a_tube_bends_by_the_law_that_the_function_of_its_name_gives`, `::test_the_bending_laws_of_a_tube_are_those_of_breukels_cantilever`, `test/runtests.jl::"the laws of tubes and plates and the frame of a body are functions"` |
| Mass of a tube's fabric from its areal density | `tube_mass` | `tube_mass` | `tests/test_tube_models.py::test_the_fabric_of_a_tube_weighs_its_surface_times_its_areal_density` |
| Wind: four profiles, or one per point | yes | yes | `tests/test_motion.py::test_a_line_flies_in_the_wind_at_its_middle_of_a_height_profile`, `::test_every_point_flies_in_a_wind_of_its_own` |
| A winch law of one's own | a winch model written in Julia | a kernel named under `model` of the winch's `dynamics`, loaded with `load_laws` | `tests/test_own_laws.py::test_a_winch_law_of_ones_own_flies_as_its_equation_integrated_apart`, `::test_the_v3_kite_flies_the_same_on_a_winch_law_that_is_the_torque_winch` |
| A line law of one's own | a Julia function | a kernel named as the `law` of the material | `tests/test_own_laws.py::test_a_line_law_of_ones_own_flies_as_its_equation_integrated_apart` |
| A tube law of one's own | a tube model written in Julia | a kernel named as the tube's `model` | `tests/test_own_laws.py::test_a_tube_law_of_ones_own_loads_its_bodies` |
| Aerodynamics of one's own on a rigid wing as a whole | an aero model written in Julia | a kernel named as the wing's `aero_mode` | `tests/test_own_laws.py::test_an_aero_law_of_ones_own_loads_a_rigid_wing_as_a_whole` |
| Aerodynamics of one's own per panel, on the library's mesh and circulation | an aero model written in Julia | a kernel named as the `panel_law` of an `aero_mode` that is `continuous`, `direct` or `linearized` | `tests/test_own_laws.py::test_the_v3_kite_flies_the_same_on_a_panel_law_that_is_the_librarys_polars`, `::test_a_panel_law_twists_the_stations_of_a_rigid_wing_as_the_librarys_polars_do` |
| States of a law of one's own | states of the model written | an input whose rate the kernel gives is a state `x.winch_<name>`, `x.<name>`, `x.tube_<name>` or `x.wing_<name>`: a property, linearized, saved, and settled by `find_equilibrium` | `tests/test_own_laws.py::test_a_winch_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart`, `::test_a_state_of_a_law_is_a_property_has_derivatives_is_found_at_rest_and_is_saved`, `::test_a_line_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart`, `::test_a_tube_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart`, `::test_an_aero_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart` |
| Numbers of a law of one's own, changed in place and differentiated | fields of the model written | given beside the law's name in the document, held as `p.*` with a column per component | `tests/test_own_laws.py::test_a_number_of_a_law_changes_in_place_and_has_its_derivative` |
| Build such laws without a checkout of the library | none: Julia code in the session | the CMake package `symawe_casadi` in the wheel and the library archive, found by `cmake_dir()`, with `add_compiled_kernels`; `examples/own_laws` is a library to copy | `test/runtests.jl::"a kite flies on a law of one's own, compiled apart"`, `tests/test_own_laws.py::test_a_law_that_no_loaded_library_has_or_whose_numbers_are_not_given_is_refused` |

## Kite: aerodynamics

| Feature | In SAM | Here | Test |
|---|---|---|---|
| Forces that follow the motion | `ContinuousAero` | `continuous`, the default | `tests/test_mesh.py::test_the_v3_kite_flies_the_same_on_the_mesh_from_its_files` |
| Forces held over a step | `AeroDirect`, the default for wings of points | `direct` | `tests/test_aerodynamics.py::test_held_forces_are_those_of_the_panels_at_the_start_of_a_step` |
| Linearized rigid wing | `AeroLinearized`, the default for rigid wings | `linearized` | `tests/test_linearized_wing.py::test_where_it_is_linearized_a_wing_is_loaded_as_by_its_panels` |
| Flat plates | `AeroPlate` | `plate` | `tests/test_rigid_wing.py::test_a_plate_is_loaded_by_the_polar_of_its_wing_at_its_twisted_angle` |
| The polar of the plates as functions | `create_plate_interpolations` | `create_plate_interpolations`: the lift and drag coefficient that a wing with that `plate_polar` flies by | `tests/test_rigid_wing.py::test_the_polar_of_a_plate_is_a_function_of_the_natural_splines_of_its_lists`, `::test_a_plate_flies_by_the_function_of_its_polar` |
| Pressure spread over the chord | `AeroPressure` | `pressure` | `tests/test_pressure.py::test_the_pressure_adds_up_to_the_force_of_the_panels` |
| No aerodynamics | `AeroNone` | `none` | `tests/test_aerodynamics.py::test_a_wing_without_aerodynamics_has_no_load` |
| Share of the drag of a rigid wing | `drag_frac` | `p.wing_drag_frac`, on a linearized wing and on one that holds its forces | `tests/test_linearized_wing.py::test_the_drag_of_a_rigid_wing_is_scaled`, `::test_the_drag_share_of_a_wing_that_holds_its_forces_moves_it_alike_about_any_origin` |
| Polars of the sections as they deform | live polars | `use_live_polars` | `tests/test_live_polars.py::test_live_polars_fly_as_tables_of_their_samples_do` |
| How live polars are sampled: angles and transition | the `airfoil` block of the solver's settings | the same block: `live_offsets`, 2 to 65 angles, `n_crit`, `xtr_upper`, `xtr_lower` | `tests/test_live_polars.py::test_live_polars_are_sampled_as_the_airfoil_block_of_the_vsm_settings_says`, `::test_a_live_polar_of_more_than_nine_angles_flies_by_all_its_samples` |
| Live polars warn of a section the network does not trust and of a wing solved outside the sampled angles | warnings | a `FlightWarning` once for each, from `p.live_confidence` below 0.5 and `p.live_drift` above 1 | `tests/test_live_polars.py::test_a_live_wing_warns_once_of_polars_its_network_does_not_trust`, `::test_a_live_wing_warns_once_of_flying_outside_the_angles_of_its_polars` |
| Check a live polar against another solver | `check_live_polar` | `check_live_polar`: with XFoil in Julia after `using Xfoil`, with a `reference` that is given in Python | `tests/test_live_polars.py::test_a_panel_of_a_live_wing_is_checked_against_another_solver`, `test/runtests.jl::"live polars come from the network the package carries"` |
| Flaps, polars over deflection | in `AeroPressure` | in every mode with panels | `tests/test_flaps.py::test_a_deflected_wing_flies_by_the_polars_at_that_deflection` |
| Wagner's lag, entrained air, flow curvature | `UnsteadyAero` | `unsteady` | `tests/test_aerodynamics.py::test_the_lift_lags_a_step_in_angle_of_attack_by_the_function_of_wagner` |
| Rigid wing with stations of static or dynamic twist | yes | yes | `tests/test_rigid_wing.py::test_a_section_turns_by_the_couple_of_its_points_and_against_damping_and_stiffness` |
| A rigid and a point wing on the same files | yes | yes | `tests/test_mesh.py::test_a_rigid_wing_has_the_loads_of_one_of_points_on_the_same_files` |
| Several wings, each with its own frame, mode, circulation and outputs | yes, each wing solved by itself | yes, each wing solved by itself: the wings do not induce velocity on each other; `wing_columns` says which panels are whose | `tests/test_wings.py::test_two_kites_far_apart_fly_as_each_does_alone`, `::test_two_unlike_kites_each_keep_their_own_loads_and_damping`, `::test_a_linearized_model_of_two_kites_answers_as_finite_differences_do` |
| Pressure mode and live polars with several wings | yes | each wing loads its own ribs and bends its own sections | `tests/test_wings.py::test_kites_that_fly_by_the_pressure_on_them_each_load_their_own_ribs`, `::test_kites_of_live_polars_each_bend_their_own_sections` |
| Solve the wing every few steps, or no more | `vsm_interval` | `run.aero_interval`, from `solver: aero_interval` of the settings | `tests/test_aero_solve.py::test_a_wing_solved_at_intervals_flies_in_the_wake_of_its_last_solve`, `::test_the_settings_say_how_often_a_wing_is_solved_and_what_a_failed_solve_does` |
| Fly on with the last solve where one fails | `vsm_warn_on_fail` | `run.aero_keep_last`, with a `FlightWarning` once | `tests/test_aero_solve.py::test_a_wing_keeps_its_last_solve_when_one_fails_and_warns_of_it_once` |
| Least wind in which a wing has a wake | `vsm_min_wind`, a switch at 0.5 m/s | `run.min_wind`, 0.5 m/s: no wake below half of it, all of it from it on, a share that rises smoothly in between | `tests/test_aero_solve.py::test_a_wing_that_holds_its_forces_has_none_below_the_least_wind`, `tests/test_wings.py::test_the_wake_of_a_wing_comes_in_with_its_inflow_without_a_jump_or_a_kink`, `::test_in_a_light_wind_a_wing_is_loaded_by_its_polars_alone` |
| Still air | loads without a wake | in no flow at all the loads and their derivatives are zero, not NaN; `find_equilibrium` balances a kite hanging in still air | `tests/test_wings.py::test_in_no_flow_a_wing_has_no_load_and_its_derivatives_are_none`, `::test_a_kite_hanging_in_still_air_carries_its_weight` |
| Options of the wing's solve: loop and its numbers, fallback to the relaxed loop, artificial viscosity, first circulation, lifting line, forces turned at the aerodynamic centres | `solver_settings` of the solver's settings file | `VortexSettings`; `VortexSettings(of=system)` reads it from that block by the solver package's own reader, every key of which acts on the kite's solve or is refused by name | `tests/test_aero_solve.py::test_a_kite_solves_its_circulation_as_its_vsm_settings_say`, `::test_with_correct_aoa_the_forces_turn_by_the_angle_at_the_aerodynamic_centres`, `::test_a_wing_that_does_not_start_from_its_last_solve_has_no_memory_of_it`, `vsm/tests/cpp/test_vortex_wing.cpp` |
| The force on the vortices' legs to the trailing edge and the friction of the flow along the span | `is_with_attached_trailed_force`, `is_with_viscous_drag_correction` of the solver's settings | `VortexSettings` `leg_force` and `span_friction`, read from the same keys: the solve gives `p.leg_force` per section with its derivatives, which loads the section's edges where the control points lie along the chord, and the panels' forces have the friction | `tests/test_aero_solve.py::test_the_legs_of_a_wings_vortices_load_its_sections_where_they_carry_their_force`, `::test_the_flow_along_the_span_adds_its_friction_to_the_panels`, `vsm/tests/cpp/test_vortex_wing.cpp` |
| The loops of the wing's solve as in VortexStepMethod.jl 6.3.1 | relaxation 0.03 for the accelerated loop and Newton's method, `atol`, a root only where it is physical | the same sequence, in the solver package's C++: `VortexSettings` `atol`; a circulation that induces more than the inflow fails the solve | `vsm/tests/cpp/test_vortex_wing.cpp` |
| Settings of the solve for each of several wings | one solver for each wing | `Model(system, [settings of each wing])`, `VortexSettings(of=system, wing=k)`; the warnings of live polars name the wing | `tests/test_wings.py::test_each_of_two_unlike_wings_is_solved_as_its_own_settings_say`, `::test_of_two_wings_only_the_one_that_starts_from_its_last_solve_remembers_it`, `::test_a_warning_of_live_polars_names_the_wing_it_is_of` |
| Intervals, a kept last solve and a simulation gone on with, of several wings | yes | each kite flies as it does alone | `tests/test_wings.py::test_two_unlike_kites_solved_at_intervals_fly_as_each_does_alone`, `::test_two_unlike_kites_keep_their_last_solves_through_a_lull_as_each_does_alone`, `::test_a_simulation_of_two_unlike_kites_goes_on_from_a_file_to_the_last_bit` |
| Artificial viscosity of a wing with flaps past stall | yes | with its derivatives through the deflection | `tests/test_flaps.py::test_a_flapped_wing_past_stall_is_smoothed_along_its_span_and_linearized_through_that` |
| Aerodynamic and drag force of each point, moments of each station | per point and per station | the fields `aero_force` and `drag_force` per point, `station_aero_moment` and `station_tether_moment` per station, and the properties `aero_force`, `drag_force`, `aero_moment`, `tether_moment` | `tests/test_properties.py::test_the_drag_of_a_point_is_apart_from_its_other_loads`, `::test_the_aerodynamic_forces_of_the_points_of_a_wing_add_up_to_the_wings`, `::test_the_moment_of_a_station_is_that_of_the_air_and_that_of_its_other_loads` |
| Aerodynamics solved on a second core | none | `aero_solve="threaded"`, or `snapshot_aero`, `solve_aero`, `use_aero` | `tests/test_aero_solve.py::test_the_thread_leaves_the_v3_flight_as_it_is_to_the_last_bit` |

## Kite: running and analysis

| Feature | In SAM | Here | Test |
|---|---|---|---|
| Fly step by step | `next_step!` | `Model.step`, `Model.fly` | `tests/test_model.py::test_a_flight_goes_on_as_if_never_interrupted` |
| Fly a series of torques, putting the kite back at intervals | `sim!`, `sim_reposition!` | `Model.simulate` | `tests/test_run.py::test_a_kite_is_put_back_after_every_interval` |
| Change a value where it is, without rebuilding | fields of `sam.sys_struct` | `model.system.segments["kcu"].unit_stiffness = 5e4`, the model's own memory | `tests/test_properties.py::test_a_number_changed_in_place_acts_as_the_system_that_gives_it`, `::test_a_view_is_the_number_the_model_reads` |
| Change a value by name | `set_run_value!` | the array `p`, by field and name | `tests/test_parameters.py::test_columns_are_known_by_the_components_they_belong_to` |
| Wind profile and air density in flight | yes | `environment.h_ref`, `alpha`, `z0`, `rho_0`, `profile_law` | `tests/test_properties.py::test_every_property_but_what_a_model_works_out_can_be_changed_with_an_effect` |
| Solvers of one's own choice | `ODEProblem` | `ODEProblem(model, tspan)` in Julia, `Model.right_hand_side` for scipy | `test/runtests.jl::"the solvers of SciML fly the V3 as the library does"`, `tests/test_right_hand_side.py::test_scipy_flies_as_the_library` |
| Heading, course, spherical coordinates, angles, loads | `run_value` | `Model.evaluate`, and properties of the wing | `tests/test_wing_outputs.py::test_heading_course_and_turn_rate_are_seen_along_the_tether` |
| Settle with the winches braked | `find_steady_state!` | `Model.find_steady_state` | `tests/test_equilibrium.py::test_a_steady_state_is_flown_to_with_the_winches_braked`, `::test_a_steady_state_is_flown_to_with_the_wing_solved_at_every_step` |
| Shape of a kite held in a pose | `find_equilibrium!` | `Model.find_equilibrium` | `tests/test_crosswind.py::test_a_kite_at_rest_pulls_as_its_predecessor_found` |
| Quasi-steady crosswind flight, straight or turning | a pull request of SAM | `find_equilibrium(flying=True, turn_rate=)`, `steer` | `tests/test_crosswind.py::test_a_simulation_flies_on_from_the_state_found` |
| Balance of several kites in one system | not compared | an `Equilibrium` for each wing, each held about its own base; `steer` takes the `wing` | `tests/test_wings.py::test_two_kites_held_in_their_poses_come_to_rest_as_each_does_alone`, `::test_two_kites_are_found_flying_crosswind_each_about_its_own_base`, `::test_two_kites_hang_in_balance_in_still_air_as_each_does_alone` |
| Choose between attached and stalled circulation | none | `branch` | `tests/test_crosswind.py::test_the_branch_chooses_between_the_circulations_of_one_pose` |
| Linearize | dense A, B, C, D, aerodynamics held | sparse, to state and parameters, of any output, circulation included | `tests/test_aerodynamics.py::test_named_outputs_are_linearized_with_the_circulation_following` |
| Check numbers before a run | at every `init!` | `Model.check_run`, which `Model.simulate` runs itself, warning of what is suspicious; and the reader's checks | `tests/test_run.py::test_all_that_would_break_a_run_is_in_one_message`, `::test_a_simulation_checks_its_run_itself`, `::test_a_rigid_wing_without_stations_is_suspicious` |
| Save and load a state | `SysState` in an Arrow log | `save_state`, `load_state`, one state as JSON | `tests/test_run.py::test_a_state_is_saved_and_read_back_to_the_last_bit` |
| Log of a flight: time, states and outputs after every step, saved and loaded | `Logger`, `SysLog`, `save_log`, `load_log` | `Model.keep_log`, `Log`, `Log.save`, `load_log` (`keep_log!`, `save_log`, `load_log` in Julia), one JSON file that both packages read | `tests/test_run.py::test_a_log_keeps_the_time_the_state_and_the_fields_named_after_every_step`, `::test_a_log_of_no_fields_named_keeps_what_the_model_works_out` |
| Go on with a flight from a file | from a `SysState` of the log | `Model.save_flight`, `Model.load_flight`: the flight goes on to the last bit as it would have, the circulation and a lagged solve included, and so does a simulation with `simulate(go_on=True)`, its filtered holding torque in the file | `tests/test_run.py::test_a_flight_resumed_from_a_file_equals_the_uninterrupted_one_to_the_last_bit`, `::test_a_simulation_gone_on_with_from_a_file_equals_the_uninterrupted_one_to_the_last_bit` |
| The flight until a step fails | `sim!` warns and returns the log so far | `fly` and `simulate` raise `FlightFailed`, which holds the states flown until then; the log keeps them | `tests/test_run.py::test_the_steps_flown_before_one_fails_are_kept_and_the_failure_raised` |
| Copies of a model in threads | one model per thread | `copy` | `tests/test_model.py::test_copies_of_a_model_fly_apart_in_threads` |
| Draw a kite in three dimensions | `plot` | `plot_geometry` of a model at a state or of a system, in Julia with MakieControlPlots loaded; `MakieControlPlots.plot(model)` is the same, and with a flight `plot_flight` | `test/plots.jl::"the geometry is drawn where the model has its parts"`, `::"a system is drawn as it is given, its tubes between their bodies"`, `::"plot draws a model, or its flight with others to compare"` |
| The name of what the mouse is over, and a click that zooms on it | hover labels and a click on a segment or body | the same: a segment with the points at its ends, or a body; a click beside them shows the whole again | `test/plots.jl::"what the mouse is over is named, and a click keeps it in view"` |
| A view that goes with the kite | the camera in the body's frame | `follow`: all is drawn in the frame of a wing | `test/plots.jl::"a kite that is followed is drawn as its wing sees it"` |
| A figure that is drawn again as the model flies | `plot!(sam)` | `plot!(model)` | `test/plots.jl::"a figure is drawn again as its model flies"` |
| Several models in one figure | the others as ghosts | `plot_geometry(models, states, ps)`, the others pale | `test/plots.jl::"several models are drawn together, the others pale"` |
| Tubes drawn as curved beams | `beam_centerline` | `tube_lines`, the places of a point riding the tube, which `plot_geometry` draws | `test/runtests.jl::"a tube's centre line is the one SymbolicAWEModels.jl draws"`, `test/plots.jl::"a tube is drawn along its centre line as its bodies turn"`, `tests/test_system.py::test_a_bent_tubes_line_leaves_each_body_along_its_axis` |
| Plot a flight: path and outputs over time, two flights compared | plots of a log over time | `plot_flight`, `plot_flight!` | `test/plots.jl::"a flight is drawn as its path and its outputs over time"` |
| Angle of attack and loads along the span | `plot_aoa` | `plot_wing`: angle of attack, lift coefficient, circulation and force of every panel | `test/plots.jl::"the wing's solution is drawn along its span"` |
| Path of the wing on the sphere | `plot_sphere_trajectory` | `plot_sphere_trajectory` | `test/plots.jl::"the wing's way over the sphere is where it is seen from its base"` |
| The wing in its own frame | `plot_body_frame` | `plot_body_frame`, from the front, the side or the top | `test/plots.jl::"the wing is drawn in its own frame from three sides"` |
| Replay a flight, and record it as a film | `replay`, `record` | `replay` with a slider, `record_flight` to an `.mp4` or a `.gif` | `test/plots.jl::"a flight is replayed by a slider and written as a film"` |
| Play, pause and speed of a replay, of several models at once | buttons, `replay_speed`, `autoplay`, `loop` | buttons to step, play and pause, `speed`, `autoplay`, `loop`; `replay(models, flights, ps)` | `test/plots.jl::"a replay is stepped, played at a speed and paused by its buttons"`, `::"several models are drawn together, the others pale"` |
| Plots of several wings | yes | every wing is drawn; `plot_wing` and `plot_body_frame` take the `wing` | `test/plots.jl::"every wing of two kites is drawn, each where and as it flies"` |
| A flight log for the viewers of KiteUtils.jl | `Logger`, `log!`, `save_log`: a `SysState` per step in an Arrow file | an extension on KiteUtils: `keep_log!(model, SysLog)`, `SysLog(model, log)`, `save_log(path, syslog)`, `load_log(SysLog, path)`, the fields filled as SAM fills them | `test/syslog.jl::"a flight log is the SysLog of KiteUtils.jl"`, against SAM's recording of the V3 kite |
| Examples to start from | 19 scripts in `examples/` | the same 19 in Julia under the same names (`cold_start.jl` for `cold_start_inference.jl`), 7 of them in Python, and `own_laws`; `examples/README.md` lists them side by side | `test/examples.jl::"the examples run and find what their systems must give"`, `tests/test_examples.py` |
| No plotting library unless plots are asked for | an extension | an extension: without MakieControlPlots the plot functions have no methods | `test/runtests.jl::"the package loads without a plotting library"` |
| Languages | Julia | C, Python, Julia on one compiled library | `test/runtests.jl::"SymAWECasADi"`, `tests/test_versions.py::test_wrappers_of_a_package_declare_one_version` |

## Kite: names of SymbolicAWEModels.jl

Every export of SymbolicAWEModels.jl 0.20.0 and what answers it here, in the Julia package unless it says otherwise; Python has the same under the names of `docs/interface.md`. `none` is followed by the reason, and "Missing or weaker" lists those again. `tests/test_names.py::test_every_export_of_symbolicawemodels_has_its_row` holds the table to the exports.

| In SAM | Here |
|---|---|
| `SymbolicAWEModel`, `AbstractKiteModel` | `Model` |
| `system_definition` | `System` of a structure document, `read_system`, `read_project` |
| `Settings`, `load_settings`, `se` | the settings document that `System` and `read_system` take, `read_project`, `model.run`, `model.system.environment` |
| `project_file` | `project_file` |
| `get_data_path`, `set_data_path` | none: files are named by their paths, and a project file names the others beside it |
| `init_module` | none: there is no folder of data and examples to copy; `examples/` is in the repository |
| `PointModel`, `SegmentSpring`, `TetherModel`, `PulleyModel`, `WinchModel`, `BodyModel`, `StationModel`, `WingModel` | the columns of the tables `points`, `segments`, `tethers`, `pulleys`, `winches`, `bodies`, `spanwise_stations` and `wings` that `schema/structure_columns.yml` declares |
| `DynamicsType`, `DYNAMIC`, `STATIC`, `KINEMATIC`, `BODY_STATIC` | the first three as words of the `type` columns of the document; a point with a `body` rides it, which is `BODY_STATIC` there |
| `WingType`, `RIGID_DYNAMICS`, `PARTICLE_DYNAMICS`, `QUATERNION`, `REFINE` | `dynamics_type` of a wing: `RIGID_DYNAMICS`, `PARTICLE_DYNAMICS`; the two older words are not read |
| `PrincipalFrameMethod`, `EIGEN_DECOMP`, `Y_ROTATION` | the same words in the column `principal_frame_method`, read and without effect: a body here has its full inertia tensor |
| `body_type`, `body_dynamics_type`, `point_type`, `pulley_type`, `station_type` | the properties `fix_static` and `fix_sphere` of points and bodies, `brake` of pulleys, and the columns of the document |
| `segment_role` | none: `ends` gives what a segment joins and the tables `tethers` and `winches` which segments are reeled, but no function says the role of one |
| `TorqueWinch`, `CascadedLengthWinch` | the same names under `model` of a winch's `dynamics` |
| `AbstractWinchModel`, `winch_component`, `validate_winch_component`, `is_builtin_winch`, `register_winch_dynamics!` | none as Julia types: a winch law of one's own is a compiled kernel named in the document, loaded with `load_laws` |
| `AbstractAeroModel`, `AbstractVSMAero`, `aero_component`, `VSMEngine` | none as Julia types: aerodynamics of one's own are a compiled kernel named as the wing's `aero_mode` or `panel_law` |
| `ContinuousAero`, `AeroDirect`, `AeroLinearized`, `AeroPlate`, `AeroPressure`, `AeroNone` | `aero_mode`: `continuous`, `direct`, `linearized`, `plate`, `pressure`, `none` |
| `UnsteadyAero`, `unsteady_aero`, `apply_apparent_mass!` | the block `unsteady` of a wing; the air carried along is in the points' `apparent_mass` once a model is built |
| `remake_wing_aero!` | `add_mesh!` on the system, and a `Model` of it |
| `WindMode`, `ProfileWind`, `PerPointWind`, `per_point_wind`, `init_wind!` | `wind_field: profile` or `per_point` in the settings, `p.wind`, `p.wing_wind` |
| `TimoshenkoTubeModel`, `ElasticTubeModel`, `TubeFormulation`, `ForceLaws`, `StrainEnergy` | `model` of a tube: `timoshenko`, `elastic`, `timoshenko_energy`, `elastic_energy` |
| `TubeRigidityLaw` | `TubeLaw` |
| `tube_linear_rigidities`, `tube_law_rigidities`, `membrane_linear_rigidities` | `tube_rigidities`, with `membrane_stiffness` for the last; pressure in Pa, the order `EA`, `GA`, `GJ`, `EI` |
| `tube_torsion_law` | `tube_torsion_law` |
| `tube_bending_law`, `tube_saturating_bending_law`, `comer_levy_bending_law` | `tube_bending_law` with `law="breukels"`, `"saturating"`, `"comer_levy"` |
| `comer_levy_bending_stiffness`, `comer_levy_wrinkling_moment`, `comer_levy_collapse_moment` | `rigidity`, `knee` and `limit` of `tube_bending_law(...; law="comer_levy")` |
| `breukels_membrane_stiffness` | `tube_rigidities(...).EI / (pi * radius^3)` |
| `breukels_tip_force`, `breukels_collapse_deflection` | the same names, pressure in Pa |
| `TUBE_SHEAR_COEFF`, `TUBE_POISSON_RATIO` | `shear_coeff` of a tube, 5/6 unless given; none for the ratio, 0.3 inside `tube_rigidities` |
| `tube_mass` | `tube_mass` |
| `unit_inertia_from_obj` | none as a function: the reader takes the centre and inertia of a wing's `.obj` surface into its row, where `wings[k]` of a system has them |
| `create_plate_interpolations` | `create_plate_interpolations`, cubic only |
| `frame_quaternion`, `frame_quaternion_xy` | the same names |
| `set_world_frame_damping`, `set_body_frame_damping`, `set_angular_damping` | `points[k].damping_w`, `damping_b`, and `damping_w`, `damping_b`, `angular_damping` of `bodies[k]`, set on a system or a model |
| `tether_length`, `unstretched_length`, `set_unstretched_length!`, `winch_force` | `tethers[k].stretched_length`, `tethers[k].length`, read and set, and `winches[k].force` of `model.system`; the fields `stretched_length`, `x.tether_len` and `winch_force` of `evaluate` |
| `run_value`, `set_run_value!` | `evaluate`, and the properties of `model.system` |
| `reset_to_initial_pose!` | `start!(model)` with `state(model)`, the state as the system gives it |
| `sim!`, `sim_reposition!` | `simulate!` |
| `calc_steady_torque` | `winches[k].holding_torque`, the field `holding_torque` |
| `find_equilibrium!`, `find_steady_state!`, `linearize!` | `find_equilibrium`, `find_steady_state`, `linearize` |
| `segment_stretch_stats` | `segment_stretch_stats` |
| `check_live_polar` | `check_live_polar` |
| `Logger`, `SysLog`, `SysState`, `log!`, `save_log`, `load_log` | `keep_log!`, `Log`, `save_log`, `load_log`; with KiteUtils loaded `SysLog(model, log)` and its Arrow file; a state is a vector, `save_state`, `load_state` |
| `update_from_sysstate!` | `start!(model, x)` with a state of a log or of `load_state`; `load_flight!` |
| `position_slots` | none: a `Log` holds its fields by name, each with a column per component |
| `plot_aoa`, `plot_body_frame`, `plot_sphere_trajectory`, `replay`, `record` | `plot_wing`, `plot_body_frame`, `plot_sphere_trajectory`, `replay`, `record_flight` |
| `update_plot_observables!` | none: a plot is not redrawn during a flight |
| `ModelBackend`, `KernelBackend`, `MonolithBackend`, `default_backend`, `default_backend!`, `BackendUnsupportedError`, `generate_io_function`, `scalar_name` | none: no symbolic model is assembled or compiled here, so there is no backend to choose and nothing to generate |

## Kite: agreement with SymbolicAWEModels.jl

Recorded again from SymbolicAWEModels.jl on its main branch, flown on the solver package of this repository, with the segment law over the rest length that both now have. The recordings are in `tests/data/agreement`, and the numbers are the largest relative differences measured, each below the bound its test holds.

| Compared | Recorded from SAM | Measured here | Test |
|---|---|---|---|
| V3 kite on the wake SAM logged | 21 states of a flight of 20 s | tensions 5e-12, accelerations of the points 1.4e-9, pulleys 1.1e-7, the wing's force 5e-14 and moment 3e-13 | `tests/test_agreement.py::test_v3_kite_responds_to_the_logged_wake_as_symbolicawemodels_does`, `test/runtests.jl::"the V3 kite flies as SymbolicAWEModels.jl logged it"` |
| V3 kite flown through a steering ramp on the logged wake | positions and tether forces | 1.7e-6 m and 0.006 N apart, bounds 1e-4 m and 0.1 N | `tests/test_agreement.py::test_v3_kite_flies_through_the_steering_ramp_on_the_logged_wake` |
| V3 kite, its own circulation: where the sections are laid, the wake, the chord weights | SAM's wing in the solver | sections within 1e-12 m, the wake's velocity 7e-12, chord weights 3e-15 | `tests/test_agreement.py::test_v3_kite_lays_its_sections_and_solves_its_circulation_as_symbolicawemodels_does` |
| V3 kite, the forces of its own circulation | forces on the sections as built | the wing's force 0.16 to 0.90 % apart, the ramp 0.042 m and 12.4 N, since the forces here act on the sections as they are laid on the struts, on which both solve the circulation | `tests/test_agreement.py::test_v3_kite_on_its_own_circulation_differs_by_the_sections_its_forces_act_on` |
| Kite of two plates: no aerodynamics, torque winch, cascaded winch | rates and 20 steps | rates 3e-12 and 4e-12, flights 1e-9 m | `tests/test_agreement.py::test_a_system_responds_as_symbolicawemodels_does`, `::test_a_system_without_a_wake_moves_as_symbolicawemodels_does` |
| Kite of two plates on the logged wake: continuous, flow curvature, Wagner's lag | rates and the wing's force | rates 4e-10 and 5e-12, force 4e-14 and 8e-15 | `tests/test_agreement.py::test_a_system_responds_as_symbolicawemodels_does` |
| Kite of two plates, its own circulation | the wake and the wing's force | wake 3e-14; force 3.8 to 5.2 % apart on a canopy that billows by 8 %, by the sections the forces act on as for the V3 | `tests/test_agreement.py::test_a_kite_of_two_plates_solves_the_circulation_of_symbolicawemodels` |
| Air carried along | set every step from the mesh as last laid | 2.6e-12 with SAM's carried air; with the air of the kite as built, which the library carries, accelerations 3.4e-4 to 8.7e-4 apart | `tests/test_agreement.py::test_the_air_carried_along_is_that_of_the_kite_as_built` |
| Pressure mode | the wing's force and moment | force 2e-14; the moment is that force on 0.33 to 0.75 mm of a chord of 1.04 m | `tests/test_agreement.py::test_a_surface_takes_its_panels_forces_as_symbolicawemodels_spreads_them` |
| Tubes: Timoshenko and springs, by forces and by energy | a body on a tube | 1e-11 | `tests/test_agreement.py::test_a_body_on_a_tube_moves_as_symbolicawemodels_has_it` |
| Kite of plates (`aero_mode: plate`) | rates, the wing's loads and 20 steps | tensions 1e-13, the wing's force 9e-7 and 9e-6, its moment 1e-5 and 4e-4, accelerations of the plates' points 2e-5 and 5e-4, the flight 3.7e-5 m | `tests/test_agreement.py::test_a_wing_of_plates_bears_the_loads_of_symbolicawemodels` |
| Rigid wing without aerodynamics, stations held, nothing damped against the wing's frame | rates in motion and at rest, 20 steps | at rest 8e-11; in motion lines 3e-11, the wing's acceleration 9e-6 and its turning 1.2e-4; the flight 1.2e-5 m | `tests/test_agreement.py::test_a_rigid_wing_without_air_moves_as_symbolicawemodels_has_it` |
| Rigid wing held in shape, `direct` and `linearized`, each on its own circulation | the wing's force and moment in motion and at rest | lines 1e-12; force 2e-5 once the air's density is that of the wing's origin; the moment is that force on 1.2 to 5.3 mm of a chord of 1 m | `tests/test_agreement.py::test_a_rigid_wing_held_in_shape_bears_the_force_of_symbolicawemodels` |
| Linearization of a rigid wing held in shape | inputs, coefficients and their derivatives | inputs 3e-17; force coefficients and their slopes to the flow 2.6e-4, the density; moment coefficients 8e-4, their slopes 0.6 %; station moments 2.3e-3 of 0.026, slopes to a twist 8 to 11 %, station slopes up to 31 %; 20 steps 17 mm | `tests/test_agreement.py::test_a_rigid_wing_is_linearized_as_symbolicawemodels_does_but_for_its_stations` |
| Rigid wing whose stations twist | lines, coefficients, twist acceleration | lines 7e-13; force coefficients 7e-5 to 2.1e-4, also while the stations turn at 0.1 to 0.25 rad/s, the wing being solved as if they stood still; twist acceleration at rest 16 % apart | `tests/test_agreement.py::test_a_rigid_wing_that_twists_is_borne_by_its_lines_alone` |
| Rigid kite of two plates as the data of SAM has it, damped, twisting and with line drag, flown to rest by `find_steady_state` | points, tensions and the winch's force after 2 s and after 20 s | after 2 s points 4.9 mm, the tether's force 1.8 % apart; at rest after 20 s points 3.6 mm, the tether's force 2e-4 (68.43 N of 68.44), the bridle's lines 0.35 N of 3 to 6 N, as the stations' moments differ; `examples/coupled_linearize` flies the same from its own files | `tests/test_agreement.py::test_the_rigid_kite_of_two_plates_settles_where_symbolicawemodels_has_it`, `tests/test_examples.py::test_the_matrices_of_the_rigid_kite_are_the_derivatives_of_its_rate`, `test/examples.jl::"coupled_linearize"` |
| Line with a law of strain | rates and 20 steps | rates 2e-15, the flight 1e-9 m of 0.4 m moved | `tests/test_agreement.py::test_a_line_with_a_law_of_strain_pulls_as_symbolicawemodels_has_it` |
| Tubes that soften: Breukels, saturating | a body on a tube | the tip's turning 4e-11 and 2e-8, flights 1e-10 m | `tests/test_agreement.py::test_a_tube_that_softens_bends_as_symbolicawemodels_has_it` |
| Forces held over a step | `AeroDirect` | equal at rest to 1e-5 once the air's density is that of the wing's origin; 6 to 31 % of the wing's force apart on a pitching kite of two plates, by where the wind is taken | `tests/test_agreement.py::test_held_forces_are_those_of_symbolicawemodels_but_for_where_the_wind_is_taken` |
| V3 kite held at rest, against the finder of SAM's pull request | tether force in 10 poses and winds | within 0.2 to 0.7 %, bound 3 % | `tests/test_crosswind.py::test_a_kite_at_rest_pulls_as_its_predecessor_found` |
| V3 kite at rest past stall | 2904 N, one of several circulations of that shape | 2710 N; the test holds SAM's load between the two that the library finds | `tests/test_crosswind.py::test_past_stall_the_load_the_predecessor_found_is_one_of_those_the_wing_has` |
| SAM's own kite of two plates in balance | the air's load at rest and flying | at rest 1.0009 and 0.9998 of it; flying 0.846 of it, and 0.994 with the wind taken at mid-chord as `AeroDirect` does | `tests/test_agreement.py::test_the_predecessors_kite_of_two_plates_bears_the_air_load_found_here` |

## Vortex-Step-Method

| Feature | In VortexStepMethod.jl 6.3.1 / VSM 2.3.0 | Here | Test |
|---|---|---|---|
| Names and arguments of the Julia package | 6.3.1 | every export, with the keywords of its functions and the fields of its types but for the scratch of 6.3.1's own solve | `vsm/test/test_names.jl::"every export of 6.3.1 is here with its keywords and fields"` |
| Names and arguments of the Python package | 2.3.0 | every public name of every module, with the parameters and defaults of each function and method | `vsm/tests/test_public_names.py::test_a_module_has_the_names_and_arguments_of_vsm_2_3_0` |
| The correction of curved bound vortices for rings of one's own | `assemble_curved_bound_correction_AIC`, `thin_airfoil_strips` of `VSM.core.utils` | the same, on the library's kernel; weights that do not add up to 1 are refused | `vsm/tests/BodyAerodynamics/test_curved_bound_vortex.py::test_the_correction_of_given_rings_is_that_of_vsm_2_3_0`, `::test_the_strips_of_a_thin_airfoil_are_those_of_vsm_2_3_0` |
| Forces | the two differ | both as VSM 2.3.0, which moves 6.3.1's by 0.6 to 2.8 % | `vsm/test/solver/test_python_reference.jl::"The solver gives the Python package's answers"`, `vsm/tests/BodyAerodynamics/test_panel_kernels.py::test_solve_outputs_match_reference_commit` |
| Circulation by fixed point, Anderson, Newton | not all in each | all in both | `vsm/tests/Solver/test_gamma_loop_casadi_newton.py::test_casadi_newton_matches_base_attached`, `vsm/test/solver/test_solver.jl::"NONLIN solve! re-runs across calls"` |
| Derivatives of a solve, first and second, also by core radius and viscosity | `ForwardDiff` in Julia | `ForwardDiff` in Julia, exact in C | `vsm/test/solver/test_forwarddiff.jl::"first and second derivatives by $field match central differences"` |
| Solves without allocation | Julia, 912 to 3544 bytes a solve | Julia, 0 bytes | `vsm/test/solver/test_solver.jl::"solve! viscosity: attached no-op, allocation-free; post-stall finite"`, `::"calc_forces! is zero-alloc"` |
| Time of a warm `solve!` in Julia | 65 to 1357 µs on four wings of 20 to 100 panels | 48 to 547 µs: 0.74, 0.84, 0.34 and 0.40 of the time of 6.3.1 by the least of 6 alternating rounds (rectangle of 20 panels inviscid, swept wing of 40 panels with polars, the same by Newton, swept wing of 100 panels), 0.75, 0.59, 0.38 and 0.53 by the medians, on a loaded machine | no timing in the suite; `vsm/examples/bench_solve.jl` repeats the comparison. What makes it faster is held by `vsm/test/body_aerodynamics/test_legs.jl::"the drag of the far wake is found when it is read, as the solve left it"` |
| Time of a `solve!` from a cold start | 6.3.1 | 0.28 to 0.57 of its time in four cases | `vsm/examples/bench_solve.jl`, as above |
| Time of a solve of the V3 kite in Python | 94 to 102 ms in 2.3.0 | 12.4 to 12.9 ms | none; `vsm/examples/python/TUDELFT_V3_KITE/benchmark_runtime.py` measures it |
| A plate spaced by the cosine, tip panels far narrower than the chord | NaN forces in 6.3.1 | a default loop that fails tries again with a relaxation that is stable, and converges | `vsm/test/solver/test_solver.jl::"tip panels far narrower than the chord converge in the default loop"` |
| Settings files | Julia | every field | `vsm/test/settings/test_settings.jl::"the documented settings file loads"` |
| Wings: refinement, billowing, deformation | both | both | `vsm/test/wing_geometry/test_billowing.jl::"Billowing"`, `vsm/tests/WingGeometry/test_WingGeometry.py::test_wing_initialization` |
| Wings from YAML, `.obj` and Surfplan | Julia | Julia; `.obj` slicing in the library, 15 to 22 times faster | `vsm/test/yaml_geometry/test_wing_constructor.jl::"Wing Constructor Tests"`, `vsm/test/obj_adapter/test_obj_adapter.jl::"ObjAdapter"`, `vsm/test/surfplan/test_surfplan.jl::"SurfplanAdapter"` |
| Section polars: inviscid, Breukels, tables | both | both | `vsm/tests/AirfoilAerodynamics/test_airfoil_aerodynamics.py::test_breukels_regression` |
| Masure's regression | Python | Python | `vsm/tests/AirfoilAerodynamics/test_masure.py::test_masure_regression_basic_creation` |
| NeuralFoil, class-shape fits, shrink wrap, live polars | Julia | in the library, for both | `vsm/test/airfoil_aero/test_live_polar.jl::"Kulfan deformation"`, `tests/test_mesh.py::test_a_neuralfoil_airfoil_has_the_lift_of_its_contour` |
| Section polars by XFoil | Julia | Julia, when Xfoil.jl is in the environment | `vsm/test/solver/test_backend_comparison.jl::"NeuralFoil vs XFoil agree on a flat wing (matched settings)"` |
| Unsteady terms: flow curvature, attached trailed force, viscous drag correction | Julia | Julia | `vsm/test/solver/test_flow_curvature.jl::"thin-airfoil moment relation behind flow_curvature_cm"` |
| Stability derivatives, trim angle, linearize | both | both | `vsm/test/solver/test_stability.jl::"stability_derivatives match central differences of solve!"` |
| Trefftz drag, bridle line drag, leg directions, curved bound vortex | Python | both; in Julia the Trefftz drag is found when `drag_induced_trefftz` of a solution is read | `vsm/test/body_aerodynamics/test_legs.jl::"Trailed legs, and several wings"`, `vsm/tests/BodyAerodynamics/test_leg_direction.py::test_perpendicular_legs_equal_ribs_where_ribs_are_perpendicular`, `vsm/tests/BodyAerodynamics/test_curved_bound_vortex.py::test_correction_vanishes_on_a_straight_wing` |
| Plots | both | both | `vsm/test/plotting/test_plotting.jl::"Plotting (Makie)"`, `vsm/tests/plotting/test_tube_geometry.py::test_circle_points_radius_and_orthogonality` |
| Examples | 15 Julia, 29 Python files | the 15 Julia ones and `bench_solve.jl`, 22 Python; those left out do not run with 2.3.0 itself | `vsm/tests/examples/test_examples.py::test_example_runs_without_error` |

## Missing or weaker

What a user of a predecessor still cannot do here, or does worse.

The wing's solve in a kite:

- The sequence of the loops is in the solver package's C++ for a kite's solve (`vsm::solve_in_turn`); the Julia front of the solver package still runs its own copy of the same sequence, and its Python front another one, which is VortexStepMethod's in Python.
- One VortexStepMethod settings file lays the meshes of all the wings of a system, so on file they share one `solver_settings` block; wings that are to be solved differently take a list of `VortexSettings` where the model is built.

Files and installing:

- Binaries are built for Linux on x86_64 and aarch64 only; the predecessors, being Julia and Python alone, also ran on macOS and Windows.
- The files that KiteGeometry.jl places a kite from (`variables`, `n_segments`, `transforms` in the file) are not read: KiteGeometry.jl stays the tool for them, and the document it writes is what is read here.
- A `SysLog` of KiteUtils.jl is written from Julia only, by an extension; Python writes the library's JSON log. In it the circulation of the panels, the set torque of the winches and the fields of a controller stay zero, and a wing that is not a rigid body has a frame of its own after the corners of the panels, where SAM has one per body.
- A KiteUtils settings file is converted by the Python package only, `symawe-convert-settings`: the conversion works on rows as dictionaries and writes YAML with PyYAML, the extra `convert` of the wheel, and is not in the library, so the Julia package has no function for it.
- `get_data_path`, `set_data_path` and `init_module` of SAM have no counterpart: files are named by their paths, and there is no folder of data and examples to copy.
- The examples build no system in code from constructors as SAM's do: each reads a structure document, the small ones written by `examples/data/structures.py`. Seven of the nineteen are in Python too. `backend_scaling.jl` times one backend, and `tube_formulations.jl` has no curve of Breukels' own tip force.

Models:

- Settings that name no `temp_ref` have the air of 15 °C, where those of KiteUtils.jl have that of 0 °C, 5.5 % denser; `symawe-convert-settings` writes the 0 °C of a file that leaves it out.
- Without an `aero_mode` a wing flies `continuous`, where SAM has `AeroDirect` for a wing of points and `AeroLinearized` for a rigid one, so a file that is to fly as there must name its mode.
- `direct` holds the forces of the `continuous` model, where `AeroDirect` takes the wind at the middle of the nearest strut and the air's density at the wing's origin: equal at rest, 6 to 31 % of the wing's force apart on a pitching kite of two plates.
- `p.wing_drag_frac` on a rigid wing in `direct` mode acts per strut along that strut's inflow, so the moment changes with it, where SAM scales the wing's whole force: the same force at rest, the moment 25 % apart.
- The forces of a model's own circulation act on the sections as laid on the present struts, where SAM keeps the offsets of the kite as built: 0.16 to 0.90 % of the V3 kite's force, 3.2 m after 20 s of flight.
- A law of one's own is a CasADi kernel compiled with CMake into a library, not a Julia function or model written in the session. A `panel` law has no states, and the `pressure` mode takes none.
- The functions of the tube laws take the pressure in Pa and the constants of Breukels' fits as an argument, where SAM's take bar for Breukels' and have the constants of its material; `tube_rigidities` gives `EA`, `GA`, `GJ`, `EI` in that order. `create_plate_interpolations` has no `spline=:linear`, since a plate here flies by the cubic spline only.
- Winch and aerodynamic models are no Julia types to extend (`AbstractWinchModel`, `winch_component`, `validate_winch_component`, `is_builtin_winch`, `register_winch_dynamics!`, `AbstractAeroModel`, `AbstractVSMAero`, `aero_component`, `VSMEngine`), and there are no backends (`ModelBackend`, `KernelBackend`, `MonolithBackend`, `default_backend`, `default_backend!`, `BackendUnsupportedError`, `generate_io_function`, `scalar_name`): nothing symbolic is assembled here.
- `segment_role`, `unit_inertia_from_obj`, `position_slots` and `update_plot_observables!` of SAM have no counterpart, and `TUBE_POISSON_RATIO` is no name; the table of names says what there is in their place.
- Python has no XFoil for `check_live_polar`: its `reference` must be given. The package `xfoil` of PyPI has wheels for CPython 3.7 only and otherwise needs a Fortran compiler, and the solver package's own sections come from the same network as the live polars, so neither is a reference that every installation has.

Agreement not shown:

- A wing of plates agrees with SAM to 1e-5 in its force and 5e-4 in its moment and accelerations, not to rounding: the polar is read here off a table of every quarter degree, where SAM evaluates its spline. At the plates' angles the table is 1e-7 to 9e-6 of the lift and 4e-6 to 2.6e-5 of the drag coefficient off the spline, which is the size of the difference.
- Rigid wings are compared with nothing damped against the wing's frame, no damping in the lines that end on the wing and no line drag. SAM gives a point of a rigid wing no velocity, so it damps and drags those lines as if their end on the wing stood still, and it slows the points damped against the wing's frame otherwise than the frame's equation gives, which the library follows: with 10 1/s on the two steering points, their accelerations differ by 2.5 m/s². The cause in SAM is not found. Flown to rest with all of its damping and drag, where none of these act, the kite of two plates ends within 4 mm of SAM's. Let go and steered as `examples/coupled_2plate_kite_linear_vsm` does, SAM's kite then leaves this one's within a second (126 N on the tether against 72 N after 1 s, and loops at up to 2000 N); with those dampings and the line drag taken out of both, the two fly the same loop for 9 s (heading -1.55 rad there and -1.52 rad here after 5 s, 89 N and 87 N).
- A rigid wing in motion turns 1.2e-4 otherwise than in SAM and at rest the same to 1e-10; the cause is not found.
- A station of a rigid wing has its span along the line through its points unless `y_airf` gives it, and its chord likewise; SAM takes both from the nearest section of its refined aerodynamic mesh. The recordings and the rigid kite of the examples name them: without them that kite pulls 6 % less at rest.
- The stations' aerodynamic moments of a rigid wing differ from SAM's by up to 16 %, the slopes of all coefficients to a twist by 8 to 11 %, and so the twist accelerates 16 % otherwise at rest. SAM sums each panel's moment about the place `moment_frac` along its chord and turns every section of its refined mesh about its own span; the library takes the moment of the struts' forces and lays its sections between the struts as they are. Not traced further.
- In pressure mode the wing's moment differs from SAM's by its force on 0.33 to 0.75 mm. All of it but 0.04 mm is the same force placed that much further along the wing's x axis, so it lies in how the pattern spreads a panel's force along the chord; of that only a part is traced, the mesh the pattern is laid on.
- Live polars are not recorded from SAM, so they are tested against their equations only: on the kite of two plates SAM's circulation does not converge with them.

Plots:

- Plots are in the Julia package only.
- The lofted skin of the airfoils is not drawn: the wings are drawn as their panels. No call gives the contour of every section at a state; `symawe_live_contour` gives that of one panel of a wing whose polars are live, after a solve.
- Of SAM's plots these are less: the speed of a replay is set when it is made and not changed in the figure, a model's `plot!` draws one figure, the last made of it, and a click does not colour what it picked.

Solver package:

- `assemble_curved_bound_correction_AIC` of `VSM` refuses strip weights that do not add up to 1, which 2.3.0 takes. `VSM.core.a` and `VSM.core.b`, the vectors 2.3.0 compiles its products with, are gone.
- `VortexStepMethod` has no fields for the scratch of 6.3.1's own solve (`Solver.cache`, `Wing.cache`, `Panel.filaments`, the buffers of `LivePolars`, the weights of `NeuralFoilModel`, `BodyAerodynamics.work_vectors`, the three `_dist` fields of `VSMSolution`), and what 6.3.1 documents without exporting it, such as the velocity of a filament or `reinit!` of one, is not held to: the library has these.
- Forces of `VortexStepMethod` follow VSM 2.3.0, so those of 6.3.1 move by 0.6 to 2.8 %; `vsm/README.md` lists the numbers.
