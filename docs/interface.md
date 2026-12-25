# What the library offers

The C header `include/symawe_casadi.h` is the reference; the Python and Julia packages call it and add nothing of their own but file reading, arrays and, in Julia, plots. Python's arrays hold one row per point, segment or panel, Julia's one column.

| what | C | Python | Julia |
|---|---|---|---|
| read a kite system | `symawe_read_system` | `read_system`, `System` | `read_system`, `System` |
| refine it | `symawe_split_lines`, `symawe_split_tubes` | `System.split_lines`, `split_tubes` | `split_lines!`, `split_tubes!` |
| write it, without its wing | `symawe_remove_wing`, `symawe_write_system` | `System.remove_wing`, `document`, `write` | `remove_wing!`, `write_system` |
| names of its components | `symawe_count`, `symawe_name` | `System.names` | `component_names` |
| assemble a model, copy it | `symawe_build_model`, `symawe_copy_model` | `Model`, `Model.copy` | `Model`, `copy` |
| settings of the circulation | `symawe_vortex_settings` | `VortexSettings` | `VortexSettings` |
| state and parameters as given | `symawe_initial_state`, `symawe_initial_parameters` | `Model.state`, `parameters` | `state`, `parameters` |
| a part of either by name | `symawe_field_shape` | `Model.part`, `shape` | `part` |
| the model's quantities | `symawe_field_name`, `symawe_free_points` | `Model.fields`, `free_points` | `fields`, `free_points` |
| the points a segment joins, the winch that reels it | `symawe_segment_points`, `symawe_segment_winches` | `Model.segment_points`, `segment_winches` | `segment_points`, `segment_winches` |
| the bodies a tube joins | `symawe_n_tubes`, `symawe_tube_bodies` | `Model.tube_bodies` | `tube_bodies` |
| evaluate them | `symawe_evaluate`, `symawe_read_field` | `Model.evaluate`, `rate` | `evaluate`, `rate` |
| linearize | `symawe_linearize` | `Model.linearize` | `linearize` |
| state at rest | `symawe_find_trim` | `Model.find_trim` | `find_trim` |
| fly | `symawe_start`, `symawe_fly` | `Model.start`, `step`, `fly` | `start!`, `step!`, `fly!` |
| what a flight took | `symawe_flight_statistics`, `symawe_set_timed` | `Model.statistics`, `time` | `statistics`, `set_timed!` |
| a wing alone | `symawe_build_wing`, `symawe_solve_wing`, `symawe_wing_sensitivity`, `symawe_wing_coefficients` | `Wing` | `Wing`, `solve!`, `sensitivity`, `coefficients` |
| plots, with MakieControlPlots.jl | | | `plot_kite`, `plot_flight`, `plot_circulation` |
| what went wrong | `symawe_last_error` | raises `LibraryError` | throws |

## State and parameters

The state `x` holds these fields one after the other, and `d.*` holds the rate of each under the same name:

| field | per | meaning |
|---|---|---|
| `x.pos`, `x.vel` | free point | position [m] and velocity [m/s], world frame (east, north, up) |
| `x.pulley_len`, `x.pulley_vel` | pulley | rest length [m] of its first segment, and its rate |
| `x.tether_len` | tether | rest length [m] |
| `x.winch_vel` | winch | reel-out speed [m/s] |
| `x.body_pos`, `x.body_vel`, `x.body_quat`, `x.body_omega` | rigid body | pose and motion: body-to-world rotation scalar first, angular velocity [rad/s] in the body frame |

The parameters `p`, held over each step, are the model's inputs:

| field | per | meaning |
|---|---|---|
| `p.rest_length` | segment | rest length [m], such as of the steering and depower tapes; without effect on a pulley's or tether's segment |
| `p.torque` | winch | motor torque [N m] |
| `p.induced_vel`, `p.chord_weight` | panel | the wake's velocity [m/s] at the panel, wing body frame, and the share of the panel's first section in its chord line; without effect where the model solves the circulation itself |

Other fields to `evaluate` include, per point, `pos`, `vel`, `wind`, `rho`, `mass` and `force`; per segment, `tension` and `rest_length`; per panel, `alpha`, `le_b`, `te_b` and `inflow_b`; and of the wing, `wing_pos`, `axes` and `omega_b`. `Model.fields` lists all.
