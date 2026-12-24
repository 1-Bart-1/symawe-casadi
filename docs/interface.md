# What the library offers

The C header `include/symawe_casadi.h` is the reference; the Python and Julia packages call it and add nothing of their own but file reading and arrays. Python's arrays hold one row per point, segment or panel, Julia's one column.

| what | C | Python | Julia |
|---|---|---|---|
| read a kite system | `symawe_read_system` | `read_system`, `System` | `read_system`, `System` |
| read the one a project file names, or another of its files | `symawe_project_file` | `read_project`, `project_file` | `read_project`, `project_file` |
| refine it | `symawe_split_lines`, `symawe_split_tubes` | `System.split_lines`, `split_tubes` | `split_lines!`, `split_tubes!` |
| fly its wing by live polars | `symawe_use_live_polars` | `System.use_live_polars` | `use_live_polars!` |
| turn it to an elevation, azimuth and heading | `symawe_place` | `System.place` | `place!` |
| write it, without its wing | `symawe_remove_wing`, `symawe_write_system` | `System.remove_wing`, `document`, `write` | `remove_wing!`, `write_system` |
| names of its components | `symawe_count`, `symawe_name` | `System.names` | `component_names` |
| assemble a model, copy it | `symawe_build_model`, `symawe_copy_model` | `Model`, `Model.copy` | `Model`, `copy` |
| settings of the circulation | `symawe_vortex_settings` | `VortexSettings` | `VortexSettings` |
| state and parameters as given | `symawe_initial_state`, `symawe_initial_parameters` | `Model.state`, `parameters` | `state`, `parameters` |
| a part of either by name | `symawe_field_shape` | `Model.part`, `shape` | `part` |
| the component of a column | `symawe_column_name` | `Model.names`, `row` | `column_names`, `part` with a name |
| the model's quantities | `symawe_field_name`, `symawe_free_points` | `Model.fields`, `free_points` | `fields`, `free_points` |
| evaluate them | `symawe_evaluate`, `symawe_read_field` | `Model.evaluate`, `rate` | `evaluate`, `rate` |
| linearize its rate, or other quantities | `symawe_linearize` | `Model.linearize` | `linearize` |
| quasi-steady state, at rest or flying crosswind | `symawe_find_equilibrium`, `symawe_default_equilibrium_settings` | `Model.find_equilibrium` | `find_equilibrium`, `Equilibrium` |
| external loads that steer the kite | `symawe_steer` | `Model.steer` | `steer` |
| state after flying with the winches braked | `symawe_find_steady_state` | `Model.find_steady_state` | `find_steady_state` |
| turn a state as a system | `symawe_reposition` | `Model.reposition` | `reposition` |
| check a state and parameters before a run | `symawe_check_run` | `Model.check_run` | `check_run` |
| fly under the winches' holding torque, put back at intervals | `symawe_simulate` | `Model.simulate` | `simulate!` |
| keep a state and parameters on file | `symawe_write_state`, `symawe_read_state` | `Model.save_state`, `load_state` | `save_state`, `load_state` |
| fly | `symawe_start`, `symawe_fly` | `Model.start`, `step`, `fly` | `start!`, `step!`, `fly!` |
| what a flight took | `symawe_flight_statistics`, `symawe_set_timed` | `Model.statistics`, `time` | `statistics`, `set_timed!` |
| what went wrong | `symawe_last_error` | raises `LibraryError` | throws |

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
| `p.wind_ground`, `p.g`, `p.cd_tether` | system | wind [m/s] at the reference height, gravity [m/s²], drag coefficient of the lines |
| `p.wind`, `p.wing_wind` | point, wing | wind [m/s] of its own, with `wind_field: per_point` only |
| `p.extra_mass`, `p.apparent_mass` | point | mass [kg] besides its segments', and mass that resists acceleration but has no weight |
| `p.area`, `p.drag_coeff` | point | drag area [m²] and its coefficient |
| `p.damping_b`, `p.damping_w` | point | damping [1/s] per axis against the frame following the wing and against the world |
| `p.external_force` | point | force [N], world frame |
| `p.fix_static`, `p.fix_sphere` | point | 1 holds it where it is, or on the sphere about the origin that it is on |
| `p.rest_length`, `p.diameter`, `p.density` | segment | rest length [m], without effect on a pulley's or tether's segment, diameter [m] and density [kg/m³] |
| `p.unit_stiffness`, `p.unit_damping` | segment | stiffness [N] and damping [N s] of a metre |
| `p.compression_frac`, `p.compression_damping_frac` | segment | the share of each that a slack segment keeps |
| `p.pulley_length`, `p.pulley_efficiency`, `p.pulley_damping`, `p.pulley_friction_epsilon`, `p.pulley_brake` | pulley | rope length [m], losses, and 1 to hold the rope |
| `p.torque`, `p.winch_set_length` | winch | motor torque [N m], or the length [m] a cascaded winch goes to |
| `p.winch_drum_radius`, `p.winch_gear_ratio`, `p.winch_inertia`, `p.winch_coulomb_friction`, `p.winch_viscous_friction`, `p.winch_friction_epsilon` | winch | the drum, its gears and their friction |
| `p.winch_brake`, `p.winch_speed_controlled` | winch | 1 holds it, or lets it run on at its speed |
| `p.winch_max_vel`, `p.winch_position_gain`, `p.winch_velocity_gain` | winch | the control of a cascaded winch |
| `p.body_mass`, `p.body_inertia`, `p.body_com_offset`, `p.body_apparent_mass` | body | mass [kg], inertia [kg m²] about the centre of mass (xx, yy, zz, xy, xz, yz), and where that centre is [m], body frame |
| `p.body_external_force`, `p.body_external_force_b`, `p.body_external_moment_b` | body | force [N], world and body frame, and moment [N m], body frame |
| `p.body_angular_damping`, `p.body_damping_b`, `p.body_damping_w` | body | damping [1/s] per axis of its turning and of its motion |
| `p.body_fix_static`, `p.body_fix_sphere` | body | as of a point |
| `p.tube_axial_stiffness`, `p.tube_shear_stiffness`, `p.tube_torsion_stiffness`, `p.tube_bending_stiffness_y`, `p.tube_bending_stiffness_z`, `p.tube_damping` | tube | rigidities (EA, GA, GJ, EIy, EIz) or spring stiffnesses, and damping [s] over stiffness |
| `p.station_twist`, `p.station_moment_frac`, `p.station_damping`, `p.station_stiffness`, `p.station_mass`, `p.station_area` | station | twist [rad] of one that does not turn, place along the chord its moment is taken about, damping [1/s] and stiffness [N m/rad] of its turning, mass [kg] that turns besides its points', and area [m²] of its plate |
| `p.wing_drag_corr`, `p.wing_drag_frac` | wing | factors on the drag of its plates and on that of a linearized wing |
| `p.flap_rest_angle` | flap | angle [rad] its deflection is counted from, at first the one the system is placed at |
| `p.wing_wind_disturbance` | wing | wind [m/s] on top of that at its origin, in its outputs |
| `p.wing_wagner_gains`, `p.wing_wagner_rates`, `p.mean_chordwise`, `p.mean_normal`, `p.mean_chord` | wing, with Wagner's lag | A and b of the indicial function, and the mean axes and chord [m] its angle of attack is taken with |
| `p.held_force_le`, `p.held_force_te` | strut, with held forces | force [N] at its edges, wing body frame; the model sets these itself, as all below |
| `p.held_traction`, `p.held_traction_moment`, `p.held_residual_arm` | point of a panel, panel, panel, with `aero_mode: pressure` | force [N] of the pressure and friction, its moment [N m] and the arm [m] of what it lacks to the panel's force, wing body frame |
| `p.aero_inputs`, `p.aero_coefficients`, `p.aero_jacobian` | of a linearized wing | angle of attack, side slip, turn rates and station twists; lift, drag, side force, moments and station moments there; and the derivatives of these to each input in turn |
| `p.live_alpha`, `p.live_polars`, `p.live_confidence` | panel, with live polars | angle of attack [rad] the polar was sampled about, its lift, drag and moment coefficients from 12 degrees below to 12 above in steps of 3, and the network's confidence in them, from 0 to 1 |
| `p.live_traction`, `p.live_pattern` | point of a panel, panel, with live polars | what the pressure on the bent sections adds up to |
| `p.induced_vel`, `p.chord_weight` | panel | the wake's velocity [m/s] at the panel, wing body frame, and the share of the panel's first section in its chord line; without effect where the model solves the circulation itself |

Other fields to `evaluate` include, per point, `pos`, `vel`, `wind`, `rho`, `mass`, `force` and `acc`; per segment, `tension`, `length` and `rest_length`; per tether, `stretched_length` and `tether_force`; per winch, `winch_force`, `winch_friction` and `holding_torque`; per panel, `alpha`, `le_b`, `te_b` and `inflow_b`; per station, `station_angle`, `station_moment`, `station_mass` and `station_acc`; per flap, `flap_deflection`; and of the wing, `wing_pos`, `wing_vel`, `wing_acc`, `axes`, `omega_b`, `elevation`, `azimuth` and `distance` with their `_vel` and `_acc`, `heading`, `course`, `turn_rate`, `turn_acc`, `apparent_wind_b`, `angle_of_attack`, `side_slip`, `aero_force_b` and `aero_moment_b`. `Model.fields` lists all.

## Lines

A segment's `material` gives its `density` and either a `youngs_modulus` or a law of its own: `force` [N] at each of two or more rising `strain`s, linear between them and beyond. `p.unit_stiffness` and the compression fractions have no effect on a segment with such a law; its damping is `unit_damping` over the rest length.

## Rigid wings, stations and plates

A wing of `dynamics_type: RIGID_DYNAMICS` is the `body` it names, and its points ride on that body. `angular_damping` [1/s] damps the body per axis, `[0, 150, 0]` unless given.

A row of the table `spanwise_stations` is a section of such a wing: its `points` turn about its leading edge as one, `STATIC` at its `twist` or `DYNAMIC` by the loads on them, with the `moment_frac`, `damping` and `stiffness` it gives. `chord` and `y_airf` give its chord and span, else the line through its points does. With `group_points_moment: false` the points' twist does not add to the moment on the body.

With `aero_mode: plate` every station is a flat plate at its one point, with a `chord` and an `area` [m²]. Its coefficients come from the settings' `alpha_cl`, `cl_list`, `alpha_cd` and `cd_list`, and the wing's `drag_corr` (0.93) scales its drag.

With `aero_mode: linearized` a rigid wing is loaded as a whole. Its lift, drag, side force and moment coefficients, and the moment coefficient of every station, are linear in the angle of attack, the side slip, the turn rates and the stations' twists about the state each step starts at. The loads follow these and the dynamic pressure within the step.

## Flaps

A row of `spanwise_stations` of `type: KINEMATIC` on a wing of points is a flap. Its angle is that at the middle one of the three points `flap_points`, about the `flap_axis` in the wing's frame, or that between the two bodies `flap_bodies`, about the `flap_axis` in the first one's frame and between the `flap_chord_refs` in each one's own. The deflection is this angle less the one at rest, positive where the trailing edge turns right-handed about the axis: down, for an axis along +y.

A mesh with a list `delta` [rad] has polars over the angle of attack and the deflection: `cl`, `cd` and `cm` then hold, for every panel and angle of attack, a list over `delta`. Each panel reads them at the deflection of the flap nearest to it along the span.

## Pressure on a wing's surface

With `aero_mode: pressure` the force of every panel is spread over the chord. The mesh gives the `surface` of each strut's section: angles `alpha` [rad], the contour nodes `x` and `y` in chords, and the pressure and friction coefficients `cp` and `cf` of each node at each angle. With a list `delta` every number is a list over it. A node loads the point nearest along the chord on each of the two ribs beside its panel, a rib being the points of the station that has the strut's edges. The rest of the panel's force and moment is added so that both are kept. The pattern is held over each step and the forces follow the flow.

`use_live_polars` replaces the tables of such a wing by a NeuralFoil network, whose files both packages carry. At the start of every step, as wherever the model is evaluated, the points of each rib bend its section by how far they have moved off the line between its edges, and polars and pressure are sampled anew for the bent sections. It needs `VortexSettings`. `linearize` leaves the sampled polars and pressure as they are, so it lacks the stiffness that a change of camber gives. A low `p.live_confidence`, or an `alpha` more than 12 degrees from `p.live_alpha`, says that the polars are not to be trusted.

## Tubes

A row of the table `tubes` joins two `bodies`, from `anchor_a` to `anchor_b` [m] in their frames, by the element its `model` names:

| `model` | law | rigidities |
|---|---|---|
| `timoshenko` (default) | corotational Timoshenko beam | `EA`, `GA`, `GJ`, `EIy`, `EIz`, `shear_coeff` |
| `timoshenko_energy` | the same beam as the gradient of a strain energy, which large rotations keep | the same |
| `elastic` | four springs on the ends' relative motion | `stiffness_axial`, `stiffness_shear`, `stiffness_torsion`, `stiffness_bending` |
| `elastic_energy` | the same springs as the gradient of their energy | the same |

With a `material`, `diameter` and `pressure` a Timoshenko tube takes the rigidities it is not given from Breukels' fits, or from its fabric's `membrane_stiffness` [N/m]. Its `torsion_law` (`linear`, `breukels`) and `bending_law` (`linear`, `breukels`, `saturating`, `comer_levy`) say how it softens as it deforms; either may also be a map of a `softening` (`arctangent`, `exponential`, `power`) with its `limit` [N m] and, for `power`, its `knee`, `exponent` and `knee_slope`.

## Conditions

The third document of `read_system` holds what belongs to a run instead of the structure, every key optional:

| key | meaning |
|---|---|
| `wind_ground`, `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0` | wind [m/s] at the reference height, its profile, and the air's density |
| `wind_field` | `profile`, or `per_point` for a wind of each point's own |
| `g` | gravity [m/s²] |
| `winch_brake` | whether each winch is held |
| `mesh` | the wing's aerodynamic mesh, with `delta` its polars over the flaps' deflection, with `surface` the pressure on its struts' sections |
| `aero_mode` | `continuous`: the panels' forces follow the motion; `direct`: they are held in the wing's frame over each step; `pressure`: each is spread over the chord as the pressure is; `linearized`: a rigid wing's coefficients are linear over each step; `plate`: a plate at every station; `none`. A wing may give its own in a column of this name |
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

A pose need not have a state that keeps the kite loaded: beyond some elevation a kite at rest overflies its lift and collapses, and the search ends without having `converged`. Near stall one shape in one wind can have several circulations. Each solve of the search follows on from the last; with `branch`, every one starts from the circulation of the wing as given, at 5 degrees angle of attack for `attached` and 20 for `stalled`, so that the state found depends less on where the search began, though it may not settle where the solution jumps between two.

`simulate` puts every winch under the torque that holds it plus the one given. `check_run` refuses numbers that are not finite and masses, inertias, lengths and radii that are not positive, all in one message, and returns what is only suspicious: a negative extra mass or damping, a very small inertia, a drag-carrying line of an odd diameter, no stiffness.

A project file names a system's files relative to itself: `sim_settings` and `structural_geometry`, which `read_project` reads, and others such as `vsm_settings` and `aero_geometry`, which `project_file` finds.
