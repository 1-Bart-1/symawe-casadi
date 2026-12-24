# Switching from 6.3.1

The names and the default options are those of OpenSourceAWE/VortexStepMethod.jl 6.3.1, so scripts and settings files run as they are. This page lists what gives other answers.

## Forces

With default options the forces are those of the [Python package](https://github.com/awegroup/Vortex-Step-Method) 2.3.0 with its `is_aoa_corrected` and `is_with_attached_trailed_vortex_force` off. They differ from 6.3.1 for two reasons:

- the cores of the trailing vortices and wakes grow as they do in the Python package, which also moves straight wings;
- the angle of attack and chord of a panel are taken square to its bound vortex, where 6.3.1 took them along the ribs, which moves swept wings.

Converged forces at 10 m/s, except for the swept wing at 15 m/s:

| Wing | | 6.3.1 | Now | Difference |
|:---|:---|---:|---:|---:|
| Straight, aspect ratio 20, inviscid, 5° | Fz [N] | 591.713 | 591.689 | -0.004 % |
| Elliptic, inviscid, 5° | Fz [N] | 370.518 | 370.518 | -0.0002 % |
| Curved, inviscid, 5° | Fz [N] | 266.604 | 265.987 | -0.2 % |
| Plate, aspect ratio 4, stalled at 21° | Fz [N] | 195.819 | 193.807 | -1.0 % |
| Swept, tapered, twisted, 8° | Fz [N] | 835.664 | 812.268 | -2.8 % |
| TU Delft V3 kite, 5° | Fz [N] | 637.433 | 633.701 | -0.6 % |
| TU Delft V3 kite, 10° | Fz [N] | 1066.441 | 1055.134 | -1.1 % |
| TU Delft V3 kite, 15° | Fz [N] | 1206.752 | 1181.163 | -2.1 % |

## Behaviour

- `XFoilSolver` needs `using Xfoil`; the package does not install it any more.
- `solver_type=NONLIN` has derivatives, and finds the physical circulation from starts that led 6.3.1 to a root thirty times too large.
- Polars of type `POLY` stay constant beyond their range instead of being extrapolated.
- `shrink_wrap` spaces its nodes by the cosine and puts more where the outline turns. In 6.3.1 they crowded at some places and left gaps at others. The outline is the same.
- [`calc_forces!`](@ref VortexStepMethod.calc_forces!) allocates.

## Derivatives that are not available

These gave derivatives with `ForwardDiff` and now throw an error:

- with respect to the core radius and the artificial viscosity factor;
- second derivatives of a solve;
- through `contour_shape_matrix`, `chord_line`, `control_point_deflection`, `flat_plate_cf`, `get_lower_upper` and `turn_trailing_edge!` of `AirfoilAero`.

## New options

`solver_type=ANDERSON`, `leg_direction` and `bridle_lines` of [`BodyAerodynamics`](@ref), and the options in [Terms that are off by default](@ref).
