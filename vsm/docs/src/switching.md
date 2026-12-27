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

- `XFoilSolver` needs the package Xfoil in the environment (`import Pkg; Pkg.add("Xfoil")`) and loads it on first use; `using Xfoil` is not needed. The package does not install it, because Xfoil brings the XFoil binary under the GPL, which a program that only uses this LGPL package would otherwise load.
- `solver_type=NONLIN` has derivatives, and finds the physical circulation from starts that led 6.3.1 to a root thirty times too large.
- `shrink_wrap` spaces its nodes by the cosine and puts more where the outline turns. In 6.3.1 they crowded at some places and left gaps at others. The outline is the same.
- `solve!` and [`calc_forces!`](@ref VortexStepMethod.calc_forces!) allocate nothing, where a `solve!` of 6.3.1 allocated 0.9 to 3.5 kB. A cold start takes 0.3 to 0.6 of the time of 6.3.1 and a warm start of the default loop 0.4 to 0.85 (20 to 100 panels, least and median times alike): `examples/bench_solve.jl` measures both.
- `drag_induced_trefftz` of a solution is found when it is first read, from the wake the solve left, so that a `solve!` does not pay for it.
- A default loop that fails tries again with the smaller of half its `relaxation_factor` and 0.8 times the largest stable one, not always with half. An inviscid plate of 40 panels spaced by the cosine, whose tip panels are 80 times narrower than the chord, converges; in 6.3.1 its forces are `NaN`.
- The forces depend on `core_radius_fraction` where `correct_aoa` is on. In 6.3.1 they did not.

## Derivatives

[`stability_derivatives`](@ref) and [`trim_angle`](@ref) differentiate in the library, for every `solver_type`, and take no `backend`.

`ForwardDiff` gives all the derivatives it gave in 6.3.1, second derivatives of a solve included, with respect to the geometry, the inflow, the polars, the density, the viscosity, the core radius and the artificial viscosity factor, and through the helpers of `AirfoilAero`. They are computed in the library, in the directions of the dual numbers, and agree with central differences to 1e-7. `chord_residual` takes dual numbers too, which it did not.

## New options

`solver_type=ANDERSON`, `leg_direction` and `bridle_lines` of [`BodyAerodynamics`](@ref), and the options in [Terms that are off by default](@ref).
