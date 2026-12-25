```@meta
CurrentModule = VortexStepMethod
```

# How it works

Each panel of the wing carries a horseshoe vortex: a bound vortex on the quarter-chord line, two legs along the ribs to the trailing edge and a wake from there downstream. The circulation of a panel follows from the lift its polar gives at the angle of attack at its control point, which the vortices of all panels change. So the circulation is solved for all panels at once.

```mermaid
flowchart TD
    sections["sections and polars"] --> panels["panels, vortices and control points"]
    panels --> matrix["velocity at the control points per unit circulation: AIC"]
    matrix --> loop["angle of attack, lift, circulation"]
    loop -->|"not converged"| loop
    loop -->|"converged"| forces["forces and moments"]
```

- `aerodynamic_model_type=VSM` takes the velocity at three quarters of the chord, `LLT` (lifting line theory) at the quarter chord.
- `solver_type` chooses how the circulation is iterated: `LOOP`, `NONLIN` or `ANDERSON`, see [`SolverType`](@ref). They converge to the same solution.
- `solver_status` is `INFEASIBLE` where the equations converged to a circulation that induces more speed than the wind has, and `FAILURE` where they did not converge. See [`SolverStatus`](@ref).

## Terms that are off by default

The plain solution leaves out effects that each have an option of [`Solver`](@ref) and [`SolverSettings`](@ref):

| Option | What it adds |
|:---|:---|
| `correct_aoa` | Forces turned by the angle of attack at the aerodynamic centers instead of the control points, with what the bound vortex being curved, swept or cut by oblique ribs induces there. The drag of the TU Delft V3 kite at 10° goes down by 19 %, its lift hardly changes. |
| `is_with_attached_trailed_force` | The force on the legs between bound vortex and trailing edge. Hardly any on a straight wing below stall; 3.5 % more lift and 5 % more drag on the TU Delft V3 kite at 10° (Gaunaa, Li and Pirrung, 2026). |
| `is_with_viscous_drag_correction` | Friction of the flow along the span. |
| `flow_curvature` | The pitching moment of a section that pitches. |
| `is_with_artificial_viscosity` | Smoothing along the span past stall, where neighbouring panels otherwise settle on different circulations. |

The Python package has the first two on.

[`BodyAerodynamics`](@ref) takes `leg_direction` to lead the legs square to the bound vortex or along the wind instead of along the ribs, and `bridle_lines` whose drag counts with the loads.
