```@meta
CurrentModule = VortexStepMethod
```

# Tips and tricks

## Loads per section

The solver sums the loads of the panels back to the sections the wing was given with: `sol.moment_unrefined_dist`, `sol.cl_unrefined_dist` and the other `_unrefined_dist` fields of [`VSMSolution`](@ref). A structure of a few ribs can so be coupled to a mesh of many panels.

## Keeping a result

[`solve!`](@ref) overwrites the solution of its solver on every call. Solve with a second [`Solver`](@ref) to keep a result past the next solve.

## Deforming a wing

[`unrefined_deform!`](@ref) twists the sections and deflects their trailing edges. `reinit!(body_aero; init_aero=false)` applies that to the panels without touching their polars, which is fast enough for every step of a simulation.

## A solve that does not converge

- Past stall, several circulations can solve the equations. `is_with_artificial_viscosity=true` smooths them along the span.
- `relaxation_factor=nothing` takes 0.8 times the largest factor that converges in attached flow, usually more than the default 0.03.
- `solver_type=NONLIN` needs far fewer iterations and falls back to `LOOP` where it fails.
- `solve!(solver, body_aero; throw_on_fail=true)` throws a [`SolveFailure`](@ref) instead of returning a solution that did not converge.

## Cached polars

The examples `ram_air_kite.jl` and `V3_neuralfoil.jl` keep the polars they generate. `cleanup.jl` deletes them, which a change of the settings they were generated with needs.

## Building these pages

```bash
julia --project=vsm/docs -e 'using Pkg; Pkg.instantiate()'
julia --project=vsm/docs vsm/docs/make.jl
```
