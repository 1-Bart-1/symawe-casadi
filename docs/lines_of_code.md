# Lines of code on both sides

`python scripts/count_lines.py <SymbolicAWEModels.jl> <VortexStepMethod.jl>` counts lines that are not blank, not comments and not docstrings. The table counts the versions `reference/julia` installs. Here every file serves one feature; `scripts/count_lines.py` lists them.

| feature | here | Julia | Julia files counted |
|---|---|---|---|
| component equations | 228 | 1,710 | `generate_system/` point, segment, pulley, tether, winch, wing, body, rigid-body and Timoshenko-tube equations and helpers; `components/kernels.jl`; `winch_models/torque.jl`; `aero_modes/continuous.jl`; the tube law of `system_structure/tube_laws.jl`; the component types of `components/components.jl`; the panel law of `aero_modes/common.jl` |
| wiring the components | 1,069 | 2,768 | `generate_system/create_sys.jl`, `backends.jl`, `assembly.jl`, `state.jl` and `params.jl` of `kernel_backend/`, the rest of `components/components.jl` |
| generating their code | 211 | 643 | `kernel_backend/kernel.jl`, `kernel_backend/codegen/mtk_codegen.jl` |
| running them | 362 | 519 | `kernel_backend/runtime.jl`, `kernel_backend/backend.jl` |
| Jacobian | 361 | 386 | `kernel_backend/jacobian.jl` |
| sparse solver and integrator | 475 | 0 | none: KLU and OrdinaryDiffEq.jl |
| structure, reading and refining | 1,017 | 1,487 | `system_structure/` types, definition models, core, run values and rigid bodies |
| time stepping, linearization and trim | 252 | 674 | `simulate.jl`, `equilibrium.jl`, `linearize.jl`, the step functions of `symbolic_awe_model.jl` and `model_management.jl` |
| Vortex-Step-Method | 684 | 2,469 | VortexStepMethod.jl's `filament.jl`, `wake.jl`, `panel.jl`, `panel_aerodynamics.jl`, `body_aerodynamics.jl`, `solver.jl` |
| **total** | **4,659** | **10,656** | |

On top of these come the C interface with 341 lines, the Python package with 276, the Julia package with 302 and its plots with 136.

Each Julia file is counted against the feature it serves; where one file serves several, only the lines of the feature are counted.

## What the Julia side has that this core does not

These are left out of the count on both sides, so the ratio above overstates the saving by what they would cost here:

- Other aerodynamic modes: frozen forces (`AeroDirect`), the linearised VSM (`AeroLinearized`), flat plates (`AeroPlate`), pressure distribution onto structural points (`AeroPressure`) and polars re-generated from the deformed shape (`live_polar.jl`).
- The lumped elastic tube (`elastic_tube_eqs.jl`), the ground-station twist (`station_eqs.jl`), scalar kinematic chains (`scalar_eqs.jl`) and the length-controlled winch (`CascadedLengthWinch`).
- Its two code generators: the ModelingToolkit monolith (`flat_params.jl`, `initial_conditions.jl`, `aero_eqs.jl`, `registries.jl`) and the model cache keyed on what a compiled model depends on (`model_key.jl`, `model_management.jl` beyond stepping).
- The project-file loader (`definition_loader.jl`) and run validation (`system_structure/utilities.jl`).
- The VSM's polar generation, plotting, stability derivatives, geometry readers (YAML, OBJ, SurfPlan) and settings adapters in VortexStepMethod.jl, of which the polar table and the panel corners are taken as given here.
