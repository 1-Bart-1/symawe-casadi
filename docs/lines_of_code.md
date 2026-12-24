# Lines of code

`python scripts/count_lines.py <SymbolicAWEModels.jl> <VortexStepMethod.jl> <Vortex-Step-Method>` counts lines that are not blank, not comments and not docstrings, in checkouts of the packages with the same features. Tests, examples and scripts are left out on all sides.

| Kite library | lines |
|---|---:|
| component equations | 1,387 |
| the rest of the C++ library | 5,708 |
| Python package | 305 |
| Julia package | 337 |
| **total** | **7,737** |
| SymbolicAWEModels.jl 0.20.0 | 15,069 |

SymbolicAWEModels.jl takes its sparse solver and integrator from other packages, which here are part of the library. It also generates models with ModelingToolkit, which has no counterpart here.

| Solver package | lines |
|---|---:|
| running and differentiating kernels | 1,309 |
| Vortex-Step-Method | 2,079 |
| airfoils, NeuralFoil, section pressures | 2,003 |
| Python package | 5,239 |
| Julia package | 6,802 |
| **total** | **17,432** |
| VortexStepMethod.jl 6.3.1 | 7,923 |
| Vortex-Step-Method 2.3.0 | 7,978 |

The solver package is no smaller than the two it replaces. Their physics is now written once, but the names and calls of both are kept, with their file readers, tables and plots, and NeuralFoil and the running of kernels came from other packages before.
