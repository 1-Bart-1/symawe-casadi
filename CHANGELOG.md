# Changelog

## Unreleased

### Added

- A C++ library with a C interface, `include/symawe_casadi.h`, and a Python (`symawe_casadi`) and a Julia (`SymAWECasADi`) package on it. The component equations are written in CasADi and compiled with their Jacobians when the library is built; opening a structure document then needs neither CasADi nor a compiler.
- `read_system`, `System`: the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, rigid bodies, tubes and the points riding them included, with a run's wind, brakes and aerodynamic mesh; `split_lines` and `split_tubes` refine it, `remove_wing` and `write` give it back as a document.
- `Model`: segment, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body and inflated Timoshenko tube as one model x' = f(x, p). `evaluate` gives any of its quantities by name, `fly` steps it with the Rosenbrock method Rodas5P on its sparse Jacobian, `find_trim` solves for the state at rest, and `copy` gives every thread its own.
- `Model.linearize`: the sparse derivatives of the state's rate to the state and to the parameters, the response of the wing's circulation included.
- `VortexSettings`: with it a `Model` solves the wing's circulation itself, by the Vortex-Step-Method, wherever it is evaluated and at the start of every step.
- `Wing`: the Vortex-Step-Method on a wing alone: circulation, its derivative and the coefficients, in the formulation of VortexStepMethod.jl and the Python VSM 2.3.0.
- `plot_kite`, `plot_flight`, `plot_circulation`: Makie figures of a kite, a flight and a wing's circulation in Julia, in a package extension that `using MakieControlPlots` loads.
- `segment_points`, `segment_winches`, `tube_bodies`: which points a segment of a model joins, which winch reels it and which bodies a tube joins, in C, Python and Julia.
- `symawe_add_kernels`: a CMake function that compiles kernels written outside the library, for systems that are not kites; `scripts/kernel_mwe` does so for a chain of point masses.
- `scripts/profile_v3.py`, `reference/julia/profile_v3.jl`, `scripts/plot_profile.py`: where the CPU time of a V3 step goes on each side.

### Changed

- A document that names a body, point, segment or material it does not define is refused, as is a winch of another model than `TorqueWinch` or one that names several tethers.

### Fixed

- A winch reels the tether its document names, with the friction its `dynamics` give; both were guessed before.
- A pulley's segment that is also a one-segment tether follows the pulley, as in SymbolicAWEModels.jl. It was held at the tether's length, which changes the V3 beam kite's motion.
