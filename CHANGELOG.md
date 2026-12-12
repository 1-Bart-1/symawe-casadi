# Changelog

## Unreleased

### Added

- Component equations of a kite system — segment, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body, inflated Timoshenko tube and the Breukels tube law — as plain functions of CasADi symbols.
- `Model`: those functions mapped over a system's components into one sparse right-hand side and its Jacobian; `Simulator` integrates it with CVODES, `find_trim` solves it for the quasi-steady state.
- `io.read_structure`, `io.write_structure`: the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, rigid bodies, tubes and the points riding them included; `io.without_wing` gives the system such a document holds when written without its wing; `io.read_run` adds a SymbolicAWEModels.jl run's wind and aerodynamic mesh.
- `refine.split_lines`: every line split into a chain of equal segments; `refine.split_tubes`: every tube split into equal Timoshenko elements.
- `vsm.Wing`: a Vortex-Step-Method in CasADi, giving the circulation and the forces of VortexStepMethod.jl's formulation (as in the Python VSM 2.3.0) from the section edges and inflow, solved with the same relaxed fixed-point loop; `vsm.Circulation` gives the converged circulation as a CasADi function whose derivative follows from the implicit function theorem; `vsm.Refresh` re-solves it between time steps.
- `find_trim(..., wing=...)`: the trim with the circulation re-converged in every Newton iterate.
- `Model` takes the wing's chord weights as a parameter beside the induced velocity, and gives the sections' edges and inflow among its outputs.
- `scripts/profile_v3.py`, `scripts/plot_profile.py`: where the CPU time of a V3 step goes, split into Python, VSM, linear solve, Jacobian, right-hand side and the rest.

### Changed

- `Simulator` continues one integration from step to step: `start(x)`, then `step(p)` per step, where `step(x, p)` restarted CVODES at every call. Time stepping runs on SUNDIALS' CVODE through scikit-sundae, with SuperLU_MT. A V3 step with the VSM takes 86 ms of CPU against 320 ms.
- `Model.jacobian` goes through the wing's polar coefficients by the chain rule: the same matrix to 3e-15 relative, in 8 ms against 21 ms on the V3 kite.
