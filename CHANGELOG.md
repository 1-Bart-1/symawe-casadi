# Changelog

## Unreleased

### Added

- Component equations of a kite system — segment, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body, inflated Timoshenko tube and the Breukels tube law — as plain functions of CasADi symbols.
- `Model`: those functions mapped over a system's components into one sparse right-hand side; `Simulator` integrates it, `find_trim` solves it for the quasi-steady state.
- `io.read_structure`, `io.write_structure`: the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, rigid bodies, tubes and the points riding them included; `io.without_wing` gives the system such a document holds when written without its wing; `io.read_run` adds a SymbolicAWEModels.jl run's wind and aerodynamic mesh.
- `refine.split_lines`: every line split into a chain of equal segments; `refine.split_tubes`: every tube split into equal Timoshenko elements.
- `vsm.Wing`: a Vortex-Step-Method in CasADi, giving the circulation and the forces of VortexStepMethod.jl's formulation (as in the Python VSM 2.3.0) from the section edges and inflow, solved with the same relaxed fixed-point loop; `vsm.Circulation` gives the converged circulation as a CasADi function whose derivative follows from the implicit function theorem; `vsm.Refresh` re-solves it between time steps.
- `find_trim(..., wing=...)`: the trim with the circulation re-converged in every Newton iterate.
- `Model` takes the wing's chord weights as a parameter beside the induced velocity, and gives the sections' edges and inflow among its outputs.
- `scripts/profile_v3.py`, `reference/julia/profile_v3.jl`, `scripts/plot_profile.py`: where the CPU time of a V3 step goes on each side, split into Python, VSM, linear solve, Jacobian, right-hand side and the rest.
- `python -m symawe_casadi.codegen`: compiles every component's equations and their Jacobian to C, once per machine. It needs a C compiler; a first simulation runs it otherwise.

### Changed

- `Simulator` runs a compiled driver: the components' compiled kernels, a sparse Jacobian assembled from theirs, a block LU planned once, and the Rosenbrock method Rodas5P. `start(x)` begins a flight, `step(p)` continues it, and `step(p, refresh)` and `fly(x, parameters, refresh)` re-solve the wing's circulation before every step inside the driver. scikit-sundae is no longer a dependency.
- `Model` is a network of kernels. `model.rhs` and `model.outputs` are CasADi functions made from it on first use; `model.n_states` and `model.n_parameters` replace the symbols `model.x` and `model.p`, and `model.jacobian` is gone: `compiled.linearize` gives the Jacobian.
- `Simulator` and `compiled.compile_model` take a network rather than a model, `Simulator(model.network, dt)`, and step any network that opens with its state's, parameters' and rates' fields `x.*`, `p.*` and `d.*`, refusing one laid out otherwise. A kernel registered outside the package is compiled into the library when a simulation first needs it; a second kernel of the same name is refused.
- `vsm.Wing.solve` and `vsm.Refresh` run in the compiled driver; `compiled.refresh` gives the parameters with the circulation re-solved at one state.

### Fixed

- A pulley's segment that is also a one-segment tether follows the pulley, as in SymbolicAWEModels.jl. It was held at the tether's length, which changes the V3 beam kite's motion.
