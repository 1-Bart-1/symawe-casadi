# Changelog

## Unreleased

### Added

- Component equations of a kite system — segment, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body, inflated Timoshenko tube and the Breukels tube law — as plain functions of CasADi symbols.
- `Model`: those functions mapped over a system's components into one sparse right-hand side and its Jacobian; `Simulator` integrates it with CVODES, `find_trim` solves it for the quasi-steady state.
- `io.read_structure`, `io.write_structure`: the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, rigid bodies, tubes and the points riding them included; `io.without_wing` gives the system such a document holds when written without its wing; `io.read_run` adds a SymbolicAWEModels.jl run's wind and aerodynamic mesh.
- `refine.split_lines`: every line split into a chain of equal segments; `refine.split_tubes`: every tube split into equal Timoshenko elements.
