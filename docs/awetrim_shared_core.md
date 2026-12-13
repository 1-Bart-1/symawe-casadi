# A shared CasADi core for AWETrim and a dynamic simulator

*Written for the AWETrim authors. It compares this package with AWETrim at awegroup/AWETrim b1b95db (2026-11-02) and proposes what the two could share.*

## What this package is

`symawe_casadi` reproduces the physics of SymbolicAWEModels.jl in Python with CasADi. It has one short function per component kind: segment tension, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body, Timoshenko tube and a point riding a body or tube. Each function is a `ca.Function` of SX symbols. The model wires their instances together with constant index arrays and sparse matrices. That one network gives:

- the right-hand side `f(x, p)` of a Cartesian lumped-mass system: positions, velocities, pulley lengths, tether lengths and the poses of rigid bodies;
- its sparse Jacobian, assembled from each function's own, which CasADi derives and a C compiler builds once for every kite; both serve the implicit time stepping;
- the quasi-steady (trim) state, from the same right-hand side with the velocities set to zero, solved with `ca.rootfinder`.

Nothing runs in Python per element or per step. The model reads the same awesIO structure document as SymbolicAWEModels.jl and AWETrim's `aerostructural/coupled/awesio_structure.py`.

## How AWETrim is built, seen from here

- **Two kite models.** The point-mass ROM (`system/`) is a course-frame quasi-steady model. The rigid-body VSM trim (`aerodynamics/vsm_quasi_steady.py`, `trim_casadi.py`) solves for the whole wing in six degrees of freedom. The ROM's coefficients are identified from the rigid-body trim.
- **MX property graphs.** Each physical quantity is an `@property` that returns an MX expression. A symbol is substituted by assigning to an attribute, and `extract_function` collects the free symbols by name.
- **No forward dynamic simulator.** `SystemModel.integrator` calls `establish_ode_function`, which uses `acceleration_total`. That is defined on `Kite`, not on `SystemModel`, so the path looks stale. The "dynamic" mode is path-following: steering is algebraic and the kite follows a prescribed spline.
- **Tethers** are lumped or Williams shooting, quasi-steady, with no node velocities beyond rigid rotation. The winch is algebraic.

## What could be shared

| layer | AWETrim today | this package | proposal |
|---|---|---|---|
| environment: wind profile laws, air density | `environment/profile_laws.py`, generic over numpy and CasADi | `components.wind_factor`, `air_density` | one module, as AWETrim has it |
| line drag, KCU drag, panel force law | `aerodynamics/panel_kernels.py`, `line_drag.py`, `kcu_drag.py` | `components.segment_drag`, `point_drag`, `panel_forces` | one set of kernels, plain functions of CasADi or numpy arguments |
| segment, pulley and winch dynamics | not present (tethers are quasi-steady) | `components.segment_tension`, `pulley_acceleration`, `winch_acceleration` | from here |
| structure reader | `awesio_structure.py`, `factory.py` | `io.read_structure` | one reader returning plain arrays |
| assembly into `f(x, p)` | `@property` graph, implicit state | `model.assemble`, explicit `x`, `p` | explicit state, mapped component functions |
| trim | IPOPT feasibility NLP; hand-written Newton for the VSM trim | `ca.rootfinder` on `f` with the velocities zeroed | both fit on top of an explicit `f` |

The core of the proposal is the **contract**: a component is a function of its own numbers. It takes the positions and velocities of its points and its parameters, and returns forces, or tensions and accelerations. It has no attributes and no global state. Such a function:

- runs over thousands of instances, compiled once, which keeps the work and the Jacobian linear in the element count;
- serves the time-domain model and the trim unchanged;
- can be called with numpy arguments for tests and plotting.

AWETrim's `panel_kernels.py` and `profile_laws.py` already have this shape. The point-mass ROM and the course-frame kinematics need not change. They can call the same kernels for aero and drag and keep their reduced states. A shared core would also give AWETrim a forward simulator of the full bridle and tether, through `f`, without new physics code.

## Choices that mattered, with numbers

- **SX, not MX, where CasADi evaluates the assembled model**, as it does for the trim. For 10k segments on the box this was measured on, the all-SX graph built in 0.4 s and its sparse Jacobian in 3.5 s. One right-hand side evaluation took 1.8 ms and one Jacobian evaluation 12 ms, all growing linearly. The same model as an MX graph with a symbolic Jacobian took 39 s to build and 2 s to evaluate.
- **Interpolated polars stay inside SX.** `ca.interpolant(..., "linear", ...)` with parametric values is one call node with derivatives, mapped over the panels.
- **Time CasADi functions through `Function.buffer()`.** Otherwise converting between Python and `DM` dominates the timing.
- **Sparse direct linear solver, chosen by structure.** CVODES with `newton_scheme: direct` on CasADi's CSparse takes 3 s per 0.05 s step of a 6,590-state split-line kite but 103 s on a 4,802-state beam kite, whose Jacobian fills in without reordering; MUMPS, also shipped in CasADi, takes 10 s and 2.4 s. Time steps now run outside CasADi, on a block LU written for these matrices, which fills in as little as SuperLU's best ordering and factors 8 to 30 times faster.

## Size

`python scripts/count_lines.py <SymbolicAWEModels.jl checkout>` counts code lines, without blanks, comments or docstrings:

| feature | this package (Python) | SymbolicAWEModels.jl |
|---|---:|---:|
| component equations | 175 | 1,710 |
| assembly | 425 | 4,316 |
| structure, reading and refining | 510 | 1,487 |
| time stepping and trim | 51 | 639 |
| **total** | **1,161** | **8,152** |

The Julia side carries more features than these rows show: several aero modes, a ModelingToolkit backend next to the kernel backend, and run-time value access. So the ratio overstates the saving for the same features. Most of the difference is in assembly, which CasADi's `map` and its automatic sparse Jacobian take over.

## Open questions for you

1. Would AWETrim take an explicit `f(x, z, p)` layer under the property graph, so that the graph's quantities become outputs of `f` rather than its definition?
2. Should the wing attitude of the point-mass ROM stay algebraic (bridle-slaved), or should a shared dynamic model carry wing points, as this package does?
3. Should the frozen-AIC VSM graph of `trim_casadi.py` move into the core, as the aero model of the time-domain simulator, with the AIC refreshed every few steps?
