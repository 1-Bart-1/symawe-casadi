# symawe-casadi

A Python + CasADi core for kite system models: one set of equations, integrated in time for a dynamic simulation and solved for a quasi-steady (trim) state.

The wing's aerodynamics come from a Vortex-Step-Method written in CasADi in `src/symawe_casadi/vsm.py`: the influence matrices, the circulation and the forces are CasADi functions, the circulation is re-solved between time steps, and the trim solve sees how it moves with the wing's shape.

Each kind of component is one short function of CasADi symbols in `src/symawe_casadi/components.py`: segment, line and point drag, pulley, winch, wing frame, frame damping, panel aerodynamics, rigid body and inflated tube. `src/symawe_casadi/kernels.py` makes each a kernel: the function and its small Jacobian, which CasADi derives. `Model` wires the kernels' instances into one network, and that network is used twice:

- **In time.** The kernels are compiled to C once per machine, eight instances at a time, and serve every kite. `Simulator` lays a model out as index arrays, with no compilation: the order in which to run the kernels, the products that assemble the sparse Jacobian from their small ones, and a block LU planned once on its pattern. `driver.c` then evaluates, factors and steps with Rodas5P, a stiffly accurate Rosenbrock method of order five, and re-solves the wing's circulation between steps. Python makes one call per flight.
- **At rest.** The same network evaluated on CasADi symbols is `model.rhs`, which a Newton solve takes to the trim.

It reads the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, so both sides fly the identical kite.

## Install and test

```bash
pip install -e ".[test]"
python -m symawe_casadi.codegen   # compiles the kernels; the first simulation does it otherwise
pytest
```

The build step needs a C compiler (`cc`, or the one `CC` names) and nothing else; gcc on Linux is what it is tested with. It writes one library to `~/.cache/symawe_casadi`, built again only when the kernels, the driver, CasADi or the processor change.

In a clean container, from the repository root:

```bash
docker run --rm -v "$PWD":/w -w /w python:3.12 sh -c 'pip install -q -e ".[test]" && pytest'
```

## Use

```python
from symawe_casadi import Model, io
from symawe_casadi.simulate import Simulator
from symawe_casadi.trim import find_trim

system = io.read_structure("kite.yml", io.read_settings("settings.yml"))
model = Model(system)
x, p = model.initial_state(), model.initial_parameters()
simulator = Simulator(model.network, dt=0.05)
simulator.start(x)
x = simulator.step(p)                         # one step in time
x_trim = find_trim(model, x, p)               # the state at rest nearby

from symawe_casadi import vsm
refresh = vsm.Refresh(model, vsm.Settings())  # circulation re-solved at a state
x = Simulator(model.network, dt=0.05).fly(x, [p] * 20, refresh)
```

A system that is not a kite runs on the same machinery: register its kernel with `kernels.kernel`, wire it into a `Network` whose first fields are the state `x.*`, the parameters `p.*` and the state's rates `d.*`, and give that network to `Simulator`. `scripts/kernel_mwe/chain.py` does this for a chain of point masses in 64 lines, and `scripts/kernel_mwe/chain.jl` flies the same chain with the same Rodas5P in plain Julia:

```bash
python scripts/kernel_mwe/chain.py 200    # the number of masses, 20 by default
julia --project=scripts/kernel_mwe scripts/kernel_mwe/chain.jl 200
```

## Reproduce the comparison

```bash
pip install -e ".[test,figures]"
python -m symawe_casadi.codegen
pytest                          # includes the V3 flight held to the Julia run
sh scripts/reproduce.sh         # prints the Python column of the timing table, draws the figures into results/
```

The Julia flight, structure documents and kernel-backend tables come from the scripts in `reference/julia`, below; `tests/data/v3` holds what they wrote for the V3 kite. The scaling figure draws the Julia tables beside the Python ones where they are in `results/scaling`.

## Studies

- `scripts/scaling.py` and `reference/julia/scaling.jl`: build time and time per step against model size, here and on SymbolicAWEModels.jl's kernel backend, on the same documents. `scripts/plot_scaling.py` draws the figure.
- `reference/julia/fly_v3.jl` and `scripts/fly_v3.py`: the V3 kite flown on both sides on the same manoeuvre. `reference/julia/beam_structure.jl` writes the placed V3 beam kite.
- `scripts/profile_v3.py` and `reference/julia/profile_v3.jl`: the CPU time of a V3 step split by what it is spent on, on both sides. `scripts/plot_profile.py` draws them. `scripts/timing_table.py` prints both sides' times as one table.
- `scripts/trim_v3_wing.py`: the V3 wing trimmed with the CasADi VSM inside the Newton solve, against a trim on frozen aerodynamics.
- `reference/python/vsm_reference.py`: the Python VSM's answer on the V3 wing, held by `tests/test_vsm.py`.
- `scripts/count_lines.py`: lines of code here and in SymbolicAWEModels.jl for the same features.
- `docs/awetrim_shared_core.md`: what a core shared with AWETrim would look like.
