# symawe-casadi

Kite system models from one compiled library, for C, Python and Julia: read a structure document, fly it in time, linearize it, or solve for its state at rest.

It reads the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, so both sides fly the identical kite. The wing's aerodynamics come from the Vortex-Step-Method, whose circulation is re-solved as the wing moves.

## Install

Installing builds the library, which takes one to three minutes and needs a C++20 compiler; it is tested with GCC 12 and 14 on x86_64 Linux, the only system it is known to run on. CMake downloads everything else on x86_64 and aarch64 Linux; on another processor, install CasADi's C++ library first. CasADi is only used during this build.

```bash
pip install git+https://github.com/1-Bart-1/symawe-casadi
```

```julia
using Pkg; Pkg.add(url="https://github.com/1-Bart-1/symawe-casadi")
```

The library is built for the processor it is built on. For one that runs elsewhere, set `SYMAWE_ARCH` to what GCC's `-march` should be, such as `x86-64-v3`: `pip install . -C cmake.define.SYMAWE_ARCH=x86-64-v3` for Python, `ENV["SYMAWE_ARCH"] = "x86-64-v3"; Pkg.build("SymAWECasADi")` for Julia.

## Use

```python
from symawe_casadi import Model, VortexSettings, read_system

system = read_system("kite.yml", "settings.yml", "conditions.json")
model = Model(system, VortexSettings())     # without settings, the wake is a parameter
x, p = model.state(), model.parameters(torque=-50.0)

model.start(x)
states = model.fly([p] * 20, 0.05)          # 20 steps of 0.05 s
out = model.evaluate(states[-1], p, "pos", "tension")   # one row per point, per segment

a, b = model.linearize(states[-1], p)       # sparse d(x')/dx and d(x')/dp
```

```julia
using SymAWECasADi

system = read_system("kite.yml", "settings.yml"; conditions="conditions.json")
model = Model(system; vortex=VortexSettings())
x, p = state(model), parameters(model; torque=-50.0)

start!(model, x)
states = fly!(model, repeat(p, 1, 20), 0.05)            # 20 steps of 0.05 s
out = evaluate(model, states[:, end], p, "pos", "tension")   # one column per point

a, b = linearize(model, states[:, end], p)              # sparse d(x')/dx and d(x')/dp
```

`find_trim` solves for the state at rest of a system that has one near the state given, such as a wing on a bridle held in the wind (`scripts/trim_v3_wing.py`). `docs/interface.md` lists what the three interfaces offer and the names of the model's quantities.

### Plots in Julia

With MakieControlPlots.jl, which needs Julia 1.12, loaded beside the package, three functions each return a Makie figure:

```julia
using MakieControlPlots                                 # brings in the plots

p = parameters(model); inputs = repeat(p, 1, 20)
plot_kite(model, x, p)                                  # lines by tension, tubes, wing panels
plot_flight(model, inputs, fly!(model, inputs, 0.05), 0.05)     # path, height, tether force, angle of attack
plot_circulation(wing, le, te)                          # of a `Wing` solved between these edges

MakieControlPlots.Makie.save("kite.png", plot_kite(model, x, p; whole=true))    # the tether included
```

## How it works

```mermaid
flowchart LR
    subgraph build ["when the library is built"]
        equations["component equations in CasADi: kernels/"] --> generated["C code of each, with its Jacobian"]
    end
    subgraph run ["when it runs"]
        document["structure document"] --> network["network: which numbers each component reads and adds to"]
        network --> rate["rate x' = f(x, p)"]
        network --> jacobian["sparse Jacobian"]
        rate --> uses["flight, trim, linearization"]
        jacobian --> uses
    end
    generated --> rate
    generated --> jacobian
```

Each kind of component is one short function of CasADi symbols in `kernels/components.hpp`, and CasADi derives its small Jacobian. Both are compiled once, eight instances at a time, and serve every kite. `cpp/wiring.cpp` lays a kite out as index arrays over these kernels, with no compilation. From that one description follow the order to evaluate them in, the products that assemble the sparse Jacobian, and a block LU planned once on its pattern. Flights are stepped by Rodas5P, a stiffly accurate Rosenbrock method of order five.

## A system of your own

A system that is not a kite runs on the same machinery. Write its kernel in CasADi, compile it with the CMake function `symawe_add_kernels`, and wire it into a `Network` that opens with the state `x.*`, the parameters `p.*` and the state's rates `d.*`. `scripts/kernel_mwe` does this in C++ for a chain of point masses, and `scripts/kernel_mwe/chain.jl` flies the same chain with the same Rodas5P in plain Julia:

```bash
cmake -S . -B build -DSYMAWE_TESTS=ON && cmake --build build
build/scripts/kernel_mwe/chain 200    # the number of masses, 20 by default
julia --project=scripts/kernel_mwe scripts/kernel_mwe/chain.jl 200
```

## Test

```bash
pip install ".[test]" && pytest       # includes the V3 flight held to the Julia run
cmake -S . -B build -DSYMAWE_TESTS=ON && cmake --build build && ctest --test-dir build
julia -e 'using Pkg; Pkg.develop(path="."); Pkg.test("SymAWECasADi")'
julia --project=test/plots -e 'using Pkg; Pkg.instantiate(); include("test/plots/runtests.jl")'     # the plots
```

## Reproduce the comparison

```bash
pip install ".[test,figures]"
sh scripts/reproduce.sh         # prints one column of the timing table, draws the figures into results/
```

The Julia flight, structure documents and kernel-backend tables come from the scripts in `reference/julia`, below; `tests/data/v3` holds what they wrote for the V3 kite. The scaling figure draws the Julia tables beside this library's where they are in `results/scaling`.

## Studies

- `scripts/scaling.py` and `reference/julia/scaling.jl`: build time and time per step against model size, here and on SymbolicAWEModels.jl's kernel backend, on the same documents. `scripts/plot_scaling.py` draws the figure.
- `reference/julia/fly_v3.jl` and `scripts/fly_v3.py`: the V3 kite flown on both sides on the same manoeuvre. `reference/julia/beam_structure.jl` writes the placed V3 beam kite.
- `scripts/profile_v3.py` and `reference/julia/profile_v3.jl`: the CPU time of a V3 step split by what it is spent on, on both sides. `scripts/plot_profile.py` draws them. `scripts/timing_table.py` prints both sides' times as one table.
- `scripts/trim_v3_wing.py`: the V3 wing trimmed with the VSM inside the Newton solve, against a trim on frozen aerodynamics.
- `reference/python/vsm_reference.py`: the Python VSM's answer on the V3 wing, held by `tests/test_wing.py`.
- `scripts/count_lines.py`: lines of code here and in SymbolicAWEModels.jl for the same features.
- `docs/awetrim_shared_core.md`: what a core shared with AWETrim would look like.
