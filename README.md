# symawe-casadi

Kite system models from one compiled library, for C, Python and Julia: read a structure document, fly it in time, linearize it, or solve for its state at rest.

It reads the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, so both sides fly the identical kite. The wing's aerodynamics come from the Vortex-Step-Method, whose circulation is re-solved as the wing moves. That solver is a package of its own in [`vsm/`](vsm/README.md), `VSM` in Python and `VortexStepMethod` in Julia, which needs nothing of the kite library.

## Install

Installing from source builds the library, which takes one to three minutes and needs a C++20 compiler; it is tested with GCC 12 to 14 on x86_64 Linux, the only system it is known to run on. Red Hat's GCC 14.2.1 crashes on it; take their GCC 13 there. CMake downloads everything else on x86_64 and aarch64 Linux; on another processor, install CasADi's C++ library first. CasADi is only used during this build.

```bash
pip install git+https://github.com/1-Bart-1/symawe-casadi
```

```julia
using Pkg; Pkg.add(url="https://github.com/1-Bart-1/symawe-casadi")
```

A release carries the library already compiled, one file per processor family (x86-64-v3 and ARMv8 Linux), and every package of that release runs that same file: the Python wheels contain it, and the Julia packages download it by checksum when their sources are those it was compiled from. Then nothing is compiled on installing. From a checkout that differs from a release, or on another system, the library is compiled for the processor it is compiled on; for one that runs elsewhere, set the environment variable `VSM_ARCH` to what GCC's `-march` should be, such as `x86-64-v3`.

For the exact versions this repository is tested with, install from a checkout: `uv sync --locked --all-packages` takes those of `uv.lock`, `./bin/install` (and `vsm/bin/install`) those of `Manifest-v<version>.toml.default`. What the library is built from is pinned by checksum in `cmake/dependencies.cmake` and `vsm/cmake/dependencies.cmake`.

### Releasing

`./bin/build_libraries` compiles both libraries in a container pinned by its digest, with a pinned compiler; the same sources give the same bytes on every machine. `.github/workflows/binaries.yml` runs it for a tag, wraps the two libraries into wheels without compiling again, and attaches the archives, the wheels and their checksums to the release of that tag. After that, `./bin/update_artifacts <tag>` with the archives in `dist/` writes their checksums and the hash of their sources into the `Artifacts.toml` of both Julia packages; the commit with those files is the one to register.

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

`find_equilibrium` solves for the quasi-steady state of a kite whose pose is held, at rest or flying crosswind, or for the state at rest of a system that has one, such as a wing on a bridle held in the wind (`scripts/trim_v3_wing.py`). `docs/interface.md` describes the structure and settings files, which `schema/` defines, lists what the three interfaces offer and the names of the model's quantities.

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

A system that is not a kite runs on the same machinery. Write its kernel in CasADi, compile it with the CMake function `add_compiled_kernels`, and wire it into a `Network` that opens with the state `x.*`, the parameters `p.*` and the state's rates `d.*`. `scripts/kernel_mwe` does this in C++ for a chain of point masses, and `scripts/kernel_mwe/chain.jl` flies the same chain with the same Rodas5P in plain Julia:

```bash
cmake -S . -B build -DSYMAWE_TESTS=ON && cmake --build build
build/scripts/kernel_mwe/chain 200    # the number of masses, 20 by default
julia --project=scripts/kernel_mwe scripts/kernel_mwe/chain.jl 200
```

## Test

```bash
pip install ".[test]" && pytest tests     # includes the V3 flight held to the Julia run
cmake -S . -B build -DSYMAWE_TESTS=ON && cmake --build build && ctest --test-dir build
julia -e 'using Pkg; Pkg.develop(path="."); Pkg.test("SymAWECasADi")'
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
- `scripts/count_lines.py`: lines of code here and in the packages with the same features.
- `docs/awetrim_shared_core.md`: what a core shared with AWETrim would look like.

## Licence

LGPL-3.0-only (`LICENSE`), as SymbolicAWEModels.jl. `REUSE.toml` names the files under another licence.
