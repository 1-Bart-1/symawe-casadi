# symawe-casadi

Kite system models from one compiled library, for C++, C, Python and Julia: read a structure document, fly it in time, linearize it, or solve for its state at rest.

It reads the awesIO structure document KiteGeometry.jl writes and SymbolicAWEModels.jl reads, so both sides fly the identical kite. The wing's aerodynamics come from the Vortex-Step-Method, whose circulation is re-solved as the wing moves. A winch, a line, a tube or a rigid wing follows the law its row names, the library's or one of your own that is compiled apart. That solver is a package of its own in [`vsm/`](vsm/README.md), `VSM` in Python and `VortexStepMethod` in Julia, which needs nothing of the kite library.

## Install

Installing the Python package from source builds the library, which takes one to three minutes and needs a C++20 compiler; it is tested with GCC 12 to 14 on x86_64 Linux. Red Hat's GCC 14.2.1 crashes on it; take their GCC 13 there. On macOS and Windows the source build needs GCC too, so take a release there, which compiles nothing. CMake downloads everything else on x86_64 and aarch64 Linux, on macOS and on x86_64 Windows; on another system, install CasADi's C++ library first. CasADi is only used during this build.

```bash
pip install git+https://github.com/1-Bart-1/symawe-casadi
```

```julia
using Pkg; Pkg.add(url="https://github.com/1-Bart-1/symawe-casadi")
```

A release carries the library already compiled by [BinaryBuilder.jl](https://binarybuilder.org), one file per platform (x86_64 and aarch64 Linux with glibc 2.17 or newer, x86_64 and Apple silicon macOS, x86_64 Windows; the x86_64 ones need a processor of the level x86-64-v3, that is Haswell or newer, and stop with an illegal instruction on an older one), and both packages of that release run that same file: the Python wheels contain it, and the Julia package loads it through its binary package `symawe_casadi_jll`. Then nothing is compiled on installing. The solver package has no release of its own from here yet; install it from source.

The Python packages installed from source compile the library for the processor they are installed on; for one that runs elsewhere, set the environment variable `VSM_ARCH` to what GCC's `-march` should be, such as `x86-64-v3`. The Julia packages never compile: they take the library from their binary package, which for a checkout `./bin/build_libraries` builds from the checkout's sources into `jll/` and `vsm/jll/`, where `Project.toml` looks for it. That needs Julia 1.12 for BinaryBuilder, and Linux with user namespaces, or Docker; the first run downloads about 8 GB of compilers. A build for macOS takes Apple's SDK, which BinaryBuilder asks you to accept the licence of; the workflow accepts it with `BINARYBUILDER_AUTOMATIC_APPLE`. Until the binary packages are registered, `Pkg.add` above needs them added first, from such a build. A library compiled otherwise, such as CMake's `build/libsymawe_casadi.so`, is loaded in place of the binary package's where `LocalPreferences.toml` beside the active `Project.toml` names it:

```toml
[symawe_casadi_jll]
libsymawe_casadi_path = "/path/to/build/libsymawe_casadi.so"

[vortex_step_method_jll]
libvortex_step_method_path = "/path/to/build/vsm/libvortex_step_method.so"
```

For the exact versions this repository is tested with, install from a checkout: `uv sync --locked --all-packages` takes those of `uv.lock`, `./bin/install` (and `vsm/bin/install`) those of `Manifest-v<version>.toml.default`. What the library is built from is pinned by checksum in `cmake/dependencies.cmake`, `vsm/cmake/dependencies.cmake` and, for LeadingFoil, `vsm/CMakeLists.txt`.

### Trying a change on one platform

`./bin/try <platform> '<command>'` runs one command on one of GitHub's computers, on the files of the last commit of the checkout, and prints what the command printed; the pull request and its checks are left alone. It is for a change that only macOS or Windows can test, where waiting for every check of a pull request takes far longer:

```bash
./bin/try x86_64-w64-mingw32 'uv sync --locked --all-packages --extra test --no-editable && uv run --no-sync pytest -c pyproject.toml tests/test_own_laws.py'
./bin/try aarch64-apple-darwin 'cp Manifest-v1.13.toml.default Manifest-v1.13.toml && julia --project=. -e "using Pkg; Pkg.instantiate(); Pkg.test()"'
```

The platforms are those of the libraries. The computer is set up as for the tests of a pull request, by `.github/actions/prepare`: uv, the compiler that laws of one's own are built with, Julia 1.13 where the command names `julia`, and the compiled libraries. These are not built again: they are taken from the last run of the workflow `CI` that built them from the same sources, so a change to what `deps/sources.txt` and `vsm/deps/sources.txt` list, to the recipes or to a `Project.toml`, is first pushed to a pull request, whose libraries are there some ten minutes later. The command runs through the workflow `.github/workflows/try.yml`, which a push to a branch `try/<platform>` starts, so whoever may push to the repository may run it, and its log is public where the repository is.

### Releasing

The recipes `deps/build_tarballs.jl` and `vsm/deps/build_tarballs.jl` build the two libraries in BinaryBuilder's sandbox with GCC 13 for every platform, from the files of the checkout, each with the compiler's own libraries inside and only its own functions exported; CasADi runs on the build machine to write the kernels' C code, which is then compiled for each platform. `vsm/deps/Manifest.toml` pins BinaryBuilder, which runs on Julia 1.12. `./bin/build_libraries` runs both recipes; the same sources give the same bytes.

A release of the kite library follows from merging a new version: a pull request that sets it in `Project.toml`, there also as the bound of `symawe_casadi_jll`, in `pyproject.toml`, in `uv.lock` (`uv lock`) and in the two `Manifest-v<version>.toml.default`, and puts the top section of `CHANGELOG.md` under a header that names it, such as `## SymAWECasADi v0.1.0 2027-01-02`. `./bin/release` then takes the first of these steps that is not done and stops:

1. Once CI passed on that commit of `main`, it makes the release `v<version>` on GitHub, with its tag and the section of `CHANGELOG.md`. Changes merged before that under a new top section, such as `## Unreleased`, are left for the next release.
2. On the tag, `.github/workflows/CI.yml` wraps the libraries it tested into the wheels without compiling again and attaches archives, wheels and their checksums to the release. Then `./bin/build_libraries --publish <owner>` pushes the binary package to `<owner>/symawe_casadi_jll.jl`, which it makes where it is not there, and uploads the archives to a release there.
3. It asks JuliaRegistrator to register `symawe_casadi_jll` in the General registry.
4. Once the registry has merged that, it asks the same for `SymAWECasADi`, from the tagged commit.

`.github/workflows/release.yml` runs it after every run of CI on `main` or a tag and once a day, so nobody has to wait for the registry. `./bin/release --dry-run` shows at any time which steps are done, what comes next and what is missing, and changes nothing; `./bin/release` by hand takes the next step too, after asking.

It needs, once:

- The secret `JLL_TOKEN` of this repository: a classic token, with the scopes `repo` and `workflow`, of somebody who may push here and create repositories for the owner. Both workflows use it, since GitHub starts no CI for a tag made with a workflow's own token, and JuliaRegistrator answers only to those who may push.
- The [JuliaRegistrator app](https://github.com/JuliaRegistries/Registrator.jl#install-registrator) on this repository and, once step 2 has made it, on that of `symawe_casadi_jll`.
- A maintainer of the General registry to merge the two registrations by hand: its [automatic merging](https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/) takes no binary package built outside Yggdrasil, and no package whose repository is not named after it, here `SymAWECasADi.jl`.

The solver package is not part of these releases, and the wheels are not uploaded to PyPI: install them from the release on GitHub.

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

```cpp
#include "symawe_casadi.hpp"
namespace sc = symawe_casadi;

sc::System system = sc::System::read_files("kite.yml", "settings.yml", "conditions.json");
sc::Model model(system, {symawe_default_vortex_settings()});
model.start();
sc::Table states = model.fly(20, 0.05);                 // 20 steps of 0.05 s, a column each
model.evaluate();                                       // where the flight is
sc::Table tension = model.field("tension");
auto [a, b] = model.linearize();                        // sparse d(x')/dx and d(x')/dp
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

Each kind of component is one short function of CasADi symbols in `kernels/components.hpp`, and CasADi derives its small Jacobian. Both are compiled once, eight instances at a time, and serve every kite. `cpp/wiring.cpp` lays a kite out as index arrays over these kernels, with no compilation. From that one description follow the order to evaluate them in, the products that assemble the sparse Jacobian, and a block LU planned once on its pattern. Flights are stepped by backward differentiation formulas (BDF) of order one to five, which find the Jacobian anew only every so many steps, or by Rodas5P, a stiffly accurate Rosenbrock method of order five, where `solver` says so.

## Laws of your own

A winch, a line, a tube and the air on a rigid wing follow the law that the structure document names, and that law may be yours: a kernel written in CasADi in a folder of your own, compiled with `add_compiled_kernels` into a library of your own and loaded beside this one, which is neither rebuilt nor changed. `examples/own_laws` holds winch laws, one with a state of its own, line laws, a tube law, an aero law of a rigid wing and one of a wing's panels to start from, and `docs/interface.md` says what each kind is given and returns.

```bash
cmake -S examples/own_laws -B build/own_laws \
    -Dsymawe_casadi_DIR=$(python -c "import symawe_casadi; print(symawe_casadi.cmake_dir())")
cmake --build build/own_laws
```

The library is `libown_laws.so` on Linux, `libown_laws.dylib` on macOS and `libown_laws.dll` on Windows. On Windows build it with the GCC of MSYS2's MINGW64 environment (`CC`, `CXX` and `-G "MinGW Makefiles"`): CasADi's package there is built against the C runtime that this GCC uses, and does not run with one built against the newer runtime. Have that compiler's folder first on the path of the build, as a MINGW64 shell has it, and build with a CMake of the system: the CMake of Julia's `CMake_jll` runs with Julia's libraries first on the path, where the compiler does not find its own, and does not start with the compiler's first.

```python
from symawe_casadi import load_laws

load_laws("build/own_laws/libown_laws.so")
# winches: dynamics: {model: GeneratorWinch, generator_gain: 0.5}
```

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
cmake -S tests/interface -B build/interface -DCMAKE_PREFIX_PATH=<unpacked library archive>  # the same on a compiled library
julia -e 'using Pkg; Pkg.develop(path="."); Pkg.test("SymAWECasADi")'
```

## Reproduce the comparison

```bash
pip install ".[test,figures]"
sh scripts/reproduce.sh         # prints one column of the timing table, draws the figures into results/
```

The Julia flight, structure documents and kernel-backend tables come from the scripts in `reference/julia`, below; `tests/data/v3` holds what they wrote for the V3 kite. The scaling figure draws the Julia tables beside this library's where they are in `results/scaling`.

## Examples

`examples/` holds the examples of SymbolicAWEModels.jl redone with this library, in Julia and the main ones in Python, and `examples/own_laws`; `examples/README.md` lists them.

## Studies

- `scripts/scaling.py` and `reference/julia/scaling.jl`: build time and time per step against model size, here and on SymbolicAWEModels.jl's kernel backend, on the same documents. `scripts/plot_scaling.py` draws the figure.
- `reference/julia/fly_v3.jl` and `scripts/fly_v3.py`: the V3 kite flown on both sides on the same manoeuvre. `reference/julia/beam_structure.jl` writes the placed V3 beam kite.
- `reference/julia/agreement`: SymbolicAWEModels.jl, at the commit its `Project.toml` pins, on this repository's `vsm/`, so that both sides fly on the same aerodynamics; what it records into `tests/data/agreement` is what `tests/test_agreement.py` holds this library to. `record_v3.jl <data folder of V3Kite.jl>` flies the V3 kite of `tests/data/v3` again, `record_modes.jl [out_dir] [case ...]` a kite of two plates in its aerodynamic modes, winches, tubes and the finder at rest. `record_predecessor.jl <data folder of V3Kite.jl> [out_dir]`, run with SymbolicAWEModels.jl at the head of its pull request 510, prints the tether forces its finder converges to on the V3 kite at rest, which `tests/test_crosswind.py` holds, and records a state past stall and its kite of two plates at rest and flying. It loads the library as the Julia packages do; one built by CMake needs the `LocalPreferences.toml` above beside its `Project.toml`.
- `scripts/profile_v3.py` and `reference/julia/profile_v3.jl`: the CPU time of a V3 step split by what it is spent on, on both sides. `scripts/plot_profile.py` draws them. `scripts/timing_table.py` prints both sides' times as one table.
- `scripts/trim_v3_wing.py`: the V3 wing trimmed with the VSM inside the Newton solve, against a trim on frozen aerodynamics.
- `scripts/count_lines.py`: lines of code here and in the packages with the same features.
- `docs/features.md`: every feature of SymbolicAWEModels.jl, VortexStepMethod.jl and the Python VSM, what answers it here and the test that shows it, and what is still missing or weaker.
- `docs/awetrim_shared_core.md`: what a core shared with AWETrim would look like.

## Licence

LGPL-3.0-only (`LICENSE`), as SymbolicAWEModels.jl. `REUSE.toml` names the files under another licence.
