# Vortex-Step-Method

Aerodynamics of wings and kites from the polars of their sections: one compiled solver, with a C++ package `vortex_step_method`, a Python package `VSM` and a Julia package `VortexStepMethod`.

The Python package takes the place of [awegroup/Vortex-Step-Method](https://github.com/awegroup/Vortex-Step-Method) and the Julia package that of [OpenSourceAWE/VortexStepMethod.jl](https://github.com/OpenSourceAWE/VortexStepMethod.jl). Both keep their predecessor's modules, names and defaults, so existing scripts run unchanged apart from the numbers under [What differs](#what-differs). The method is described by [Cayon, Gaunaa and Schmehl (2023)](https://doi.org/10.3390/en16073061).

## Install

Installing the Python package from source builds the library, which needs a C++20 compiler and takes a few minutes. The Julia package takes the library from its binary package.

```bash
pip install "VSM @ git+https://github.com/1-Bart-1/symawe-casadi#subdirectory=vsm"
```

```julia
using Pkg; Pkg.add(url="https://github.com/1-Bart-1/symawe-casadi", subdir="vsm")
```

The solver has no release of its own from this repository yet. Every run of CI compiles its library for x86_64 (x86-64-v3) and aarch64 Linux, x86_64 and Apple silicon macOS and x86_64 Windows, as the binary package `vortex_step_method_jll` that the Julia package loads; the README of the repository says how a checkout or another processor gets its library. The Python package installed from source compiles the library for the processor it is installed on. For another one, set the environment variable `VSM_ARCH` to what GCC's `-march` should be, such as `x86-64-v3`.

## Use

```python
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver

body = BodyAerodynamics.instantiate(n_panels=36, file_path="aero_geometry.yaml")
body.va_initialize(Umag=10.0, angle_of_attack=8.0)
results = Solver().solve(body)
print(results["cl"], results["cd"])
```

```cpp
#include "vortex_step_method.hpp"
namespace vsm = vortex_step_method;

vsm::Polar polar = vsm::Polar::read("polar.csv");
vsm::Wing wing({{{0, 5, 0}, {1, 5, 0}, polar}, {{0, -5, 0}, {1, -5, 0}, polar}});
vsm::Solution found = vsm::solve(vsm::Body({wing}), {.speed = 10, .alpha = 0.14});
```

The C++ package is a header over the C functions. The library archive that `bin/build_libraries` of the repository builds holds both with the CMake package `vortex_step_method`: `find_package(vortex_step_method)` gives the target `vortex_step_method::vortex_step_method` where `CMAKE_PREFIX_PATH` names the folder the archive is unpacked in. `solve`, `stability` and `trims` are its functions, `Wing`, `Body`, `Settings` and `Flight` what they take.

`examples/` holds the examples of the three packages.

## What it is made of

```mermaid
flowchart LR
    subgraph library ["compiled library"]
        kernels["filament velocities, in CasADi: kernels/"] --> solver["panels, circulation, loads: cpp/"]
        polars["polars, NeuralFoil, airfoil shapes: cpp/"] --> solver
    end
    solver --> python["Python: python/VSM"]
    solver --> julia["Julia: src/"]
    solver --> c["C and C++: include/"]
```

`include/vortex_step_method.h` and `include/vsm_airfoil.h` describe the C functions. They keep no state between calls, but for what curved bound vortices induce on each other, which is kept until the panels change. Those of the solver return derivatives with their results, in the directions the caller gives, and second derivatives where a second set of directions is given.

## What differs

### From the Python package 2.3.0

Numbers that change:

- `lift`, `drag` and `side` are the components of the total force. They were sums of components each panel took along its own inflow, which is not the same where the inflow varies along the span or the wing rotates: 4e-5 of the force in the V3 kite's yaw test.
- `va_initialize` with both an angle of attack and a sideslip gives a wind of the speed asked for. It was faster: by 0.01 % at 5° and 10°, by 0.2 % at 15° and 15°.
- `compute_panel_center_of_pressures` honours a `reference_point` other than the origin.
- `gamma_initial_distribution_type="previous"` starts from the last circulation.
- The stalled part of a polar is found from all its peaks, and polars on different angles are blended on all the angles of both.
- `gamma_loop_type="non_linear"` is Newton's method, no longer Broyden's.
- `center_of_pressure` is an array of NaN where the force acts beside the wing. It was `None`.
- NeuralFoil's coefficients agree with the package `neuralfoil` 0.3.3 to 2e-5.
- Airfoils of type `masure_regression` have the polars of [LeadingFoil.jl](https://github.com/OpenSourceAWE/LeadingFoil.jl), a network trained on the flows that Masure's regression was fitted to, at any Reynolds number from 1e6 to 2e7. They need no models in `ml_models_dir` and no scikit-learn. On shapes held out of the training its lift is off by 0.010 on average and that of the regression by 0.029, by LeadingFoil.jl's own comparison. An airfoil unlike those of the training gives a warning.

New: `Wing.twist`, `Wing.billowing_percentage`, a pitch rate along the span, and all outputs for bodies of several wings. The inflow is kept when a body is turned or its points are moved.

Kept: the public names of every module with their parameters and defaults, which `tests/test_public_names.py` holds to the source of 2.3.0, but for `intersect_line_with_plane`, `point_in_quad` and `point_in_triangle` of `VSM.core.utils`, steps of the centre of pressure that the library takes. Gone are also the steps of differences of the stability functions (`derivative_step`, `step_sizes` and the like), whose derivatives are exact. `assemble_curved_bound_correction_AIC` of `VSM.core.utils` refuses strip weights that do not add up to 1.

Gone: the dependencies on `numba`, `screeninfo` and `neuralfoil`, and the examples that do not run with 2.3.0 itself: `aoa_correction_test`, `attitude_and_yaw_rate_optimize`, `cmz_sensitivity_default`, `fit_polynomials_polars`, `sensitivity` and `testing_center_of_pressure_calculation` of the V3 kite and `aoa_correction_V3_and_Belloc`, which call an older interface or read files that the package does not hold. So is `tutorial_no_dependency_on_src_code` of the regression for airfoils with an inflated leading edge, which read the scikit-learn models.

### From the Julia package 6.3.1

With default options the forces are now those of the Python package with both of its corrections off. They change by up to 1 % on straight wings and by 0.6 to 2.8 % on swept wings and the V3 kite, because vortex cores and wakes grow as in the Python package and the angle of attack is taken square to the bound vortex. [Switching from 6.3.1](docs/src/switching.md) has the table and the changes in behaviour.

A `solve!` takes less time than in 6.3.1: 0.3 to 0.6 of it from a cold start and 0.4 to 0.85 with `use_gamma_prev` (20 to 100 panels, default loop), and allocates nothing; `examples/bench_solve.jl` repeats the measurement. The Python package solves the V3 kite of `examples/python/TUDELFT_V3_KITE/benchmark_runtime.py` in 12 ms where 2.3.0 takes 94 ms.

The coefficients of a turning body in a uniform wind are over that wind, and `lift`, `drag` and `side` are the components of the whole force in it, both as in the Python package. 6.3.1 took the mean speed of the panels, their turning included, and added up what each panel's force has in its own inflow.

The two corrections are off in Julia and on in Python, as they were: `correct_aoa` and `is_with_attached_trailed_force` switch them.

## Develop

```bash
cmake -S vsm -B build/vsm -G Ninja -DVSM_TESTS=ON && cmake --build build/vsm && ctest --test-dir build/vsm
cmake -S vsm/tests/interface -B build/interface -DCMAKE_PREFIX_PATH=<unpacked library archive>   # the same tests on a compiled library
VORTEX_STEP_METHOD_LIBRARY=$PWD/build/vsm/libvortex_step_method.so PYTHONPATH=vsm/python pytest -c vsm/pyproject.toml vsm/tests -n auto
```

## Licence

LGPL-3.0-only (`LICENSE`). It contains work of its two predecessors and the networks of [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil), both under the MIT licence: their notices are in `LICENSE-MIT` and `data/neuralfoil/LICENSE`. The network of LeadingFoil.jl is LGPL-3.0-only too. Who uses it is asked to cite the flows it is trained on: K. R. G. Masure's [thesis](https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9) and [Poland et al. (2026)](https://doi.org/10.5194/wes-11-4147-2026).
