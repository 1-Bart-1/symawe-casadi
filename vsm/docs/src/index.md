```@meta
CurrentModule = VortexStepMethod
```

# VortexStepMethod

Aerodynamics of wings and kites from the polars of their sections. The Vortex Step Method (VSM) is a lifting line method that solves the circulation at three quarters of the chord, which makes its lift and induced drag better on wings of low aspect ratio and on wings with sweep, dihedral and anhedral. The viscous part comes from two-dimensional polars. [How it works](@ref) says more.

The package keeps the names of [OpenSourceAWE/VortexStepMethod.jl](https://github.com/OpenSourceAWE/VortexStepMethod.jl) 6.3.1 and computes with a compiled library that a Python package shares. [Switching from 6.3.1](@ref) lists the numbers that differ.

## Install

Julia 1.12 or later on x86_64 or aarch64 Linux; the compiled library comes with the binary package `vortex_step_method_jll`:

```julia
using Pkg
Pkg.add(url="https://github.com/1-Bart-1/symawe-casadi", subdir="vsm")
```

To copy the example scripts and their data to the current folder and install what they need:

```julia
using VortexStepMethod
VortexStepMethod.install_examples()
include("examples/menu.jl")
```

In a clone of the repository, `vsm/bin/install` sets up the package with its examples and tests, and `vsm/bin/run_julia` starts Julia in it, where `menu()` lists the examples.

## A first wing

What goes in is the geometry, section by section, each with its polars; the apparent wind and the turn rate in the [body frame](@ref "Reference frames"); and the number of panels.

```@example first
using VortexStepMethod

span, chord = 20.0, 1.0                                                          # [m]
wing = Wing(20; spanwise_distribution=LINEAR)                                    # 20 panels
add_section!(wing, [0.0, span / 2, 0.0], [chord, span / 2, 0.0], INVISCID)       # left tip
add_section!(wing, [0.0, -span / 2, 0.0], [chord, -span / 2, 0.0], INVISCID)     # right tip
refine!(wing)

body_aero = BodyAerodynamics([wing])
set_va!(body_aero, apparent_wind(deg2rad(5), 0.0, 20.0))        # 5° angle of attack, 20 m/s

solver = Solver(wing.n_panels, wing.n_unrefined_sections)
sol = solve!(solver, body_aero)
(; sol.solver_status, sol.cl, sol.cd, sol.force)
```

What comes out is a [`VSMSolution`](@ref): forces [N], moments [N m] and their coefficients, for the body, per panel and per section, and a `solver_status` that says whether to trust them.

A wing can also be read from a YAML file, or made from a CAD mesh ([From CAD mesh to aerodynamic model](@ref)) or from the output of the [SurfplanAdapter](https://github.com/jellepoland/SurfplanAdapter) with [`surfplan_to_aero_yaml`](@ref VortexStepMethod.SurfplanAdapter.surfplan_to_aero_yaml). One [settings file](@ref "The settings file") can configure a whole run.

## Derivatives

[`linearize`](@ref) gives the Jacobian of forces and moments with respect to twist, trailing-edge deflection, apparent wind and turn rate; [`stability_derivatives`](@ref) and [`trim_angle`](@ref) build on it. They are those of the converged solution, for every `solver_type`.

`ForwardDiff` differentiates a solve, also twice, with respect to the geometry, the apparent wind, the polars, the air and the settings `core_radius_fraction` and `artificial_viscosity_factor`. The library computes these derivatives with the solution, so a Jacobian costs one solve with as many directions as it has columns.

## Licence and citation

LGPL-3.0-only. The package contains work of its predecessor and the networks of [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil), both under the MIT licence; their notices are in `LICENSE-MIT` and `data/neuralfoil/LICENSE`. The network of [LeadingFoil.jl](https://github.com/OpenSourceAWE/LeadingFoil.jl) is LGPL-3.0-only too. In research, please cite [Cayon, Gaunaa and Schmehl (2023)](https://doi.org/10.3390/en16073061).
