# Examples

Each example of [SymbolicAWEModels.jl](https://github.com/OpenSourceAWE/SymbolicAWEModels.jl) has one here that does the same with this library, under the same name. A system is a structure document in `data/`, where SymbolicAWEModels.jl builds it in code; `data/structures.py` writes the small ones, and the kite of two plates in `data/2plate_kite` is that of SymbolicAWEModels.jl. The V3 kite is read from `tests/data/v3`.

Run one in Julia with CairoMakie, MakieControlPlots and SymAWECasADi in the environment, or pick from `menu.jl`:

```
julia --project=. -e 'include("examples/menu.jl"); example_menu()'
julia --project=. examples/hanging_mass.jl
python examples/hanging_mass.py
```

`test/examples.jl` and `tests/test_examples.py` run every one and check what it finds.

| SymbolicAWEModels.jl | here | Python | what it shows |
|---|---|---|---|
| `hanging_mass.jl` | `hanging_mass.jl` | `hanging_mass.py` | a mass on a spring comes to rest; a log kept, saved and read back; a replay |
| `catenary_line.jl` | `catenary_line.jl` | `catenary_line.py` | a rope between two points falls into a hanging chain |
| `pulley.jl` | `pulley.jl` | `pulley.py` | a pulley runs along a rope in wind to where both sides pull alike |
| `saddle_form.jl` | `saddle_form.jl` | | a net of springs in a frame with corners high and low draws itself into a saddle |
| `airbag.jl` | `airbag.jl` | | a membrane held at its rim is blown up by a pressure given as forces on its points |
| `coupled_tether_deflection.jl` | `coupled_tether_deflection.jl` | | a line between two held points bends under the drag of the wind alone |
| `custom_tape_winch.jl` | `custom_tape_winch.jl` | `custom_tape_winch.py` | a winch that goes to a set length; a law of one's own is built in `own_laws` |
| `coupled_2plate_kite.jl` | `coupled_2plate_kite.jl` | `coupled_2plate_kite.py` | a kite of points steered into a turn, its circulation solved every step |
| `coupled_2plate_kite_linear_vsm.jl` | `coupled_2plate_kite_linear_vsm.jl` | | the same kite as a rigid wing on linearized aerodynamics, steered by the twist of its tips |
| `coupled_linearize.jl` | `coupled_linearize.jl` | `coupled_linearize.py` | the matrices A, B, C, D of the rigid kite about a steady flight |
| `vsm_linearization.jl` | `vsm_linearization.jl` | | the lines that the coefficients of a linearized wing follow over each of its inputs |
| `sam_tutorial.jl` | `sam_tutorial.jl` | `sam_tutorial.py` | from a tether to a winch, a pulley and a wing, a document each |
| `tube_formulations.jl` | `tube_formulations.jl` | | the tip of an inflated cantilever under load by the force laws, the energy form and the saturating law |
| `inflated_beam_fit.jl` | `inflated_beam_fit.jl` | | the Comer-Levy law against its closed form over loads and pressures |
| `cosine_steering_trajectory.jl` | `cosine_steering_trajectory.jl` | | the figure of eight a cosine of the turn rate draws, and the kite steered by one |
| `heading_gate.jl` | `heading_gate.jl` | | the heading on the sphere and in the wind's frame over a steered flight |
| `backend_scaling.jl` | `backend_scaling.jl` | | build, rate and step times as the V3 kite's lines are split finer |
| `cold_start_inference.jl` | `cold_start.jl` | | what the first read, build and step of a process cost |
| `menu.jl` | `menu.jl` | | a menu of the examples |
| a model written in Julia | `own_laws/` | | laws of one's own in CasADi, compiled with CMake and named in a document |

What differs from the examples there:

- A system is not assembled from constructors in the script: it is a document, and what a script changes it changes in `system` or `model.system`.
- `backend_scaling.jl` has one backend to time, the compiled library, and `cold_start.jl` nothing to infer or compile.
- `tube_formulations.jl` draws no curve of Breukels' own formula for the tip force, which the library does not give as a function, and `inflated_beam_fit.jl` checks the library's law where SymbolicAWEModels.jl fits one.
- `cosine_steering_trajectory.jl` and `heading_gate.jl` fly the kite of two plates.
