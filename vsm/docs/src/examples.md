```@meta
CurrentModule = VortexStepMethod
```

# Examples

`VortexStepMethod.install_examples()` copies the scripts to a folder `examples` and their data to `data`. In a clone they are in `vsm/examples`. Each runs on its own from the folder above, and `menu.jl` lists most of them:

| Script | What it shows |
|:---|:---|
| `rectangular_wing.jl` | A straight wing with VSM and LLT, below |
| `V3_kite.jl` | The TU Delft V3 leading-edge-inflatable kite against RANS and wind tunnel |
| `V3_neuralfoil.jl` | The same kite from its CAD mesh, with polars of NeuralFoil |
| `ram_air_kite.jl` | A ram-air kite from its CAD mesh, with polars of XFoil and NeuralFoil |
| `obj_to_yaml_kite.jl` | A mesh turned into a geometry file, loaded and solved |
| `show_slices.jl` | The sections a mesh is cut into |
| `billowing.jl` | A canopy that billows between its ribs |
| `pyramid_model.jl` | A wing read from a settings file |
| `stall_model.jl` | Polars past stall |
| `linearize_check.jl` | [`linearize`](@ref) against sweeps of its inputs |
| `readme_figure.jl` | The figure of the V3 kite below |
| `bench.jl` | Run times |
| `bench_solve.jl` | Times of `solve!` to set against another version, such as 6.3.1 |

![TU Delft V3 kite: geometry, distributions along the span and polars](TU_Delft_V3_Kite.png)

## A rectangular wing

```@example rectangle
using CairoMakie, MakieControlPlots
using VortexStepMethod

span, chord, va = 20.0, 1.0, 20.0
wing = Wing(20; spanwise_distribution=LINEAR)
add_section!(wing, [0.0, span / 2, 0.0], [chord, span / 2, 0.0], INVISCID)
add_section!(wing, [0.0, -span / 2, 0.0], [chord, -span / 2, 0.0], INVISCID)
refine!(wing)
body_aero = BodyAerodynamics([wing])
set_va!(body_aero, apparent_wind(deg2rad(10), 0.0, va), [0, 0, 0.1])
```

Turning at 0.1 rad/s about z, the wing meets more wind on one side. The circulation stays almost symmetric, because the faster side has a smaller angle of attack; the lift does not. Lifting line theory and the Vortex Step Method on it:

```@example rectangle
llt_solver = Solver(wing.n_panels, wing.n_unrefined_sections; aerodynamic_model_type=LLT)
vsm_solver = Solver(wing.n_panels, wing.n_unrefined_sections; aerodynamic_model_type=VSM)
llt = solve!(llt_solver, body_aero)
vsm = solve!(vsm_solver, body_aero)
(LLT=(; llt.cl, llt.cd), VSM=(; vsm.cl, vsm.cd))
```

```@example rectangle
span_position = [panel.aero_center[2] for panel in body_aero.panels]
fig = Figure(size=(640, 320))
ax = Axis(fig[1, 1]; xlabel="y [m]", ylabel="circulation [m²/s]")
lines!(ax, span_position, llt.gamma_distribution; label="LLT")
lines!(ax, span_position, vsm.gamma_distribution; label="VSM", linestyle=:dash)
axislegend(ax; position=:cb)
fig
```

[`plot_combined_analysis`](@ref) draws the geometry, the distributions along the span and the polars of several solvers in one figure, and [`plot_geometry`](@ref), [`plot_distribution`](@ref), `plot_polars` and [`plot_section_polars`](@ref) each of them. They need a Makie backend: `GLMakie` opens interactive windows and needs a display, `CairoMakie` draws to PNG and PDF anywhere.
