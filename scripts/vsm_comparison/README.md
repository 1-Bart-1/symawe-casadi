# Python VSM against VortexStepMethod.jl on the V3 wing

Computes CL, CD, CS, CMx, CMy and CMz of the TU Delft V3 kite in both aerodynamic codes, over the inflows of `case.yaml`, once at each code's default solver settings and once at hand-matched settings, and compares them.

Both codes read the same 37 sections and the same polar CSVs from their own repository. The Python code resamples the polars onto its YAML's `alpha_range` (-10° to 31°); Julia uses the CSV grid as it is. The two agree while every panel's angle of attack stays inside that range.

| Setting | Python v2.3.0 `Solver` | VortexStepMethod.jl `Solver` |
|---|---|---|
| model, iteration | `aerodynamic_model_type="VSM"`, `gamma_loop_type="base"` | `aerodynamic_model_type=VSM`, `solver_type=LOOP` |
| start | `gamma_initial_distribution_type="zero"` | `type_initial_gamma_distribution=ZEROS`, solved with `nothing` |
| relaxation | `relaxation_factor=0.03` | `relaxation_factor=0.03` |
| stop | `allowed_error=1e-12` on the relaxed step | `rtol=1e-12 / 0.03` on the unrelaxed step |
| iterations | `max_iterations=400000` | `max_iterations=400000` |
| core radius | `core_radius_fraction=0.05` | `core_radius_fraction=0.05` |
| quarter-chord force direction | `is_aoa_corrected=True` | `correct_aoa=true` |
| force on the chordwise trailed vortices | `is_with_attached_trailed_vortex_force=True` | `is_with_attached_trailed_force=true` |
| artificial viscosity | `is_with_artificial_viscosity=False` | `is_with_artificial_viscosity=false` |
| viscous drag correction | `is_with_viscous_drag_correction=False` | `is_with_viscous_drag_correction=false` |
| air | `rho=1.225`, `mu=1.81e-5` | `density=1.225`, `mu=1.81e-5` |
| panels | 40, `"uniform"` | 40, `LINEAR` |

Both codes get the inflow as the same velocity vector, `speed * [cos α cos β, sin β, sin α cos β]`.

Keep the panel count away from 36, one fewer than the sections: there VortexStepMethod.jl keeps the given sections as panels while Python respaces them, and the two meshes differ.

## Running it

```bash
pip install "VSM @ git+https://github.com/awegroup/Vortex-Step-Method.git@v2.3.0" matplotlib pyyaml
git clone --branch v2.3.0 https://github.com/awegroup/Vortex-Step-Method.git
python run_python.py Vortex-Step-Method python.csv

julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. run_julia.jl julia-main julia-main.csv

python compare.py . python.csv julia-main.csv
```

For OpenSourceAWE/VortexStepMethod.jl#415, run `run_julia.jl` under the code label `julia-415` from an environment holding its branch, `Pkg.add(url="https://github.com/OpenSourceAWE/VortexStepMethod.jl", rev="agent/410-vortexstepmethod-jl-has-drifted-from-the")`, and pass `julia-415.csv` to `compare.py` as well.
