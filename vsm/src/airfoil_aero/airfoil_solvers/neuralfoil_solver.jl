"""
    NeuralFoilSolver

NeuralFoil backend. Evaluates the deformed section's Kulfan parameters through the
network (vectorized over angle) and reconstructs the surface pressure from the
predicted edge-velocity ratios. Fast, differentiable, and guarded by
`analysis_confidence` (carried into `SectionSolution.confidence`).

# Fields
- `model_size`: network size (default "large").
- `n_crit`: critical amplification factor (default 9.0).
- `xtr_upper`, `xtr_lower`: forced transition locations (default 1.0).
- `weights_dir`: override for the weights directory (default package data).
"""
@with_kw struct NeuralFoilSolver <: AbstractAirfoilSolver
    model_size::String = "large"
    n_crit::Float64 = 9.0
    xtr_upper::Float64 = 1.0
    xtr_lower::Float64 = 1.0
    weights_dir::Union{Nothing,String} = nothing
end

"""
    analyze_sweep(solver::NeuralFoilSolver, def, alpha_range, Re) -> Vector{SectionSolution}

Evaluate all angles (radians) in one vectorized NeuralFoil call on the deformed
Kulfan parameters, then assemble a per-node `cp` on the deformed contour nodes
(`def.x`, `def.y`) from the predicted edge velocities ([`contour_pressure!`](@ref)). `cf`
is a flat-plate closure ([`flat_plate_cf`](@ref)), NeuralFoil not exposing skin friction.
"""
function analyze_sweep(solver::NeuralFoilSolver, def::DeformedSection, alpha_range, Re)
    res = neuralfoil_section(def.kulfan, rad2deg.(collect(alpha_range)), Re;
        model_size=solver.model_size, weights_dir=solver.weights_dir,
        n_crit=solver.n_crit, xtr_upper=solver.xtr_upper, xtr_lower=solver.xtr_lower)
    (; x, y) = def
    cf = flat_plate_cf(x, Re)
    return map(eachindex(alpha_range)) do i
        cp = contour_pressure!(similar(x), x, y, res.x, view(res.ue_upper, :, i),
                               view(res.ue_lower, :, i))
        SectionSolution(alpha_range[i], res.cl[i], res.cd[i], res.cm[i], res.confidence[i],
                        x, y, cp, cf)
    end
end

"""
    contour_pressure!(cp, x, y, stations, ue_upper, ue_lower) -> cp

Fill `cp` with the pressure coefficient at every node of the closed contour `(x, y)` from
the edge-velocity ratios of its surfaces at the chord fractions `stations`.

The velocity is one curve over arc length, negative along the lower surface, so it passes
through zero at the stagnation point between the innermost stations of the two surfaces. It
is interpolated by a monotone cubic and squared into `Cp = 1 - ue²`. Both surfaces have the
same speed at the trailing edge (Kutta).
"""
function contour_pressure!(cp, x, y, stations, ue_upper, ue_lower)
    n_nodes = same_length(cp, x, y)
    n_stations = same_length(stations, ue_upper, ue_lower)
    written = dense(cp)
    checked_input(@ccall library.vsm_contour_pressure(n_nodes::Cint, dense(x)::Ptr{Cdouble},
        dense(y)::Ptr{Cdouble}, n_stations::Cint, dense(stations)::Ptr{Cdouble},
        dense(ue_upper)::Ptr{Cdouble}, dense(ue_lower)::Ptr{Cdouble},
        written::Ptr{Cdouble})::Cint)
    return write_back!(Float64, cp, written)
end

"""
    analyze_section(solver::NeuralFoilSolver, def, alpha, Re) -> SectionSolution

Single-angle convenience; delegates to [`analyze_sweep`](@ref).
"""
function analyze_section(solver::NeuralFoilSolver, def::DeformedSection, alpha, Re)
    return analyze_sweep(solver, def, [alpha], Re)[1]
end
