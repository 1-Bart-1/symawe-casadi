using VortexStepMethod

"""
    swept_wing(n_panels; kwargs...)

A swept, tapered, twisted wing with anhedral, whose polars are not linear in the angle.
"""
function swept_wing(n_panels; kwargs...)
    alphas = deg2rad.(collect(-20.0:2.0:30.0))
    polar = (alphas, 2π .* sin.(alphas) .* cos.(alphas), 0.01 .+ 0.1 .* alphas .^ 2,
        -0.05 .+ 0.02 .* alphas)
    wing = Wing(n_panels; kwargs...)
    for y in (5.0, 2.0, 0.0, -2.0, -5.0)
        leading_edge = [0.3abs(y), y, -0.015y^2]
        add_section!(wing, leading_edge, leading_edge .+ [1.5 - 0.1abs(y), 0.0, 0.02abs(y)],
            POLAR_VECTORS, polar)
    end
    refine!(wing)
    return wing
end
