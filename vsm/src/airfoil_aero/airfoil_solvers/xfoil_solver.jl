"""
    XFoilSolver

XFoil backend, for which the package Xfoil has to be in the environment. Loads the deformed
coordinates (optionally repaneling them) and reads the pressure distribution from
`Xfoil.cpdump`. Defaults match NeuralFoil's training runs (`ncrit=9`, `max_iter=100`,
incompressible) so the two backends are comparable.

# Fields
- `npan`: XFoil panel count when repaneling (default 160, XFoil's `PANE` default).
- `max_iter`: viscous iterations per angle (default 100).
- `xtrip`: forced transition `(upper, lower)` as `x/c` (default `(0.05, 0.05)`). Tripping
  near the leading edge is a valid NeuralFoil transition input and, unlike free
  transition, converges on the shrink-wrapped hinge of a deflected section.
- `ncrit`: e^N transition criticality (default 9.0, the standard clean-tunnel value).
- `mach`: Mach number (default 0.0, incompressible).
- `repanel`: repanel the input coordinates with `Xfoil.pane` before solving (default
  `false`). The [`shrink_wrap`](@ref) already emits smoothed cosine panels, and XFoil's
  own curvature-attracted repaneling re-clusters a deflected section's hinge crease —
  which NeuralFoil (analysing the smooth Kulfan fit) never sees — so `false` tracks
  NeuralFoil more closely. Set `true` to let XFoil repanel anyway.
"""
@with_kw struct XFoilSolver <: AbstractAirfoilSolver
    npan::Int = 160
    max_iter::Int = 100
    xtrip::Tuple{Float64,Float64} = (0.05, 0.05)
    ncrit::Float64 = 9.0
    mach::Float64 = 0.0
    repanel::Bool = false
end

"""
    analyze_sweep(solver::XFoilSolver, def, alpha_range, Re) -> Vector{SectionSolution}

Set the deformed coordinates once (repaneling if `solver.repanel`), then solve
`alpha_range` (radians) sweeping negative and positive angles outward from zero with a
reinit at each side for convergence. Each converged angle reads the surface pressure
(`Xfoil.cpdump`) and the boundary layer (`Xfoil.bldump`, giving `cf` and the node
coordinates) at the same panel nodes. Non-converged angles yield empty node arrays and
`NaN` confidence.
"""
function analyze_sweep(solver::XFoilSolver, def::DeformedSection, alpha_range, Re)
    if isempty(methods(xfoil_sweep))
        xfoil = Base.identify_package("Xfoil")
        isnothing(xfoil) && throw(ArgumentError(
            "XFoilSolver needs the package Xfoil: run `import Pkg; Pkg.add(\"Xfoil\")`. " *
            "It brings the XFoil library, which is under the GNU General Public License."))
        Base.require(xfoil)
    end
    return invokelatest(xfoil_sweep, solver, def, alpha_range, Re)
end

"""
    xfoil_sweep(solver::XFoilSolver, def, alpha_range, Re) -> Vector{SectionSolution}

[`analyze_sweep`](@ref) by XFoil; the extension that loading Xfoil brings provides it.
"""
function xfoil_sweep end

"""
    analyze_section(solver::XFoilSolver, def, alpha, Re) -> SectionSolution

Single-angle convenience; delegates to [`analyze_sweep`](@ref).
"""
function analyze_section(solver::XFoilSolver, def::DeformedSection, alpha, Re)
    return analyze_sweep(solver, def, [alpha], Re)[1]
end
