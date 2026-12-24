# Answers of VortexStepMethod.jl on airfoils.
#
#     julia --project=<VortexStepMethod.jl> vsm/reference/airfoil_reference.jl
#
# Writes airfoil_julia.npz, which tests/cpp/test_airfoil.cpp holds the C++ library to.
using NPZ
using VortexStepMethod
using VortexStepMethod.AirfoilAero
using VortexStepMethod.AirfoilAero: densify_contour, normalize_airfoil, pivot_contour

# A panel that keeps the polar a refresh hands it.
mutable struct PolarRecorder
    table::Matrix{Float64}
end
function VortexStepMethod.set_polar!(panel::PolarRecorder, alpha, cl, cd, cm; shape=nothing)
    panel.table = [alpha cl cd cm]
    return nothing
end

airfoil(p::KulfanParameters) =
    [p.upper_weights; p.lower_weights; p.leading_edge_weight; p.TE_thickness]

# The outline of an inflated leading edge and the canopy behind it, open at the trailing edge.
function inflatable_cloud()
    around = range(0.2pi, 1.9pi, 30)
    along = range(0.09, 1.0, 40)
    canopy = @. 0.04 + 0.35 * along * (1 - along)
    return [0.05 .+ 0.05 .* cos.(around); along], [0.05 .* sin.(around); canopy]
end

function add_contours!(reference)
    base = KulfanParameters(collect(range(0.2, 0.3, 8)), collect(range(-0.1, 0.05, 8)),
                            0.1, 0.004)
    clouds = Dict("loop" => kulfan_to_coordinates(base; n_points=40),
                  "inflatable" => inflatable_cloud())
    for (name, (x, y)) in clouds
        reference["$(name)_cloud"] = [x y]
        xw, yw = shrink_wrap(x, y, ShrinkWrap(; n_points=60))
        reference["$(name)_wrap"] = [xw yw]
        reference["$(name)_fit"] = airfoil(fit_kulfan_parameters(xw, yw))
        for (side, delta) in ("down" => 0.2, "up" => -0.15)
            section = deform_section(xw, yw, delta; crease_frac=0.75, thickness_frac=0.8,
                                     wrap_method=ShrinkWrap(; n_points=60))
            reference["$(name)_$(side)"] = [section.x section.y]
            reference["$(name)_$(side)_fit"] = airfoil(section.kulfan)
        end
    end
    x, y, _ = normalize_airfoil(clouds["loop"]...)
    nodes = densify_contour(collect(zip(x, y)), 0.01)
    reference["loop_outline"] = hcat(pivot_contour(first.(nodes), last.(nodes), 0.02, 0.006)...)
    return base
end

function add_live_polars!(reference, base)
    slim = KulfanParameters(fill(0.15, 8), fill(-0.05, 8), 0.0, 0.0)
    live = LivePolars([base, slim])
    deflection = [(@. 0.02 * live.basis.x * (1 - live.basis.x) + 0.01 * live.basis.x),
                  (@. -0.01 * sin(3 * live.basis.x)^2)]
    panels = [PolarRecorder(zeros(0, 0)) for _ in 1:2]
    alpha_ref, reynolds = [0.1, -0.05], [3e6, 8e5]
    refresh_live_polars!(live, panels, alpha_ref, reynolds; deflection)
    reference["projection"] = live.basis.projection
    reference["live_base"] = [airfoil(base) airfoil(slim)]
    reference["live_flow"] = [alpha_ref reynolds]
    reference["live_deflection"] = reduce(hcat, deflection)
    reference["live_airfoils"] = reduce(hcat, airfoil.(live.deformed))
    reference["live_polars"] = reduce(vcat, panel.table for panel in panels)
    reference["live_confidence"] = live.confidence
    reference["live_drift"] = [polar_drift(live, [0.15, 0.1])]

    x, y = kulfan_to_coordinates(base; n_points=50)
    cp = [zeros(length(x)) for _ in 1:2]
    refresh_live_pressure!(cp, live, [x, x], [y, y], fill(argmin(x), 2), [0.12, -0.02],
                           reynolds)
    cf = [zeros(length(x)) for _ in 1:2]
    live_surface_friction!(cf, [x, x], reynolds)
    offset = [zeros(length(x)) for _ in 1:2]
    live_shape_offset!(offset, live, fill(contour_shape_matrix(x, 8), 2))
    reference["pressure_contour"] = [x y]
    reference["pressure"] = [cp[1] cp[2] cf[1] cf[2] offset[1] offset[2]]
    return nothing
end

function add_tables!(reference, base)
    alpha, delta = deg2rad.([-5.0, 2.0, 10.0]), deg2rad.([0.0, 6.0])
    x, y = kulfan_to_coordinates(base)
    solver = NeuralFoilSolver(; model_size="medium")
    aero, sweeps = generate_airfoil_aero(solver, base; alpha_range=alpha, delta_range=delta,
        reynolds_number=2e6, crease_frac=0.75, wrap_method=ShrinkWrap(; n_points=30))
    points = [-0.02 0.01; -0.2 0.05; 0.3 0.05; 0.1 0.2; 0.3 -0.1]
    reference["grid_alpha"], reference["grid_delta"] = alpha, delta
    reference["grid_contour"] = [x y]
    reference["grid_polars"] = reduce(vcat, [s.cl s.cd s.cm s.confidence]
                                      for sweep in sweeps for s in sweep)
    reference["grid_points"] = points
    reference["grid_surface"] = reduce(hcat,
        reduce(vcat, section_surface(aero, point...)) for point in eachrow(points))

    holes = [sin(i) + 0.3j for i in 1:7, j in 1:5]
    holes[[1, 3, 10, 11, 12, 17, 18, 19, 25, 35]] .= NaN
    reference["holes"] = copy(holes)
    reference["filled"] = VortexStepMethod.interpolate_matrix_nans!(holes; prn=false)
    return nothing
end

reference = Dict{String, Any}()
base = add_contours!(reference)
add_live_polars!(reference, base)
add_tables!(reference, base)
npzwrite(joinpath(@__DIR__, "airfoil_julia.npz"), reference)
