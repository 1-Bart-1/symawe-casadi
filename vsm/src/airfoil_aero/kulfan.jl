"""
    KulfanFitMethod

Abstract supertype for Kulfan-parameter fitting strategies. The concrete method
[`LeastSquaresFit`](@ref) is passed to [`fit_kulfan_parameters`](@ref), which dispatches
on it. To wrap a noisy or open point cloud into a clean airfoil first, use
[`shrink_wrap`](@ref) and then fit the result.
"""
abstract type KulfanFitMethod end

"""
    LeastSquaresFit(; n_weights=8)

Least-squares Kulfan fit: solves a single system that fits both surfaces
*through* the points, matching AeroSandbox's `get_kulfan_parameters` (the
parameterization NeuralFoil was trained on). Sensitive to noisy interior points; wrap
the cloud with [`shrink_wrap`](@ref) first when fitting a raw slice.
"""
@with_kw struct LeastSquaresFit <: KulfanFitMethod
    n_weights::Int = NEURALFOIL_WEIGHTS
end

"""
    normalize_airfoil(x::Vector, y::Vector) -> (x, y, frame)

Airfoil coordinates turned, moved and scaled to a chord from `(0, 0)` to `(1, 0)`, the chord
running from the foremost to the rearmost point. `frame` is the `(; x_le, y_le, chord,
angle)` they had.
"""
function normalize_airfoil(x::Vector, y::Vector)
    n = same_length(x, y)
    x_norm, y_norm, frame = zeros(n), zeros(n), zeros(4)
    checked_input(@ccall library.vsm_normalize_contour(n::Cint,
        Vector{Float64}(x)::Ptr{Cdouble}, Vector{Float64}(y)::Ptr{Cdouble},
        FOREMOST_TO_REAREST::Cint, x_norm::Ptr{Cdouble}, y_norm::Ptr{Cdouble},
        frame::Ptr{Cdouble})::Cint)
    x_le, y_le, chord, angle = frame
    return x_norm, y_norm, (; x_le, y_le, chord, angle)
end

"""
    fit_kulfan_parameters(x::Vector, y::Vector, method::LeastSquaresFit) -> KulfanParameters
    fit_kulfan_parameters(x::Vector, y::Vector; n_weights=8)

Fit Kulfan CST parameters to airfoil coordinates in Selig order (upper trailing edge →
leading edge → lower trailing edge). Both surfaces share one least-squares system with a
leading-edge weight and a trailing-edge thickness, as AeroSandbox's
`get_kulfan_parameters`. Singular values below `1e-4` times the largest are dropped, so
stations crowded into part of the chord give bounded weights, and a warning says so. For a
noisy or open point cloud, wrap it with [`shrink_wrap`](@ref) first.
"""
fit_kulfan_parameters(x::Vector, y::Vector; n_weights::Int=NEURALFOIL_WEIGHTS) =
    fit_kulfan_parameters(x, y, LeastSquaresFit(; n_weights))

function fit_kulfan_parameters(x::Vector, y::Vector, method::LeastSquaresFit)
    n_weights = method.n_weights
    airfoil, n_dropped = zeros(2n_weights + 2), Ref{Cint}(0)
    checked_input(@ccall library.vsm_fit_airfoil(same_length(x, y)::Cint,
        Vector{Float64}(x)::Ptr{Cdouble}, Vector{Float64}(y)::Ptr{Cdouble}, n_weights::Cint,
        FOREMOST_TO_REAREST::Cint, airfoil::Ptr{Cdouble}, n_dropped::Ptr{Cint})::Cint)
    n_dropped[] > 0 && @warn "Kulfan fit dropped $(n_dropped[]) of $(length(airfoil)) \
        singular values: the stations leave part of the shape unconstrained, as when they \
        crowd into a narrow band of the chord."
    return KulfanParameters(airfoil[1:n_weights], airfoil[n_weights+1:2n_weights],
                            airfoil[2n_weights+1], airfoil[2n_weights+2])
end

"""
    kulfan_to_coordinates(params::KulfanParameters; n_points=100) -> (x, y)

Airfoil coordinates of Kulfan parameters at `n_points` cosine-spaced stations per surface,
in Selig order (upper trailing edge → leading edge → lower trailing edge).
"""
function kulfan_to_coordinates(params::KulfanParameters; n_points::Int=100)
    n_weights = length(params.upper_weights)
    airfoil = write_airfoil!(zeros(2n_weights + 2, 1), 1, params)
    x, y = zeros(max(2n_points - 1, 0)), zeros(max(2n_points - 1, 0))
    checked_input(@ccall library.vsm_airfoil_contour(n_weights::Cint, airfoil::Ptr{Cdouble},
        n_points::Cint, x::Ptr{Cdouble}, y::Ptr{Cdouble})::Cint)
    return x, y
end

"""
    contour_shape_matrix(contour_x, n_weights) -> Matrix

The CST shape matrix `C(x)·B(x)` at chord fractions `contour_x`, mapping a change in
Kulfan weights to the normal offset it produces there. Build it once per contour: the
chord fractions of a panel's contour nodes never move, only the weights do.
"""
function contour_shape_matrix(contour_x, n_weights)
    T, n_nodes = number_type(contour_x), length(contour_x)
    matrix = empty_pack(T, n_nodes * n_weights)
    checked_input(@ccall library.vsm_shape_matrix(n_nodes::Cint,
        directions_of(T)::Directions, dense(T, contour_x)::Ptr{Cdouble}, n_weights::Cint,
        matrix::Ptr{Cdouble})::Cint)
    return unpack!(Matrix{T}(undef, n_nodes, n_weights), matrix)
end
