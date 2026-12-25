"""
    ShrinkWrap(; clearance=0.006, min_concave_radius=0.02, min_clearance=0.001,
               n_points=120, curvature_weight=0.05)

Rolling-ball shrink wrap: the offset of a raw slice point cloud, traced exactly as
one closed airfoil contour. A disk of radius `min_concave_radius` is pivoted around
the outside of the cloud and the polygon through the points it touches is offset by
`clearance`. Being traced rather than sampled on a grid,
the wrap has no resolution floor: the leading edge comes out genuinely round — the
offset of the cloud nose — the blunt trailing edge is capped by an arc of radius
`clearance`, and a single-membrane cloud becomes a capsule of exactly that
half-thickness.

# Fields
- `clearance`: offset the contour keeps outside every cloud point, and the radius
  every convex corner is rounded at; floored at `min_clearance` only when the cloud
  is an open single membrane rather than a closed loop.
- `min_concave_radius`: rolling-ball radius — concave features narrower than about
  twice this are bridged straight; convex geometry is unaffected. Raised where the
  cloud is sparse enough that the ball would otherwise fall through its largest point
  gap.
- `min_clearance`: floor on `clearance` for an open single-membrane cloud, so
  `clearance=0` still leaves it a capsule with two distinguishable sides instead of
  a bare curve; a closed loop uses its true `clearance`, so `clearance=0` hugs the
  cloud and keeps its sharp trailing edge sharp. Also accepted under its former name
  `cell_size`.
- `n_points`: output stations per surface; the contour has `2*n_points - 1` points,
  cosine-clustered in arclength at the leading and trailing edges.
- `curvature_weight`: extra sampling measure per radian of contour turning (chord
  fraction), concentrating output points into corners so XFoil's spline can follow
  them; `0` gives plain cosine-in-arclength sampling.
"""
struct ShrinkWrap
    clearance::Float64
    min_concave_radius::Float64
    min_clearance::Float64
    n_points::Int
    curvature_weight::Float64
end

function ShrinkWrap(; clearance=0.006, min_concave_radius=0.02, min_clearance=0.001,
                    cell_size=nothing, n_points=120, curvature_weight=0.05)
    return ShrinkWrap(clearance, min_concave_radius,
                      isnothing(cell_size) ? min_clearance : cell_size,
                      n_points, curvature_weight)
end

"The settings `method` as the library takes them, the clearance replaced by `clearance`."
library_settings(method::ShrinkWrap, clearance=method.clearance) =
    ShrinkWrapSettings(clearance, method.min_concave_radius, method.min_clearance,
                       method.curvature_weight, method.n_points)

"""
    shrink_wrap(x, y, method::ShrinkWrap) -> (x, y)

Wrap the point cloud `(x, y)` into a clean closed airfoil in Selig order (TE upper →
LE → TE lower), following [`ShrinkWrap`](@ref): the rolling ball
(`min_concave_radius`) is pivoted around the cloud, its contact side offset outward
by `clearance`, and the resulting arcs are resampled to cosine panels in a
curvature-weighted arclength measure. The first and last point coincide at the trailing
edge (the TE cap is part of the contour). A closed loop (first and last cloud points
coincident) is wrapped as the polygon through its points, its edges split to at most
`min(0.01, min_concave_radius/2)` chord, and keeps its true `clearance`, so `clearance=0`
hugs the input and leaves a sharp trailing edge sharp; an open single-membrane cloud is
floored at `min_clearance`. Warns when the wrapped contour crosses itself. The output stays
in the normalized frame of the input cloud (chord slightly longer than 1, nose apex near
`x = -clearance`) and is ready to write as a `.dat` or fit with
[`LeastSquaresFit`](@ref).
"""
function shrink_wrap(x, y, method::ShrinkWrap)
    x_out, y_out = wrapped_nodes(method)
    checked_input(@ccall library.vsm_shrink_wrap(same_length(x, y)::Cint,
        collect(Float64, x)::Ptr{Cdouble}, collect(Float64, y)::Ptr{Cdouble},
        library_settings(method)::Ref{ShrinkWrapSettings}, x_out::Ptr{Cdouble},
        y_out::Ptr{Cdouble})::Cint)
    warn_of_crossing(x_out, y_out)
    return x_out, y_out
end

"Room for the coordinates `(x, y)` of a contour wrapped by `method`."
function wrapped_nodes(method::ShrinkWrap)
    n_nodes = max(2 * method.n_points - 1, 0)
    return zeros(n_nodes), zeros(n_nodes)
end

"Warn when the wrapped contour `(x, y)` crosses itself."
function warn_of_crossing(x, y)
    crossing = crossing_panels(x, y)
    isnothing(crossing) || @warn "shrink_wrap: panels $crossing of the wrapped contour \
        cross; its rolling ball or its clearance does not fit this cloud"
    return nothing
end

"""
    crossing_panels(x, y) -> Tuple{Int,Int} or nothing

The first pair of non-neighbouring panels of the contour `(x, y)` that cross, or
`nothing` when the contour is a simple closed curve. A contour that does not end on its
first node is closed by a panel back to it, which carries the highest panel index.
"""
function crossing_panels(x, y)
    panels = zeros(Cint, 2)
    checked_input(@ccall library.vsm_crossing_panels(same_length(x, y)::Cint,
        collect(Float64, x)::Ptr{Cdouble}, collect(Float64, y)::Ptr{Cdouble},
        panels::Ptr{Cint})::Cint)
    return panels[1] < 0 ? nothing : (Int(panels[1]) + 1, Int(panels[2]) + 1)
end
