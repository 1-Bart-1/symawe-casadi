# Slicing the mesh of a wing into airfoils, on the functions of the compiled library.

"The most stations `march_edges` takes."
const MAX_STATIONS = 20_001

"The triangles of a mesh, as the library takes them."
struct SurfaceMesh
    n_vertices::Cint
    n_faces::Cint
    vertices::Ptr{Cdouble}
    faces::Ptr{Cint}
end

"""
    with_mesh(call, vertices, faces)

The result of `call` with a reference to the [`SurfaceMesh`](@ref) of `vertices` and
`faces`.
"""
function with_mesh(call, vertices, faces)
    points = Float64.(reduce(hcat, vertices))
    corners = Cint.(reduce(hcat, faces) .- 1)
    GC.@preserve points corners begin
        return call(Ref(SurfaceMesh(size(points, 2), size(corners, 2), pointer(points),
                                    pointer(corners))))
    end
end

"The columns of a matrix of three rows."
columns(matrix) = [matrix[:, k] for k in axes(matrix, 2)]

"""
    march_edges(vertices, faces; step) -> (; le, te, point, tangent)

Cut the mesh at mid-span and march the leading edge outward from there in both directions
in steps of the arc length `step`. Returns, ordered along the span, the LE/TE points, each
cut's plane origin, and the LE tangent. Build the airfoil for a chosen station with
[`build_section`](@ref).
"""
function march_edges(vertices, faces; step)
    count = Ref{Cint}(0)
    le, te, point, tangent = (Matrix{Float64}(undef, 3, MAX_STATIONS) for _ in 1:4)
    with_mesh(vertices, faces) do mesh
        checked(@ccall library.vsm_march_edges(
            mesh::Ref{SurfaceMesh}, step::Cdouble, MAX_STATIONS::Cint, count::Ref{Cint},
            le::Ptr{Cdouble}, te::Ptr{Cdouble}, point::Ptr{Cdouble},
            tangent::Ptr{Cdouble})::Cint)
    end
    found = 1:count[]
    return (; le=columns(le[:, found]), te=columns(te[:, found]),
            point=columns(point[:, found]), tangent=columns(tangent[:, found]))
end

"""
    build_section(vertices, faces, le, te, point, tangent) -> section or nothing

Slice the mesh at one marched station ([`airfoil_frame`](@ref) drops the chordwise
tilt) and project it, producing the full
`(; LE_point, TE_point, span_dir, contour3d, x_airfoil, y_airfoil)`, or `nothing`.
"""
function build_section(vertices, faces, le, te, point, tangent)
    ends = map(edge -> Float64.(collect(edge)), (le, te, point, tangent))
    n_outline, n_contour = Ref{Cint}(0), Ref{Cint}(0)
    outline, x, y = zeros(3, 0), Float64[], Float64[]
    slice(capacity) = with_mesh(vertices, faces) do mesh
        outline, x, y = zeros(3, capacity), zeros(capacity), zeros(capacity)
        checked(@ccall library.vsm_slice(
            mesh::Ref{SurfaceMesh}, ends[1]::Ptr{Cdouble}, ends[2]::Ptr{Cdouble},
            ends[3]::Ptr{Cdouble}, ends[4]::Ptr{Cdouble}, capacity::Cint,
            n_outline::Ref{Cint}, outline::Ptr{Cdouble}, n_contour::Ref{Cint},
            x::Ptr{Cdouble}, y::Ptr{Cdouble})::Cint)
        return max(n_outline[], n_contour[])
    end
    needed = slice(4096)
    needed > 4096 && slice(needed)
    n_contour[] == 0 && return nothing
    return (; LE_point=le, TE_point=te, span_dir=airfoil_frame(le, te, tangent)[2],
            contour3d=columns(outline[:, 1:n_outline[]]), x_airfoil=x[1:n_contour[]],
            y_airfoil=y[1:n_contour[]])
end

"""
    airfoil_frame(LE_point, TE_point, span_tangent) -> (x_af, y_af, z_af)

Local airfoil axes for a slice, built so the slice plane contains the chord. With
`x̂ = [1,0,0]` and the LE `span_tangent`: `ẑ = x̂ × span` (up), `ŷ = ẑ × x̂` (spanwise
slice normal — the span projected into the `y`-`z` plane), `x̂_c = ŷ × ẑ` (chord,
oriented LE → TE). Slice the mesh with `y_af`. Returns `nothing` if the span is
parallel to global-x.
"""
function airfoil_frame(LE_point, TE_point, span_tangent)
    ends = map(edge -> Float64.(collect(edge)), (LE_point, TE_point, span_tangent))
    axes = zeros(3, 3)
    checked(@ccall library.vsm_slice_axes(ends[1]::Ptr{Cdouble}, ends[2]::Ptr{Cdouble},
                                          ends[3]::Ptr{Cdouble}, axes::Ptr{Cdouble})::Cint)
    return iszero(axes) ? nothing : (axes[:, 1], axes[:, 2], axes[:, 3])
end

"""
    perpendicular_sections(vertices, faces, n_sections; n_bins=60, rotation=I)

Extract `n_sections` airfoil cross-sections following a curved or swept span. The
leading edge is marched into `n_bins` stations (`march_edges`); the airfoil is
built (`build_section`) at the marched station nearest each of `n_sections` targets
spread evenly over the span ([`station_indices`](@ref)). Each section is
`(; LE_point, TE_point, span_dir, contour3d, x_airfoil, y_airfoil)`.

Stations closed to a point at the tips are skipped, and `wingtip_distance` [m]
insets the outermost sections a further spanwise length.

The slicer assumes `x` = chordwise, `y` = spanwise, `z` = up. Pass a `3×3` rotation
matrix to reorient a mesh stored in another convention before slicing.
"""
function perpendicular_sections(vertices, faces, n_sections; n_bins=60, rotation=I,
                                wingtip_distance=0.0)
    rotation === I || (vertices = [rotation * v for v in vertices])
    ys = [v[2] for v in vertices]
    m = march_edges(vertices, faces; step=(maximum(ys) - minimum(ys)) / n_bins)
    out = NamedTuple[]
    for i in station_indices(m, n_sections; wingtip_distance)
        sec = build_section(vertices, faces, m.le[i], m.te[i], m.point[i], m.tangent[i])
        sec === nothing || push!(out, sec)
    end
    return out
end

"""
    station_indices(march, n; wingtip_distance=0.0, min_chord_frac=0.01) -> Vector{Int}

Indices of the [`march_edges`](@ref) stations nearest `n` targets spread evenly over
the spanwise length of the quarter-chord line: its arc length with the chordwise `x`
component dropped. Stations whose chord has closed to less than `min_chord_frac` of
the longest one are left out of that range first, so a wing tapering to a point puts
its outermost sections on the last stations that still have an airfoil to slice. The
remaining first and last targets sit a further `wingtip_distance` [m] inboard.
"""
function station_indices(march, n; wingtip_distance=0.0, min_chord_frac=0.01)
    le, te = Float64.(reduce(hcat, march.le)), Float64.(reduce(hcat, march.te))
    stations = Vector{Cint}(undef, n)
    checked(@ccall library.vsm_spread_stations(
        length(march.le)::Cint, le::Ptr{Cdouble}, te::Ptr{Cdouble}, n::Cint,
        wingtip_distance::Cdouble, min_chord_frac::Cdouble, stations::Ptr{Cint})::Cint)
    return Int.(stations) .+ 1
end
