"""
    @with_kw mutable struct Panel

Represents a panel in a vortex step method simulation. All points and vectors are in the
kite aero body (KA) frame.

# Fields
- `TE_point_1`::MVec3=zeros(MVec3): First trailing edge point
- `LE_point_1`::MVec3=zeros(MVec3): First leading edge point
- `TE_point_2`::MVec3=zeros(MVec3): Second trailing edge point
- `LE_point_2`::MVec3=zeros(MVec3): Second leading edge point
- `chord`::Float64=0: Panel chord length
- `va_vec`::MVec3=zeros(MVec3): apparent wind vector at the panel [m/s]
- `corner_points`::MMatrix{3, 4, Float64}=zeros(MMatrix{3, 4, Float64}: Panel corner points
- `aero_model`::AeroModel=INVISCID: Aerodynamic model type [`AeroModel`](@ref)
- `aero_center::Vector{Float64}`: Panel aerodynamic center
- cl_coeffs::Vector{Float64}=zeros(Float64, 3)
- cd_coeffs::Vector{Float64}=zeros(Float64, 3)
- cm_coeffs::Vector{Float64}=zeros(Float64, 3)
- cl_interp::CL = nothing: lift interpolation (its type is a struct parameter)
- cd_interp::CD = nothing: drag interpolation
- cm_interp::CM = nothing: moment interpolation
- section_aero::SA = nothing: optional surface aero table, see [`SectionAero`](@ref)
- `control_point`::Vector{MVec3}: Panel control point
- `bound_point_1`::Vector{MVec3}: First bound point
- `bound_point_2`::Vector{MVec3}: Second bound point
- `x_airf`::MVec3=zeros(MVec3): Unit vector tangential to chord line
- `y_airf`::MVec3=zeros(MVec3): Unit vector in spanwise direction
- `z_airf`::MVec3=zeros(MVec3): Unit vector, cross product of x_airf and y_airf
- `width`::Float64=0: Panel width
- `trailing_point_1`, `trailing_point_2`: where the trailed vortices leave the wing: the
  corners at the trailing edge, or other points on it where the body's
  [`LegDirection`](@ref) is not `RIB`
- `delta`::T=0: flap trailing-edge deflection [rad]
- `crease_frac`::T=0: chordwise flap-hinge fraction (0–1); 0 disables the plate kink
- `alpha_ref`::Float64=0: centre angle [rad] of the range the polar table covers
- `alpha_window`::Float64=0: half width [rad] the table reaches; 0 = unbounded
- `alpha_knots`::Vector{Float64}=Float64[]: ascending angles [rad] the panel's own table
  holds values at
- `live_shape`::Union{Nothing, KulfanParameters}=nothing: the deformed airfoil the polar was
  generated from
"""
@with_kw mutable struct Panel{T, CL, CD, CM, SA}
    TE_point_1::MVector{3, T} = zeros(MVector{3, T})
    LE_point_1::MVector{3, T} = zeros(MVector{3, T})
    TE_point_2::MVector{3, T} = zeros(MVector{3, T})
    LE_point_2::MVector{3, T} = zeros(MVector{3, T})
    chord::T = zero(T)
    va_vec::MVector{3, T} = zeros(MVector{3, T})
    corner_points::MMatrix{3, 4, T, 12} = zeros(MMatrix{3, 4, T, 12})
    aero_model::AeroModel = INVISCID
    cl_coeffs::Vector{Float64} = zeros(Float64, 3)
    cd_coeffs::Vector{Float64} = zeros(Float64, 3)
    cm_coeffs::Vector{Float64} = zeros(Float64, 3)
    cl_interp::CL = nothing
    cd_interp::CD = nothing
    cm_interp::CM = nothing
    section_aero::SA = nothing
    aero_center::MVector{3, T} = zeros(MVector{3, T})
    control_point::MVector{3, T} = zeros(MVector{3, T})
    bound_point_1::MVector{3, T} = zeros(MVector{3, T})
    bound_point_2::MVector{3, T} = zeros(MVector{3, T})
    x_airf::MVector{3, T} = zeros(MVector{3, T})
    y_airf::MVector{3, T} = zeros(MVector{3, T})
    z_airf::MVector{3, T} = zeros(MVector{3, T})
    width::T = zero(T)
    trailing_point_1::MVector{3, T} = zeros(MVector{3, T})
    trailing_point_2::MVector{3, T} = zeros(MVector{3, T})
    delta::T = zero(T)
    crease_frac::T = zero(T)
    alpha_ref::Float64 = 0.0
    alpha_window::Float64 = 0.0
    alpha_knots::Vector{Float64} = Float64[]
    live_shape::Union{Nothing, KulfanParameters} = nothing
end

"""
    Panel{T}(; kwargs...)

Construct an empty (INVISCID) panel: the interpolation fields default to `nothing`, so
their type parameters are `Nothing`. Panels backed by polars are built with concrete
interpolation parameters via [`panel_interp_types`](@ref).
"""
Panel{T}(; kwargs...) where {T} = Panel{T, Nothing, Nothing, Nothing, Nothing}(; kwargs...)

"""
    ScanKnots(data)

Polar angles that a lookup scans rather than bisects. `Interpolations` finds a gridded
knot with `searchsortedfirst`, which dispatches on the knot vector, so a short table can
choose the search that suits it: below `SCAN_KNOT_MAX` a linear scan over contiguous
memory beats a binary search's mispredicted branches, and above it loses badly. Wraps
its vector rather than copying it, so the angles stay writable in place.
"""
struct ScanKnots <: AbstractVector{Float64}
    data::Vector{Float64}
end

"Longest table a linear knot scan still beats a binary search on."
const SCAN_KNOT_MAX = 24

Base.size(knots::ScanKnots) = size(knots.data)
Base.@propagate_inbounds Base.getindex(knots::ScanKnots, i::Int) = knots.data[i]
Base.IndexStyle(::Type{ScanKnots}) = IndexLinear()

@inline function Base.searchsortedfirst(knots::ScanKnots, x, ::Base.Order.ForwardOrdering)
    @inbounds for i in eachindex(knots.data)
        knots.data[i] >= x && return i
    end
    return length(knots.data) + 1
end

"""
    polar_knots(alphas) -> AbstractVector

The angles of a 1D polar in the container whose knot search fits its length, see
[`ScanKnots`](@ref).
"""
polar_knots(alphas::Vector{Float64}) =
    length(alphas) <= SCAN_KNOT_MAX ? ScanKnots(alphas) : alphas

"""
    build_interps(section_1, section_2, remove_nan) -> (cl, cd, cm, section_aero)

Build the averaged aerodynamic interpolations for the panel between two sections.
Returns `(cl_interp, cd_interp, cm_interp, section_aero)`, each `nothing` for models
that do not use it (INVISCID, POLY). They hold their end values (`Flat`) past the alpha
range and extrapolate linearly (`Line`) over delta. The concrete return types parameterise
[`Panel`](@ref), see [`panel_interp_types`](@ref).
"""
function build_interps(section_1::Section, section_2::Section, remove_nan)
    am = section_1.aero_model
    cl_i = cd_i = cm_i = nothing
    if am in (POLAR_VECTORS, POLAR_MATRICES)
        extrap_flat = remove_nan ? Flat() : NaN
        aero_1 = section_1.aero_data
        aero_2 = section_2.aero_data
        if am == POLAR_VECTORS
            (aero_1 isa Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64},
                Vector{Float64}} &&
             aero_2 isa Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64},
                 Vector{Float64}}) ||
                throw(ArgumentError(
                    "POLAR_VECTORS requires aero_data = (alpha, cl, cd, cm) vectors."))
            all(size.(aero_1) .== size.(aero_2)) ||
                throw(ArgumentError("Polar data must have same shape"))
            (length(aero_1[1]) == length(aero_2[1]) &&
             all(isapprox.(diff(aero_1[1]), diff(aero_2[1])))) ||
                throw(ArgumentError("Alpha steps must be identical."))
            alphas = Vector{Float64}(aero_1[1])
            cl = Vector{Float64}((aero_1[2] .+ aero_2[2]) ./ 2)
            cd = Vector{Float64}((aero_1[3] .+ aero_2[3]) ./ 2)
            cm = Vector{Float64}((aero_1[4] .+ aero_2[4]) ./ 2)
            knots = polar_knots(alphas)
            cl_i = linear_interpolation(knots, cl; extrapolation_bc=extrap_flat)
            cd_i = linear_interpolation(knots, cd; extrapolation_bc=extrap_flat)
            cm_i = linear_interpolation(knots, cm; extrapolation_bc=extrap_flat)
        else
            (aero_1 isa Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64},
                Matrix{Float64}, Matrix{Float64}} &&
             aero_2 isa Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64},
                 Matrix{Float64}, Matrix{Float64}}) ||
                throw(ArgumentError(
                    "POLAR_MATRICES requires aero_data = (alpha, delta, cl, cd, cm)."))
            all(size.(aero_1) .== size.(aero_2)) ||
                throw(ArgumentError("Polar data must have same shape"))
            (length(aero_1[1]) == length(aero_2[1]) &&
             all(isapprox.(diff(aero_1[1]), diff(aero_2[1])))) ||
                throw(ArgumentError("Alpha steps must be identical."))
            (length(aero_1[2]) == length(aero_2[2]) &&
             all(isapprox.(diff(aero_1[2]), diff(aero_2[2])))) ||
                throw(ArgumentError("Delta steps must be identical."))
            alphas = Vector{Float64}(aero_1[1])
            deltas = Vector{Float64}(aero_1[2])
            cl = Matrix{Float64}((aero_1[3] .+ aero_2[3]) ./ 2)
            cd = Matrix{Float64}((aero_1[4] .+ aero_2[4]) ./ 2)
            cm = Matrix{Float64}((aero_1[5] .+ aero_2[5]) ./ 2)
            beyond = remove_nan ? (Flat(), Line()) : NaN
            cl_i = linear_interpolation((alphas, deltas), cl; extrapolation_bc=beyond)
            cd_i = linear_interpolation((alphas, deltas), cd; extrapolation_bc=beyond)
            cm_i = linear_interpolation((alphas, deltas), cm; extrapolation_bc=beyond)
        end
    end
    aero = nothing
    if section_1.section_aero !== nothing
        a1, a2 = section_1.section_aero, section_2.section_aero
        aero = SectionAero(a1.alpha_range, a1.delta_range,
            (a1.x .+ a2.x) ./ 2, (a1.y .+ a2.y) ./ 2,
            (a1.cp .+ a2.cp) ./ 2, (a1.cf .+ a2.cf) ./ 2)
    end
    return cl_i, cd_i, cm_i, aero
end

"""
    panel_interp_types(section, remove_nan) -> (CL, CD, CM, CP)

Field types for a [`Panel`](@ref) whose aero model matches `section`. Since a wing has
one aero model, every panel shares these, so `Vector{Panel{...}}` is concretely typed.
"""
function panel_interp_types(section::Section, remove_nan)
    cl, cd, cm, cp = build_interps(section, section, remove_nan)
    return (Union{Nothing, typeof(cl)}, Union{Nothing, typeof(cd)},
            Union{Nothing, typeof(cm)}, Union{Nothing, typeof(cp)})
end

function init_aero!(panel::Panel, section_1::Section, section_2::Section;
                    remove_nan = true)
    panel.aero_model = section_1.aero_model
    panel.alpha_ref, panel.alpha_window = 0.0, 0.0
    panel.live_shape = nothing
    section_1.aero_model == section_2.aero_model ||
        throw(ArgumentError("Both sections must have the same aero model, not " *
            "$(section_1.aero_model) and $(section_2.aero_model)"))
    if panel.aero_model == POLY
        c1, c2 = section_1.aero_data, section_2.aero_data
        (c1 isa NTuple{3, Vector{Float64}} && c2 isa NTuple{3, Vector{Float64}}) ||
            throw(ArgumentError(
                "POLY requires aero_data = (cl_coeffs, cd_coeffs, cm_coeffs)."))
        panel.cl_coeffs = (c1[1] .+ c2[1]) ./ 2
        panel.cd_coeffs = (c1[2] .+ c2[2]) ./ 2
        panel.cm_coeffs = (c1[3] .+ c2[3]) ./ 2
    elseif !(panel.aero_model in (POLAR_VECTORS, POLAR_MATRICES, INVISCID))
        throw(ArgumentError("Unsupported aero model: $(panel.aero_model)"))
    end
    panel.cl_interp, panel.cd_interp, panel.cm_interp, panel.section_aero =
        build_interps(section_1, section_2, remove_nan)
    return nothing
end

"""
    window_alpha(panel, alpha)

`alpha` [rad] clamped into the range the panel's polar was built over. A table generated
over a window around one angle of attack says nothing past its ends, so it is held at its
end values rather than extrapolated out of them; `alpha_window` of `0` means unbounded and
leaves `alpha` alone, which is what a full-range polar wants.
"""
@inline function window_alpha(panel::Panel, alpha)
    panel.alpha_window > 0 || return alpha
    return clamp(alpha, panel.alpha_ref - panel.alpha_window,
                 panel.alpha_ref + panel.alpha_window)
end

set_polar!(panel::Panel{<:Any, Nothing}, alphas, cl, cd, cm; shape=nothing) =
    throw(ArgumentError("set_polar! needs a panel that carries interpolations. This one " *
        "was built without them (INVISCID or POLY sections); build the wing from " *
        "POLAR_VECTORS sections so its panels have the interpolation types."))

"""
    set_polar!(panel, alphas, cl, cd, cm; shape=nothing)

Rewrite a panel's polar table with values at `alphas` [rad], ascending, and rebuild its
interpolations. The table keeps the shape the panel was built with: a `POLAR_VECTORS`
panel takes the angles as they are, and a `POLAR_MATRICES` panel takes them at every
`delta` it already spans, since a regenerated polar carries its deflection as shape
rather than as a flap angle and so says the same thing at each. The panel's `alpha_ref`
and `alpha_window` are taken from the angles, so a table covering only a window around one
angle is held at its ends rather than extrapolated past them (see [`window_alpha`](@ref)).

Written in place: the knots and the three value vectors reuse the panel's own
`alpha_knots` and `cl_coeffs`/`cd_coeffs`/`cm_coeffs` storage whenever the sample count is
unchanged ([`polar_column!`](@ref)), and the interpolations read that storage rather than
a copy of it, so writing it is the whole update and the interpolation objects stay put
([`refresh_polar!`](@ref)). Only a table that changes shape is rebuilt. Values may be
views into a caller's own buffers; nothing here holds on to them.

`shape` is the [`KulfanParameters`](@ref) the values were generated from, stored on the
panel as `live_shape` so a panel's polar and the shape behind it are set together and
cannot drift apart. The panel holds the shape itself, not a copy, so a source that
rewrites one in place has already updated every panel flying it.
"""
function set_polar!(panel::Panel, alphas, cl, cd, cm; shape=nothing)
    length(alphas) == length(cl) == length(cd) == length(cm) ||
        throw(ArgumentError("A polar table needs one value per angle; got " *
            "$(length(alphas)) angles and $(length(cl))/$(length(cd))/" *
            "$(length(cm)) values."))
    length(alphas) >= 2 ||
        throw(ArgumentError("A polar table needs at least two angles."))
    issorted(alphas) ||
        throw(ArgumentError("A polar table needs ascending angles."))
    panel.aero_model = polar_model(panel.cl_interp)
    panel.alpha_ref = (alphas[1] + alphas[end]) / 2
    panel.alpha_window = (alphas[end] - alphas[1]) / 2
    panel.live_shape = shape
    panel.alpha_knots = polar_column!(panel.alpha_knots, alphas)
    panel.cl_coeffs = polar_column!(panel.cl_coeffs, cl)
    panel.cd_coeffs = polar_column!(panel.cd_coeffs, cd)
    panel.cm_coeffs = polar_column!(panel.cm_coeffs, cm)
    cl_interp = refresh_polar!(panel.cl_interp, panel.alpha_knots, panel.cl_coeffs)
    cd_interp = refresh_polar!(panel.cd_interp, panel.alpha_knots, panel.cd_coeffs)
    cm_interp = refresh_polar!(panel.cm_interp, panel.alpha_knots, panel.cm_coeffs)
    cl_interp === panel.cl_interp || (panel.cl_interp = cl_interp)
    cd_interp === panel.cd_interp || (panel.cd_interp = cd_interp)
    cm_interp === panel.cm_interp || (panel.cm_interp = cm_interp)
    return nothing
end

"""
    polar_column!(stored, values) -> Vector{Float64}

One column of a rewritten polar table in the panel's own `stored` vector, which is
returned, or in a fresh vector when the sample count has changed — the one case a
rewritten table has to grow, and the one that costs the panel's interpolations a rebuild.
"""
function polar_column!(stored::Vector{Float64}, values)
    length(stored) == length(values) || return collect(Float64, values)
    stored .= values
    return stored
end

"""
    refresh_polar!(old, knots, values) -> Extrapolation

An interpolation reading `knots` and `values` themselves, carrying `old`'s extrapolation
and knot container so it keeps the type the panel's field was parameterised with.
`interpolate!` takes both arrays by reference, so once an interpolation reads a panel's
own storage, writing that storage is the whole update and there is nothing to rebuild.
A table that changes shape is rebuilt once, and reads in place from then on. The two
dimensional form spreads the angles over every `delta` the panel spans.
"""
function refresh_polar!(old::E, knots, values
                       ) where {E <: Interpolations.Extrapolation{<:Any, 1}}
    reads_from(old.itp.knots[1], knots) && old.itp.coefs === values && return old
    return extrapolate(interpolate!((same_knots(old.itp.knots[1], knots),), values,
                                    Gridded(Linear())), old.et)::E
end

function refresh_polar!(old::E, knots, values
                       ) where {E <: Interpolations.Extrapolation{<:Any, 2}}
    deltas = old.itp.knots[2]
    coefs = old.itp.coefs
    if reads_from(old.itp.knots[1], knots) && size(coefs) == (length(knots), length(deltas))
        for column in axes(coefs, 2)
            @views coefs[:, column] .= values
        end
        return old
    end
    return extrapolate(interpolate!((same_knots(old.itp.knots[1], knots), deltas),
                                    repeat(values, 1, length(deltas)),
                                    Gridded(Linear())), old.et)::E
end

"Whether an interpolation's knot container is a view of `knots` rather than a copy."
reads_from(container::ScanKnots, knots) = container.data === knots
reads_from(container::AbstractVector, knots) = container === knots

"The angles in the container the panel's interpolations were parameterised with."
same_knots(::ScanKnots, knots) = ScanKnots(knots)
same_knots(::AbstractVector, knots) = knots

"""
    polar_model(interp) -> AeroModel

The model a rewritten table leaves the panel on: the one its interpolations were built
with, since their shape is fixed by the panel's type.
"""
polar_model(::Interpolations.Extrapolation{<:Any, 1}) = POLAR_VECTORS
polar_model(::Interpolations.Extrapolation{<:Any, 2}) = POLAR_MATRICES

"""
    reinit!(panel, section_1, section_2, panel_props::PanelProperties, i, delta;
            init_aero=true, remove_nan=true, flip=false)

Set `panel` to panel `i` of `panel_props`, which lies between `section_1` and `section_2`,
with the trailing-edge deflection `delta` [rad], and with `init_aero` its polars to the mean
of theirs.

`flip` swaps the sections so `y_airf` points along `+spanwise_direction` and `z_airf` to the
airfoil upper surface, making the aero independent of section ordering. The caller owns it
and must not derive it from the live geometry, which would invert normals mid-run;
[`reinit!(::BodyAerodynamics)`](@ref) decides it once per wing.
"""
function reinit!(panel::Panel, section_1::Section, section_2::Section,
        panel_props::PanelProperties, i, delta; init_aero=true, remove_nan=true,
        flip::Bool=false)
    bound_point_1 = matrix_row(panel_props.bound_points_1, i)
    bound_point_2 = matrix_row(panel_props.bound_points_2, i)
    if flip
        section_1, section_2 = section_2, section_1
        bound_point_1, bound_point_2 = bound_point_2, bound_point_1
    end
    orient = flip ? -1 : 1
    panel.LE_point_1 .= section_1.LE_point
    panel.TE_point_1 .= section_1.TE_point
    panel.LE_point_2 .= section_2.LE_point
    panel.TE_point_2 .= section_2.TE_point
    panel.corner_points[:, 1] .= panel.LE_point_1
    panel.corner_points[:, 2] .= panel.TE_point_1
    panel.corner_points[:, 3] .= panel.TE_point_2
    panel.corner_points[:, 4] .= panel.LE_point_2
    panel.trailing_point_1 .= panel.TE_point_1
    panel.trailing_point_2 .= panel.TE_point_2
    panel.bound_point_1 .= bound_point_1
    panel.bound_point_2 .= bound_point_2
    panel.aero_center .= matrix_row(panel_props.aero_centers, i)
    panel.control_point .= matrix_row(panel_props.control_points, i)
    panel.x_airf .= matrix_row(panel_props.x_airf, i)
    panel.y_airf .= orient .* matrix_row(panel_props.y_airf, i)
    panel.z_airf .= orient .* matrix_row(panel_props.z_airf, i)
    panel.chord = panel_props.chords[i]
    panel.width = panel_props.widths[i]
    panel.delta = delta
    init_aero && init_aero!(panel, section_1, section_2; remove_nan)
    return nothing
end

"""
    panel_axes(panel::Panel)

The panel's stored airfoil frame and size in the shape [`panel_axes`](@ref)
returns, so a panel built by the geometry pass feeds the same functions as one built
straight from section points.
"""
@inline panel_axes(panel::Panel) =
    (x_airf = SVector{3}(panel.x_airf), y_airf = SVector{3}(panel.y_airf),
     z_airf = SVector{3}(panel.z_airf), chord = panel.chord,
     width = panel.width)

"""
    calculate_relative_alpha_and_relative_velocity(panel::Panel,
        induced_velocity::Vector{Float64})

Calculate the relative angle of attack and relative velocity of the panel.

# Arguments
- `panel::Panel`: The panel object
- `induced_velocity::Vector{Float64}`: Induced velocity at the control point

# Returns
- `Tuple{Float64,Vector{Float64}}`: Tuple containing:
  - alpha: Relative angle of attack of the panel (in radians)
  - relative_velocity: Relative velocity vector of the panel
"""
function calculate_relative_alpha_and_relative_velocity(
    panel::Panel{T},
    induced_velocity::AbstractVector{T}
) where T
    flow = panel_inflow(panel_axes(panel), panel.va_vec, panel.va_vec, induced_velocity)
    return flow.alpha, flow.v_eff
end

"""
    calculate_cl(panel::Panel, alpha)
    calculate_cl(panel::Panel, alpha, delta)

Calculate lift coefficient for given angle of attack `alpha` [rad]. The 3-arg
form evaluates the `(α, δ)` polar (`POLAR_MATRICES`) at the passed flap
deflection `delta` [rad] instead of the panel's stored `delta`; the 2-arg form
forwards with `panel.delta`. Other aero models ignore `delta`.

# Returns
- `Float64`: Lift coefficient (Cl)
"""
calculate_cl(panel::Panel, alpha) = calculate_cl(panel, alpha, panel.delta)
function calculate_cl(panel::Panel{Tp}, alpha::Ta, delta::Td) where {Tp, Ta, Td}
    R = promote_type(Tp, Ta, Td)
    isnan(alpha) && return R(NaN)
    alpha = window_alpha(panel, alpha)
    if panel.aero_model == POLY
        cl = evalpoly(rad2deg(alpha), panel.cl_coeffs)
        if abs(alpha) > POLY_STALL_ANGLE
            cl = 2 * cos(alpha) * sin(alpha)^2
        end
        return R(cl)
    elseif panel.aero_model == INVISCID
        return R(2π * alpha)
    end
    interp = panel.cl_interp
    interp === nothing &&
        throw(ArgumentError("cl_interp is not initialized for $(panel.aero_model)."))
    return panel.aero_model == POLAR_VECTORS ? R(interp(alpha)) :
                                               R(interp(alpha, delta))
end


"""
    calculate_cd(panel::Panel, alpha)
    calculate_cd(panel::Panel, alpha, delta)

Calculate the drag coefficient for the given angle of attack. The 3-arg form
evaluates the `(α, δ)` polar at the passed flap deflection `delta`; see
[`calculate_cl`](@ref).
"""
calculate_cd(panel::Panel, alpha) = calculate_cd(panel, alpha, panel.delta)
function calculate_cd(panel::Panel{Tp}, alpha::Ta, delta::Td) where {Tp, Ta, Td}
    R = promote_type(Tp, Ta, Td)
    isnan(alpha) && return R(NaN)
    alpha = window_alpha(panel, alpha)
    if panel.aero_model == POLY
        if abs(alpha) > POLY_STALL_ANGLE  # Outside ±20 degrees
            return R(2 * sin(alpha)^3)
        end
        return R(evalpoly(rad2deg(alpha), panel.cd_coeffs))
    elseif panel.aero_model in (POLAR_VECTORS, POLAR_MATRICES)
        cd_interp = panel.cd_interp
        cd_interp === nothing &&
            throw(ArgumentError("cd_interp is not initialized for $(panel.aero_model)."))
        return panel.aero_model == POLAR_VECTORS ? R(cd_interp(alpha)) :
                                                   R(cd_interp(alpha, delta))
    elseif !(panel.aero_model == INVISCID)
        throw(ArgumentError("Unsupported aero model: $(panel.aero_model)"))
    end
    return zero(R)
end

"""
    calculate_cm(panel::Panel, alpha)
    calculate_cm(panel::Panel, alpha, delta)

Calculate the pitching-moment coefficient for the given angle of attack. The
3-arg form evaluates the `(α, δ)` polar at the passed flap deflection `delta`;
see [`calculate_cl`](@ref).
"""
calculate_cm(panel::Panel, alpha) = calculate_cm(panel, alpha, panel.delta)
function calculate_cm(panel::Panel{Tp}, alpha::Ta, delta::Td) where {Tp, Ta, Td}
    R = promote_type(Tp, Ta, Td)
    isnan(alpha) && return R(NaN)
    alpha = window_alpha(panel, alpha)
    if panel.aero_model == POLY
        return R(evalpoly(rad2deg(alpha), panel.cm_coeffs))
    elseif panel.aero_model in (POLAR_VECTORS, POLAR_MATRICES)
        cm_interp = panel.cm_interp
        cm_interp === nothing &&
            throw(ArgumentError("cm_interp is not initialized for $(panel.aero_model)."))
        return panel.aero_model == POLAR_VECTORS ? R(cm_interp(alpha)) :
                                                   R(cm_interp(alpha, delta))
    elseif !(panel.aero_model == INVISCID)
        throw(ArgumentError("Unsupported aero model: $(panel.aero_model)"))
    end
    return zero(R)
end

"""
    calculate_cd_cm(panel::Panel, alpha)

Calculate drag and moment coefficients for the given angle of attack
([`calculate_cd`](@ref) and [`calculate_cm`](@ref)).
"""
calculate_cd_cm(panel::Panel{Tp}, alpha::Ta) where {Tp, Ta} =
    (calculate_cd(panel, alpha), calculate_cm(panel, alpha))

"""
    calculate_filaments_for_plotting(panel::Panel)

The vortex filaments of `panel` as tuples of start, end and colour: the bound vortex, its
two legs to the trailing edge, and two chords of each half of the wake along `panel.va_vec`.
"""
function calculate_filaments_for_plotting(panel::Panel)
    points = (panel.bound_point_1, panel.bound_point_2, panel.trailing_point_1,
        panel.trailing_point_2)
    bound_1, bound_2, trailing_1, trailing_2 = Vector{Float64}.(points)
    wake = Vector{Float64}(2 * panel.chord .* normalize(panel.va_vec))
    return [(bound_2, bound_1, "magenta"), (bound_1, trailing_1, "green"),
        (trailing_2, bound_2, "green"), (trailing_1, trailing_1 .+ wake, "orange"),
        (trailing_2 .+ wake, trailing_2, "red")]
end

# ---- polars for the library ----

"""
    polar_arrays!(polar::PolarArrays, panel::Panel) -> polar

Write into `polar` the coefficients of `panel` over the angle of attack at its `delta`, as
[`calculate_cl`](@ref) and its companions evaluate them, for the library.
"""
function polar_arrays!(polar::PolarArrays, panel::Panel)
    if panel.aero_model == INVISCID
        resize_polar!(polar, 0, 2)
        polar.cl .= (0.0, 2π)
        polar.cd .= 0.0
        polar.cm .= 0.0
        return polar
    elseif panel.aero_model == POLY
        return polynomial_arrays!(polar, panel)
    end
    (; cl_interp, cd_interp, cm_interp) = panel
    isnothing(cl_interp) && throw(ArgumentError(
        "the polars of a panel are not initialized for $(panel.aero_model)."))
    alphas = knot_values(first(cl_interp.itp.knots))
    # a table says nothing beyond its angles unless it is held at its ends
    is_open = cl_interp isa Interpolations.FilledExtrapolation && panel.alpha_window == 0
    before, n = is_open ? 1 : 0, length(alphas)
    n_slabs = panel.aero_model == POLAR_MATRICES ? slab_count(typeof(panel.delta)) : 1
    resize_polar!(polar, n + 2before, n + 2before, n_slabs)
    if is_open
        polar.alpha[1], polar.alpha[end] = prevfloat(alphas[1]), nextfloat(alphas[end])
        for values in (polar.cl, polar.cd, polar.cm)
            fill!(values, NaN)
        end
    end
    copyto!(polar.alpha, before + 1, alphas, 1, n)
    copy_table!(polar.cl, cl_interp, panel.delta, before)
    copy_table!(polar.cd, cd_interp, panel.delta, before)
    copy_table!(polar.cm, cm_interp, panel.delta, before)
    return polar
end

"""
    copy_table!(values, interp, delta, before)

Write what `interp` holds at its angles of attack, at the deflection `delta` where it has
any, into the rows of the packed `values` after the first `before`.
"""
function copy_table!(values, interp::Interpolations.AbstractExtrapolation{<:Any, 1}, delta,
        before)
    copyto!(values, before + 1, interp.itp.coefs, 1, length(interp.itp.coefs))
    return nothing
end
function copy_table!(values, interp::Interpolations.AbstractExtrapolation{<:Any, 2}, delta,
        before)
    table, deltas = interp.itp.coefs, interp.itp.knots[2]
    column = clamp(searchsortedfirst(deltas, delta) - 1, 1, length(deltas) - 1)
    share = (delta - deltas[column]) / (deltas[column + 1] - deltas[column])
    if interp isa Interpolations.FilledExtrapolation &&
            !(first(deltas) <= delta <= last(deltas))
        share *= NaN
    end
    for i in axes(table, 1)
        store!(values, before + i,
            table[i, column] + share * (table[i, column + 1] - table[i, column]))
    end
    return nothing
end

"The angles of a polar's knots as a plain vector."
knot_values(knots::ScanKnots) = knots.data
knot_values(knots::Vector{Float64}) = knots

"Angle [rad] past which a `POLY` panel is stalled."
const POLY_STALL_ANGLE = π / 9

"""
    polynomial_arrays!(polar::PolarArrays, panel::Panel) -> polar

A `POLY` panel's coefficients per power of an angle in radians.
"""
function polynomial_arrays!(polar::PolarArrays, panel::Panel)
    (; cl_coeffs, cd_coeffs, cm_coeffs) = panel
    n = max(length(cl_coeffs), length(cd_coeffs), length(cm_coeffs))
    resize_polar!(polar, 0, n; stall_angle=POLY_STALL_ANGLE)
    for (values, per_degree) in
            ((polar.cl, cl_coeffs), (polar.cd, cd_coeffs), (polar.cm, cm_coeffs))
        for i in 1:n
            values[i] = i > length(per_degree) ? 0.0 : per_degree[i] * rad2deg(1)^(i - 1)
        end
    end
    return polar
end
