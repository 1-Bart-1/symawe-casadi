# The compiled solver, `include/vortex_step_method.h`, on arrays that hold the values and
# then their derivatives, slab by slab. An array of `ForwardDiff.Dual`s, or of duals of
# them, is packed into such an array with its partials as the directions, one of `Float64`s
# into an array without any.

const library = libvortex_step_method

const UNIFORM_SPACING, COSINE_SPACING, SPLIT_SPACING = Cint.(0:2)
const WHOLE_RINGS, RINGS_WITHOUT_BOUND, RINGS_WITHOUT_OWN_2D = Cint.(0:2)

"""
    SolverError(msg)

Thrown where the compiled solver refuses what it is given.
"""
struct SolverError <: Exception
    msg::String
end
Base.showerror(io::IO, failure::SolverError) = print(io, failure.msg)

"""
    checked(status, failure=SolverError)

Throw as a `failure` what the library reports of a call that returned the `status` of one.
"""
checked(status, failure=SolverError) = status == 0 ? nothing :
    throw(failure(unsafe_string(@ccall library.vsm_last_error()::Cstring)))

# ---- numbers and their derivatives ----

"""`vsm_directions`."""
struct Directions
    first::Cint
    second::Cint
end

"""
    directions_of(T) -> Directions

The directions the library follows derivatives in for numbers of type `T`: none for
`Float64`, one per partial for a `ForwardDiff.Dual` of it, and for a dual of such duals
those of the inner one and then those of the outer one.
"""
directions_of(::Type{Float64}) = Directions(0, 0)
directions_of(::Type{ForwardDiff.Dual{Tag, Float64, N}}) where {Tag, N} = Directions(N, 0)
directions_of(::Type{<:ForwardDiff.Dual{<:Any, ForwardDiff.Dual{Tag, Float64, N}, M}}
    ) where {Tag, N, M} = Directions(N, M)
directions_of(::Type{T}) where {T} = throw(ArgumentError(
    "the solver works on Float64 and on ForwardDiff duals of it up to second " *
    "derivatives, not on $T"))

"How many slabs, one of values included, the numbers of type `T` take."
slab_count(::Type{Float64}) = 1
slab_count(::Type{ForwardDiff.Dual{Tag, V, N}}) where {Tag, V, N} = (1 + N) * slab_count(V)

"The value of a `number` without any of its derivatives."
plain_value(number::Real) = Float64(number)
plain_value(number::ForwardDiff.Dual) = plain_value(ForwardDiff.value(number))

"""
    store!(packed, i, number)

Write number `i` of a `packed` array with its derivatives, see [`pack!`](@ref). One without
any is a constant in all the directions of the array.
"""
@inline function store!(packed, i, number::Real)
    packed[i, 1] = number
    for slab in 2:size(packed, 2)
        packed[i, slab] = 0.0
    end
    return nothing
end
@inline function store!(packed, i, number::T) where {T <: ForwardDiff.Dual}
    slab_count(T) == size(packed, 2) || throw(DimensionMismatch(
        "a number of $(slab_count(T)) slabs in an array of $(size(packed, 2))"))
    return store_slabs!(packed, i, number, 1)
end

@inline store_slabs!(packed, i, number::Real, slab) = (packed[i, slab] = number; nothing)
@inline function store_slabs!(packed, i, number::ForwardDiff.Dual{Tag, V, N}, slab
        ) where {Tag, V, N}
    store_slabs!(packed, i, ForwardDiff.value(number), slab)
    for k in 1:N
        store_slabs!(packed, i, ForwardDiff.partials(number, k), slab + k * slab_count(V))
    end
    return nothing
end

"""
    packed_number(T, packed, i)

Number `i` of a `packed` array as a `T`, see [`pack`](@ref).
"""
@inline packed_number(::Type{Float64}, packed, i, slab=1) = packed[i, slab]
@inline packed_number(::Type{ForwardDiff.Dual{Tag, V, N}}, packed, i, slab=1
        ) where {Tag, V, N} =
    ForwardDiff.Dual{Tag}(packed_number(V, packed, i, slab),
        ntuple(k -> packed_number(V, packed, i, slab + k * slab_count(V)), Val(N)))

@inline packed_vector(::Type{T}, packed, i) where {T} =
    SVector{3, T}(ntuple(axis -> packed_number(T, packed, 3(i - 1) + axis), Val(3)))

"""
    pack!(packed, numbers) -> packed

Write `numbers` as the library takes them: a column of values and one per direction of
their derivatives.
"""
function pack!(packed, numbers)
    for (i, number) in enumerate(numbers)
        store!(packed, i, number)
    end
    return packed
end

"""
    pack(array)
    pack(T, numbers)

[`pack!`](@ref) one number or more into a new array for the type `T`, that of the `array`
where none is given.
"""
pack(::Type{T}, numbers) where {T} = pack!(empty_pack(T, length(numbers)), numbers)
pack(array::AbstractArray) = pack(eltype(array), array)

"""
    pack_vectors!(packed, vector, items) -> packed

[`pack!`](@ref) the 3-vectors `vector(item)` of `items`.
"""
function pack_vectors!(packed, vector::F, items) where {F}
    for (i, item) in enumerate(items), axis in 1:3
        store!(packed, 3(i - 1) + axis, vector(item)[axis])
    end
    return packed
end
pack_vectors(vector, items) = pack_vectors!(
    empty_pack(eltype(vector(first(items))), 3length(items)), vector, items)

"Whether some partial of `number` is not zero."
has_derivatives(number::Real) = false
has_derivatives(number::ForwardDiff.Dual) =
    has_derivatives(ForwardDiff.value(number)) || !all(iszero, ForwardDiff.partials(number))

"""
    without_derivatives(what, number)

The value of a `number` the library takes without derivatives, or an `ArgumentError` naming
`what` it is where some partial of it is not zero.
"""
function without_derivatives(what, number)
    has_derivatives(number) && throw(ArgumentError(
        "the solver cannot follow derivatives with respect to $what"))
    return plain_value(number)
end

"""
    pack_span(direction, arrays, part=0)

The `direction` of a span in `arrays`, which the library takes
[`without_derivatives`](@ref).
"""
function pack_span(direction, arrays, part=0)
    packed = arrays(:span, 3, part)
    for axis in 1:3
        store!(packed, axis, without_derivatives("the direction of the span", direction[axis]))
    end
    return packed
end

"""
    unpack!(array, packed)

Fill `array` with the numbers of a `packed` one, see [`pack!`](@ref).
"""
function unpack!(array::AbstractArray{T}, packed) where {T}
    for (place, i) in zip(eachindex(array), axes(packed, 1))
        array[place] = packed_number(T, packed, i)
    end
    return array
end

empty_pack(::Type{T}, count) where {T} = Matrix{Float64}(undef, count, slab_count(T))

"""
    PackedArrays{T}()

Arrays of packed numbers of type `T` that are kept to be written again:
`arrays(name, count, part=0)` is the one of `count` numbers by that name.
"""
struct PackedArrays{T}
    known::Dict{Tuple{Symbol, Int}, Matrix{Float64}}
end
PackedArrays{T}() where {T} = PackedArrays{T}(Dict{Tuple{Symbol, Int}, Matrix{Float64}}())

function (arrays::PackedArrays{T})(name::Symbol, count, part=0) where {T}
    known = get(arrays.known, (name, part), nothing)
    !isnothing(known) && size(known, 1) == count && return known
    return arrays.known[(name, part)] = empty_pack(T, count)
end

# ---- structures of the interface ----

"""A structure of pointers for the library, together with what they point into."""
struct Rooted{P, S}
    pointers::Base.RefValue{P}
    source::S
end
Base.unsafe_convert(::Type{Ptr{P}}, rooted::Rooted{P}) where {P} =
    Base.unsafe_convert(Ptr{P}, rooted.pointers)

"""`struct vsm_panels`."""
struct PanelPointers
    x::Ptr{Cdouble}
    y::Ptr{Cdouble}
    z::Ptr{Cdouble}
    chord::Ptr{Cdouble}
    width::Ptr{Cdouble}
    aero_centre::Ptr{Cdouble}
    control_point::Ptr{Cdouble}
    bound_1::Ptr{Cdouble}
    bound_2::Ptr{Cdouble}
    te_1::Ptr{Cdouble}
    te_2::Ptr{Cdouble}
end

"""
    PanelArrays{T}

What the library knows of a row of `count` panels of numbers `T`, [`pack`](@ref)ed: the axes
`x`, `y` and `z`, `chord` and `width`, and the points of the horseshoe vortex.
"""
struct PanelArrays{T}
    count::Int
    x::Matrix{Float64}
    y::Matrix{Float64}
    z::Matrix{Float64}
    chord::Matrix{Float64}
    width::Matrix{Float64}
    aero_centre::Matrix{Float64}
    control_point::Matrix{Float64}
    bound_1::Matrix{Float64}
    bound_2::Matrix{Float64}
    te_1::Matrix{Float64}
    te_2::Matrix{Float64}
end

"""
    PanelArrays(T, count)
    PanelArrays(arrays::PackedArrays, count, part=0)

Panels to be written, in new arrays or in those that `arrays` keeps for a `part`.
"""
PanelArrays(::Type{T}, count) where {T} = PanelArrays(PackedArrays{T}(), count)
PanelArrays(arrays::PackedArrays{T}, count, part=0) where {T} = PanelArrays{T}(count,
    arrays(:x, 3count, part), arrays(:y, 3count, part), arrays(:z, 3count, part),
    arrays(:chord, count, part), arrays(:width, count, part),
    arrays(:aero_centre, 3count, part), arrays(:control_point, 3count, part),
    arrays(:bound_1, 3count, part), arrays(:bound_2, 3count, part),
    arrays(:te_1, 3count, part), arrays(:te_2, 3count, part))

panel_arrays(panels::PanelArrays) = (panels.x, panels.y, panels.z, panels.chord,
    panels.width, panels.aero_centre, panels.control_point, panels.bound_1,
    panels.bound_2, panels.te_1, panels.te_2)
Base.cconvert(::Type{Ptr{PanelPointers}}, panels::PanelArrays) =
    Rooted(Ref(PanelPointers(map(pointer, panel_arrays(panels))...)), panels)

"Copy the packed vectors `chosen` of all the packed `vectors` into `selected`."
function select_vectors!(selected, vectors, chosen)
    for slab in axes(vectors, 2), (to, from) in enumerate(chosen), axis in 1:3
        selected[3(to - 1) + axis, slab] = vectors[3(from - 1) + axis, slab]
    end
    return selected
end

"Copy the `chosen` ones of `panels` into `selected`."
function select_panels!(selected::PanelArrays, panels::PanelArrays, chosen)
    foreach(panel_arrays(selected), panel_arrays(panels)) do to, from
        size(from, 1) == panels.count ? copyto!(to, view(from, chosen, :)) :
            select_vectors!(to, from, chosen)
    end
    return selected
end

"""`struct vsm_polar`."""
struct PolarPointers
    n::Cint
    has_derivatives::Cint
    alpha::Ptr{Cdouble}
    cl::Ptr{Cdouble}
    cd::Ptr{Cdouble}
    cm::Ptr{Cdouble}
    stall_angle::Cdouble
end

"""
    PolarArrays

One panel's coefficients for the library: values at the angles `alpha` [rad], or, without
any `alpha`, the factors of the powers of the angle, which hold up to `stall_angle` [rad]
where that is not 0. Columns after the first are derivatives.
"""
@with_kw mutable struct PolarArrays
    alpha::Vector{Float64} = Float64[]
    cl::Matrix{Float64} = zeros(0, 1)
    cd::Matrix{Float64} = zeros(0, 1)
    cm::Matrix{Float64} = zeros(0, 1)
    stall_angle::Float64 = 0.0
end

"""
    resize_polar!(polar::PolarArrays, n_angles, n_values, n_slabs=1; stall_angle=0.0)

Make room in `polar` for that many angles, and coefficients with derivatives.
"""
function resize_polar!(polar::PolarArrays, n_angles, n_values, n_slabs=1; stall_angle=0.0)
    polar.stall_angle = stall_angle
    length(polar.alpha) == n_angles || resize!(polar.alpha, n_angles)
    if size(polar.cl) != (n_values, n_slabs)
        polar.cl, polar.cd, polar.cm = (zeros(n_values, n_slabs) for _ in 1:3)
    end
    return polar
end

"""
    PolarRow(count)

The [`PolarArrays`](@ref) of a row of `count` panels.
"""
struct PolarRow
    polars::Vector{PolarArrays}
    pointers::Vector{PolarPointers}
end
PolarRow(count) =
    PolarRow([PolarArrays() for _ in 1:count], Vector{PolarPointers}(undef, count))

function Base.cconvert(::Type{Ptr{PolarPointers}}, row::PolarRow)
    for (i, polar) in enumerate(row.polars)
        row.pointers[i] = PolarPointers(size(polar.cl, 1), size(polar.cl, 2) > 1,
            isempty(polar.alpha) ? C_NULL : pointer(polar.alpha), pointer(polar.cl),
            pointer(polar.cd), pointer(polar.cm), polar.stall_angle)
    end
    return row
end
Base.unsafe_convert(::Type{Ptr{PolarPointers}}, row::PolarRow) = pointer(row.pointers)

"""`struct vsm_circulation_settings`."""
struct CirculationSettings
    loop::Cint
    max_iterations::Cint
    anderson_iterations::Cint
    newton_iterations::Cint
    tolerance::Cdouble
    smallest_circulation::Cdouble
    atol::Cdouble
    unrelaxed::Cint
    relaxation::Cdouble
    anderson_relaxation::Cdouble
    at_aero_centre::Cint
    damped::Cint
    patience::Cint
    improvement::Cdouble
    anderson_depth::Cint
    anderson_mixing::Cdouble
    pseudo_time_step::Cdouble
    falls_back::Cint
    retried_above::Cdouble
    physical_only::Cint
end

"""
    CirculationSettings(; settings...)

The library's settings of a solve whose loops follow one another as in VortexStepMethod.jl
6.3.1, `VSM_AS_JULIA`, but for the `settings` given.
"""
function CirculationSettings(; settings...)
    default = Ref{CirculationSettings}()
    @ccall library.vsm_default_circulation_settings(2::Cint,
        default::Ptr{CirculationSettings})::Cvoid
    names = fieldnames(CirculationSettings)
    held = NamedTuple{names}(ntuple(i -> getfield(default[], i), Val(length(names))))
    return CirculationSettings(merge(held, values(settings))...)
end

"""`struct vsm_circulation_report`."""
struct CirculationReport
    converged::Cint
    iterations::Cint
    evaluations::Cint
    stagnated::Cint
    change::Cdouble
    loop::Cint
    relaxation::Cdouble
    retried::Cint
    physical::Cint
end

"""`struct vsm_wing_flow`."""
struct FlowPointers
    induction::Ptr{Cdouble}
    inflow::Ptr{Cdouble}
    x::Ptr{Cdouble}
    z::Ptr{Cdouble}
    chord::Ptr{Cdouble}
    width::Ptr{Cdouble}
    polars::Ptr{PolarPointers}
    viscosity::Ptr{Cdouble}
end

"""
    WingFlow(panels, polars, inflow, induction, viscosity)

`panels` with their `polars` in the `inflow` (3 per panel) [m/s], with the velocity
`induction` that unit circulation on each of them causes at their control points, as
[`ring_induction`](@ref) gives it, and the factor of the artificial `viscosity`.
"""
struct WingFlow{T}
    panels::PanelArrays{T}
    polars::PolarRow
    inflow::Matrix{Float64}
    induction::Matrix{Float64}
    viscosity::Matrix{Float64}
end

function Base.cconvert(::Type{Ptr{FlowPointers}}, flow::WingFlow)
    (; panels, inflow, induction, viscosity) = flow
    polars = Base.unsafe_convert(Ptr{PolarPointers},
        Base.cconvert(Ptr{PolarPointers}, flow.polars))
    return Rooted(Ref(FlowPointers(pointer(induction), pointer(inflow), pointer(panels.x),
        pointer(panels.z), pointer(panels.chord), pointer(panels.width), polars,
        pointer(viscosity))), flow)
end

"""`struct vsm_section_loads`."""
struct LoadPointers
    cl::Ptr{Cdouble}
    cd::Ptr{Cdouble}
    cm::Ptr{Cdouble}
    friction_drag::Ptr{Cdouble}
    friction_span::Ptr{Cdouble}
    force::Ptr{Cdouble}
    moment::Ptr{Cdouble}
end

# ---- polars and contours ----

"""`struct vsm_polar_grid`."""
struct PolarGridPointers
    n_alpha::Cint
    n_delta::Cint
    alpha::Ptr{Cdouble}
    delta::Ptr{Cdouble}
    cl::Ptr{Cdouble}
    cd::Ptr{Cdouble}
    cm::Ptr{Cdouble}
end

"A polar without trailing edge deflections, `(alpha, cl, cd, cm)`."
const PolarVectors = NTuple{4, Vector{Float64}}
"A polar over deflections, `(alpha, delta, cl, cd, cm)`."
const PolarMatrices = Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64},
    Matrix{Float64}, Matrix{Float64}}

grid_of((alpha, cl, cd, cm)::PolarVectors) = (alpha, [0.0], cl, cd, cm)
grid_of(polar::PolarMatrices) = polar

"""
    made_polar(make) -> PolarMatrices

The numbers of the table of the library that `make`, given the place for it, makes.
"""
function made_polar(make)
    table = Ref{Ptr{Cvoid}}(C_NULL)
    checked(make(table), ArgumentError)
    try
        grid = Ref{PolarGridPointers}()
        checked(@ccall library.vsm_grid_of(table[]::Ptr{Cvoid},
            grid::Ptr{PolarGridPointers})::Cint)
        (; n_alpha, n_delta, alpha, delta, cl, cd, cm) = grid[]
        tables = map(values -> copy(unsafe_wrap(Array, values, (n_alpha, n_delta))),
            (cl, cd, cm))
        return (copy(unsafe_wrap(Array, alpha, n_alpha)),
            copy(unsafe_wrap(Array, delta, n_delta)), tables...)
    finally
        @ccall library.vsm_free_polar_table(table[]::Ptr{Cvoid})::Cvoid
    end
end

"""
    blend_polars(one, other, share)

`share` of the polar `one` and the rest of `other`, on the angles of both.
"""
function blend_polars(one::P, other::P, share
        ) where {P <: Union{PolarVectors, PolarMatrices}}
    first, second = grid_of(one), grid_of(other)
    alpha, delta, tables... = GC.@preserve first second made_polar() do table
        pointers(grid) = Ref(PolarGridPointers(length(grid[1]), length(grid[2]),
            map(pointer, grid)...))
        @ccall library.vsm_blend_polars(pointers(first)::Ptr{PolarGridPointers},
            pointers(second)::Ptr{PolarGridPointers}, share::Cdouble,
            table::Ptr{Ptr{Cvoid}})::Cint
    end
    return P <: PolarVectors ? (alpha, map(vec, tables)...) : (alpha, delta, tables...)
end

"""
    read_contour(path) -> (x, y)

The nodes of a `.dat` file, its lines that begin with two numbers.
"""
function read_contour(path)
    count = Ref{Cint}(0)
    nodes(x, y) = checked(@ccall(library.vsm_read_contour(path::Cstring, length(x)::Cint,
        count::Ptr{Cint}, x::Ptr{Cdouble}, y::Ptr{Cdouble})::Cint), ArgumentError)
    nodes(Float64[], Float64[])
    x, y = zeros(count[]), zeros(count[])
    nodes(x, y)
    return x, y
end

# ---- geometry ----

"""
    order_sections(le, spanwise) -> Vector{Int}

The indices of sections with the leading edges `le` (3 × n) from the one farthest along
`spanwise` on, each followed by the nearest that is left.
"""
function order_sections(le, spanwise)
    order = zeros(Cint, size(le, 2))
    checked(@ccall(library.vsm_order_sections(length(order)::Cint,
        plain_value.(le)::Ptr{Cdouble}, collect(plain_value.(spanwise))::Ptr{Cdouble},
        order::Ptr{Cint})::Cint), ArgumentError)
    return order .+ 1
end

"""
    lay_sections(le, te, n_panels, spacing, billowing=0) -> (; le, te, left, weight)

The edges of `n_panels + 1` sections over the ones with the edges `le` and `te` (3 × n), and
the given section before each of them with its share.
"""
function lay_sections(le, te, n_panels, spacing, billowing=0.0)
    le, te = map((le, te)) do edge
        Matrix{Float64}(without_derivatives.("the edges of the unrefined sections", edge))
    end
    le_out, te_out = zeros(3, n_panels + 1), zeros(3, n_panels + 1)
    left, weight = zeros(Cint, n_panels + 1), zeros(n_panels + 1)
    checked(@ccall library.vsm_refine(size(le, 2)::Cint, le::Ptr{Cdouble}, te::Ptr{Cdouble},
        n_panels::Cint, spacing::Cint, billowing::Cdouble, le_out::Ptr{Cdouble},
        te_out::Ptr{Cdouble}, left::Ptr{Cint}, weight::Ptr{Cdouble})::Cint)
    return (; le=le_out, te=te_out, left=left .+ 1, weight)
end

"""
    twisted_edge(T, le, te, angle)

The packed trailing edges `te` of sections of numbers `T`, turned about the span through
their leading edges `le` by the `angle` [rad] of each, nose up.
"""
function twisted_edge(::Type{T}, le, te, angle) where {T}
    out = similar(te)
    checked(@ccall library.vsm_twist(size(angle, 1)::Cint, directions_of(T)::Directions,
        le::Ptr{Cdouble}, te::Ptr{Cdouble}, angle::Ptr{Cdouble}, out::Ptr{Cdouble})::Cint)
    return out
end

"""
    make_panels(T, le, te, aero_centre, control_point) -> PanelArrays

The panels between sections of numbers `T` with the packed edges `le` and `te`, their bound
vortex and control point at those shares of the chord.
"""
function make_panels(::Type{T}, le, te, aero_centre, control_point) where {T}
    panels = PanelArrays(T, size(le, 1) ÷ 3 - 1)
    checked(@ccall library.vsm_make_panels(panels.count::Cint, directions_of(T)::Directions,
        le::Ptr{Cdouble}, te::Ptr{Cdouble}, aero_centre::Cdouble, control_point::Cdouble,
        panels::Ptr{PanelPointers})::Cint)
    return panels
end

"""
    turn_legs!(panels::PanelArrays, te, aero_centre, control_point, direction=nothing)

Let the wake of `panels` between sections with the trailing edges `te` leave where legs
square to the bound vortex, or along the packed `direction`, reach the trailing edge, and
move the control points between those legs.
"""
function turn_legs!(panels::PanelArrays{T}, te, aero_centre, control_point,
        direction=nothing) where {T}
    along = isnothing(direction) ? C_NULL : direction
    checked(@ccall library.vsm_turn_legs(panels.count::Cint, directions_of(T)::Directions,
        te::Ptr{Cdouble}, aero_centre::Cdouble, control_point::Cdouble, along::Ptr{Cdouble},
        panels::Ptr{PanelPointers})::Cint)
    return panels
end

# ---- induced velocity ----

"""
    ring_induction(rings, points, panels, inflow, core_fraction, induction=empty_pack(...))
        -> induction

Velocity at the packed `points` of unit circulation on each of `panels`, whose wake leaves
along their `inflow` and whose bound vortex has a core of the packed `core_fraction` of its
length: packed, by panel, point and axis. `rings` is `WHOLE_RINGS`, `RINGS_WITHOUT_BOUND`
for points on the bound vortex or `RINGS_WITHOUT_OWN_2D` for the control points of `panels`,
which do not see the 2-D vortex of their own section.
"""
function ring_induction(rings, points, panels::PanelArrays{T}, inflow, core_fraction,
        induction=empty_pack(T, size(points, 1) * panels.count)) where {T}
    checked(@ccall library.vsm_induction(rings::Cint, (size(points, 1) ÷ 3)::Cint,
        panels.count::Cint, directions_of(T)::Directions, points::Ptr{Cdouble},
        panels::Ptr{PanelPointers}, inflow::Ptr{Cdouble}, core_fraction::Ptr{Cdouble},
        induction::Ptr{Cdouble})::Cint)
    return induction
end

"""
    curved_bound_induction(panels, inflow, aero_centre, core_fraction,
                           induction=empty_pack(...)) -> induction

What the bound vortex of the one wing of `panels` being curved, swept or cut by oblique ribs
adds to the induction of its rings without bound vortex at its aerodynamic centres.
"""
function curved_bound_induction(panels::PanelArrays{T}, inflow, aero_centre, core_fraction,
        induction=empty_pack(T, 3panels.count^2)) where {T}
    checked(@ccall library.vsm_curved_bound_induction(panels.count::Cint,
        directions_of(T)::Directions, panels::Ptr{PanelPointers}, inflow::Ptr{Cdouble},
        aero_centre::Cdouble, core_fraction::Ptr{Cdouble}, 0::Cint, C_NULL::Ptr{Cdouble},
        C_NULL::Ptr{Cdouble}, induction::Ptr{Cdouble})::Cint)
    return induction
end

"""
    add_induced!(T, velocity, induction, circulation) -> velocity

Add to the packed `velocity` [m/s] at the points of `induction`, see
[`ring_induction`](@ref), what the packed `circulation` [m²/s] of the panels induces.
"""
function add_induced!(::Type{T}, velocity, induction, circulation) where {T}
    checked(@ccall library.vsm_add_induced((size(velocity, 1) ÷ 3)::Cint,
        size(circulation, 1)::Cint, directions_of(T)::Directions, induction::Ptr{Cdouble},
        circulation::Ptr{Cdouble}, velocity::Ptr{Cdouble})::Cint)
    return velocity
end

# ---- circulation ----

"""
    solve_circulation(flow::WingFlow, settings, start, arrays=PackedArrays{T}())
        -> (; circulation, alpha, speed, report)

The packed circulation [m²/s] of the panels in `flow`, solved from the values `start`, and
the angle of attack [rad] and speed across the span [m/s] it was last evaluated at, in
`arrays`.
"""
function solve_circulation(flow::WingFlow{T}, settings::CirculationSettings, start,
        arrays=PackedArrays{T}()) where {T}
    n = flow.panels.count
    circulation = arrays(:circulation, n)
    alpha, speed = arrays(:alpha, n), arrays(:speed, n)
    circulation[:, 1] .= start
    report = Ref{CirculationReport}()
    checked(@ccall library.vsm_solve_circulation(n::Cint, directions_of(T)::Directions,
        flow::Ptr{FlowPointers}, settings::Ref{CirculationSettings},
        circulation::Ptr{Cdouble}, alpha::Ptr{Cdouble}, speed::Ptr{Cdouble},
        report::Ptr{CirculationReport})::Cint)
    return (; circulation, alpha, speed, report=report[])
end

# ---- loads ----

"""
    section_flow(panels, velocity, arrays=PackedArrays{T}()) -> (; alpha, speed)

Packed angle of attack [rad] and speed across the span [m/s] of the packed `velocity` at
each of `panels`, in `arrays`.
"""
function section_flow(panels::PanelArrays{T}, velocity, arrays=PackedArrays{T}()) where {T}
    n = panels.count
    alpha, speed = arrays(:flow_alpha, n), arrays(:flow_speed, n)
    checked(@ccall library.vsm_section_flow(n::Cint, directions_of(T)::Directions,
        velocity::Ptr{Cdouble}, panels.x::Ptr{Cdouble}, panels.z::Ptr{Cdouble},
        alpha::Ptr{Cdouble}, speed::Ptr{Cdouble})::Cint)
    return (; alpha, speed)
end

"""
    section_loads(panels, polars, alpha, speed, direction, rho, viscosity,
                  arrays=PackedArrays{T}(); velocity=nothing, pitch_rate=nothing)
        -> (; cl, cd, cm, friction_drag, friction_span, force, moment)

Packed coefficients at the angle `alpha` and `speed`, forces [N] turned by the angle
`direction` and moments [N m] about the aerodynamic centres, in air of the packed density
`rho` and `viscosity`, in `arrays`. The `velocity` at the control points adds the friction
of the flow along the span, `pitch_rate` the moment of pitching.
"""
function section_loads(panels::PanelArrays{T}, polars, alpha, speed, direction, rho,
        viscosity, arrays=PackedArrays{T}(); velocity=nothing, pitch_rate=nothing
        ) where {T}
    n = panels.count
    out = (cl=arrays(:cl, n), cd=arrays(:cd, n), cm=arrays(:cm, n),
        friction_drag=arrays(:friction_drag, n), friction_span=arrays(:friction_span, n),
        force=arrays(:force, 3n), moment=arrays(:moment, 3n))
    pointers = Ref(LoadPointers(map(pointer, values(out))...))
    along = isnothing(velocity) ? C_NULL : pointer(velocity)
    pitching = isnothing(pitch_rate) ? C_NULL : pointer(pitch_rate)
    GC.@preserve out velocity pitch_rate checked(@ccall library.vsm_make_section_loads(
        n::Cint, directions_of(T)::Directions, panels::Ptr{PanelPointers},
        polars::Ptr{PolarPointers}, alpha::Ptr{Cdouble}, speed::Ptr{Cdouble},
        direction::Ptr{Cdouble}, along::Ptr{Cdouble}, pitching::Ptr{Cdouble},
        rho::Ptr{Cdouble}, viscosity::Ptr{Cdouble}, pointers::Ptr{LoadPointers})::Cint)
    return out
end

"""
    section_legs(panels, along, arrays=PackedArrays{T}(), part=0) -> (; leg, point)

The packed legs from bound vortex to trailing edge at the sections of the one wing of
`panels`, and the point at the share `along` of each, in `arrays`.
"""
function section_legs(panels::PanelArrays{T}, along, arrays=PackedArrays{T}(), part=0
        ) where {T}
    count = 3(panels.count + 1)
    leg, point = arrays(:leg, count, part), arrays(:leg_point, count, part)
    checked(@ccall library.vsm_legs(panels.count::Cint, directions_of(T)::Directions,
        panels::Ptr{PanelPointers}, along::Cdouble, leg::Ptr{Cdouble},
        point::Ptr{Cdouble})::Cint)
    return (; leg, point)
end

"""
    leg_forces(T, leg, inflow, induced, circulation, rho, force=similar(leg)) -> force

Packed force [N] on each `leg` of [`section_legs`](@ref) in the `inflow` of the panels and
the velocity `induced` at the legs' points.
"""
function leg_forces(::Type{T}, leg, inflow, induced, circulation, rho, force=similar(leg)
        ) where {T}
    checked(@ccall library.vsm_leg_forces(size(circulation, 1)::Cint,
        directions_of(T)::Directions, leg::Ptr{Cdouble}, inflow::Ptr{Cdouble},
        induced::Ptr{Cdouble}, circulation::Ptr{Cdouble}, rho::Ptr{Cdouble},
        force::Ptr{Cdouble})::Cint)
    return force
end

"""
    trefftz_drag(T, te_1, te_2, inflow, circulation, rho, drag=empty_pack(T, 1)) -> drag

Packed induced drag [N] of panels with the packed trailing edge points `te_1` and `te_2` and
`circulation` in the uniform `inflow`, from their wakes far behind.
"""
function trefftz_drag(::Type{T}, te_1, te_2, inflow, circulation, rho,
        drag=empty_pack(T, 1)) where {T}
    checked(@ccall library.vsm_trefftz_drag(size(circulation, 1)::Cint,
        directions_of(T)::Directions, te_1::Ptr{Cdouble}, te_2::Ptr{Cdouble},
        inflow::Ptr{Cdouble}, circulation::Ptr{Cdouble}, rho::Ptr{Cdouble},
        drag::Ptr{Cdouble})::Cint)
    return drag
end

"""
    cable_drag(T, end_1, end_2, diameter, inflow, cd, cf, rho, force=similar(end_1))
        -> force

Packed force [N] on cables between the points `end_1` and `end_2` in the `inflow`, with the
drag coefficient `cd` across them and the friction `cf` along them.
"""
function cable_drag(::Type{T}, end_1, end_2, diameter, inflow, cd, cf, rho,
        force=similar(end_1)) where {T}
    checked(@ccall library.vsm_cable_drag(size(diameter, 1)::Cint,
        directions_of(T)::Directions, end_1::Ptr{Cdouble}, end_2::Ptr{Cdouble},
        diameter::Ptr{Cdouble}, inflow::Ptr{Cdouble}, cd::Cdouble, cf::Cdouble,
        rho::Ptr{Cdouble}, force::Ptr{Cdouble})::Cint)
    return force
end

# ---- whole wings ----

"""
    apparent_wind(alpha, beta, va)

Apparent wind vector in the body frame [m/s] at angle of attack `alpha` [rad], sideslip
`beta` [rad] and apparent wind speed `va` [m/s].
"""
function apparent_wind(alpha, beta, va)
    T = float(promote_type(typeof(alpha), typeof(beta), typeof(va)))
    wind = empty_pack(T, 3)
    checked(@ccall library.vsm_wind(directions_of(T)::Directions,
        pack(T, (va,))::Ptr{Cdouble}, pack(T, (alpha,))::Ptr{Cdouble},
        pack(T, (beta,))::Ptr{Cdouble}, wind::Ptr{Cdouble})::Cint)
    return Vector(packed_vector(T, wind, 1))
end

"""
    turning_inflow!(T, inflow, point, wind, rates, about) -> inflow

Packed inflow at the points of a body that turns at `rates` [rad/s] about the point `about`,
in one `wind` or one for each point.
"""
function turning_inflow!(::Type{T}, inflow, point, wind, rates, about) where {T}
    checked(@ccall library.vsm_inflow((size(point, 1) ÷ 3)::Cint,
        directions_of(T)::Directions, point::Ptr{Cdouble}, (size(wind, 1) ÷ 3)::Cint,
        wind::Ptr{Cdouble}, rates::Ptr{Cdouble}, about::Ptr{Cdouble},
        inflow::Ptr{Cdouble})::Cint)
    return inflow
end

"""
    mean_wind(panels::PanelArrays, inflow, arrays=PackedArrays{T}()) -> SVector

The one wind that stands for the packed `inflow` of `panels`: along its mean over their
area, as fast as its root mean square over it.
"""
function mean_wind(panels::PanelArrays{T}, inflow, arrays=PackedArrays{T}()) where {T}
    wind = arrays(:mean_wind, 3)
    checked(@ccall library.vsm_mean_wind(panels.count::Cint, directions_of(T)::Directions,
        inflow::Ptr{Cdouble}, panels.chord::Ptr{Cdouble}, panels.width::Ptr{Cdouble},
        wind::Ptr{Cdouble})::Cint)
    return packed_vector(T, wind, 1)
end

"""
    extent(points, direction, arrays::PackedArrays)

How far the packed `points` reach along the packed `direction`.
"""
function extent(points, direction, arrays::PackedArrays{T}) where {T}
    found = arrays(:extent, 1)
    checked(@ccall library.vsm_extent((size(points, 1) ÷ 3)::Cint,
        directions_of(T)::Directions, points::Ptr{Cdouble}, direction::Ptr{Cdouble},
        found::Ptr{Cdouble})::Cint)
    return packed_number(T, found, 1)
end

"""
    wing_area(le, te, normal)

The area between two edges of 3-vectors, seen along `normal`.
"""
function wing_area(le, te, normal)
    T = eltype(first(le))
    area = empty_pack(T, 1)
    checked(@ccall library.vsm_wing_area(length(le)::Cint, directions_of(T)::Directions,
        pack_vectors(identity, le)::Ptr{Cdouble}, pack_vectors(identity, te)::Ptr{Cdouble},
        Vector{Float64}(normal)::Ptr{Cdouble}, area::Ptr{Cdouble})::Cint)
    return packed_number(T, area, 1)
end

"""
    load_components(force, inflow, spanwise, arrays::PackedArrays, part=0)
        -> (; lift, drag, side)

What each packed `force` has along its `inflow`, the drag, square to that and to `spanwise`,
the lift, and square to both, the side force; all packed, in `arrays`.
"""
function load_components(force, inflow, spanwise, arrays::PackedArrays{T}, part=0
        ) where {T}
    n = size(force, 1) ÷ 3
    lift, drag = arrays(:lift, n, part), arrays(:drag, n, part)
    side = arrays(:side, n, part)
    checked(@ccall library.vsm_load_components(n::Cint, directions_of(T)::Directions,
        force::Ptr{Cdouble}, inflow::Ptr{Cdouble}, spanwise::Ptr{Cdouble},
        lift::Ptr{Cdouble}, drag::Ptr{Cdouble}, side::Ptr{Cdouble})::Cint)
    return (; lift, drag, side)
end

"""
    centre_of_pressure(corners, force, moment, about, arrays::PackedArrays) -> SVector

Where the line that the packed `force` acts along, given its `moment` about the point
`about`, first meets a panel with the packed `corners`, four each; `NaN` where it meets
none.
"""
function centre_of_pressure(corners, force, moment, about, arrays::PackedArrays{T}
        ) where {T}
    centre = arrays(:centre_of_pressure, 3)
    checked(@ccall library.vsm_centre_of_pressure((size(corners, 1) ÷ 12)::Cint,
        directions_of(T)::Directions, corners::Ptr{Cdouble}, force::Ptr{Cdouble},
        moment::Ptr{Cdouble}, about::Ptr{Cdouble}, centre::Ptr{Cdouble})::Cint)
    return packed_vector(T, centre, 1)
end

"""
    panel_centres_of_pressure(panels::PanelArrays, aero_centre, force, moment, about,
                              arrays::PackedArrays)

Packed points on the chords of the `panels` where the force of each alone has the pitching
part of its `moment` about the point `about`, in `arrays`.
"""
function panel_centres_of_pressure(panels::PanelArrays{T}, aero_centre, force, moment,
        about, arrays::PackedArrays{T}) where {T}
    centre = arrays(:panel_centres, 3panels.count)
    checked(@ccall library.vsm_panel_centres_of_pressure(panels.count::Cint,
        directions_of(T)::Directions, panels::Ptr{PanelPointers}, aero_centre::Cdouble,
        force::Ptr{Cdouble}, moment::Ptr{Cdouble}, about::Ptr{Cdouble},
        centre::Ptr{Cdouble})::Cint)
    return centre
end

"""
    elliptic_circulation(point, edge, spanwise, peak) -> Vector{Float64}

An elliptic circulation of `peak` [m²/s] for the packed control points `point` of a wing,
over how far its packed points `edge` reach along the packed `spanwise`.
"""
function elliptic_circulation(point, edge, spanwise, peak)
    circulation = zeros(size(point, 1) ÷ 3)
    checked(@ccall library.vsm_elliptic_circulation(length(circulation)::Cint,
        point::Ptr{Cdouble}, (size(edge, 1) ÷ 3)::Cint, edge::Ptr{Cdouble},
        spanwise::Ptr{Cdouble}, plain_value(peak)::Cdouble,
        circulation::Ptr{Cdouble})::Cint)
    return circulation
end
