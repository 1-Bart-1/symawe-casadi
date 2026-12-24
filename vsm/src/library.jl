# The compiled solver, `include/vortex_step_method.h`, on arrays that hold the values and
# then one slab per direction of their derivatives. A `ForwardDiff.Dual` array is packed
# into such an array with its partials as the directions, a `Float64` array into one without
# any.

include("../deps/library_file.jl")

const library = library_file()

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

"""
    direction_count(T) -> Int

How many directions the library follows derivatives in for numbers of type `T`: none for
`Float64`, one per partial for a `ForwardDiff.Dual` of it.
"""
direction_count(::Type{Float64}) = 0
direction_count(::Type{ForwardDiff.Dual{Tag, Float64, N}}) where {Tag, N} = N
direction_count(::Type{T}) where {T} = throw(ArgumentError(
    "the solver works on Float64 and on ForwardDiff duals of it, not on $T"))

"""
    pack(T, count, numbers) -> Matrix{Float64}
    pack(array)

The `count` `numbers` of type `T` as the library takes them: a column of values and one of
partials per direction.
"""
function pack(::Type{T}, count, numbers) where {T}
    packed = Matrix{Float64}(undef, count, 1 + direction_count(T))
    for (i, number) in enumerate(numbers)
        packed[i, 1] = ForwardDiff.value(number)
        for direction in 1:direction_count(T)
            packed[i, 1 + direction] = ForwardDiff.partials(number, direction)
        end
    end
    return packed
end
pack(array::AbstractArray{T}) where {T} = pack(T, length(array), array)

"""
    pack_vectors(vector, items)

The 3-vectors `vector(item)` of `items`, see [`pack`](@ref).
"""
pack_vectors(vector, items) = pack(eltype(vector(first(items))), 3length(items),
    (vector(item)[axis] for item in items for axis in 1:3))

"Whether some partial of `number` is not zero."
has_derivatives(number::Real) = false
has_derivatives(number::ForwardDiff.Dual) = !all(iszero, ForwardDiff.partials(number))

"""
    without_derivatives(what, number)

The value of a `number` the library takes without derivatives, or an `ArgumentError` naming
`what` it is where some partial of it is not zero.
"""
without_derivatives(what, number::Real) = number
function without_derivatives(what, number::ForwardDiff.Dual)
    has_derivatives(number) && throw(ArgumentError(
        "the solver cannot follow derivatives with respect to $what"))
    return ForwardDiff.value(number)
end

"""
    packed_number(T, packed, i)

Number `i` of a `packed` array as a `T`, see [`pack`](@ref).
"""
packed_number(::Type{Float64}, packed, i) = packed[i, 1]
packed_number(::Type{ForwardDiff.Dual{Tag, Float64, N}}, packed, i) where {Tag, N} =
    ForwardDiff.Dual{Tag}(packed[i, 1], ntuple(k -> packed[i, 1 + k], Val(N)))

packed_vector(::Type{T}, packed, i) where {T} =
    SVector{3, T}(ntuple(axis -> packed_number(T, packed, 3(i - 1) + axis), Val(3)))

"""
    unpack!(array, packed)

Fill `array` with the numbers of a `packed` one, see [`pack`](@ref).
"""
function unpack!(array::AbstractArray{T}, packed) where {T}
    for (place, i) in zip(eachindex(array), axes(packed, 1))
        array[place] = packed_number(T, packed, i)
    end
    return array
end

"""
    scaled(packed, factor)

A `packed` array times a number, which may have derivatives where the array has directions.
"""
scaled(packed, factor::Real) = packed .* factor
function scaled(packed, factor::ForwardDiff.Dual)
    product = packed .* ForwardDiff.value(factor)
    for (k, partial) in enumerate(ForwardDiff.partials(factor))
        product[:, 1 + k] .+= packed[:, 1] .* partial
    end
    return product
end

empty_pack(::Type{T}, count) where {T} =
    Matrix{Float64}(undef, count, 1 + direction_count(T))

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
    PanelArrays(T, count)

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

function PanelArrays(::Type{T}, count) where {T}
    vectors() = empty_pack(T, 3count)
    scalars() = empty_pack(T, count)
    return PanelArrays{T}(count, vectors(), vectors(), vectors(), scalars(), scalars(),
        (vectors() for _ in 1:6)...)
end

panel_arrays(panels::PanelArrays) = (panels.x, panels.y, panels.z, panels.chord,
    panels.width, panels.aero_centre, panels.control_point, panels.bound_1,
    panels.bound_2, panels.te_1, panels.te_2)
Base.cconvert(::Type{Ptr{PanelPointers}}, panels::PanelArrays) =
    Rooted(Ref(PanelPointers(map(pointer, panel_arrays(panels))...)), panels)

"The packed vectors `chosen` of all the packed `vectors`."
select_vectors(vectors, chosen) =
    reshape(reshape(vectors, 3, :, size(vectors, 2))[:, chosen, :], :, size(vectors, 2))

"The `chosen` ones of `panels`."
select_panels(panels::PanelArrays{T}, chosen) where {T} =
    PanelArrays{T}(length(chosen), map(panel_arrays(panels)) do array
        size(array, 1) == panels.count ? array[chosen, :] : select_vectors(array, chosen)
    end...)

"""`struct vsm_polar`."""
struct PolarPointers
    n::Cint
    has_derivatives::Cint
    alpha::Ptr{Cdouble}
    cl::Ptr{Cdouble}
    cd::Ptr{Cdouble}
    cm::Ptr{Cdouble}
end

"""
    PolarArrays(alpha, cl, cd, cm)

One panel's coefficients for the library: values at the angles `alpha` [rad], or, without
any `alpha`, the factors of the powers of the angle. Columns after the first are
derivatives.
"""
struct PolarArrays
    alpha::Vector{Float64}
    cl::VecOrMat{Float64}
    cd::VecOrMat{Float64}
    cm::VecOrMat{Float64}
end

Base.cconvert(::Type{Ptr{PolarPointers}}, polars::Vector{PolarArrays}) =
    (PolarPointers[PolarPointers(size(polar.cl, 1), size(polar.cl, 2) > 1,
        isempty(polar.alpha) ? C_NULL : pointer(polar.alpha), pointer(polar.cl),
        pointer(polar.cd), pointer(polar.cm)) for polar in polars], polars)
Base.unsafe_convert(::Type{Ptr{PolarPointers}},
        rooted::Tuple{Vector{PolarPointers}, Vector{PolarArrays}}) = pointer(rooted[1])

"""`struct vsm_circulation_settings`."""
@with_kw struct CirculationSettings
    loop::Cint = 0
    max_iterations::Cint = 5000
    tolerance::Cdouble = 1e-6
    smallest_circulation::Cdouble = 0.0
    unrelaxed::Cint = 0
    relaxation::Cdouble = 0.03
    damped::Cint = 1
    patience::Cint = 0
    improvement::Cdouble = 0.05
    viscosity::Cdouble = 0.0
    anderson_depth::Cint = 5
    anderson_mixing::Cdouble = 1.0
    pseudo_time_step::Cdouble = 0.03
end

"""`struct vsm_circulation_report`."""
struct CirculationReport
    converged::Cint
    iterations::Cint
    evaluations::Cint
    stagnated::Cint
    change::Cdouble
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
end

"""
    WingFlow(panels, polars, inflow, induction)

`panels` in the `inflow` (3 per panel) [m/s], with the velocity `induction` that unit
circulation on each of them causes at their control points, as [`ring_induction`](@ref)
gives it.
"""
struct WingFlow{T}
    panels::PanelArrays{T}
    polars::Vector{PolarArrays}
    inflow::Matrix{Float64}
    induction::Matrix{Float64}
end

function Base.cconvert(::Type{Ptr{FlowPointers}}, flow::WingFlow)
    (; panels, inflow, induction) = flow
    polars = Base.cconvert(Ptr{PolarPointers}, flow.polars)
    return Rooted(Ref(FlowPointers(pointer(induction), pointer(inflow), pointer(panels.x),
        pointer(panels.z), pointer(panels.chord), pointer(panels.width),
        Base.unsafe_convert(Ptr{PolarPointers}, polars))), (flow, polars))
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

# ---- geometry ----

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
    checked(@ccall library.vsm_twist(size(angle, 1)::Cint, direction_count(T)::Cint,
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
    checked(@ccall library.vsm_make_panels(panels.count::Cint, direction_count(T)::Cint,
        le::Ptr{Cdouble}, te::Ptr{Cdouble}, aero_centre::Cdouble, control_point::Cdouble,
        panels::Ptr{PanelPointers})::Cint)
    return panels
end

"""
    turn_legs!(panels::PanelArrays, te, aero_centre, control_point, direction=nothing)

Let the wake of `panels` between sections with the trailing edges `te` leave where legs
square to the bound vortex, or along `direction`, reach the trailing edge, and move the
control points between those legs.
"""
function turn_legs!(panels::PanelArrays, te, aero_centre, control_point, direction=nothing)
    along = isnothing(direction) ? C_NULL : direction
    checked(@ccall library.vsm_turn_legs(panels.count::Cint, te::Ptr{Cdouble},
        aero_centre::Cdouble, control_point::Cdouble, along::Ptr{Cdouble},
        panels::Ptr{PanelPointers})::Cint)
    return panels
end

# ---- induced velocity ----

"""
    ring_induction(rings, points, panels, inflow, core_fraction)

Velocity at the packed `points` of unit circulation on each of `panels`, whose wake leaves
along their `inflow`: packed, by panel, point and axis. `rings` is `WHOLE_RINGS`,
`RINGS_WITHOUT_BOUND` for points on the bound vortex or `RINGS_WITHOUT_OWN_2D` for the
control points of `panels`, which do not see the 2-D vortex of their own section.
"""
function ring_induction(rings, points, panels::PanelArrays{T}, inflow,
        core_fraction) where {T}
    n_points = size(points, 1) ÷ 3
    induction = empty_pack(T, 3n_points * panels.count)
    checked(@ccall library.vsm_induction(rings::Cint, n_points::Cint, panels.count::Cint,
        direction_count(T)::Cint, points::Ptr{Cdouble}, panels::Ptr{PanelPointers},
        inflow::Ptr{Cdouble}, core_fraction::Cdouble, induction::Ptr{Cdouble})::Cint)
    return induction
end

"""
    curved_bound_induction(panels, inflow, aero_centre, core_fraction)

What the bound vortex of the one wing of `panels` being curved, swept or cut by oblique ribs
adds to the induction of its rings without bound vortex at its aerodynamic centres.
"""
function curved_bound_induction(panels::PanelArrays{T}, inflow, aero_centre,
        core_fraction) where {T}
    induction = empty_pack(T, 3panels.count^2)
    checked(@ccall library.vsm_curved_bound_induction(panels.count::Cint,
        direction_count(T)::Cint, panels::Ptr{PanelPointers}, inflow::Ptr{Cdouble},
        aero_centre::Cdouble, core_fraction::Cdouble, induction::Ptr{Cdouble})::Cint)
    return induction
end

"""
    induced_velocity(induction, circulation)

Packed velocity [m/s] at the points of `induction`, see [`ring_induction`](@ref), from the
packed `circulation` [m²/s].
"""
function induced_velocity(induction, circulation)
    n_panels, n_slabs = size(circulation)
    from_panels(slab) = transpose(reshape(view(induction, :, slab), n_panels, :))
    by_axis = from_panels(1) * circulation
    for slab in 2:n_slabs
        @views mul!(by_axis[:, slab], from_panels(slab), circulation[:, 1], 1, 1)
    end
    by_point = permutedims(reshape(by_axis, :, 3, n_slabs), (2, 1, 3))
    return reshape(by_point, :, n_slabs)
end

# ---- circulation ----

"""
    solve_circulation(flow::WingFlow, settings, circulation)
        -> (; circulation, alpha, speed, report)

The packed circulation [m²/s] of the panels in `flow`, solved from the values `circulation`,
and the angle of attack [rad] and speed across the span [m/s] it was last evaluated at.
"""
function solve_circulation(flow::WingFlow{T}, settings::CirculationSettings,
        circulation) where {T}
    n = flow.panels.count
    found, alpha, speed = empty_pack(T, n), empty_pack(T, n), empty_pack(T, n)
    found[:, 1] .= circulation
    report = Ref{CirculationReport}()
    checked(@ccall library.vsm_solve_circulation(n::Cint, direction_count(T)::Cint,
        flow::Ptr{FlowPointers}, settings::Ref{CirculationSettings}, found::Ptr{Cdouble},
        alpha::Ptr{Cdouble}, speed::Ptr{Cdouble}, report::Ptr{CirculationReport})::Cint)
    return (; circulation=found, alpha, speed, report=report[])
end

"""
    relaxation_limit(flow::WingFlow, at_aero_centre) -> Float64

The largest relaxation factor the relaxed loop converges with in attached flow, its
velocities taken at the aerodynamic centres or else at the control points.
"""
function relaxation_limit(flow::WingFlow, at_aero_centre)
    limit = Ref(0.0)
    checked(@ccall library.vsm_relaxation_limit(flow.panels.count::Cint,
        flow::Ptr{FlowPointers}, at_aero_centre::Cint, limit::Ptr{Cdouble})::Cint)
    return limit[]
end

# ---- loads ----

"""
    section_flow(panels, velocity) -> (; alpha, speed)

Packed angle of attack [rad] and speed across the span [m/s] of the packed `velocity` at
each of `panels`.
"""
function section_flow(panels::PanelArrays{T}, velocity) where {T}
    n = panels.count
    alpha, speed = empty_pack(T, n), empty_pack(T, n)
    checked(@ccall library.vsm_section_flow(n::Cint, direction_count(T)::Cint,
        velocity::Ptr{Cdouble}, panels.x::Ptr{Cdouble}, panels.z::Ptr{Cdouble},
        alpha::Ptr{Cdouble}, speed::Ptr{Cdouble})::Cint)
    return (; alpha, speed)
end

"""
    section_loads(panels, polars, alpha, speed, direction, rho, viscosity; velocity=nothing,
                  pitch_rate=nothing)
        -> (; cl, cd, cm, friction_drag, friction_span, force, moment)

Packed coefficients at the angle `alpha` and `speed`, forces [N] turned by the angle
`direction` and moments [N m] about the aerodynamic centres. The `velocity` at the control
points adds the friction of the flow along the span, `pitch_rate` the moment of pitching.
"""
function section_loads(panels, polars, alpha, speed, direction, rho, viscosity;
        velocity=nothing, pitch_rate=nothing)
    kinematic = viscosity / rho
    at_unit_density(; kwargs...) = section_loads_at_unit_density(panels, polars, alpha,
        speed, direction, ForwardDiff.value(kinematic); pitch_rate, kwargs...)
    (; cl, cd, cm, friction_drag, friction_span, force, moment) = at_unit_density(; velocity)
    if !isnothing(velocity) && has_derivatives(kinematic)
        # friction goes with Re^(-1/7)
        growth = (kinematic / ForwardDiff.value(kinematic))^(1 / 7)
        friction_force = force .- at_unit_density().force
        force = force .+ scaled(friction_force, growth - 1)
        friction_drag, friction_span =
            scaled(friction_drag, growth), scaled(friction_span, growth)
    end
    return (; cl, cd, cm, friction_drag, friction_span, force=scaled(force, rho),
        moment=scaled(moment, rho))
end

"[`section_loads`](@ref) in a fluid of density 1 and the given `viscosity`."
function section_loads_at_unit_density(panels::PanelArrays{T}, polars, alpha, speed,
        direction, viscosity; velocity=nothing, pitch_rate=nothing) where {T}
    n = panels.count
    scalars() = empty_pack(T, n)
    out = (cl=scalars(), cd=scalars(), cm=scalars(), friction_drag=scalars(),
        friction_span=scalars(), force=empty_pack(T, 3n), moment=empty_pack(T, 3n))
    pointers = Ref(LoadPointers(map(pointer, values(out))...))
    along = isnothing(velocity) ? C_NULL : velocity
    pitching = isnothing(pitch_rate) ? C_NULL : pitch_rate
    GC.@preserve out checked(@ccall library.vsm_make_section_loads(n::Cint,
        direction_count(T)::Cint, panels::Ptr{PanelPointers}, polars::Ptr{PolarPointers},
        alpha::Ptr{Cdouble}, speed::Ptr{Cdouble}, direction::Ptr{Cdouble},
        along::Ptr{Cdouble}, pitching::Ptr{Cdouble}, 1.0::Cdouble, viscosity::Cdouble,
        pointers::Ptr{LoadPointers})::Cint)
    return out
end

"""
    section_legs(panels, along) -> (; leg, point)

The packed legs from bound vortex to trailing edge at the sections of the one wing of
`panels`, and the point at the share `along` of each.
"""
function section_legs(panels::PanelArrays{T}, along) where {T}
    leg, point = empty_pack(T, 3panels.count + 3), empty_pack(T, 3panels.count + 3)
    checked(@ccall library.vsm_legs(panels.count::Cint, direction_count(T)::Cint,
        panels::Ptr{PanelPointers}, along::Cdouble, leg::Ptr{Cdouble},
        point::Ptr{Cdouble})::Cint)
    return (; leg, point)
end

"""
    leg_forces(T, leg, inflow, induced, circulation, rho)

Packed force [N] on each `leg` of [`section_legs`](@ref) in the `inflow` of the panels and
the velocity `induced` at the legs' points.
"""
function leg_forces(::Type{T}, leg, inflow, induced, circulation, rho) where {T}
    force = similar(leg)
    checked(@ccall library.vsm_leg_forces(size(circulation, 1)::Cint,
        direction_count(T)::Cint, leg::Ptr{Cdouble}, inflow::Ptr{Cdouble},
        induced::Ptr{Cdouble}, circulation::Ptr{Cdouble}, 1.0::Cdouble,
        force::Ptr{Cdouble})::Cint)
    return scaled(force, rho)
end

"""
    trefftz_drag(panels, inflow, circulation, rho) -> Float64

Induced drag [N] of the one wing of `panels` in the uniform `inflow`, from its wake far
behind.
"""
function trefftz_drag(panels::PanelArrays, inflow, circulation, rho)
    drag = Ref(0.0)
    checked(@ccall library.vsm_trefftz_drag(panels.count::Cint, panels::Ptr{PanelPointers},
        inflow::Ptr{Cdouble}, circulation::Ptr{Cdouble}, rho::Cdouble,
        drag::Ptr{Cdouble})::Cint)
    return drag[]
end

"""
    cable_drag(end_1, end_2, diameter, inflow, cd, cf, rho) -> Matrix

Force (3 × n) [N] on cables between the points `end_1` and `end_2` (3 × n) in the `inflow`
(3 × n) with the drag coefficient `cd` across them and the friction `cf` along them.
"""
function cable_drag(end_1::Matrix{Float64}, end_2::Matrix{Float64},
        diameter::Vector{Float64}, inflow::Matrix{Float64}, cd, cf, rho)
    force = similar(end_1)
    checked(@ccall library.vsm_cable_drag(length(diameter)::Cint, end_1::Ptr{Cdouble},
        end_2::Ptr{Cdouble}, diameter::Ptr{Cdouble}, inflow::Ptr{Cdouble}, cd::Cdouble,
        cf::Cdouble, 1.0::Cdouble, force::Ptr{Cdouble})::Cint)
    return force .* rho
end
