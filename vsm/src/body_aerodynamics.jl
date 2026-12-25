"""
    CurvedBound

The [`curved_bound_induction`](@ref) of a wing with the panels, the core radius and the
`aero_center` it holds for, in `arrays`. The inflow counts only within the vortices' cores
and is not compared.
"""
@with_kw mutable struct CurvedBound{T}
    arrays::PackedArrays{T} = PackedArrays{T}()
    aero_center::Float64 = NaN
end

"""
    curved_bound_induction!(known::CurvedBound, panels, inflow, aero_center, core_fraction)

[`curved_bound_induction`](@ref), computed only if `known` holds it for other panels.
"""
function curved_bound_induction!(known::CurvedBound, panels, inflow, aero_center,
        core_fraction)
    (; arrays) = known
    induction = arrays(:induction, 3panels.count^2)
    of_panels, of_core = PanelArrays(arrays, panels.count), arrays(:core_fraction, 1)
    if known.aero_center != aero_center || of_core != core_fraction ||
            panel_arrays(of_panels) != panel_arrays(panels)
        known.aero_center = NaN
        curved_bound_induction(panels, inflow, aero_center, core_fraction, induction)
        foreach(copyto!, panel_arrays(of_panels), panel_arrays(panels))
        copyto!(of_core, core_fraction)
        known.aero_center = aero_center
    end
    return induction
end

"""
    @with_kw mutable struct BodyAerodynamics{P,W<:AbstractWing}

Main structure for calculating aerodynamic properties of bodies. Use the constructor to
initialize.

# Fields
- panels::Vector{<:Panel}: Vector of refined [`Panel`](@ref) structs
- wings::Vector{W}: A vector of wings of type `W <: AbstractWing`; a body can have multiple
  wings
- `va_vec::MVec3` = zeros(MVec3): apparent wind vector [m/s], see: [`MVec3`](@ref)
- `omega`::MVec3 = zeros(MVec3): A vector of the turn rates around the KA body axes
- `reference_point`::MVec3 = zeros(MVec3): The point `omega` turns the body about [m]
- `pitch_rate_dist::MVector{P, Float64}` = zeros(Float64, P): rotation rate of each
    panel about its own spanwise axis, positive nose-up [rad/s]; set by
    [`set_va!`](@ref) and read when the solver has `flow_curvature` enabled
- `AIC::Array{Float64, 3}` = zeros(P, P, 3): control-point influence coefficients, the
                        matrix the circulation is solved against; component last so that
                        each `AIC[:, :, k]` slice is a contiguous BLAS matrix
- `AIC_aero_center::Array{Float64, 3}` = zeros(P, P, 3): aerodynamic-centre (LLT)
                        influence coefficients, used only for the corrected angle of attack
- `projected_area::Float64` = 1.0: The area projected onto the xy-plane of the KA body frame
  [m²]
- `c_ref::Float64` = 1.0: Reference chord length (max panel chord) [m]
- `aerodynamic_center_location::Float64` = 0.25, `control_point_location::Float64` = 0.75:
  where the bound vortex and the control points lie, as shares of the chord
- `leg_direction::LegDirection` = RIB: way of the bound vortices to the trailing edge, see
  [`LegDirection`](@ref)
- `bridle_lines`: cables whose drag counts with the body's loads, as tuples of both ends and
  the diameter [m]
- `cache`: the last [`CurvedBound`](@ref) of each wing
- `arrays`, `polars`: what the library is given of the panels and gives back
"""
@with_kw mutable struct BodyAerodynamics{P, W<:AbstractWing, T, PN<:Panel{T}}
    panels::Vector{PN}
    wings::Vector{W}
    va_vec::MVector{3, T} = zeros(MVector{3, T})
    has_distributed_va::Bool = false
    omega::MVector{3, T} = zeros(MVector{3, T})
    reference_point::MVector{3, T} = zeros(MVector{3, T})
    pitch_rate_dist::MVector{P, T} = zeros(MVector{P, T})
    AIC::Array{T, 3} = zeros(T, P, P, 3)
    AIC_aero_center::Array{T, 3} = zeros(T, P, P, 3)
    projected_area::T = one(T)
    c_ref::T = one(T)
    aerodynamic_center_location::Float64 = 0.25
    control_point_location::Float64 = 0.75
    leg_direction::LegDirection = RIB
    bridle_lines::Vector{Tuple{SVector{3, Float64}, SVector{3, Float64}, Float64}} = []
    cache::Vector{CurvedBound{T}} = [CurvedBound{T}() for _ in wings]
    arrays::PackedArrays{T} = PackedArrays{T}()
    polars::PolarRow = PolarRow(P)
end

"""
    BodyAerodynamics(wings::Vector{T}; 
                     kite_body_origin=zeros(MVec3), kwargs...) where T <: AbstractWing

Construct a [`BodyAerodynamics`](@ref) object for aerodynamic calculations.

This constructor handles initialization of panels, coordinate transformations, and
aerodynamic properties, returning a fully initialized structure ready for simulation.

# Arguments
- `wings::Vector{T}`: Vector of wings to analyze, where T is an AbstractWing type

# Keyword Arguments
- `kite_body_origin=zeros(MVec3)`: Origin point of the KA body frame in CAD reference frame
- `va_vec=[15.0, 0.0, 0.0]`: Apparent wind vector [m/s]
- `omega=zeros(3)`: Turn rate about the KA body x, y and z axes
- `aerodynamic_center_location=0.25`, `control_point_location=0.75`: where the bound vortex
  and the control points lie, as shares of the chord behind the leading edge
- `leg_direction=RIB`: way of the bound vortices to the trailing edge, see
  [`LegDirection`](@ref)
- `bridle_lines=[]`: cables whose drag counts with the body's loads, as tuples of both ends
  and the diameter [m]

# Returns
- [`BodyAerodynamics`](@ref) object initialized with panels and wings

# Example
```julia
wing = Wing("wing.yaml"; n_panels=40); refine!(wing)
body_aero = BodyAerodynamics([wing], va_vec=[15.0, 0.0, 0.0], omega=zeros(3))
```
"""
function BodyAerodynamics(
    wings::Vector{W};
    kite_body_origin=zeros(MVec3),
    va_vec=[15.0, 0.0, 0.0],
    omega=zeros(MVec3),
    kwargs...
) where {T, W <: AbstractWing{T}}
    # Validate all wings are refined
    for (i, wing) in enumerate(wings)
        if isempty(wing.refined_sections) ||
           length(wing.refined_sections) != wing.n_panels + 1
            throw(ArgumentError(
                "Wing $i has not been refined. " *
                "Call refine!(wing) before creating BodyAerodynamics.\n\n" *
                "Expected workflow:\n" *
                "  wing = Wing(...)\n" *
                "  refine!(wing)\n" *
                "  body_aero = BodyAerodynamics([wing])"
            ))
        end

        if isempty(wing.non_deformed_sections)
            @warn "Wing $i has no non_deformed_sections. " *
                  "Deformation (unrefined_deform!) will not work. " *
                  "This should have been created by refine!." maxlog=1
        end
    end

    # All panels share one concrete type from the wings' (uniform) aero model, so the
    # panel vector stays concretely typed — see panel_interp_types.
    sec0 = first(first(wings).unrefined_sections)
    CL, CD, CM, CP = panel_interp_types(sec0, first(wings).remove_nan)
    panels = Panel{T, CL, CD, CM, CP}[]
    for wing in wings
        for section in wing.unrefined_sections
            section.LE_point .-= kite_body_origin
            section.TE_point .-= kite_body_origin
        end

        # Create panels
        for _ in 1:wing.n_panels
            push!(panels, Panel{T, CL, CD, CM, CP}())
        end
    end

    body_aero = BodyAerodynamics{length(panels), W, T, eltype(panels)}(; panels, wings,
        kwargs...)
    reinit!(body_aero; va_vec, omega)
    return body_aero
end

"""
    wing_span_flip(wing) -> Int8

`-1` when `wing`'s sections run against its `spanwise_direction`, `+1` otherwise: the
`flip` every panel of the wing is reinitialized with ([`reinit!`](@ref)). One answer per
wing, so neighbouring panels cannot disagree and invert a single normal by 180°.
"""
wing_span_flip(wing) =
    dot(first(wing.refined_sections).LE_point - last(wing.refined_sections).LE_point,
        wing.spanwise_direction) < 0 ? Int8(-1) : Int8(1)

function Base.getproperty(obj::BodyAerodynamics, sym::Symbol)
    if sym === :va_vec && getfield(obj, :has_distributed_va)
        throw(ArgumentError(
            "body_aero.va_vec is undefined after set_va! with distributed inflow. " *
            "Use panel.va_vec or solver.sol.va_vec_dist for per-panel inflow data."
        ))
    end
    return getfield(obj, sym)
end

function Base.setproperty!(obj::BodyAerodynamics, sym::Symbol, val)
    if sym === :va_vec
        set_va!(obj, val)
    elseif sym === :omega
        set_va!(obj, getfield(obj, :va_vec), val)
    elseif sym === :reference_point
        set_va!(obj, getfield(obj, :va_vec), obj.omega; reference_point=val)
    else
        setfield!(obj, sym, val)
    end
end

@inline function can_skip_panel_aero_reinit(wing::Wing, panels, panel_idx_start::Int)
    wing.use_prior_polar || return false
    wing.n_panels > 0 || return false
    length(wing.refined_sections) == wing.n_panels + 1 || return false

    # Only skip when panel interpolators are already initialized for polar models.
    if isempty(wing.refined_sections)
        return false
    end
    model = wing.refined_sections[1].aero_model
    if !(model in (POLAR_VECTORS, POLAR_MATRICES))
        return false
    end

    for i in 0:(wing.n_panels - 1)
        panel = panels[panel_idx_start + i]
        if panel.cl_interp === nothing || panel.cd_interp === nothing ||
            panel.cm_interp === nothing
            return false
        end
    end
    return true
end

"""
    unrefined_section_range(body_aero::BodyAerodynamics, wing_idx)

Indices of the unrefined sections of wing `wing_idx` in a distribution that runs over the
unrefined sections of all wings in order, such as `moment_unrefined_dist`.
"""
function unrefined_section_range(body_aero::BodyAerodynamics, wing_idx)
    wings = body_aero.wings
    offset = sum(wing.n_unrefined_sections for wing in view(wings, 1:wing_idx-1); init=0)
    return offset .+ (1:wings[wing_idx].n_unrefined_sections)
end

"""
    panel_range(body_aero::BodyAerodynamics, wing_idx)

Indices of the panels of wing `wing_idx` in `body_aero.panels`.
"""
function panel_range(body_aero::BodyAerodynamics, wing_idx)
    wings = body_aero.wings
    offset = sum(wing.n_panels for wing in view(wings, 1:wing_idx-1); init=0)
    return offset .+ (1:wings[wing_idx].n_panels)
end

"""
    unrefined_deform!(body_aero::BodyAerodynamics, theta_angles, delta_angles)

Deform each wing of `body_aero` by its entries of `theta_angles` and `delta_angles` [rad],
which run over the unrefined sections of all wings in order; `nothing` leaves that angle
unchanged. Call [`reinit!`](@ref) afterwards to update the panels.
"""
function unrefined_deform!(body_aero::BodyAerodynamics, theta_angles, delta_angles)
    for (wing_idx, wing) in enumerate(body_aero.wings)
        section_range = unrefined_section_range(body_aero, wing_idx)
        unrefined_deform!(wing,
            isnothing(theta_angles) ? nothing : view(theta_angles, section_range),
            isnothing(delta_angles) ? nothing : view(delta_angles, section_range))
    end
    return nothing
end

"""
    reinit!(body_aero::BodyAerodynamics; init_aero, va_vec, omega)

Initialize a BodyAerodynamics struct in-place by setting up panels and coefficients.

# Arguments
- `body_aero::BodyAerodynamics`: The structure to initialize

# Keyword Arguments
- `init_aero::Bool`: Whether to initialize the aero data or not
- `va_vec=[15.0, 0.0, 0.0]`: Apparent wind vector [m/s]
- `omega=zeros(3)`: Turn rate about the KA body x, y and z axes

# Returns
nothing
"""
function reinit!(body_aero::BodyAerodynamics{P, W, T};
    init_aero=true,
    va_vec=[15.0, 0.0, 0.0],
    omega=zeros(MVector{3, T})
) where {P, W, T}
    idx = 1
    for (wing_idx, wing) in enumerate(body_aero.wings)
        reinit!(wing; body_aero.aerodynamic_center_location,
            body_aero.control_point_location)
        validate_section_aero(wing.refined_sections)
        wing_init_aero = init_aero &&
            !can_skip_panel_aero_reinit(wing, body_aero.panels, idx)
        wing_flip = wing_span_flip(wing) == -1

        # Create panels
        for i in 1:wing.n_panels
            if length(wing.delta_dist) > 0
                # Panel i gets its delta directly from delta_dist[i]
                delta = wing.delta_dist[i]
            else
                delta = zero(T)
            end
            reinit!(body_aero.panels[idx], wing.refined_sections[i],
                wing.refined_sections[i+1], wing.panel_props, i, delta;
                remove_nan=wing.remove_nan, init_aero=wing_init_aero, flip=wing_flip)
            body_aero.panels[idx].crease_frac = wing.crease_frac
            idx += 1
        end
    end

    body_aero.leg_direction == PERPENDICULAR && turn_wing_legs!(body_aero)

    # Initialize rest of the struct
    body_aero.projected_area = sum(calculate_projected_area, body_aero.wings)
    isempty(body_aero.panels) &&
        throw(ArgumentError("Cannot compute c_ref: body_aero has no panels."))
    body_aero.c_ref = maximum(panel.chord for panel in body_aero.panels)
    body_aero.AIC .= 0.0
    set_va!(body_aero, va_vec, omega)
    return nothing
end

"""
    reference_velocity(va_input, n_panels, panel_areas=nothing)

Return a single reference velocity vector from uniform or distributed inflow.
For distributed inflow, the speed is area-weighted RMS and the direction is
the area-weighted mean direction.
"""
@inline function reference_velocity(
    va_input::AbstractVector,
    n_panels::Int,
    panel_areas::Union{Nothing, AbstractVector}=nothing
)
    length(va_input) == 3 ||
        throw(ArgumentError("va_vec must be shape (3,) or va_vec_dist ($(n_panels), 3); " *
                            "got length $(length(va_input))"))
    T = eltype(va_input)
    return MVector{3, T}(va_input[1], va_input[2], va_input[3])
end

@inline function reference_velocity(
    va_input::AbstractMatrix,
    n_panels::Int,
    panel_areas::Union{Nothing, AbstractVector}=nothing
)
    size(va_input) == (n_panels, 3) ||
        throw(ArgumentError("va_vec must be shape (3,) or va_vec_dist ($(n_panels), 3); " *
                            "got $(size(va_input))"))
    if !isnothing(panel_areas)
        length(panel_areas) == n_panels ||
            throw(ArgumentError(
                "panel_areas must be shape ($(n_panels),), " *
                "got length $(length(panel_areas))"))
    end

    T = promote_type(eltype(va_input),
                     isnothing(panel_areas) ? Float64 : eltype(panel_areas))
    total_area = zero(T)
    weighted_speed_sq = zero(T)
    direction = zeros(MVector{3, T})
    @inbounds for i in 1:n_panels
        area_i = isnothing(panel_areas) ? one(T) : T(panel_areas[i])
        va1 = va_input[i, 1]
        va2 = va_input[i, 2]
        va3 = va_input[i, 3]
        speed_i = sqrt(va1^2 + va2^2 + va3^2)
        total_area += area_i
        weighted_speed_sq += area_i * speed_i^2
        direction[1] += area_i * va1
        direction[2] += area_i * va2
        direction[3] += area_i * va3
    end
    total_area > 0.0 || throw(ArgumentError("Total panel area must be positive."))

    reference_speed = sqrt(weighted_speed_sq / total_area)
    direction_norm = norm(direction)
    if direction_norm <= 0.0
        direction .= (one(T), zero(T), zero(T))
        direction_norm = one(T)
    end

    return direction ./ direction_norm .* reference_speed
end

"""
    running_panels(body_aero::BodyAerodynamics, wing_idx)

Indices of the panels of wing `wing_idx` along its span in the order in which each panel's
second section is the next one's first, which the library takes the panels of a wing in.
"""
function running_panels(body_aero::BodyAerodynamics, wing_idx)
    own = panel_range(body_aero, wing_idx)
    length(own) == 1 && return own[1]:1:own[1]
    one, other = body_aero.panels[own[1]], body_aero.panels[own[2]]
    runs_on = norm(one.bound_point_2 - other.bound_point_1) <=
        norm(one.bound_point_1 - other.bound_point_2)
    return runs_on ? (first(own):1:last(own)) : (last(own):-1:first(own))
end

"""
    pack_panels(body_aero::BodyAerodynamics) -> PanelArrays

The panels of `body_aero` as they are now, for the library, in the body's `arrays`.
"""
function pack_panels(body_aero::BodyAerodynamics{P}) where {P}
    (; panels) = body_aero
    packed = PanelArrays(body_aero.arrays, P)
    pack_vectors!(packed.x, panel -> panel.x_airf, panels)
    pack_vectors!(packed.y, panel -> panel.y_airf, panels)
    pack_vectors!(packed.z, panel -> panel.z_airf, panels)
    pack_vectors!(packed.aero_centre, panel -> panel.aero_center, panels)
    pack_vectors!(packed.control_point, panel -> panel.control_point, panels)
    pack_vectors!(packed.bound_1, panel -> panel.bound_point_1, panels)
    pack_vectors!(packed.bound_2, panel -> panel.bound_point_2, panels)
    pack_vectors!(packed.te_1, panel -> panel.trailing_point_1, panels)
    pack_vectors!(packed.te_2, panel -> panel.trailing_point_2, panels)
    for (i, panel) in enumerate(panels)
        store!(packed.chord, i, panel.chord)
        store!(packed.width, i, panel.width)
    end
    return packed
end

"""
    pack_wing!(body_aero, wing_idx, own, panels, inflow) -> (; panels, inflow)

The panels `own` of wing `wing_idx` and the inflow at them on their own, in the body's
`arrays`.
"""
function pack_wing!(body_aero::BodyAerodynamics, wing_idx, own, panels, inflow)
    (; arrays) = body_aero
    return (;
        panels=select_panels!(PanelArrays(arrays, length(own), wing_idx), panels, own),
        inflow=select_vectors!(arrays(:inflow, 3length(own), wing_idx), inflow, own))
end

"The apparent wind at each panel of `body_aero` [m/s], see [`pack!`](@ref)."
pack_inflow(body_aero::BodyAerodynamics{P}) where {P} =
    pack_vectors!(body_aero.arrays(:inflow, 3P), panel -> panel.va_vec, body_aero.panels)

"The [`PolarRow`](@ref) of the panels of `body_aero` as they are now."
function pack_polars(body_aero::BodyAerodynamics)
    foreach(polar_arrays!, body_aero.polars.polars, body_aero.panels)
    return body_aero.polars
end

"The packed `number` by the `name` in the `arrays` of `body_aero`."
pack_number(body_aero::BodyAerodynamics, name, number) =
    pack!(body_aero.arrays(name, 1), (number,))

"""
    aero_center_induction(body_aero, panels, inflow, core_fraction; is_curved)

[`ring_induction`](@ref) at the aerodynamic centres. A panel does not see the bound vortices
of its own wing, on whose line it lies; with `is_curved` it sees what their being curved,
swept or cut by oblique ribs adds.
"""
function aero_center_induction(body_aero::BodyAerodynamics{P}, panels, inflow,
        core_fraction; is_curved) where {P}
    (; arrays) = body_aero
    induction = arrays(:aero_center_induction, 3P^2)
    length(body_aero.wings) == 1 || ring_induction(WHOLE_RINGS, panels.aero_centre, panels,
        inflow, core_fraction, induction)
    for wing_idx in eachindex(body_aero.wings)
        own = running_panels(body_aero, wing_idx)
        n = length(own)
        wing = pack_wing!(body_aero, wing_idx, own, panels, inflow)
        within = ring_induction(RINGS_WITHOUT_BOUND, wing.panels.aero_centre, wing.panels,
            wing.inflow, core_fraction, arrays(:within, 3n^2, wing_idx))
        is_curved && (within .+= curved_bound_induction!(body_aero.cache[wing_idx],
            wing.panels, wing.inflow, body_aero.aerodynamic_center_location, core_fraction))
        for slab in axes(within, 2), axis in 1:3, (i, point) in enumerate(own),
                (j, ring) in enumerate(own)
            induction[ring + P * (point - 1 + P * (axis - 1)), slab] =
                within[j + n * (i - 1 + n * (axis - 1)), slab]
        end
    end
    return induction
end

"""
    model_induction(body_aero, model::Model, panels, inflow, core_fraction)

[`ring_induction`](@ref) at the points where `model` solves the circulation: the control
points for `VSM`, the aerodynamic centres for `LLT`.
"""
model_induction(body_aero::BodyAerodynamics{P}, model::Model, panels, inflow,
        core_fraction) where {P} =
    model == VSM ? ring_induction(RINGS_WITHOUT_OWN_2D, panels.control_point, panels,
        inflow, core_fraction, body_aero.arrays(:induction, 3P^2)) :
    aero_center_induction(body_aero, panels, inflow, core_fraction; is_curved=false)

"""
    unpack_induction!(target, induction)

Fill `target`, by point, panel and axis, with the packed `induction` of
[`ring_induction`](@ref), so that `target[:, :, k] * gamma` is a velocity.
"""
function unpack_induction!(target::AbstractArray{T, 3}, induction) where {T}
    n_points, n_panels = size(target)
    for axis in 1:3, panel in 1:n_panels, point in 1:n_points
        target[point, panel, axis] = packed_number(T, induction,
            panel + n_panels * (point - 1 + n_points * (axis - 1)))
    end
    return target
end

"""
    calculate_AIC_matrices!(body_aero::BodyAerodynamics, model::Model, core_radius_fraction,
                            va_dist, va_unit_dist, target=body_aero.AIC)

Fill `target`, by point, panel and axis, with the velocity that unit circulation on each
panel induces where `model` solves the circulation. Each panel's wake leaves along its row
of `va_unit_dist`, at the speed `va_dist` [m/s].
"""
function calculate_AIC_matrices!(body_aero::BodyAerodynamics{P, W, T}, model::Model,
        core_radius_fraction, va_dist::AbstractVector{T}, va_unit_dist::AbstractMatrix{T},
        target::AbstractArray{T, 3}=body_aero.AIC) where {P, W, T}
    inflow = body_aero.arrays(:inflow, 3P)
    for i in 1:P, axis in 1:3
        store!(inflow, 3(i - 1) + axis, va_dist[i] * va_unit_dist[i, axis])
    end
    unpack_induction!(target, model_induction(body_aero, model, pack_panels(body_aero),
        inflow, pack_number(body_aero, :core_fraction, core_radius_fraction)))
    return nothing
end

"""
    calculate_circulation_distribution_elliptical_wing(gamma_i, body_aero::BodyAerodynamics,
                                                       gamma_0=1.0)

Write into `gamma_i` an elliptic circulation of peak `gamma_0` over each wing, its control
points measured along that wing's `spanwise_direction` from the wing's mid-span.
"""
function calculate_circulation_distribution_elliptical_wing(gamma_i,
        body_aero::BodyAerodynamics, gamma_0=1.0)
    for (wing_idx, wing) in enumerate(body_aero.wings)
        lo, hi = spanwise_extent(wing)
        axis = normalize(wing.spanwise_direction)
        for i in panel_range(body_aero, wing_idx)
            span_position = dot(body_aero.panels[i].control_point, axis) - (lo + hi) / 2
            # Clamped: a control point can lie outside the span of the unrefined sections
            gamma_i[i] = gamma_0 * sqrt(max(0.0, 1 - (2span_position / (hi - lo))^2))
        end
    end
    return nothing
end

"""
    update_effective_angle_of_attack!(alpha_corrected, body_aero::BodyAerodynamics, gamma,
                                      core_radius_fraction)

Write each panel's angle of attack [rad] at its aerodynamic centre into `alpha_corrected`,
the velocity there being its inflow and what the circulation `gamma` induces by
`body_aero.AIC_aero_center`, which this fills.
"""
function update_effective_angle_of_attack!(alpha_corrected,
        body_aero::BodyAerodynamics{P, W, T}, gamma, core_radius_fraction) where {P, W, T}
    (; arrays) = body_aero
    panels, inflow = pack_panels(body_aero), pack_inflow(body_aero)
    induction = aero_center_induction(body_aero, panels, inflow,
        pack_number(body_aero, :core_fraction, core_radius_fraction); is_curved=true)
    unpack_induction!(body_aero.AIC_aero_center, induction)
    velocity = copyto!(arrays(:aero_center_velocity, 3P), inflow)
    add_induced!(T, velocity, induction, pack!(arrays(:gamma, P), gamma))
    unpack!(alpha_corrected, section_flow(panels, velocity, arrays).alpha)
    return nothing
end

"""
    attached_trailed_loads!(force, moment, section_force, body_aero::BodyAerodynamics,
                            gamma, density, core_radius_fraction, reference_point)
    attached_trailed_loads(body_aero, gamma, density, core_radius_fraction, reference_point)
        -> (; force, moment, section_force)

Kutta–Joukowski force [N] on the vortices' legs between the bound vortex and the trailing
edge (Gaunaa, Li & Pirrung 2026). The leg at a section carries the difference of the
circulations `gamma` beside it and sees the mean of the inflows beside it plus the velocity
induced at its point as far along as the control points are.
`section_force` holds it by refined section (3 × sections of all wings); `force` and its
`moment` [N·m] about `reference_point` (3 × panels), which the first form adds to, split
it evenly over the panels beside.
"""
function attached_trailed_loads!(force, moment, section_force,
        body_aero::BodyAerodynamics{P, W, T}, gamma, density, core_radius_fraction,
        reference_point) where {P, W, T}
    (; arrays, aerodynamic_center_location, control_point_location) = body_aero
    panels, inflow = pack_panels(body_aero), pack_inflow(body_aero)
    circulation = pack!(arrays(:gamma, P), gamma)
    core_fraction = pack_number(body_aero, :core_fraction, core_radius_fraction)
    rho = pack_number(body_aero, :rho, density)
    along = (control_point_location - aerodynamic_center_location) /
        (1 - aerodynamic_center_location)
    for wing_idx in eachindex(body_aero.wings)
        own = running_panels(body_aero, wing_idx)
        n = length(own)
        wing = pack_wing!(body_aero, wing_idx, own, panels, inflow)
        legs = section_legs(wing.panels, along, arrays, wing_idx)
        induction = ring_induction(WHOLE_RINGS, legs.point, panels, inflow, core_fraction,
            arrays(:leg_induction, 3(n + 1) * P, wing_idx))
        induced = fill!(arrays(:leg_velocity, 3(n + 1), wing_idx), 0.0)
        add_induced!(T, induced, induction, circulation)
        own_circulation = arrays(:gamma, n, wing_idx)
        for slab in axes(circulation, 2), (to, from) in enumerate(own)
            own_circulation[to, slab] = circulation[from, slab]
        end
        leg_force = leg_forces(T, legs.leg, wing.inflow, induced, own_circulation, rho,
            arrays(:leg_force, 3(n + 1), wing_idx))
        for section in 1:n+1
            on_leg = packed_vector(T, leg_force, section)
            arm = packed_vector(T, legs.point, section) - SVector{3}(reference_point)
            beside = own[max(section - 1, 1):min(section, n)]
            for i in beside
                @views force[:, i] .+= on_leg ./ length(beside)
                @views moment[:, i] .+= cross(arm, on_leg) ./ length(beside)
            end
            place = step(own) > 0 ? section : n + 2 - section
            section_force[:, minimum(own) + wing_idx - 2 + place] .= on_leg
        end
    end
    return nothing
end

function attached_trailed_loads(body_aero::BodyAerodynamics{P, W, T}, gamma, density,
        core_radius_fraction, reference_point) where {P, W, T}
    force, moment = zeros(T, 3, P), zeros(T, 3, P)
    section_force = zeros(T, 3, P + length(body_aero.wings))
    attached_trailed_loads!(force, moment, section_force, body_aero, gamma, density,
        core_radius_fraction, reference_point)
    return (; force, moment, section_force)
end

"""
    bridle_line_loads!(force, midpoint, body_aero::BodyAerodynamics, va_ref_vec, density)

Write the drag [N] of each of `body_aero.bridle_lines` and the middle of it, where it acts,
into `force` and `midpoint` (3 × lines). A line sees the apparent wind at its middle on the
turning body, or `va_ref_vec` where the inflow was set by panel. Friction runs from the
lower end of a line to the higher one.
"""
function bridle_line_loads!(force, midpoint, body_aero::BodyAerodynamics{P, W, T},
        va_ref_vec, density) where {P, W, T}
    (; arrays, bridle_lines, omega, reference_point) = body_aero
    n = length(bridle_lines)
    n == 0 && return nothing
    end_1, end_2 = arrays(:line_end_1, 3n), arrays(:line_end_2, 3n)
    inflow, diameters = arrays(:line_inflow, 3n), arrays(:line_diameter, n)
    for (i, (one, other, diameter)) in enumerate(bridle_lines)
        lower, higher = one[3] > other[3] ? (other, one) : (one, other)
        middle = (lower + higher) / 2
        midpoint[:, i] .= middle
        va = body_aero.has_distributed_va ? SVector{3, T}(va_ref_vec) :
            SVector{3, T}(body_aero.va_vec) -
            cross(SVector{3, T}(omega), middle - SVector{3, T}(reference_point))
        for axis in 1:3
            place = 3(i - 1) + axis
            store!(end_1, place, T(lower[axis]))
            store!(end_2, place, T(higher[axis]))
            store!(inflow, place, va[axis])
        end
        store!(diameters, i, T(diameter))
    end
    unpack!(force, cable_drag(T, end_1, end_2, diameters, inflow, BRIDLE_DRAG_COEFFICIENT,
        BRIDLE_FRICTION_COEFFICIENT, pack_number(body_aero, :rho, density),
        arrays(:line_force, 3n)))
    return nothing
end

"Drag coefficient of the flow across a bridle line."
const BRIDLE_DRAG_COEFFICIENT = 1.1
"Friction coefficient of the flow along a bridle line."
const BRIDLE_FRICTION_COEFFICIENT = 0.01

@inline function intersect_line_with_plane(
    x_cp, f_unit, plane_point, plane_normal; tol=1e-6
)
    numerator = plane_normal[1]*(plane_point[1]-x_cp[1]) +
                plane_normal[2]*(plane_point[2]-x_cp[2]) +
                plane_normal[3]*(plane_point[3]-x_cp[3])
    denominator = dot(plane_normal, f_unit)
    abs(denominator) < tol && return nothing
    λ = numerator / denominator
    return SVector{3}(x_cp[1] + λ*f_unit[1],
                      x_cp[2] + λ*f_unit[2],
                      x_cp[3] + λ*f_unit[3])
end

@inline function point_in_quad(pt, corners)
    return point_in_triangle(pt, corners, 1, 2, 3) ||
           point_in_triangle(pt, corners, 1, 3, 4)
end

@inline function point_in_triangle(
    pt, corners, c0, c1, c2; tol=1e-8
)
    uu = 0.0; uv = 0.0; vv = 0.0; wu = 0.0; wv = 0.0
    @inbounds for k in 1:3
        uk = corners[k, c1] - corners[k, c0]
        vk = corners[k, c2] - corners[k, c0]
        wk = pt[k] - corners[k, c0]
        uu += uk * uk
        uv += uk * vk
        vv += vk * vk
        wu += wk * uk
        wv += wk * vk
    end

    denom = uv * uv - uu * vv
    abs(denom) < 1e-12 && return false

    s = (uv * wv - vv * wu) / denom
    t = (uv * wu - uu * wv) / denom
    return (s >= -tol) && (t >= -tol) && (s + t <= 1 + tol)
end

"""
    find_center_of_pressure!(center_of_pressure, body_aero::BodyAerodynamics, force,
                             moment, reference_point; force_tol=1e-12)

Set `center_of_pressure` to the first point where the line of action of `force` and
`moment` about `reference_point` crosses a panel, or to `NaN` where it crosses none.
"""
function find_center_of_pressure!(
    center_of_pressure,
    body_aero::BodyAerodynamics,
    force,
    moment,
    reference_point;
    force_tol::Float64 = 1e-12
)
    F = force
    M0 = moment
    r0 = reference_point
    F_norm_sq = dot(F, F)
    center_of_pressure .= NaN
    # Treat near-zero forces as "CoP undefined"
    if !(isfinite(F_norm_sq)) || F_norm_sq ≤ force_tol^2
        return center_of_pressure
    end

    on_line = SVector{3}(r0) + cross(SVector{3}(F), SVector{3}(M0)) / F_norm_sq
    f_unit = SVector{3}(F) / sqrt(F_norm_sq)
    for panel in body_aero.panels
        corners = panel.corner_points
        corner = SVector{3}(corners[1, 1], corners[2, 1], corners[3, 1])
        normal = cross(SVector{3}(corners[1, 2], corners[2, 2], corners[3, 2]) - corner,
            SVector{3}(corners[1, 3], corners[2, 3], corners[3, 3]) - corner)
        iszero(norm(normal)) && continue
        intersection = intersect_line_with_plane(on_line, f_unit, corner,
            normal / norm(normal))
        if !isnothing(intersection) && point_in_quad(intersection, corners)
            center_of_pressure .= intersection
            return center_of_pressure
        end
    end
    return center_of_pressure
end

"""
    compute_panel_center_of_pressures!(panel_cp_locations, body_aero::BodyAerodynamics,
                                       f_distribution, m_distribution, reference_point)

Set each entry of `panel_cp_locations` to the point on its panel's chord, clamped between
leading and trailing edge, where the panel's column of `f_distribution` gives its column of
`m_distribution` about `reference_point`; to the aerodynamic center where that force has
no finite component normal to the chord.
"""
function compute_panel_center_of_pressures!(
    panel_cp_locations,
    body_aero::BodyAerodynamics,
    f_distribution::AbstractMatrix,
    m_distribution::AbstractMatrix,
    reference_point
)
    for i in eachindex(body_aero.panels)
        panel = body_aero.panels[i]
        @views F = f_distribution[:, i]
        @views M_ref = m_distribution[:, i]
        ac = panel.aero_center
        chord_dir = panel.x_airf
        span_dir = panel.y_airf
        c = panel.chord

        # Guard against non-finite forces and near-zero forces
        if !all(isfinite, F) || dot(F, F) ≤ 1e-24
            panel_cp_locations[i] .= ac
            continue
        end

        # cross(r, F) where r = ac - reference_point
        rx = ac[1]-reference_point[1]
        ry = ac[2]-reference_point[2]
        rz = ac[3]-reference_point[3]
        crx = ry*F[3] - rz*F[2]
        cry = rz*F[1] - rx*F[3]
        crz = rx*F[2] - ry*F[1]

        # m_pitch = dot(M_ref - cross(r,F), span_dir)
        m_pitch = (M_ref[1]-crx)*span_dir[1] +
                  (M_ref[2]-cry)*span_dir[2] +
                  (M_ref[3]-crz)*span_dir[3]

        # F_perp_mag = dot(cross(chord_dir, F), span_dir)
        cx = chord_dir[2]*F[3] - chord_dir[3]*F[2]
        cy = chord_dir[3]*F[1] - chord_dir[1]*F[3]
        cz = chord_dir[1]*F[2] - chord_dir[2]*F[1]
        F_perp_mag = cx*span_dir[1] + cy*span_dir[2] +
                     cz*span_dir[3]

        if abs(F_perp_mag) < 1e-12
            panel_cp_locations[i] .= ac
            continue
        end

        ac_share = body_aero.aerodynamic_center_location
        lever = clamp(m_pitch / F_perp_mag, -ac_share * c, (1 - ac_share) * c)
        panel_cp_locations[i] .= (
            ac[1] + lever*chord_dir[1],
            ac[2] + lever*chord_dir[2],
            ac[3] + lever*chord_dir[3])
    end

    return panel_cp_locations
end

"""
    set_pitch_rate_dist!(body_aero, omega)

Fill `body_aero.pitch_rate_dist` from a rigid-body turn rate by projecting it
onto each panel's own spanwise axis. Panels with different dihedral see
different rates from the same `omega`.
"""
function set_pitch_rate_dist!(body_aero::BodyAerodynamics, omega)
    for (i, panel) in enumerate(body_aero.panels)
        body_aero.pitch_rate_dist[i] = dot(omega, panel.y_airf)
    end
    return nothing
end

"""
    turn_wing_legs!(body_aero::BodyAerodynamics, direction=nothing)

Lead the bound vortices of the panels to the trailing edge square to their line, or along
the unit vector `direction`, and move the control points between those legs.
"""
function turn_wing_legs!(body_aero::BodyAerodynamics{P, W, T}, direction=nothing
        ) where {P, W, T}
    (; arrays) = body_aero
    along = isnothing(direction) ? nothing : pack!(arrays(:leg_direction, 3), direction)
    for wing_idx in eachindex(body_aero.wings)
        own = running_panels(body_aero, wing_idx)
        panels = view(body_aero.panels, own)
        te = arrays(:edge, 3(length(own) + 1), wing_idx)
        pack_vectors!(te, panel -> panel.TE_point_1, panels)
        for axis in 1:3
            store!(te, 3length(own) + axis, last(panels).TE_point_2[axis])
        end
        packed = select_panels!(PanelArrays(arrays, length(own), wing_idx),
            pack_panels(body_aero), own)
        turn_legs!(packed, te, body_aero.aerodynamic_center_location,
            body_aero.control_point_location, along)
        for (i, panel) in enumerate(panels)
            panel.trailing_point_1 .= packed_vector(T, packed.te_1, i)
            panel.trailing_point_2 .= packed_vector(T, packed.te_2, i)
            panel.control_point .= packed_vector(T, packed.control_point, i)
        end
    end
    return nothing
end

"""
    reset_legs!(body_aero::BodyAerodynamics)

Lead the bound vortices to the trailing edge along the ribs again.
"""
function reset_legs!(body_aero::BodyAerodynamics)
    for (wing_idx, wing) in enumerate(body_aero.wings)
        for (i, panel_idx) in enumerate(panel_range(body_aero, wing_idx))
            panel = body_aero.panels[panel_idx]
            panel.trailing_point_1 .= panel.TE_point_1
            panel.trailing_point_2 .= panel.TE_point_2
            panel.control_point .= matrix_row(wing.panel_props.control_points, i)
        end
    end
    return nothing
end

"""
    turn_legs_downstream!(body_aero::BodyAerodynamics)

[`turn_wing_legs!`](@ref) along the mean of the panels' apparent wind. Where that has no
direction or does not lead to the trailing edge the legs stay along the ribs, with a
warning.
"""
function turn_legs_downstream!(body_aero::BodyAerodynamics)
    va_mean = mean(SVector{3}(panel.va_vec) for panel in body_aero.panels)
    speed = mean(norm(panel.va_vec) for panel in body_aero.panels)
    if norm(va_mean) <= 1e-3 * speed
        @warn "The mean apparent wind is zero: the legs stay along the ribs"
        return nothing
    end
    try
        turn_wing_legs!(body_aero, va_mean ./ norm(va_mean))
    catch failure
        failure isa SolverError || rethrow()
        @warn "The legs stay along the ribs: $(failure.msg)"
        reset_legs!(body_aero)
    end
    return nothing
end

"""
    prescribed_va_directions(va, spanwise)

Lift and side unit vectors, `(; dir_lift, dir_side)`, of inflow `va` on a wing along
`spanwise`: lift normal to both, side normal to lift and `va`.
"""
@inline function prescribed_va_directions(va, spanwise)
    dir_lift = normalize(cross(va, spanwise))
    return (; dir_lift, dir_side=cross(dir_lift, va) / norm(va))
end

"""
    set_va!(body_aero::BodyAerodynamics, va_vec::VelVector, omega=zeros(MVec3);
            reference_point=body_aero.reference_point)

Set a uniform apparent wind and a body turn rate, and turn
`STREAMWISE` legs along it. Each panel sees `va_vec - omega × (control_point -
reference_point)`.

# Arguments
- body_aero::BodyAerodynamics: The [`BodyAerodynamics`](@ref) struct to modify
- `va_vec::VelVector`: Velocity vector of the apparent wind speed       [m/s]
- `omega::VelVector`: Turn rate vector around x y and z axis            [rad/s]
- `reference_point`: Point the body turns about, stored on `body_aero`  [m]

`omega` is also projected onto each panel's spanwise axis into
`pitch_rate_dist`, which the solver reads when `flow_curvature` is enabled.
"""
function set_va!(body_aero::BodyAerodynamics{P, W, T}, va_vec::AbstractVector,
                 omega=zeros(MVector{3, T});
                 reference_point=body_aero.reference_point) where {P, W, T}
    body_aero.omega .= omega
    body_aero.reference_point .= reference_point
    set_pitch_rate_dist!(body_aero, omega)
    body_aero.leg_direction == STREAMWISE && reset_legs!(body_aero)

    for panel in body_aero.panels
        panel.va_vec .= va_vec .-
            omega × (panel.control_point .- body_aero.reference_point)
    end
    body_aero.leg_direction == STREAMWISE && turn_legs_downstream!(body_aero)
    getfield(body_aero, :va_vec) .= va_vec
    body_aero.has_distributed_va = false
    return nothing
end

"""
    set_va!(body_aero::BodyAerodynamics, va_vec_dist::AbstractMatrix;
            pitch_rate_dist=nothing)

Set a per-panel inflow distribution. `pitch_rate_dist` gives each panel's rotation
rate about its own spanwise axis [rad/s], positive nose-up; build it with
[`section_pitch_rate`](@ref) when the structure deforms, since twist and flapping
rates differ per section and no single body rate describes them. It is reset to
zero when omitted, because this method takes no `omega` and a stale one would
silently feed the `flow_curvature` moment.
"""
function set_va!(body_aero::BodyAerodynamics, va_vec_dist::AbstractMatrix;
                 pitch_rate_dist=nothing)
    size(va_vec_dist, 1) != length(body_aero.panels) &&
        throw(ArgumentError(
            "Number of rows in va_vec_dist should be equal to number of panels."))
    if isnothing(pitch_rate_dist)
        body_aero.pitch_rate_dist .= 0
    else
        length(pitch_rate_dist) != length(body_aero.panels) &&
            throw(ArgumentError(
                "Length of pitch rate distribution should be equal to number of panels."))
        body_aero.pitch_rate_dist .= pitch_rate_dist
    end

    for (i, panel) in enumerate(body_aero.panels)
        panel.va_vec .= va_vec_dist[i, :]
    end

    if body_aero.leg_direction == STREAMWISE
        reset_legs!(body_aero)
        turn_legs_downstream!(body_aero)
    end
    getfield(body_aero, :va_vec) .= [mean(va_vec_dist[:,i]) for i in 1:3]
    body_aero.has_distributed_va = true
    return nothing
end

"""
    apparent_wind(alpha, beta, va)

Apparent wind vector in the body frame [m/s] at angle of attack `alpha` [rad], sideslip
`beta` [rad] and apparent wind speed `va` [m/s].
"""
apparent_wind(alpha, beta, va) =
    va .* [cos(alpha) * cos(beta), sin(beta), sin(alpha) * cos(beta)]

"""
    set_va!(body_aero::BodyAerodynamics, settings::VSMSettings)

Set the uniform inflow of `body_aero` to the [`apparent_wind`](@ref) at the `alpha` and
`beta` [°] and apparent wind speed `va` [m/s] of `settings.condition`, turning the body
about `body_aero.reference_point` at its `yaw_rate` [°/s] about Z_b.

# Example
```julia
settings = VSMSettings("path/to/settings.yaml")
body_aero = BodyAerodynamics([wing])
set_va!(body_aero, settings)
```
"""
function set_va!(body_aero::BodyAerodynamics, settings::VSMSettings)
    condition = settings.condition
    va_vec = apparent_wind(deg2rad(condition.alpha), deg2rad(condition.beta),
        condition.va)
    set_va!(body_aero, va_vec, [0.0, 0.0, deg2rad(condition.yaw_rate)])
end
