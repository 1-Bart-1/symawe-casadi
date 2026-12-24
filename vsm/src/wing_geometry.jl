"""
    mutable struct Section{T}

Represents a wing section with leading edge, trailing edge, and aerodynamic properties.

# Fields
- `LE_point::MVector{3, T}`: Leading edge point coordinates
- `TE_point::MVector{3, T}`: Trailing edge point coordinates
- `aero_model::AeroModel`: [`AeroModel`](@ref)
- `aero_data::AeroData`: See: [`AeroData`](@ref)
- `section_aero::Union{Nothing, SectionAero}`: optional surface aero table, see
  [`SectionAero`](@ref)
"""
mutable struct Section{T}
    LE_point::MVector{3, T}
    TE_point::MVector{3, T}
    aero_model::AeroModel
    aero_data::AeroData
    section_aero::Union{Nothing, SectionAero}
end

Section{T}(; LE_point=zeros(MVector{3, T}), TE_point=zeros(MVector{3, T}),
           aero_model=INVISCID, aero_data=nothing, section_aero=nothing) where {T} =
    Section{T}(LE_point, TE_point, aero_model, aero_data, section_aero)

Section() = Section{Float64}()

"""
    Section(LE_point, TE_point, aero_model)

Create a new wing section with the specified leading edge point, trailing edge point,
and aerodynamic model.

# Arguments
- `LE_point::PosVector`: Leading edge point coordinates
- `TE_point::PosVector`: Trailing edge point coordinates
- `aero_model::AeroModel`: Aerodynamic model type (e.g., INVISCID, POLAR_VECTORS)

# Returns
- `Section`: A new section with the specified parameters and no aerodynamic data
"""
function Section(LE_point, TE_point, aero_model)
    return Section{Float64}(MVector{3,Float64}(LE_point), MVector{3,Float64}(TE_point),
                            aero_model, nothing, nothing)
end

function Section(LE_point, TE_point, aero_model, aero_data, section_aero=nothing)
    return Section{Float64}(MVector{3,Float64}(LE_point), MVector{3,Float64}(TE_point),
                            aero_model, aero_data, section_aero)
end

"""
    span_order_key(section) -> Float64

Spanwise coordinate that [`normalize_span_order!`](@ref) and `refine!`'s
`sort_sections` order sections on.
"""
@inline span_order_key(s::Section) = s.LE_point[2]

"""
    normalize_span_order!(sections) -> sections

Reverse `sections` if they do not already run `+y` to `-y`, the order panel normals
are built from. Use `refine!`'s `sort_sections` for a scrambled list.
"""
function normalize_span_order!(sections)
    length(sections) > 1 && span_order_key(last(sections)) >
        span_order_key(first(sections)) && reverse!(sections)
    return sections
end

function reinit!(section::Section, LE_point, TE_point, aero_model=nothing,
                aero_data=nothing, section_aero=nothing)
    section.LE_point .= LE_point
    section.TE_point .= TE_point
    (!isnothing(aero_model)) && (section.aero_model = aero_model)
    if !isnothing(aero_data)
        # NTuple is immutable, so we must assign directly
        # For mutable types (Vector, Matrix), we can broadcast for efficiency
        if aero_data isa NTuple || aero_data isa Tuple || isnothing(section.aero_data)
            section.aero_data = aero_data
        else
            section.aero_data .= aero_data
        end
    end
    (!isnothing(section_aero)) && (section.section_aero = section_aero)
    nothing
end

function reinit!(refined_section::Section{Tr}, section::Section) where {Tr}
    reinit!(
        refined_section,
        section.LE_point,
        section.TE_point,
        section.aero_model,
        section.aero_data,
        section.section_aero,
    )
end

"""
    copy_sections(sections) -> Vector{Section}

Copy a vector of [`Section`](@ref)s into fresh objects with their own
`LE_point`/`TE_point` storage; the read-only `aero_data`/`section_aero` tables are
shared by reference.
"""
function copy_sections(sections::AbstractVector{Section{T}}) where {T}
    copies = [Section{T}() for _ in sections]
    for (dest, src) in zip(copies, sections)
        reinit!(dest, src)
    end
    return copies
end

"""
    validate_section_aero(sections)

Enforce the all-or-none surface-aero rule and a uniform node resolution: either every
section in `sections` carries [`SectionAero`](@ref) or none does, and all present tables
share the same node count. Throws `ArgumentError` on a violation.
"""
function validate_section_aero(sections)
    have = [!isnothing(s.section_aero) for s in sections]
    all(have) || !any(have) || throw(ArgumentError(
        "Section aero must be present on all sections or none " *
        "(found $(count(have))/$(length(have)))."))
    any(have) || return nothing
    reference = size(sections[findfirst(have)].section_aero.cp, 1)
    for s in sections
        size(s.section_aero.cp, 1) == reference ||
            throw(ArgumentError("All sections must share the same surface node count."))
    end
    return nothing
end

"""
    PanelProperties

Geometry of a wing's panels, a row per panel.

# Fields
- `aero_centers`, `control_points`: where the loads act and where the circulation is solved
- `bound_points_1`, `bound_points_2`: ends of the bound vortex
- `x_airf`, `y_airf`, `z_airf`: unit vectors along the chord, along the span and normal to
  both; the chord's is square to the bound vortex
- `chords`, `widths`: size of each panel [m], square to and along the bound vortex
"""
@with_kw mutable struct PanelProperties{P, T}
    aero_centers::Matrix{T} = zeros(T, P, 3)
    control_points::Matrix{T} = zeros(T, P, 3)
    bound_points_1::Matrix{T} = zeros(T, P, 3)
    bound_points_2::Matrix{T} = zeros(T, P, 3)
    x_airf::Matrix{T} = zeros(T, P, 3)
    y_airf::Matrix{T} = zeros(T, P, 3)
    z_airf::Matrix{T} = zeros(T, P, 3)
    chords::Vector{T} = zeros(T, P)
    widths::Vector{T} = zeros(T, P)
end

"""
    pack_points(sections, edge)

The points `edge` (`:LE_point` or `:TE_point`) of `sections`, see [`pack`](@ref).
"""
pack_points(sections::AbstractVector{Section{T}}, edge) where {T} =
    pack!(empty_pack(T, 3length(sections)),
        (getfield(section, edge)[axis] for section in sections for axis in 1:3))

"""
    update_panel_properties!(panel_props::PanelProperties, sections;
                             aerodynamic_center_location=0.25, control_point_location=0.75)

Lay panels between `sections`, their bound vortex and control point at those shares of the
chord behind the leading edge.
"""
function update_panel_properties!(panel_props::PanelProperties{P, T},
        sections::AbstractVector{Section{T}}; aerodynamic_center_location=0.25,
        control_point_location=0.75) where {P, T}
    panels = make_panels(T, pack_points(sections, :LE_point),
        pack_points(sections, :TE_point), aerodynamic_center_location,
        control_point_location)
    by_panel(target, packed) = for i in 1:panels.count
        target[i, :] .= packed_vector(T, packed, i)
    end
    by_panel(panel_props.aero_centers, panels.aero_centre)
    by_panel(panel_props.control_points, panels.control_point)
    by_panel(panel_props.bound_points_1, panels.bound_1)
    by_panel(panel_props.bound_points_2, panels.bound_2)
    by_panel(panel_props.x_airf, panels.x)
    by_panel(panel_props.y_airf, panels.y)
    by_panel(panel_props.z_airf, panels.z)
    unpack!(panel_props.chords, panels.chord)
    unpack!(panel_props.widths, panels.width)
    return nothing
end


"""
    Wing

Represents a wing composed of multiple sections with aerodynamic properties.

# Core Fields (all wings)
- `n_panels::Int16`: Number of panels in aerodynamic mesh
- `n_unrefined_sections::Int16`: Number of unrefined sections (sections before mesh
  refinement)
- `spanwise_distribution`::PanelDistribution: [`PanelDistribution`](@ref)
- `spanwise_direction::MVec3`: Wing span direction vector
- `sections::AbstractVector{<:Section}`: Vector of wing sections, see: [`Section`](@ref)
- `refined_sections::AbstractVector{<:Section}`: Vector of refined wing sections, see:
  [`Section`](@ref)
- `remove_nan::Bool`: Wether to remove the NaNs from interpolations or not
- `use_prior_polar::Bool`: Keep previously-initialized section/panel polar data when
  refining geometry updates
- `crease_frac::Float64`: chordwise flap-hinge fraction (0–1) used when plotting the
  deflected plate

# Deformation Fields (optional, for deformable wings)
- `non_deformed_sections::AbstractVector{<:Section}`: Original undeformed sections
- `theta_dist::Vector{Float64}`: Panel twist angle distribution
- `delta_dist::Vector{Float64}`: Trailing edge deflection distribution

# Physical Properties (optional, for OBJ-based wings)
- `mass::Float64`: Total wing mass in kg (0.0 if not applicable)
- `gamma_tip::Float64`: Angular extent from center to wing tip (0.0 if not applicable)
- `inertia_tensor::Matrix{Float64}`: 3x3 inertia tensor (empty if not applicable)
- `T_cad_body::MVec3`: Translation from CAD to body frame (zeros if not applicable)
- `R_cad_body::MMat3`: Rotation from CAD to body frame (identity if not applicable)
- `radius::Float64`: Wing curvature radius (0.0 if not applicable)
- `le_interp::Union{Nothing, NTuple{3, Extrapolation}}`: Leading edge interpolation
- `te_interp::Union{Nothing, NTuple{3, Extrapolation}}`: Trailing edge interpolation
- `area_interp::Union{Nothing, Extrapolation}`: Area interpolation
"""
mutable struct Wing{P, T} <: AbstractWing{T}
    n_panels::Int16
    n_unrefined_sections::Int16
    spanwise_distribution::PanelDistribution
    panel_props::PanelProperties{P, T}
    spanwise_direction::MVector{3, T}
    unrefined_sections::Vector{Section{T}}
    refined_sections::Vector{Section{T}}
    remove_nan::Bool
    use_prior_polar::Bool
    billowing_percentage::Float64  # TE billow as percentage of arc length (0=flat)
    crease_frac::T

    # Grouping
    # Maps each refined panel index to unrefined section index (1 to n_unrefined_sections)
    refined_panel_mapping::Vector{Int16}

    # Linear interpolation cache from unrefined sections to refined sections.
    # For refined section i: value = weight * unrefined[left_idx] + (1 - weight) *
    # unrefined[left_idx + 1]. First refined section is pinned to weight==1, left_idx==1
    # (takes unrefined[1]); last refined section is pinned to weight==0, left_idx==n_unref-1
    # (takes unrefined[end]).
    refined_section_left_idx::Vector{Int16}  # Length: n_panels + 1
    refined_section_weight::Vector{T}        # Length: n_panels + 1

    # Deformation fields
    non_deformed_sections::Vector{Section{T}}
    theta_dist::Vector{T}  # Length: n_panels (panel twist angles)
    delta_dist::Vector{T}  # Length: n_panels (panel TE deflection angles)

    # Physical properties (OBJ-based wings)
    mass::T
    gamma_tip::T
    inertia_tensor::Matrix{T}
    T_cad_body::MVector{3, T}
    R_cad_body::MMatrix{3, 3, T, 9}
    radius::T
    le_interp::Union{Nothing, NTuple{3, Interpolations.Extrapolation}}
    te_interp::Union{Nothing, NTuple{3, Interpolations.Extrapolation}}
    area_interp::Union{Nothing, Interpolations.Extrapolation}
end


"""
    Wing(n_panels::Int;
         n_unrefined_sections=nothing,
         spanwise_distribution::PanelDistribution=LINEAR,
         spanwise_direction::PosVector=MVec3([0.0, 1.0, 0.0]),
         remove_nan::Bool=true,
         use_prior_polar::Bool=false,
         billowing_percentage::Float64=0.0)

Constructor for a [`Wing`](@ref) struct with default values that initializes the sections
and refined sections as empty arrays. Creates a basic wing suitable for YAML-based
construction.

# Parameters
- `n_panels::Int`: Number of panels in aerodynamic mesh
- `n_unrefined_sections::Int`: Number of unrefined sections (inferred from added sections
  for YAML wings)
- `spanwise_distribution`::PanelDistribution = LINEAR: [`PanelDistribution`](@ref)
- `spanwise_direction::MVec3` = MVec3([0.0, 1.0, 0.0]): Wing span direction vector
- `remove_nan::Bool`: Whether to remove the NaNs from interpolations or not
- `use_prior_polar::Bool`: Reuse prior refined/panel polar mapping during geometry-only
  updates
- `billowing_percentage::Float64`: TE billow as percentage of arc length (0=flat)
"""
function Wing(n_panels::Int;
    n_unrefined_sections::Union{Nothing, Int}=nothing,
        spanwise_distribution::PanelDistribution=LINEAR,
        spanwise_direction::PosVector=MVec3([0.0, 1.0, 0.0]),
        remove_nan::Bool=true,
        use_prior_polar::Bool=false,
        billowing_percentage=0.0,
        crease_frac=0.75)

    # For YAML wings, n_unrefined_sections will be set when sections are added
    # Set to 0 as placeholder for now
    n_unrefined_sections_value::Int16 =
        isnothing(n_unrefined_sections) ? Int16(0) : Int16(n_unrefined_sections)

    panel_props::PanelProperties{n_panels, Float64} = PanelProperties{n_panels, Float64}()
    spanwise_direction_m::MVector{3, Float64} = MVector{3, Float64}(spanwise_direction)

    # Initialize with default/empty values for optional fields
    Wing{n_panels, Float64}(
        Int16(n_panels), n_unrefined_sections_value, spanwise_distribution, panel_props,
        spanwise_direction_m,
        Section{Float64}[], Section{Float64}[], remove_nan, use_prior_polar,
        Float64(billowing_percentage),
        Float64(crease_frac),
        # Grouping
        Int16[],
        # Refined-section interpolation cache
        Int16[], Float64[],
        # Deformation fields
        Section{Float64}[], zeros(max(0, n_panels)), zeros(max(0, n_panels)),
        # Physical properties (defaults for non-OBJ wings)
        0.0, 0.0, zeros(0, 0), zeros(MVec3), MMat3(I),
        0.0, nothing, nothing, nothing
    )
end

"""
    reinit!(wing::AbstractWing; aerodynamic_center_location=0.25,
            control_point_location=0.75)

Lay the panels of `wing` between its refined sections as they are now, deformed or not, with
the bound vortex and the control point at those shares of the chord. Use [`refine!`](@ref)
to lay the refined sections themselves.
"""
reinit!(wing::AbstractWing; kwargs...) =
    update_panel_properties!(wing.panel_props, wing.refined_sections; kwargs...)

"""
    rotate!(wing::AbstractWing, angle; axis=[0.0, 0.0, 1.0], point=zeros(3))

Turn all sections of `wing` and its `spanwise_direction` by `angle` [rad] about the `axis`
through `point`, by the right-hand rule. [`reinit!`](@ref) a body of the wing afterwards.
"""
function rotate!(wing::AbstractWing, angle; axis=[0.0, 0.0, 1.0], point=zeros(3))
    unit = SVector{3}(axis) / norm(axis)
    turned(vec) = vec * cos(angle) + cross(unit, vec) * sin(angle) +
        unit * dot(unit, vec) * (1 - cos(angle))
    for sections in (wing.unrefined_sections, wing.refined_sections,
            wing.non_deformed_sections), section in sections
        for edge in (section.LE_point, section.TE_point)
            edge .= point .+ turned(SVector{3}(edge) - SVector{3}(point))
        end
    end
    wing.spanwise_direction .= turned(SVector{3}(wing.spanwise_direction))
    return nothing
end

"""
    unrefined_deform!(wing::Wing, theta_angles=nothing, delta_angles=nothing)

Apply deformation angles defined per unrefined section.

Refined-section twist and TE-deflection values are computed by linear interpolation
from the unrefined-section inputs using the precomputed `refined_section_left_idx` /
`refined_section_weight` cache built at refinement time. Endpoint refined sections
take the unrefined endpoint values exactly. The panel-level `theta_dist` /
`delta_dist` arrays are then filled by averaging adjacent refined-section values, so
downstream consumers (solver, body aerodynamics) see a per-panel value.

# Arguments
- `wing::Wing`: Wing to deform (must have non_deformed_sections, populated by
  `refine!` for manual/YAML wings or by OBJ refinement for OBJ-based wings).
- `theta_angles::AbstractVector`: Twist angles in radians, one per unrefined section.
  Pass `nothing` to leave twist unchanged.
- `delta_angles::AbstractVector`: TE deflection angles in radians, one per unrefined
  section. Pass `nothing` to leave deflection unchanged.

# Keyword arguments
- `smooth`, `smooth_window`: accepted for backwards compatibility with callers of
  `deform!`, but ignored here — the linear interpolation between unrefined sections
  is already smooth, so no post-hoc smoothing is applied.
"""
function unrefined_deform!(wing::Wing, theta_angles=nothing, delta_angles=nothing;
                           smooth=false, smooth_window=nothing)
    can_deform = !isempty(wing.non_deformed_sections)
    isnothing(theta_angles) && isnothing(delta_angles) && return nothing

    if !can_deform
        throw(ArgumentError(
            "This Wing has no non_deformed_sections to deform from. " *
            "Call refine!(wing) before calling unrefined_deform!."))
    end

    n_unref = wing.n_unrefined_sections
    !isnothing(theta_angles) && length(theta_angles) != n_unref &&
        throw(ArgumentError(
            "theta_angles must have length n_unrefined_sections = $(n_unref), " *
            "got $(length(theta_angles))"))
    !isnothing(delta_angles) && length(delta_angles) != n_unref &&
        throw(ArgumentError(
            "delta_angles must have length n_unrefined_sections = $(n_unref), " *
            "got $(length(delta_angles))"))

    n_sec = wing.n_panels + 1
    length(wing.refined_section_left_idx) == n_sec &&
        length(wing.refined_section_weight) == n_sec ||
        throw(ArgumentError(
            "Refined-section interpolation cache is not initialized. " *
            "Call refine!(wing) first."))

    if !isnothing(theta_angles)
        section_thetas = interpolate_unrefined_to_refined(wing, theta_angles)
        twist_refined_sections!(wing, section_thetas)
        for i in 1:wing.n_panels
            wing.theta_dist[i] = (section_thetas[i] + section_thetas[i + 1]) / 2
        end
    end
    if !isnothing(delta_angles)
        section_deltas = interpolate_unrefined_to_refined(wing, delta_angles)
        for i in 1:wing.n_panels
            wing.delta_dist[i] = (section_deltas[i] + section_deltas[i + 1]) / 2
        end
    end
    return nothing
end

"""
    interpolate_unrefined_to_refined(wing, unrefined_values) -> Vector

Linearly interpolate `unrefined_values` (length `n_unrefined_sections`) to refined
sections (length `n_panels + 1`) using the cached weights. Endpoints match exactly.
"""
function interpolate_unrefined_to_refined(wing::Wing{P, T},
                                            unrefined_values) where {P, T}
    n_sec = wing.n_panels + 1
    out = Vector{T}(undef, n_sec)
    for i in 1:n_sec
        l = wing.refined_section_left_idx[i]
        wl = wing.refined_section_weight[i]
        out[i] = wl * unrefined_values[l] + (one(T) - wl) * unrefined_values[l + 1]
    end
    return out
end

"""
    smooth_distribution!(dist, window_size)

Apply moving average smoothing to a distribution in-place.
Uses a centered window of size `window_size` (must be odd).

# Arguments
- `dist::Vector{Float64}`: Distribution to smooth (modified in-place)
- `window_size::Int`: Size of smoothing window (must be odd)
"""
function smooth_distribution!(dist::Vector{Float64}, window_size::Int)
    n = length(dist)
    window_size <= 1 && return nothing
    n <= window_size && return nothing

    # Create temporary copy
    dist_copy = copy(dist)
    half_window = div(window_size, 2)

    # Apply moving average
    for i in 1:n
        start_idx = max(1, i - half_window)
        end_idx = min(n, i + half_window)
        dist[i] = sum(dist_copy[start_idx:end_idx]) / (end_idx - start_idx + 1)
    end

    return nothing
end

"""
    deform!(wing::Wing, theta_dist::AbstractVector, delta_dist::AbstractVector;
            smooth=false, smooth_window=nothing)

Deform wing by applying theta and delta distributions at the panel level.

# Arguments
- `wing::Wing`: Wing to deform (must support deformation)
- `theta_dist::AbstractVector`: Twist angles for each panel (length = n_panels)
- `delta_dist::AbstractVector`: TE deflections for each panel (length = n_panels)
- `smooth::Bool`: Whether to apply smoothing (default: false)
- `smooth_window::Union{Nothing, Int}`: Smoothing window size (default: auto-calculated)

# Effects
Updates wing.refined_sections with deformed geometry based on wing.non_deformed_sections
"""
function deform!(wing::Wing, theta_dist::AbstractVector, delta_dist::AbstractVector;
                 smooth=false, smooth_window=nothing)
    !isempty(wing.non_deformed_sections) ||
        throw(ArgumentError("Wing does not support deformation"))

    expected_len = wing.n_panels
    !(length(theta_dist) == expected_len) &&
        throw(ArgumentError(
            "theta_dist must have length $(expected_len), got $(length(theta_dist))"))
    !(length(delta_dist) == expected_len) &&
        throw(ArgumentError(
            "delta_dist must have length $(expected_len), got $(length(delta_dist))"))

    wing.theta_dist .= theta_dist
    wing.delta_dist .= delta_dist

    deform!(wing, smooth=smooth, smooth_window=smooth_window)
end

"""
    deform!(wing::Wing; smooth=false, smooth_window=nothing)

Apply stored theta_dist and delta_dist to deform the wing geometry.
Converts panel angles (n_panels) to section angles (n_panels+1) by averaging adjacent
panels.

# Arguments
- `wing::Wing`: Wing to deform (must have non_deformed_sections)
- `smooth::Bool`: Whether to apply smoothing to theta_dist and delta_dist (default: false)
- `smooth_window::Union{Nothing, Int}`: Smoothing window size (default: auto-calculated)

# Effects
Updates wing.refined_sections based on wing.non_deformed_sections and stored distributions
"""
function deform!(wing::Wing{P, T}; smooth=false, smooth_window=nothing) where {P, T}
    !isempty(wing.non_deformed_sections) || return nothing

    if smooth
        if isnothing(smooth_window)
            smooth_window = max(3, round(Int, wing.n_panels / wing.n_unrefined_sections))
        end
        if smooth_window % 2 == 0
            smooth_window += 1
        end
        smooth_distribution!(wing.theta_dist, smooth_window)
        smooth_distribution!(wing.delta_dist, smooth_window)
    end

    n_sec = wing.n_panels + 1
    section_thetas = Vector{T}(undef, n_sec)
    panel_thetas_to_section_thetas!(section_thetas, wing.theta_dist)
    twist_refined_sections!(wing, section_thetas)
    return nothing
end

"""
    panel_thetas_to_section_thetas!(section_thetas, panel_thetas)

Convert panel-level twist angles (length `n`) to refined-section angles (length `n+1`).
Interior sections take the average of adjacent panels. Boundary sections use linear
extrapolation from the two nearest panels, so a linear input produces a linear output
across the full refined-section range.
"""
function panel_thetas_to_section_thetas!(section_thetas, panel_thetas)
    n = length(panel_thetas)
    n_sec = length(section_thetas)
    n_sec == n + 1 || throw(ArgumentError(
        "section_thetas length $(n_sec) must equal panel_thetas length + 1 = $(n + 1)"))
    if n == 1
        section_thetas[1] = panel_thetas[1]
        section_thetas[2] = panel_thetas[1]
        return nothing
    end
    section_thetas[1] = 1.5 * panel_thetas[1] - 0.5 * panel_thetas[2]
    for i in 2:n
        section_thetas[i] = (panel_thetas[i - 1] + panel_thetas[i]) / 2
    end
    section_thetas[n_sec] = 1.5 * panel_thetas[n] - 0.5 * panel_thetas[n - 1]
    return nothing
end

"""
    twist_refined_sections!(wing, section_thetas)

Turn the chord of each refined section of `wing` by its angle in `section_thetas` [rad],
nose up, about the span through its leading edge, from where `wing.non_deformed_sections`
has it.
"""
function twist_refined_sections!(wing::Wing{P, T}, section_thetas) where {P, T}
    turned = twisted_edge(T, pack_points(wing.non_deformed_sections, :LE_point),
        pack_points(wing.non_deformed_sections, :TE_point), pack(section_thetas))
    for (i, section) in enumerate(wing.refined_sections)
        section.TE_point .= packed_vector(T, turned, i)
    end
    return nothing
end


"""
    remove_vector_nans(aero_data)

Remove the indices from aero_data where a NaN is found.
"""
function remove_vector_nans(aero_data::NTuple{4,AbstractVector})
    alpha_range, cl_vector, cd_vector, cm_vector = aero_data
    alpha_range = collect(alpha_range)
    nan_indices = Set{Int}()
    for vec in (cl_vector, cd_vector, cm_vector)
        union!(nan_indices, findall(isnan, vec))
    end
    if isempty(nan_indices)
        return aero_data
    end
    # Convert to sorted array for consistent removal
    nan_indices = sort(collect(nan_indices))
    # Create mask for valid indices
    valid_mask = trues(length(alpha_range))
    valid_mask[nan_indices] .= false
    # Remove NaN values from all vectors
    clean_alpha = alpha_range[valid_mask]
    clean_cl = cl_vector[valid_mask]
    clean_cd = cd_vector[valid_mask]
    clean_cm = cm_vector[valid_mask]
    @info "Removed $(length(nan_indices)) indices containing NaNs from aero_data."
    return (clean_alpha, clean_cl, clean_cd, clean_cm)
end

@inline remove_vector_nans(::Nothing) = nothing
@inline remove_vector_nans(::Tuple{Float64, Float64}) =
    throw(ArgumentError("POLAR_VECTORS requires aero_data = (alpha, cl, cd, cm) vectors."))
@inline remove_vector_nans(::Tuple{AbstractVector, AbstractVector, AbstractMatrix,
    AbstractMatrix, AbstractMatrix}) =
    throw(ArgumentError("POLAR_VECTORS requires aero_data = (alpha, cl, cd, cm) vectors."))

function interpolate_polar_matrix_nans!(
    aero_data::Tuple{AbstractVector, AbstractVector, AbstractMatrix, AbstractMatrix,
        AbstractMatrix}
)
    interpolate_matrix_nans!.(aero_data[3:5])
    return nothing
end

@inline interpolate_polar_matrix_nans!(::Nothing) = nothing
@inline interpolate_polar_matrix_nans!(::Tuple{Float64, Float64}) =
    throw(ArgumentError("POLAR_MATRICES requires aero_data = (alpha, delta, cl, cd, cm)."))
@inline interpolate_polar_matrix_nans!(::NTuple{4,AbstractVector}) =
    throw(ArgumentError("POLAR_MATRICES requires aero_data = (alpha, delta, cl, cd, cm)."))

"""
    add_section!(wing::Wing, LE_point::PosVector, TE_point::PosVector,
                 aero_model, aero_data::AeroData=nothing, section_aero=nothing)

Add a new section to the wing.

# Arguments:
- wing::Wing: The [`Wing`](@ref) to which a section shall be added
- LE_point::PosVector: [`PosVector`](@ref) of the point on the side of the leading edge
- TE_point::PosVector: [`PosVector`](@ref) of the point on the side of the trailing edge
- `aero_model`::AeroModel: [`AeroModel`](@ref)
- `aero_data`::AeroData: See [`AeroData`](@ref)
- `section_aero`::Union{Nothing, SectionAero}: optional surface aero table, see
  [`SectionAero`](@ref)
"""
function add_section!(wing::Wing{P, T}, LE_point, TE_point, aero_model::AeroModel,
                     aero_data::AeroData=nothing,
                     section_aero::Union{Nothing, SectionAero}=nothing) where {P, T}
    if aero_model == POLAR_VECTORS && wing.remove_nan
        aero_data = remove_vector_nans(aero_data)
    elseif aero_model == POLAR_MATRICES && wing.remove_nan
        interpolate_polar_matrix_nans!(aero_data)
    end
    push!(wing.unrefined_sections, Section{T}(MVector{3,T}(LE_point),
        MVector{3,T}(TE_point), aero_model, aero_data, section_aero))
    wing.n_unrefined_sections = Int16(length(wing.unrefined_sections))
    return nothing
end

"""
    update_non_deformed_sections!(wing::AbstractWing)

Create non_deformed_sections to match refined_sections.
This enables deformation support for all wings (YAML and OBJ).
Should be called after refined_sections are populated.
Once populated, non_deformed_sections serves as the undeformed reference geometry.
"""
function update_non_deformed_sections!(wing::AbstractWing{T}) where {T}
    n_sections = wing.n_panels + 1

    # Populate or update non_deformed_sections
    if isempty(wing.non_deformed_sections)
        # Initial setup
        wing.non_deformed_sections = [Section{T}() for _ in 1:n_sections]
        for i in 1:n_sections
            reinit!(wing.non_deformed_sections[i], wing.refined_sections[i])
        end
    elseif length(wing.non_deformed_sections) != n_sections
        # Size mismatch - error
        throw(ArgumentError(
            "non_deformed_sections has incorrect size. " *
            "Expected $(n_sections) sections (n_panels+1), " *
            "got $(length(wing.non_deformed_sections)). " *
            "This indicates an inconsistent wing state."
        ))
    else
        # Correct size - update all sections
        for i in 1:n_sections
            reinit!(wing.non_deformed_sections[i], wing.refined_sections[i])
        end
    end
    return nothing
end

@inline function has_initialized_section_aero_data(section::Section)
    section.aero_model == INVISCID && return true
    return !isnothing(section.aero_data)
end

@inline function can_reuse_prior_refined_polar_data(wing::AbstractWing, n_sections::Int)
    wing.use_prior_polar || return false
    length(wing.refined_sections) == n_sections || return false
    return all(has_initialized_section_aero_data, wing.refined_sections)
end

"""
    can_reuse_prior_refined_surface_tables(wing) -> Bool

Whether every refined section already carries a [`SectionAero`](@ref), so a
remesh can keep them instead of reblending from the unrefined sections. False on
a wing that has none, where the blend is what fills them in the first place.
"""
@inline function can_reuse_prior_refined_surface_tables(wing::AbstractWing)
    isempty(wing.refined_sections) && return false
    return all(s -> !isnothing(s.section_aero), wing.refined_sections)
end

"""
    copy_sections_to_refined!(wing; reuse_aero_data=false)

Copy unrefined sections to refined sections 1:1 (no interpolation).
If `refined_sections` is empty, allocates via `copy`; otherwise
reinitialises in-place.  Warns if billowing was requested but there
are no intermediate sections to billow.
"""
function copy_sections_to_refined!(
    wing::AbstractWing; reuse_aero_data::Bool=false
)
    if isequal(wing.spanwise_distribution, BILLOWING) &&
            wing.billowing_percentage > 0
        @warn "Billowing requested but n_panels " *
            "($(wing.n_panels)) == n_provided; no " *
            "intermediate sections to billow. " *
            "Increase n_panels."
    end
    if length(wing.refined_sections) == 0
        wing.refined_sections = copy_sections(wing.unrefined_sections)
    else
        for (refined, unrefined) in zip(
                wing.refined_sections, wing.unrefined_sections)
            if reuse_aero_data
                reinit!(refined, unrefined.LE_point,
                    unrefined.TE_point, unrefined.aero_model)
            else
                reinit!(refined, unrefined)
            end
        end
    end
    return nothing
end

"""
    refine!(wing::AbstractWing; recompute_mapping=true, sort_sections=true)

Refine the wing aerodynamic mesh from unrefined sections to refined sections.

This function interpolates the wing geometry from a coarse set of unrefined sections
to a fine mesh of refined sections (n_panels+1 sections) based on the wing's
spanwise_distribution setting. It also populates non_deformed_sections which
enables deformation support via `unrefined_deform!`.

# Required Workflow
Must be called after wing construction and before creating `BodyAerodynamics`:
```julia
wing = Wing("wing.yaml"; n_panels=40)  # or a manually built Wing
refine!(wing)                          # Refine mesh
body_aero = BodyAerodynamics([wing])   # Create aerodynamics
```

# Distribution Methods
- `LINEAR`: Linear interpolation between sections
- `COSINE`: Cosine spacing (more panels near tips)
- `SPLIT_PROVIDED`: Split each unrefined section into sub-panels
- `UNCHANGED`: 1:1 copy when n_unrefined_sections == n_panels+1

# Keyword Arguments
- `recompute_mapping::Bool=true`: Recompute the mapping from refined panels to unrefined
  sections
- `sort_sections::Bool=true`: Sort sections by spanwise position using global `LE_point[2]`
  (Y-axis). Disable for structural ordering.

# Effects
1. Populates `wing.refined_sections` (n_panels+1 sections)
2. Populates `wing.non_deformed_sections` (copy of refined_sections for deformation
   reference)
3. Computes `wing.refined_panel_mapping` (panel → unrefined section mapping)
4. Resizes `wing.theta_dist` and `wing.delta_dist` to n_panels

# Example
```julia
# YAML wing
wing = Wing("wing.yaml"; n_panels=40)
refine!(wing)
body_aero = BodyAerodynamics([wing])

# After refinement, deformation is supported
unrefined_deform!(wing, theta_angles, delta_angles)
```
"""
function refine!(wing::AbstractWing{T}; recompute_mapping=true,
        sort_sections=true) where {T}
    # Validate unrefined_sections exist
    if isempty(wing.unrefined_sections)
        throw(ArgumentError(
            "Cannot refine mesh: wing has no unrefined_sections. " *
            "Add sections using add_section! or check wing construction."
        ))
    end

    # Only sort sections if requested (skip for REFINE wings with fixed structural order)
    #TODO: only works if can be sorted by global y position
    if sort_sections
        sorted = true
        for i in 1:(length(wing.unrefined_sections) - 1)
            if span_order_key(wing.unrefined_sections[i]) <
               span_order_key(wing.unrefined_sections[i+1])
                sorted = false
                break
            end
        end
        sorted || sort!(wing.unrefined_sections;
            by=span_order_key, rev=true)
    elseif recompute_mapping
        normalize_span_order!(wing.unrefined_sections)
    end

    n_sections = wing.n_panels + 1
    reuse_aero_data = can_reuse_prior_refined_polar_data(wing, n_sections)
    is_copy = isequal(wing.spanwise_distribution, UNCHANGED) ||
        length(wing.unrefined_sections) == n_sections
    if is_copy
        copy_sections_to_refined!(wing; reuse_aero_data)
    else
        lay_refined_sections!(wing; reuse_aero_data)
    end
    if recompute_mapping
        compute_refined_panel_mapping!(wing)
        compute_refined_section_interpolation!(wing; reuse_aero_data)
    end

    if !is_copy
        wing.n_unrefined_sections = Int16(length(wing.unrefined_sections))
        for angles in (wing.theta_dist, wing.delta_dist)
            length(angles) == wing.n_panels && continue
            resize!(angles, wing.n_panels)
            fill!(angles, 0.0)
        end
    end
    update_non_deformed_sections!(wing)
    return nothing
end


"""
    section_centre_dist2(section, x, y, z)

Squared distance from the centre of `section` (the midpoint of its LE and TE) to
`(x, y, z)`.
"""
function section_centre_dist2(section, x, y, z)
    d1 = (section.LE_point[1] + section.TE_point[1]) * 0.5 - x
    d2 = (section.LE_point[2] + section.TE_point[2]) * 0.5 - y
    d3 = (section.LE_point[3] + section.TE_point[3]) * 0.5 - z
    return d1 * d1 + d2 * d2 + d3 * d3
end

"""
    section_span_position(wing, section)

Position of the centre of `section` along `wing.spanwise_direction`.
"""
function section_span_position(wing, section)
    direction = wing.spanwise_direction
    return (direction[1] * (section.LE_point[1] + section.TE_point[1]) +
            direction[2] * (section.LE_point[2] + section.TE_point[2]) +
            direction[3] * (section.LE_point[3] + section.TE_point[3])) * 0.5
end

"""
    compute_refined_panel_mapping!(wing::AbstractWing)

Compute the mapping from refined panels to unrefined sections by finding
the closest unrefined section for each refined panel (based on section center distance).
Maps each refined panel index to its corresponding unrefined section index
(1 to n_unrefined_sections). Sections within `1e-9` of the closest distance, relative,
tie, and a tie goes to the one farther along `spanwise_direction` from the middle of
the span, so a mirror-symmetric wing maps mirror panels to mirror sections.
Works after refinement is complete.
"""
function compute_refined_panel_mapping!(wing::AbstractWing)
    n_unref = length(wing.unrefined_sections)
    n_panels = wing.n_panels

    # Ensure mapping array is correctly sized
    if length(wing.refined_panel_mapping) != n_panels
        resize!(wing.refined_panel_mapping, n_panels)
    end

    # Handle case where no refinement occurred
    if n_unref == n_panels + 1
        for i in 1:n_panels
            wing.refined_panel_mapping[i] = Int16(i)
        end
        return nothing
    end

    span_min, span_max = Inf, -Inf
    for u in wing.unrefined_sections
        span = section_span_position(wing, u)
        span_min, span_max = min(span_min, span), max(span_max, span)
    end
    span_middle = 0.5 * (span_min + span_max)
    # For each refined panel, find closest unrefined section
    # using scalar arithmetic to avoid MVec3 allocations
    for pi in 1:n_panels
        r1 = wing.refined_sections[pi]
        r2 = wing.refined_sections[pi + 1]
        rc1 = (r1.LE_point[1] + r1.TE_point[1] +
               r2.LE_point[1] + r2.TE_point[1]) * 0.25
        rc2 = (r1.LE_point[2] + r1.TE_point[2] +
               r2.LE_point[2] + r2.TE_point[2]) * 0.25
        rc3 = (r1.LE_point[3] + r1.TE_point[3] +
               r2.LE_point[3] + r2.TE_point[3]) * 0.25

        min_dist = Inf
        for u in wing.unrefined_sections
            min_dist = min(min_dist, section_centre_dist2(u, rc1, rc2, rc3))
        end
        closest = Int16(1)
        outboard = -Inf
        for ui in 1:n_unref
            u = wing.unrefined_sections[ui]
            section_centre_dist2(u, rc1, rc2, rc3) <= min_dist * (1 + 1e-9) || continue
            offset = abs(section_span_position(wing, u) - span_middle)
            if offset > outboard
                outboard = offset
                closest = Int16(ui)
            end
        end
        wing.refined_panel_mapping[pi] = closest
    end

    return nothing
end

"""
    compute_refined_section_interpolation!(wing::AbstractWing;
                                           reuse_aero_data=false)

Compute per-refined-section linear-interpolation weights from the unrefined
sections. For refined section i, the interpolated value is:

    out[i] = weight[i] * unrefined[left_idx[i]] +
             (1 - weight[i]) * unrefined[left_idx[i] + 1]

Each refined quarter-chord point is projected onto the nearest unrefined bay (the
straight segment between two consecutive unrefined quarter-chord points); `left_idx`
is that bay and `weight` is one minus the projection parameter, so a refined section
that coincides with an unrefined one gets it exactly. The first refined section is
pinned to `left_idx == 1`, `weight == 1` (returns `unrefined[1]` exactly) and the last
refined section to `left_idx == n_unref - 1`, `weight == 0` (returns `unrefined[end]`
exactly).

`reuse_aero_data` keeps the surface tables the refined sections already hold
instead of reblending them from the unrefined ones, the same preservation
[`refine!`](@ref) applies to `aero_data` under `use_prior_polar`. A remesh that
replaces the unrefined sections with a coarser set would otherwise resample the
surface tables down to that set even while the polars stay at full resolution.
"""
function compute_refined_section_interpolation!(wing::AbstractWing{T};
        reuse_aero_data::Bool=false) where {T}
    n_unref = length(wing.unrefined_sections)
    n_sections = wing.n_panels + 1

    if length(wing.refined_section_left_idx) != n_sections
        resize!(wing.refined_section_left_idx, n_sections)
    end
    if length(wing.refined_section_weight) != n_sections
        resize!(wing.refined_section_weight, n_sections)
    end

    if n_unref < 2
        for i in 1:n_sections
            wing.refined_section_left_idx[i] = Int16(1)
            wing.refined_section_weight[i] = one(T)
        end
        return nothing
    end

    @inline qc(s, j) = s.LE_point[j] + 0.25 * (s.TE_point[j] - s.LE_point[j])

    for i in 1:n_sections
        r = wing.refined_sections[i]
        p1, p2, p3 = qc(r, 1), qc(r, 2), qc(r, 3)
        best_left = 1
        best_t = 0.0
        best_d2 = Inf
        for k in 1:(n_unref - 1)
            ua = wing.unrefined_sections[k]
            ub = wing.unrefined_sections[k + 1]
            a1, a2, a3 = qc(ua, 1), qc(ua, 2), qc(ua, 3)
            e1, e2, e3 = qc(ub, 1) - a1, qc(ub, 2) - a2, qc(ub, 3) - a3
            len2 = e1 * e1 + e2 * e2 + e3 * e3
            t = len2 > 1e-30 ?
                ((p1 - a1) * e1 + (p2 - a2) * e2 + (p3 - a3) * e3) / len2 : 0.0
            t = clamp(t, 0.0, 1.0)
            d1, d2, d3 = p1 - (a1 + t * e1), p2 - (a2 + t * e2), p3 - (a3 + t * e3)
            dist2 = d1 * d1 + d2 * d2 + d3 * d3
            # strict improvement: a point on a shared section stays in the first bay
            if dist2 < best_d2 - 1e-24
                best_left, best_t, best_d2 = k, t, dist2
            end
        end
        wing.refined_section_left_idx[i] = Int16(best_left)
        wing.refined_section_weight[i] = T(1.0 - best_t)
    end

    wing.refined_section_left_idx[1] = Int16(1)
    wing.refined_section_weight[1] = one(T)
    wing.refined_section_left_idx[n_sections] = Int16(n_unref - 1)
    wing.refined_section_weight[n_sections] = zero(T)

    keep = reuse_aero_data && can_reuse_prior_refined_surface_tables(wing)
    keep || interpolate_section_aero_to_refined!(wing)
    return nothing
end

"""
    interpolate_section_aero_to_refined!(wing)

Set each refined section's [`SectionAero`](@ref) by spanwise-interpolating the unrefined
sections' surface tables (contour, Cp, cf) using the refined→unrefined mapping
(`refined_section_left_idx`, `refined_section_weight`). No-op when the unrefined
sections carry no surface aero.
"""
function interpolate_section_aero_to_refined!(wing::AbstractWing)
    unref = wing.unrefined_sections
    all(s -> isnothing(s.section_aero), unref) && return nothing
    for i in eachindex(wing.refined_sections)
        left = Int(wing.refined_section_left_idx[i])
        weight = Float64(wing.refined_section_weight[i])
        aero_l = unref[left].section_aero
        aero_r = unref[left + 1].section_aero
        (isnothing(aero_l) || isnothing(aero_r)) && continue
        blend(a, b) = weight .* a .+ (1 - weight) .* b
        wing.refined_sections[i].section_aero = SectionAero(
            aero_l.alpha_range, aero_l.delta_range,
            blend(aero_l.x, aero_r.x), blend(aero_l.y, aero_r.y),
            blend(aero_l.cp, aero_r.cp), blend(aero_l.cf, aero_r.cf))
    end
    return nothing
end


"""
    calculate_new_aero_data(sections, section_index, left_weight, right_weight)

Interpolate aerodynamic input between two adjacent sections (zero-copy variant).
"""
function calculate_new_aero_data(
    sections::AbstractVector{<:Section},
    section_index::Int,
    left_weight::Float64,
    right_weight::Float64
)
    s_l = sections[section_index]
    s_r = sections[section_index + 1]
    aero_model = (s_l.aero_model, s_r.aero_model)
    aero_data = (s_l.aero_data, s_r.aero_data)
    return calculate_new_aero_data(
        aero_model, aero_data,
        1, left_weight, right_weight)
end

"""
    calculate_new_aero_data(aero_model, aero_data, section_index,
                            left_weight, right_weight)

Interpolate aerodynamic input between two sections.
"""
function calculate_new_aero_data(aero_model,
                                aero_data,
                                section_index::Int,
                                left_weight::Float64,
                                right_weight::Float64)
    
    model_type = aero_model[section_index]
    model_type_2 = aero_model[section_index+1]
    if !(model_type isa AeroModel) || !(model_type_2 isa AeroModel)
        throw(ArgumentError("Unsupported aero model type"))
    end
    if !isequal(model_type, model_type_2)
        throw(ArgumentError("Different aero models over the span are not supported"))
    end
    
    if isequal(model_type, INVISCID)
        return nothing
        
    elseif isequal(model_type, POLAR_VECTORS)
        polar_left = aero_data[section_index]
        polar_right = aero_data[section_index + 1]
        (polar_left isa Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64},
            Vector{Float64}}) ||
            throw(ArgumentError("Provide polar vector data in the correct format."))
        (polar_right isa Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64},
            Vector{Float64}}) ||
            throw(ArgumentError("Provide polar vector data in the correct format."))
        
        alpha_left, CL_left, CD_left, CM_left = polar_left
        alpha_right, CL_right, CD_right, CM_right = polar_right

        (
            length(alpha_left) == length(alpha_right) &&
            all(isapprox.(diff(alpha_left), diff(alpha_right)))
        ) || throw(ArgumentError("Alpha steps must be identical."))
        
        # Weighted interpolation
        CL_data = CL_left .* left_weight .+ CL_right .* right_weight
        CD_data = CD_left .* left_weight .+ CD_right .* right_weight
        CM_data = CM_left .* left_weight .+ CM_right .* right_weight
        
        return (alpha_left, CL_data, CD_data, CM_data)
            
    elseif isequal(model_type, POLAR_MATRICES)
        polar_left = aero_data[section_index]
        polar_right = aero_data[section_index + 1]
        (polar_left isa Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64},
            Matrix{Float64}, Matrix{Float64}}) ||
            throw(ArgumentError("Provide polar matrix data in the correct format."))
        (polar_right isa Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64},
            Matrix{Float64}, Matrix{Float64}}) ||
            throw(ArgumentError("Provide polar matrix data in the correct format."))

        alpha_left, delta_left, CL_left, CD_left, CM_left = polar_left
        alpha_right, delta_right, CL_right, CD_right, CM_right = polar_right
        
        (
            length(alpha_left) == length(alpha_right) &&
            all(isapprox.(diff(alpha_left), diff(alpha_right)))
        ) || throw(ArgumentError("Alpha steps must be identical."))
        (
            length(delta_left) == length(delta_right) &&
            all(isapprox.(diff(delta_left), diff(delta_right)))
        ) || throw(ArgumentError("Delta steps must be identical."))

        # Weighted interpolation
        CL_data = CL_left .* left_weight .+ CL_right .* right_weight
        CD_data = CD_left .* left_weight .+ CD_right .* right_weight
        CM_data = CM_left .* left_weight .+ CM_right .* right_weight
        
        return (alpha_left, delta_left, CL_data, CD_data, CM_data)

    elseif isequal(model_type, POLY)
        data_left = aero_data[section_index]
        data_right = aero_data[section_index + 1]
        (data_left isa NTuple{3, Vector{Float64}} &&
         data_right isa NTuple{3, Vector{Float64}}) ||
            throw(ArgumentError(
                "POLY requires aero_data = (cl_coeffs, cd_coeffs, cm_coeffs)."))
        return (
            data_left[1] .* left_weight .+ data_right[1] .* right_weight,
            data_left[2] .* left_weight .+ data_right[2] .* right_weight,
            data_left[3] .* left_weight .+ data_right[3] .* right_weight,
        )
    else
        throw(ArgumentError("Unsupported aero model: $(model_type)"))
    end
end

"""
    lay_refined_sections!(wing; reuse_aero_data=false)

Lay the `n_panels + 1` refined sections of `wing` over its unrefined ones as its
`spanwise_distribution` says: evenly or by the cosine along the quarter-chord line, or
splitting each given panel evenly. `BILLOWING` splits them too and turns the chords in
between about the leading edge until the trailing edge is `billowing_percentage` longer than
straight. The polars are blended with the sections unless `reuse_aero_data` keeps the
present ones.
"""
function lay_refined_sections!(wing::AbstractWing{T}; reuse_aero_data::Bool=false) where {T}
    distribution = wing.spanwise_distribution
    spacing = wing.n_panels == 1 || distribution == LINEAR ? UNIFORM_SPACING :
        distribution == COSINE ? COSINE_SPACING : SPLIT_SPACING
    billowing = distribution == BILLOWING && spacing == SPLIT_SPACING ?
        wing.billowing_percentage / 100 : 0.0
    sections = wing.unrefined_sections
    laid = lay_sections(stack(section -> section.LE_point, sections),
        stack(section -> section.TE_point, sections), wing.n_panels, spacing, billowing)
    isempty(wing.refined_sections) &&
        (wing.refined_sections = [Section{T}() for _ in 1:wing.n_panels + 1])
    for (i, refined) in enumerate(wing.refined_sections)
        left, weight = laid.left[i], laid.weight[i]
        aero_data = reuse_aero_data ? nothing :
            calculate_new_aero_data(sections, left, weight, 1 - weight)
        reinit!(refined, view(laid.le, :, i), view(laid.te, :, i),
            sections[left].aero_model, aero_data)
    end
    return nothing
end

"""
    spanwise_extent(wing::AbstractWing)
    spanwise_extent(wings, spanwise_direction)

Lowest and highest projection of the unrefined sections' LE and TE points on `wing`'s
`spanwise_direction`, or of all `wings` on `spanwise_direction`, as `(lo, hi)` [m].
"""
function spanwise_extent(wings, spanwise_direction)
    axis = SVector{3}(spanwise_direction) / norm(spanwise_direction)
    lo, hi = Inf, -Inf
    for wing in wings, section in wing.unrefined_sections
        for point in (section.LE_point, section.TE_point)
            distance = dot(point, axis)
            lo, hi = min(lo, distance), max(hi, distance)
        end
    end
    return lo, hi
end
spanwise_extent(wing::AbstractWing) = spanwise_extent((wing,), wing.spanwise_direction)

"""
    calculate_span(wing::AbstractWing)
    calculate_span(wings, spanwise_direction)

Extent [m] of the unrefined sections of `wing` along its spanwise direction, or of all
`wings` together along `spanwise_direction`.
"""
function calculate_span(wings, spanwise_direction)
    lo, hi = spanwise_extent(wings, spanwise_direction)
    return hi - lo
end
calculate_span(wing::AbstractWing) = calculate_span((wing,), wing.spanwise_direction)

# Project point onto plane
@inline function project_onto_plane!(point_proj, point, normal)
    point_proj .= point .- (point ⋅ normal) .* normal
    return nothing
end

"""
    calculate_projected_area(wing::AbstractWing, z_plane_vector=[0.0, 0.0, 1.0])

Calculate projected wing area onto plane defined by normal vector.

Returns:
    Float64: Projected area
"""
function calculate_projected_area(wing::AbstractWing{T},
                                z_plane_vector=[0.0, 0.0, 1.0]) where T
    # Normalize plane normal vector
    z_plane_vector = z_plane_vector ./ norm(z_plane_vector)

    LE_current_proj = zeros(MVector{3, T})
    TE_current_proj = zeros(MVector{3, T})
    LE_next_proj = zeros(MVector{3, T})
    TE_next_proj = zeros(MVector{3, T})

    # Calculate area by decomposing each projected panel quadrilateral
    # into two triangles: (A, B, C) and (A, C, D).
    projected_area = zero(T)
    for i in 1:(length(wing.unrefined_sections)-1)
        # Get section points
        LE_current = wing.unrefined_sections[i].LE_point
        TE_current = wing.unrefined_sections[i].TE_point
        LE_next = wing.unrefined_sections[i+1].LE_point
        TE_next = wing.unrefined_sections[i+1].TE_point
        
        # Project points
        project_onto_plane!(LE_current_proj, LE_current, z_plane_vector)
        project_onto_plane!(TE_current_proj, TE_current, z_plane_vector)
        project_onto_plane!(LE_next_proj, LE_next, z_plane_vector)
        project_onto_plane!(TE_next_proj, TE_next, z_plane_vector)
        
        # Two triangles: A=LE_i, B=TE_i, C=TE_{i+1}, D=LE_{i+1}
        projected_area += 0.5 *
            norm(cross(TE_current_proj - LE_current_proj, TE_next_proj - LE_current_proj))
        projected_area += 0.5 *
            norm(cross(TE_next_proj - LE_current_proj, LE_next_proj - LE_current_proj))
    end
    
    return projected_area
end

# Add span property to Wing struct
Base.propertynames(w::AbstractWing) = (fieldnames(typeof(w))..., :span)
function Base.getproperty(w::AbstractWing, s::Symbol)
    if s === :span
        return calculate_span(w)
    else
        return getfield(w, s)
    end
end
