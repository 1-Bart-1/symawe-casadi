
"""
    FarWake{T}(n_panels)

What the induced drag in the Trefftz plane of a solution of numbers `T` is found from, kept
[`pack!`](@ref)ed as the solve left it: the trailing edge points `te_1` and `te_2` of the
panels, the uniform `inflow`, the `circulation` and `rho`; and the `drag` once it
`is_found`. The drag `is_defined` for a body that does not turn in a uniform inflow.
"""
@with_kw mutable struct FarWake{T}
    te_1::Matrix{Float64}
    te_2::Matrix{Float64}
    inflow::Matrix{Float64} = empty_pack(T, 3)
    circulation::Matrix{Float64}
    rho::Matrix{Float64} = empty_pack(T, 1)
    drag::Matrix{Float64} = empty_pack(T, 1)
    is_defined::Bool = false
    is_found::Bool = false
end
FarWake{T}(n_panels::Integer) where {T} = FarWake{T}(; te_1=empty_pack(T, 3n_panels),
    te_2=empty_pack(T, 3n_panels), circulation=empty_pack(T, n_panels))

"""
    VSMSolution

Struct for storing the solution of the [`solve!`](@ref) function. Must contain all info
needed by `KiteModels.jl`.

# Naming Convention
- Variables ending in `_dist`: Per-panel distributions (length P, one value per panel)
- Variables ending in `_unrefined_dist`: Per-unrefined-section distributions (length U,
  averaged values per unrefined section)

# Attributes
- `width_dist`::Vector{Float64}: Width of the panels [m]
- `panel_area_dist`::Vector{Float64}: Area of the panels [m²]
- `alpha_dist`::Vector{Float64}: Effective angle of attack of each panel, induced velocity
  included; at its aerodynamic center with `correct_aoa`, else `alpha_uncorrected` [rad]
- `alpha_geometric_dist`::Vector{Float64}: Angle of attack of each panel relative to its
  own inflow, without induced velocity [rad]
- cl_dist::Vector{Float64}: Lift coefficients of the panels [-]
- cd_dist::Vector{Float64}: Drag coefficients of the panels [-]
- cm_dist::Vector{Float64}: Pitching moment coefficients of the panels [-]
- lift_dist::Vector{Float64}: Lift force per unit span of the panels [N/m]
- drag_dist::Vector{Float64}: Drag force per unit span of the panels [N/m]
- panel_moment_dist::Vector{Float64}: Pitching moment per unit span about y_airf [Nm/m]
- `f_body_3D`::Matrix{Float64}: Matrix of the aerodynamic forces (x, y, z vectors) [N]
- `m_body_3D`::Matrix{Float64}: Matrix of the aerodynamic moments [Nm]
- `gamma_distribution`::Union{Nothing, Vector{Float64}}: Vector containing the panel
  circulations.
- force::MVec3: Aerodynamic force vector in the KA frame [N]
- moment::MVec3: Aerodynamic moments [Mx, My, Mz] around the reference point [Nm]
- force_coeffs::MVec3: Aerodynamic force coefficients [CFx, CFy, CFz] [-]
- `moment_coeffs`::MVec3: Aerodynamic moment coefficients [CMx, CMy, CMz] [-]
- `lift`, `drag`, `side`¹: Total force along the lift, drag and side directions of the
  reference inflow `va_ref_vec` [N]
- `cl`, `cd`, `cs`¹: `lift`, `drag` and `side` divided by `q_ref * projected_area` [-]
- `cl_distribution`, `cd_distribution`, `cs_distribution`¹::Vector{Float64}: Panel force
  along the lift, drag and side directions of the panel's own inflow, divided by its
  dynamic pressure and area [-]; unlike `cl_dist` and `cd_dist`, these include every
  force term
- `alpha_uncorrected`::Vector{Float64}: Angle of attack of each panel at its evaluation
  point, before the aerodynamic-center correction [rad]
- `va_ref_vec`::MVec3: The wind the coefficients are over: the uniform one, without the
  turning of the body, or the area-weighted mean of an inflow by panel [m/s]
- `q_ref`: Dynamic pressure of `va_ref_vec` [Pa]
- `rey`: Reynolds number of `va_ref_vec` on the reference chord [-]
- `area_all_panels`: Sum of the panel areas [m²]
- `projected_area`: Projected area of the body [m²]
- `wing_span`¹: Span along the first wing's spanwise direction [m]
- `aspect_ratio_projected`¹: `wing_span^2 / projected_area` [-]
- `center_of_pressure`¹::MVec3: Point where the line of action of `force` crosses a
  panel, `NaN` where it crosses none [m]
- `panel_cp_locations`¹::Vector{MVec3}: Center of pressure of each panel [m]
- `moment_dist`::Vector{Float64}: Pitching moments around the spanwise vector of each panel.
  [Nm]
- `moment_coeff_dist`::Vector{Float64}: Pitching moment coefficient around the spanwise
  vector of each panel. [-]
- `moment_unrefined_dist`::MVector{U, Float64}: Averaged moments for unrefined sections [Nm]
- `cl_unrefined_dist`::MVector{U, Float64}: Averaged lift coefficients for unrefined
  sections [-]
- `cd_unrefined_dist`::MVector{U, Float64}: Averaged drag coefficients for unrefined
  sections [-]
- `cm_unrefined_dist`::MVector{U, Float64}: Averaged airfoil moment coefficients for
  unrefined sections [-]
- `moment_coeff_unrefined_dist`::MVector{U, Float64}: Summed `moment_frac`-referenced
  pitching-moment coefficient per unrefined section [-]
- `alpha_unrefined_dist`::MVector{U, Float64}: Averaged angles of attack for unrefined
  sections [rad]
- `solver_status`::SolverStatus: enum, see [`SolverStatus`](@ref)
- `gamma_converged`: whether the circulation met the solver's tolerances
- `F_attached_trailed_distribution`: Force on the vortices' legs to the trailing edge by
  refined section of all wings (3 × sections), zero without
  `is_with_attached_trailed_force` [N]
- `bridle_line_forces`, `bridle_line_midpoints`: drag of each of the body's bridle lines [N]
  and where it acts [m] (3 × lines), part of `force` and `moment`
- `drag_induced_trefftz`¹: Induced drag from the wakes far behind the wings, to compare with
  the drag on them; `NaN` for a turning body or an inflow by panel, where it is not defined
  [N]. A property found from the solution's `wake` when it is first read, not in the solve

¹ Kept at its last value when the solver's `calc_only_f_and_gamma` is set.
"""
@with_kw mutable struct VSMSolution{P, U, T}
    va_vec_dist::Matrix{T} = zeros(T, P, 3)
    width_dist::Vector{T} = zeros(T, P)
    panel_area_dist::Vector{T} = zeros(T, P)
    alpha_dist::Vector{T} = zeros(T, P)
    alpha_geometric_dist::Vector{T} = zeros(T, P)
    cl_dist::Vector{T} = zeros(T, P)
    cd_dist::Vector{T} = zeros(T, P)
    cm_dist::Vector{T} = zeros(T, P)
    lift_dist::Vector{T} = zeros(T, P)
    drag_dist::Vector{T} = zeros(T, P)
    panel_moment_dist::Vector{T} = zeros(T, P)
    f_body_3D::Matrix{T} = zeros(T, 3, P)
    m_body_3D::Matrix{T} = zeros(T, 3, P)
    gamma_distribution::Union{Nothing, Vector{T}} = nothing
    force::MVector{3, T} = zeros(MVector{3, T})
    moment::MVector{3, T} = zeros(MVector{3, T})
    force_coeffs::MVector{3, T} = zeros(MVector{3, T})
    moment_coeffs::MVector{3, T} = zeros(MVector{3, T})
    lift::T = zero(T)
    drag::T = zero(T)
    side::T = zero(T)
    cl::T = zero(T)
    cd::T = zero(T)
    cs::T = zero(T)
    cl_distribution::Vector{T} = zeros(T, P)
    cd_distribution::Vector{T} = zeros(T, P)
    cs_distribution::Vector{T} = zeros(T, P)
    alpha_uncorrected::Vector{T} = zeros(T, P)
    va_ref_vec::MVector{3, T} = zeros(MVector{3, T})
    q_ref::T = zero(T)
    rey::T = zero(T)
    area_all_panels::T = zero(T)
    projected_area::T = zero(T)
    wing_span::T = zero(T)
    aspect_ratio_projected::T = zero(T)
    center_of_pressure::MVector{3, T} = zeros(MVector{3, T})
    panel_cp_locations::Vector{MVector{3, T}} = [zeros(MVector{3, T}) for _ in 1:P]
    moment_dist::MVector{P, T} = zeros(MVector{P, T})
    moment_coeff_dist::MVector{P, T} = zeros(MVector{P, T})
    moment_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    cl_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    cd_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    cm_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    moment_coeff_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    alpha_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    x_airf_unrefined_dist::Vector{MVector{3, T}} = [zeros(MVector{3, T}) for _ in 1:U]
    y_airf_unrefined_dist::Vector{MVector{3, T}} = [zeros(MVector{3, T}) for _ in 1:U]
    z_airf_unrefined_dist::Vector{MVector{3, T}} = [zeros(MVector{3, T}) for _ in 1:U]
    va_vec_unrefined_dist::Vector{MVector{3, T}} = [zeros(MVector{3, T}) for _ in 1:U]
    chord_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    width_unrefined_dist::MVector{U, T} = zeros(MVector{U, T})
    unrefined_count_dist::Vector{Int} = zeros(Int, U)
    solver_status::SolverStatus = FAILURE
    gamma_converged::Bool = false
    F_attached_trailed_distribution::Matrix{T} = zeros(T, 3, 0)
    bridle_line_forces::Matrix{T} = zeros(T, 3, 0)
    bridle_line_midpoints::Matrix{Float64} = zeros(3, 0)
    wake::FarWake{T} = FarWake{T}(P)
end

Base.propertynames(sol::VSMSolution) = (fieldnames(typeof(sol))..., :drag_induced_trefftz)
Base.getproperty(sol::VSMSolution, name::Symbol) = name === :drag_induced_trefftz ?
    induced_drag(getfield(sol, :wake)) : getfield(sol, name)

"""
    LoopResult

What [`gamma_loop!`](@ref) found.

# Fields
- `converged`: whether it met the tolerances at a physical circulation
- `physical`: whether every panel's induced speed is below its onset speed
- `stagnated`: whether it stopped because the change no longer fell
- `iterations`: how many it took
- `change`: the last change of the circulation over the largest circulation
- `relaxation_factor`: the one used
- `gamma_new`: circulation [m²/s]
- `alpha_dist`, `v_rel_dist`, `v_span_dist`: angle of attack [rad], and speed across and
  velocity along the span [m/s] at each panel
"""
@with_kw mutable struct LoopResult{P, T}
    converged::Bool                  = false
    physical::Bool                   = true
    stagnated::Bool                  = false
    iterations::Int                  = 0
    change::Float64                  = Inf
    relaxation_factor::Float64       = NaN
    gamma_new::MVector{P, T}         = zeros(MVector{P, T})
    alpha_dist::MVector{P, T}        = zeros(MVector{P, T})
    v_rel_dist::MVector{P, T}        = zeros(MVector{P, T})
    v_span_dist::MVector{P, T}       = zeros(MVector{P, T})
end

@with_kw struct BaseResult{P, T}
    va_dist::MVector{P, T} = zeros(MVector{P, T})
    va_unit_dist::Matrix{T} = zeros(T, P, 3)
    gamma_initial::Vector{Float64} = zeros(P)
end

@inline function check_reference_point(reference_point, ::Type{T}=Float64) where {T}
    msg = "reference_point must be a list/array with 3 numbers."
    reference_point isa AbstractVector || throw(ArgumentError(msg))
    length(reference_point) == 3 || throw(ArgumentError(msg))
    all(x -> x isa Number, reference_point) || throw(ArgumentError(msg))
    try
        return MVector{3, T}(reference_point[1], reference_point[2], reference_point[3])
    catch
        throw(ArgumentError(msg))
    end
end

"""
    Solver

Main solver structure for the Vortex Step Method. See also: [`solve!`](@ref)

# Attributes

## General settings
- `aerodynamic_model_type`::Model = VSM: The model type, see: [`Model`](@ref)
- density::Float64 = 1.225: Air density [kg/m³] 
- `max_iterations`::Int64 = 1500
- `rtol`::Float64 = 1e-5: Relative tolerance on the fixed-point residual
- `tol_reference_error`::Float64 = 0.001
- `relaxation_factor`::Union{Nothing, Float64} = 0.03: Relaxation factor for convergence;
    `nothing` for 0.8 times the largest that converges in attached flow
- `stagnation_patience`::Int64 = 0: iterations without improvement after which the loop
    gives up; 0 for never
- `stagnation_rtol`::Float64 = 0.05: share by which the residual must fall in them

## Settings of the other solver types
- `anderson_depth`::Int64 = 5, `anderson_beta`::Float64 = 1.0: how many earlier steps
    `ANDERSON` combines, and how far it goes to where they point
- `anderson_fallback_to_base`::Bool = false: run the `LOOP` where `ANDERSON` fails
- `newton_max_iterations`::Int64 = 200
- `newton_pseudo_time_step`::Float64 = 0.03: step `NONLIN` starts from where plain Newton
    steps stall
- `newton_fallback_to_base`::Bool = true: run the `LOOP` where `NONLIN` fails

## Artificial viscosity settings
- `is_with_artificial_viscosity`::Bool = false: Apply the Li/Gaunaa spanwise artificial
    viscosity (TORQUE 2026) to post-stall panels
- `artificial_viscosity_factor`::Float64 = 0.035: Coefficient k in the viscosity scaling
    (the conservative envelope from the paper)

Both default to their [`SolverSettings`](@ref) values.

## Additional settings
- `type_initial_gamma_distribution`::InitialGammaDistribution = ZEROS: see:
  [`InitialGammaDistribution`](@ref)
- `use_gamma_prev`::Bool = true: start a solve handed no circulation from the previous
    solve's circulation, if that converged
- `correct_aoa`::Bool = false: Turn the forces of the `VSM` by the angle of attack at the
    aerodynamic centers instead of the control points, with what the bound vortex being
    curved, swept or cut by oblique ribs induces there
- `core_radius_fraction`::Float64 = 0.05: Bound vortex core cut-off, as a fraction of the
    filament length, following Damiani et al. (2019)
- mu::Float64 = 1.81e-5: Dynamic viscosity [N·s/m²]
- `is_only_f_and_gamma_output`::Bool = false: Whether `solve!` skips the fields of
  [`VSMSolution`](@ref) that only analysis reads, see [`SolverSettings`](@ref)
- `flow_curvature`::Bool = false: Add the thin-airfoil pitch-rate moment
    increment `-(π/4) q̂` to each section, see: [`flow_curvature_cm`](@ref)
- `is_with_viscous_drag_correction`::Bool = false: Add the spanwise-flow viscous drag
    and side force to each section, see: [`spanwise_flow_drag`](@ref)
- `is_with_attached_trailed_force`::Bool = false: Add the force on the chordwise vortex
    segments between the bound vortex and the trailing edge, 3.5 % more lift on the TU Delft
    V3 kite at 10°, see: [`attached_trailed_loads`](@ref)
- `reference_point`::MVec3 = [0.0, 0.0, 0.0]: Moment reference point in body frame

## Solution
sol::VSMSolution = VSMSolution(): The result of calling [`solve!`](@ref) 
"""
@with_kw mutable struct Solver{P, U, T}
    # General settings
    solver_type::SolverType = LOOP
    aerodynamic_model_type::Model = VSM
    density::T = T(1.225)
    max_iterations::Int64 = 1500
    rtol::T = T(1e-5)
    tol_reference_error::T = T(0.001)
    relaxation_factor::Union{Nothing, T} = T(0.03)
    stagnation_patience::Int64 = 0
    stagnation_rtol::Float64 = 0.05
    atol::T = T(1e-5)
    anderson_depth::Int64 = 5
    anderson_beta::Float64 = 1.0
    anderson_fallback_to_base::Bool = false
    newton_max_iterations::Int64 = 200
    newton_pseudo_time_step::Float64 = 0.03
    newton_fallback_to_base::Bool = true

    # Li/Gaunaa spanwise artificial viscosity (TORQUE 2026) settings
    is_with_artificial_viscosity::Bool = SolverSettings().is_with_artificial_viscosity
    artificial_viscosity_factor::T = T(SolverSettings().artificial_viscosity_factor)

    # Additional settings
    type_initial_gamma_distribution::InitialGammaDistribution = ZEROS
    use_gamma_prev::Bool = true
    core_radius_fraction::T = T(0.05)
    mu::T = T(1.81e-5)
    is_only_f_and_gamma_output::Bool = false
    correct_aoa::Bool = SolverSettings().correct_aoa
    flow_curvature::Bool = false
    is_with_viscous_drag_correction::Bool = false
    is_with_attached_trailed_force::Bool =
        SolverSettings().is_with_attached_trailed_force
    reference_point::MVector{3, T} = zeros(MVector{3, T})

    # Intermediate results
    lr::LoopResult{P, T} = LoopResult{P, T}()
    br::BaseResult{P, T} = BaseResult{P, T}()

    # Solution
    sol::VSMSolution{P, U, T} = VSMSolution{P, U, T}()
end

"""
    Solver(n_panels, n_unrefined_sections, T=Float64; reference_point=[0.0, 0.0, 0.0],
           kwargs...)
    Solver(settings::VSMSettings; kwargs...)

Build a [`Solver`](@ref) for `n_panels` panels and `n_unrefined_sections` unrefined
sections of element type `T`, with `kwargs` setting its fields. `settings` supplies the
counts from the `n_panels` and `geometry_file` of its wings, and from its
`solver_settings` the fields `kwargs` leaves unset. [`solve!`](@ref) throws a
`DimensionMismatch` for a body of other counts.

`Solver(body_aero; kwargs...)` and `Solver(body_aero, settings)` are deprecated.
"""
function Solver(n_panels::Integer, n_unrefined_sections::Integer, ::Type{T}=Float64;
        reference_point=[0.0, 0.0, 0.0], kwargs...) where {T}
    reference_point_checked = check_reference_point(reference_point, T)
    return Solver{Int(n_panels), Int(n_unrefined_sections), T}(;
        reference_point=reference_point_checked, kwargs...)
end

function Solver(settings::VSMSettings; kwargs...)
    n_panels = sum(wing.n_panels for wing in settings.wings)
    n_sections = sum(n_unrefined_sections, settings.wings)
    return Solver(n_panels, n_sections; solver_kwargs(settings.solver_settings)...,
        kwargs...)
end

function Solver(body_aero::BodyAerodynamics{P, W, T}; kwargs...) where {P, W, T}
    Base.depwarn("`Solver(body_aero; kwargs...)` is deprecated, use " *
        "`Solver(n_panels, n_unrefined_sections; kwargs...)` or " *
        "`Solver(settings; kwargs...)`.", :Solver; force=true)
    return Solver(P, n_unrefined_sections(body_aero), T; kwargs...)
end

function Solver(body_aero::BodyAerodynamics{P, W, T}, settings::VSMSettings
        ) where {P, W, T}
    Base.depwarn("`Solver(body_aero, settings)` is deprecated, use `Solver(settings)`.",
        :Solver; force=true)
    return Solver(P, n_unrefined_sections(body_aero), T;
        solver_kwargs(settings.solver_settings)...)
end

"""
    n_unrefined_sections(body_aero::BodyAerodynamics) -> Int

Number of unrefined sections summed over the wings of `body_aero`.
"""
n_unrefined_sections(body_aero::BodyAerodynamics) =
    sum(wing -> wing.n_unrefined_sections, body_aero.wings)

"""
    solver_kwargs(solver_settings::SolverSettings) -> NamedTuple

The [`Solver`](@ref) fields that `solver_settings` sets, as keyword arguments.
"""
function solver_kwargs(solver_settings::SolverSettings)
    return (
        solver_type=parse_enum(SolverType, solver_settings.solver_type),
        aerodynamic_model_type=solver_settings.aerodynamic_model_type,
        density=solver_settings.density,
        max_iterations=solver_settings.max_iterations,
        rtol=solver_settings.rtol,
        tol_reference_error=solver_settings.tol_reference_error,
        relaxation_factor=solver_settings.relaxation_factor,
        stagnation_patience=solver_settings.stagnation_patience,
        stagnation_rtol=solver_settings.stagnation_rtol,
        anderson_depth=solver_settings.anderson_depth,
        anderson_beta=solver_settings.anderson_beta,
        anderson_fallback_to_base=solver_settings.anderson_fallback_to_base,
        newton_max_iterations=solver_settings.newton_max_iterations,
        newton_pseudo_time_step=solver_settings.newton_pseudo_time_step,
        newton_fallback_to_base=solver_settings.newton_fallback_to_base,
        is_with_artificial_viscosity=solver_settings.is_with_artificial_viscosity,
        artificial_viscosity_factor=solver_settings.artificial_viscosity_factor,
        type_initial_gamma_distribution=solver_settings.type_initial_gamma_distribution,
        use_gamma_prev=solver_settings.use_gamma_prev,
        core_radius_fraction=solver_settings.core_radius_fraction,
        mu=solver_settings.mu,
        is_only_f_and_gamma_output=solver_settings.calc_only_f_and_gamma,
        correct_aoa=solver_settings.correct_aoa,
        flow_curvature=solver_settings.flow_curvature,
        is_with_viscous_drag_correction=solver_settings.is_with_viscous_drag_correction,
        is_with_attached_trailed_force=solver_settings.is_with_attached_trailed_force,
    )
end

"""
    SolveFailure(msg)

Thrown by `solve!(...; throw_on_fail=true)` when the circulation loop missed the
solver's tolerances or met them at a non-physical circulation, or when the coefficients
it assembled are not finite.
"""
struct SolveFailure <: Exception
    msg::String
end

Base.showerror(io::IO, failure::SolveFailure) = print(io, failure.msg)

"""
    finite_full(x) -> Bool

`true` if `x` is finite. A `ForwardDiff.Dual` needs every partial finite too, so
a non-finite *derivative* of a solve is caught as well as a non-finite value.
"""
finite_full(x::Real) = isfinite(x)
finite_full(x::ForwardDiff.Dual) =
    finite_full(ForwardDiff.value(x)) && all(finite_full, ForwardDiff.partials(x))

"""
    solve!(solver::Solver, body_aero::BodyAerodynamics, gamma_distribution=nothing; 
          log=false, reference_point=solver.reference_point, moment_frac=0.1,
          throw_on_fail=false)

Main solving routine for the aerodynamic model. Reference point is in the kite aero body
(KA) frame. Fills and returns `solver.sol`.

# Arguments:
- solver::Solver: The solver to use, could be a VSM or LLT solver. See: [`Solver`](@ref)
- body_aero::BodyAerodynamics: The aerodynamic body. See: [`BodyAerodynamics`](@ref)
- gamma_distribution: Initial circulation vector, or `nothing` to start from the previous
  solve's circulation if that converged (`solver.use_gamma_prev`) or else the configured
  initial distribution; Length: Number of segments. [m²/s]

# Keyword Arguments:
- log=false: If true, print the number of iterations and other info.
- reference_point=solver.reference_point
- moment_frac=0.1: X-coordinate of normalized panel around which the moment distribution
  should be calculated.
- throw_on_fail=false: If true, throw a [`SolveFailure`](@ref) instead of returning a
  solution that is not `FEASIBLE` or carries a non-finite coefficient.

# Returns
The solution of type [`VSMSolution`](@ref), whose `solver_status` is `FAILURE` when the
circulation loop missed the solver's tolerances, and `INFEASIBLE` when it met them at a
circulation whose induced speed exceeds the onset speed at some panel.
"""
function solve!(solver::Solver{P, U, T}, body_aero::BodyAerodynamics,
        gamma_distribution=nothing;
        log=false, reference_point=solver.reference_point, moment_frac=0.1,
        throw_on_fail=false) where {P, U, T}

    if isnothing(gamma_distribution) && solver.use_gamma_prev && solver.lr.converged
        gamma_distribution = solver.sol.gamma_distribution
    end
    solve_base!(solver, body_aero, gamma_distribution; log)
    gamma_new = solver.lr.gamma_new
    if !isnothing(solver.sol.gamma_distribution)
        solver.sol.gamma_distribution .= gamma_new
    else
        solver.sol.gamma_distribution = Vector{T}(gamma_new)
    end

    sol = calc_forces!(solver, body_aero; reference_point, moment_frac)
    throw_on_fail || return sol
    solver.lr.physical || throw(SolveFailure("VSM solve converged to a circulation " *
        "whose induced speed exceeds the onset speed."))
    solver.lr.converged || throw(SolveFailure(
        "VSM solve did not converge in $(solver.max_iterations) iterations."))
    all(finite_full, sol.force_coeffs) && all(finite_full, sol.moment_coeffs) ||
        throw(SolveFailure("VSM solve assembled non-finite coefficients."))
    return sol
end

"""
    calc_forces!(solver::Solver, body_aero::BodyAerodynamics;
                 reference_point=solver.reference_point, moment_frac=0.1)

Assemble aerodynamic forces and moments from the circulation already converged
by [`solve_base!`](@ref) and stored in `solver`. Split out of [`solve!`](@ref).
"""
function calc_forces!(solver::Solver{P, U, T}, body_aero::BodyAerodynamics;
        reference_point=solver.reference_point, moment_frac=0.1) where {P, U, T}
    (; sol, lr, density) = solver
    (; panels) = body_aero
    found = load_panels!(solver, body_aero, reference_point)
    unpack!(sol.alpha_dist, found.direction)
    unpack!(sol.cl_dist, found.cl)
    unpack!(sol.cd_dist, found.cd)
    unpack!(sol.cm_dist, found.cm)
    unpack!(sol.f_body_3D, found.force)
    unpack!(sol.m_body_3D, found.moment)
    for (i, panel) in enumerate(panels)
        force = packed_vector(T, found.section_force, i)
        moment = packed_vector(T, found.section_moment, i)
        q_dyn = dynamic_pressure(density, density, lr.v_rel_dist[i])
        sol.width_dist[i] = panel.width
        sol.panel_area_dist[i] = panel.chord * panel.width
        sol.alpha_geometric_dist[i] = inflow_angle(SVector{3}(panel.va_vec),
            SVector{3}(panel.y_airf), SVector{3}(panel.z_airf))
        sol.lift_dist[i] = sol.cl_dist[i] * q_dyn * panel.chord
        sol.drag_dist[i] = sol.cd_dist[i] * q_dyn * panel.chord
        sol.panel_moment_dist[i] = panel_moment(sol.cm_dist[i], q_dyn, panel.chord)
        sol.moment_dist[i] = dot(force, panel.z_airf) * panel.chord *
            (moment_frac - body_aero.aerodynamic_center_location) +
                dot(moment, panel.y_airf)
    end
    sol.F_attached_trailed_distribution =
        sized(sol.F_attached_trailed_distribution, P + length(body_aero.wings))
    if solver.is_with_attached_trailed_force
        unpack!(sol.F_attached_trailed_distribution, found.leg_force)
    else
        fill!(sol.F_attached_trailed_distribution, zero(T))
    end

    (; projected_area, c_ref) = body_aero
    unpack!(sol.va_ref_vec, found.wind)
    va_ref = norm(sol.va_ref_vec)
    q_ref = 0.5 * density * va_ref^2
    sol.q_ref = q_ref
    sol.rey = density * va_ref * c_ref / solver.mu
    sol.moment_coeff_dist .= sol.moment_dist ./ (q_ref * projected_area * c_ref)

    # Only compute unrefined arrays if there are unrefined sections
    if length(sol.moment_unrefined_dist) > 0
        moment_unrefined_dist = sol.moment_unrefined_dist
        cl_unrefined_dist = sol.cl_unrefined_dist
        cd_unrefined_dist = sol.cd_unrefined_dist
        cm_unrefined_dist = sol.cm_unrefined_dist
        moment_coeff_unrefined_dist = sol.moment_coeff_unrefined_dist
        alpha_unrefined_dist = sol.alpha_unrefined_dist
        x_airf_unrefined_dist = sol.x_airf_unrefined_dist
        y_airf_unrefined_dist = sol.y_airf_unrefined_dist
        z_airf_unrefined_dist = sol.z_airf_unrefined_dist
        va_vec_unrefined_dist = sol.va_vec_unrefined_dist
        chord_unrefined_dist = sol.chord_unrefined_dist
        width_unrefined_dist = sol.width_unrefined_dist
        unrefined_count_dist = sol.unrefined_count_dist

        # Zero all unrefined arrays
        moment_unrefined_dist .= 0.0
        cl_unrefined_dist .= 0.0
        cd_unrefined_dist .= 0.0
        cm_unrefined_dist .= 0.0
        moment_coeff_unrefined_dist .= 0.0
        alpha_unrefined_dist .= 0.0
        for i in eachindex(x_airf_unrefined_dist)
            x_airf_unrefined_dist[i] .= 0.0
            y_airf_unrefined_dist[i] .= 0.0
            z_airf_unrefined_dist[i] .= 0.0
            va_vec_unrefined_dist[i] .= 0.0
        end
        chord_unrefined_dist .= 0.0
        width_unrefined_dist .= 0.0
        fill!(unrefined_count_dist, 0)

        for (wing_idx, wing) in enumerate(body_aero.wings)
            if wing.n_unrefined_sections > 0
                section_range = unrefined_section_range(body_aero, wing_idx)
                wing_panels = panel_range(body_aero, wing_idx)
                for (local_panel_idx, panel_idx) in enumerate(wing_panels)
                    panel = body_aero.panels[panel_idx]
                    original_section_idx = wing.refined_panel_mapping[local_panel_idx]
                    target_unrefined_idx = section_range[original_section_idx]

                    # Accumulate coefficients and moments
                    moment_unrefined_dist[target_unrefined_idx] +=
                        sol.moment_dist[panel_idx]
                    cl_unrefined_dist[target_unrefined_idx] += sol.cl_dist[panel_idx]
                    cd_unrefined_dist[target_unrefined_idx] += sol.cd_dist[panel_idx]
                    cm_unrefined_dist[target_unrefined_idx] += sol.cm_dist[panel_idx]
                    moment_coeff_unrefined_dist[target_unrefined_idx] +=
                        sol.moment_coeff_dist[panel_idx]
                    alpha_unrefined_dist[target_unrefined_idx] += sol.alpha_dist[panel_idx]

                    # Accumulate geometry
                    x_airf_unrefined_dist[target_unrefined_idx] .+= panel.x_airf
                    y_airf_unrefined_dist[target_unrefined_idx] .+= panel.y_airf
                    z_airf_unrefined_dist[target_unrefined_idx] .+= panel.z_airf
                    va_vec_unrefined_dist[target_unrefined_idx] .+= panel.va_vec
                    chord_unrefined_dist[target_unrefined_idx] += panel.chord
                    width_unrefined_dist[target_unrefined_idx] += panel.width

                    unrefined_count_dist[target_unrefined_idx] += 1
                end

                # Average coefficients and geometry. width and
                # moment_coeff_unrefined_dist stay summed (extensive).
                for target_unrefined_idx in section_range
                    if unrefined_count_dist[target_unrefined_idx] > 0
                        count = unrefined_count_dist[target_unrefined_idx]
                        moment_unrefined_dist[target_unrefined_idx] /= count
                        cl_unrefined_dist[target_unrefined_idx] /= count
                        cd_unrefined_dist[target_unrefined_idx] /= count
                        cm_unrefined_dist[target_unrefined_idx] /= count
                        alpha_unrefined_dist[target_unrefined_idx] /= count
                        x_airf_unrefined_dist[target_unrefined_idx] ./= count
                        y_airf_unrefined_dist[target_unrefined_idx] ./= count
                        z_airf_unrefined_dist[target_unrefined_idx] ./= count
                        va_vec_unrefined_dist[target_unrefined_idx] ./= count
                        chord_unrefined_dist[target_unrefined_idx] /= count
                        # width_unrefined_dist is NOT averaged - it is the
                        # sum of panel widths in the unrefined section
                    end
                end
            end
        end
    end

    n_lines = length(body_aero.bridle_lines)
    sol.bridle_line_forces = sized(sol.bridle_line_forces, n_lines)
    sol.bridle_line_midpoints = sized(sol.bridle_line_midpoints, n_lines)
    unpack!(sol.bridle_line_forces, found.cable_force)
    unpack!(sol.bridle_line_midpoints, found.cable_point)
    unpack!(sol.force, found.total_force)
    unpack!(sol.moment, found.total_moment)
    unpack!(sol.force_coeffs, found.force_coefficient)
    unpack!(sol.moment_coeffs, found.moment_coefficient)
    sol.alpha_uncorrected .= lr.alpha_dist
    sol.area_all_panels = sum(sol.panel_area_dist)
    sol.projected_area = projected_area
    sol.gamma_converged = lr.converged
    solver.is_only_f_and_gamma_output ||
        analysis_fields!(sol, body_aero, density, found)
    sol.solver_status = lr.converged ? FEASIBLE : lr.physical ? FAILURE : INFEASIBLE

    return sol
end

"`matrix` where it has `n_columns` of three numbers, or a new one that has."
sized(matrix::Matrix, n_columns) =
    size(matrix) == (3, n_columns) ? matrix : similar(matrix, 3, n_columns)

"""
    load_panels!(solver::Solver, body_aero::BodyAerodynamics, reference_point) -> NamedTuple

The packed loads of `body_aero` with the circulation and flow that `solver.lr` holds, its
moments about `reference_point`: what `vsm_load_wings` finds, by the names there, in the
`arrays` of `body_aero`.
"""
function load_panels!(solver::Solver{P, U, T}, body_aero::BodyAerodynamics{P, W, T},
        reference_point) where {P, U, W, T}
    (; lr) = solver
    (; arrays) = body_aero
    n_wings, n_lines = length(body_aero.wings), length(body_aero.bridle_lines)
    inflow = pack_inflow(body_aero)
    wind = body_aero.has_distributed_va ? inflow :
        pack!(arrays(:wind, 3), getfield(body_aero, :va_vec))
    vector(name, value) = pointer(pack!(arrays(name, 3), value))
    found = (; direction=arrays(:found_direction, P), cl=arrays(:cl, P), cd=arrays(:cd, P),
        cm=arrays(:cm, P), section_force=arrays(:section_force, 3P),
        section_moment=arrays(:section_moment, 3P), force=arrays(:force, 3P),
        moment=arrays(:moment, 3P), leg_force=arrays(:leg_force, 3(P + n_wings)),
        cable_force=arrays(:cable_force, 3n_lines),
        cable_point=arrays(:cable_point, 3n_lines),
        total_force=arrays(:total_force, 3), total_moment=arrays(:total_moment, 3),
        wind=arrays(:reference_wind, 3), force_coefficient=arrays(:force_coefficient, 3),
        moment_coefficient=arrays(:moment_coefficient, 3), lift=arrays(:lift, 1),
        drag=arrays(:drag, 1), side=arrays(:side, 1), own_lift=arrays(:own_lift, P),
        own_drag=arrays(:own_drag, P), own_side=arrays(:own_side, P),
        centre_of_pressure=arrays(:centre_of_pressure, 3),
        centres_of_pressure=arrays(:centres_of_pressure, 3P))
    GC.@preserve body_aero load_wings(T, wings_pointers(body_aero),
        OnsetPointers(size(wind, 1) ÷ 3, pointer(wind), vector(:rates, body_aero.omega),
            vector(:turned_about, body_aero.reference_point),
            pointer(pack!(arrays(:pitch_rate, P), body_aero.pitch_rate_dist)),
            pointer(inflow)),
        settings_pointers(solver, body_aero, reference_point),
        WingStatePointers(pointer(pack!(arrays(:gamma, P), lr.gamma_new)),
            pointer(pack!(arrays(:alpha, P), lr.alpha_dist)),
            pointer(pack!(arrays(:speed, P), lr.v_rel_dist)),
            pointer(arrays(:velocity, 3P))),
        WingLoadPointers(; map(pointer, found)...))
    return found
end

"""
    wings_pointers(body_aero::BodyAerodynamics; follow_wind=false) -> WingsPointers

The panels, polars, corners and bridle lines of `body_aero` as they are now, in what it
keeps for the library. With `follow_wind` the legs of its vortices are the library's to turn
along the wind.
"""
function wings_pointers(body_aero::BodyAerodynamics{P}; follow_wind=false) where {P}
    (; arrays, wings, polars) = body_aero
    n_wings = length(wings)
    arrays.panels[] = PanelPointers(pack_panels(body_aero))
    lines = pack_lines(body_aero)
    corners, spans = arrays(:corners, 12P), arrays(:spans, 3n_wings)
    for (i, panel) in enumerate(body_aero.panels)
        for (k, number) in enumerate(panel.corner_points)
            store!(corners, 12(i - 1) + k, number)
        end
    end
    for (i, wing) in enumerate(wings), axis in 1:3
        store!(spans, 3(i - 1) + axis, without_derivatives("the direction of the span",
            wing.spanwise_direction[axis]))
    end
    number(name, value) = pointer(pack_number(body_aero, name, value))
    return WingsPointers(P, n_wings, pointer(wing_panels(body_aero)),
        Base.unsafe_convert(Ptr{PanelPointers}, arrays.panels),
        Base.unsafe_convert(Ptr{PolarPointers},
            Base.cconvert(Ptr{PolarPointers}, pack_polars(body_aero))),
        pointer(corners), follow_wind ? pointer(pack_trailing_edge(body_aero)) : C_NULL,
        body_aero.aerodynamic_center_location, body_aero.control_point_location,
        pointer(spans), number(:area, body_aero.projected_area),
        number(:c_ref, body_aero.c_ref), length(body_aero.bridle_lines),
        pointer(lines.lower), pointer(lines.higher), pointer(lines.diameter),
        BRIDLE_DRAG_COEFFICIENT, BRIDLE_FRICTION_COEFFICIENT)
end

"""
    pack_trailing_edge(body_aero::BodyAerodynamics)

The packed trailing edge points of the refined sections, those of one wing after another.
"""
function pack_trailing_edge(body_aero::BodyAerodynamics{P}) where {P}
    edge = body_aero.arrays(:trailing_edge, 3(P + length(body_aero.wings)))
    for wing_idx in eachindex(body_aero.wings)
        runs_on = step(running_panels(body_aero, wing_idx)) > 0
        own = panel_range(body_aero, wing_idx)
        for i in first(own):last(own)+1
            panel = body_aero.panels[min(i, last(own))]
            point = (i <= last(own)) == runs_on ? panel.TE_point_1 : panel.TE_point_2
            for axis in 1:3
                store!(edge, 3(i + wing_idx - 2) + axis, point[axis])
            end
        end
    end
    return edge
end

"""
    settings_pointers(solver::Solver, body_aero::BodyAerodynamics, moment_point)
        -> WingSettingsPointers

The settings of `solver` for a whole solve of `body_aero`, whose `arrays` hold them, with
moments about `moment_point`.
"""
function settings_pointers(solver::Solver, body_aero::BodyAerodynamics, moment_point)
    number(name, value) = pointer(pack_number(body_aero, name, value))
    return WingSettingsPointers(circulation_settings(solver),
        number(:core_fraction, solver.core_radius_fraction),
        number(:viscosity_factor, stall_viscosity(solver)), number(:rho, solver.density),
        number(:mu, solver.mu),
        pointer(pack!(body_aero.arrays(:about, 3), moment_point)), solver.correct_aoa,
        solver.is_with_attached_trailed_force, solver.is_with_viscous_drag_correction,
        solver.flow_curvature)
end

"The factor of the artificial viscosity of `solver`, zero where that is off."
stall_viscosity(solver::Solver) = solver.is_with_artificial_viscosity ?
    solver.artificial_viscosity_factor : zero(solver.artificial_viscosity_factor)

"""
    pack_lines(body_aero::BodyAerodynamics) -> (; lower, higher, diameter)

The packed ends and diameters of the bridle lines, friction running from the lower end of a
line to the higher one.
"""
function pack_lines(body_aero::BodyAerodynamics{P, W, T}) where {P, W, T}
    (; arrays, bridle_lines) = body_aero
    n_lines = length(bridle_lines)
    lower, higher = arrays(:line_lower, 3n_lines), arrays(:line_higher, 3n_lines)
    diameter = arrays(:line_diameter, n_lines)
    for (i, (one, other, thickness)) in enumerate(bridle_lines)
        ends = one[3] > other[3] ? (other, one) : (one, other)
        for axis in 1:3
            store!(lower, 3(i - 1) + axis, T(ends[1][axis]))
            store!(higher, 3(i - 1) + axis, T(ends[2][axis]))
        end
        store!(diameter, i, T(thickness))
    end
    return (; lower, higher, diameter)
end

"""
    analysis_fields!(sol::VSMSolution, body_aero::BodyAerodynamics, density, found)

Fill the fields of `sol` that `is_only_f_and_gamma_output` skips from what
[`load_panels!`](@ref) `found`: `wing_span`, `aspect_ratio_projected`,
`drag_induced_trefftz`, both centers of pressure, `lift`, `drag`, `side`, `cl`, `cd` and
`cs`, what the whole `sol.force` has along and across the reference inflow
`sol.va_ref_vec`, and their `_distribution`s, the same of the force on each panel's section,
without that on its vortices' legs, in its own inflow.
"""
function analysis_fields!(sol::VSMSolution, body_aero::BodyAerodynamics{P, W, T}, density,
        found) where {P, W, T}
    sol.wing_span = calculate_span(body_aero.wings, body_aero.wings[1].spanwise_direction,
        body_aero.arrays)
    sol.aspect_ratio_projected = sol.wing_span^2 / sol.projected_area
    unpack!(sol.center_of_pressure, found.centre_of_pressure)
    for i in 1:P
        sol.panel_cp_locations[i] .= packed_vector(T, found.centres_of_pressure, i)
    end
    unpack!(sol.cl_distribution, found.own_lift)
    unpack!(sol.cd_distribution, found.own_drag)
    unpack!(sol.cs_distribution, found.own_side)
    leave_wake!(sol.wake, body_aero, sol.gamma_distribution, density)
    lift, drag, side = packed_number(T, found.lift, 1), packed_number(T, found.drag, 1),
        packed_number(T, found.side, 1)
    q_area_ref = sol.q_ref * sol.projected_area
    sol.lift, sol.drag, sol.side = lift, drag, side
    sol.cl, sol.cd, sol.cs = lift / q_area_ref, drag / q_area_ref, side / q_area_ref
    return nothing
end

"""
    leave_wake!(wake::FarWake, body_aero::BodyAerodynamics, circulation, density)

Keep in `wake` what the induced drag of `body_aero` with the `circulation` of its panels is
found from, for [`induced_drag`](@ref).
"""
function leave_wake!(wake::FarWake, body_aero::BodyAerodynamics, circulation, density)
    wake.is_defined = !body_aero.has_distributed_va && iszero(body_aero.omega)
    wake.is_found = false
    wake.is_defined || return wake
    pack_vectors!(wake.te_1, panel -> panel.trailing_point_1, body_aero.panels)
    pack_vectors!(wake.te_2, panel -> panel.trailing_point_2, body_aero.panels)
    pack!(wake.inflow, body_aero.va_vec)
    pack!(wake.circulation, circulation)
    pack!(wake.rho, (density,))
    return wake
end

"""
    induced_drag(wake::FarWake)

The property `drag_induced_trefftz` of the [`VSMSolution`](@ref) that left `wake`.
"""
function induced_drag(wake::FarWake{T}) where {T}
    wake.is_defined || return T(NaN)
    wake.is_found || trefftz_drag(T, wake.te_1, wake.te_2, wake.inflow, wake.circulation,
        wake.rho, wake.drag)
    wake.is_found = true
    return packed_number(T, wake.drag, 1)
end

"""
    fill_skipped_analysis!(sol::VSMSolution, solver::Solver, body_aero::BodyAerodynamics)

Fill the analysis fields of `sol`, which `solver` solved on `body_aero`, where the solver's
`is_only_f_and_gamma_output` made [`solve!`](@ref) skip them. Returns `sol`.
"""
function fill_skipped_analysis!(sol::VSMSolution, solver::Solver,
        body_aero::BodyAerodynamics)
    solver.is_only_f_and_gamma_output &&
        analysis_fields!(sol, body_aero, solver.density,
            load_panels!(solver, body_aero, solver.reference_point))
    return sol
end

"""
    check_dimensions(solver::Solver, body_aero::BodyAerodynamics)

Throw a `DimensionMismatch` unless `solver` was built for as many panels and unrefined
sections as `body_aero` has.
"""
function check_dimensions(::Solver{P, U}, body_aero::BodyAerodynamics) where {P, U}
    n_panels = length(body_aero.panels)
    n_sections = n_unrefined_sections(body_aero)
    n_panels == P && n_sections == U || throw(DimensionMismatch(
        "Solver built for $P panels and $U unrefined sections is given a body_aero " *
        "with $n_panels panels and $n_sections unrefined sections"))
    return nothing
end

"""
    solve_base!(solver::Solver, body_aero::BodyAerodynamics, gamma_distribution=nothing;
                log=false)

Converge the circulation distribution and leave it in `solver.lr.gamma_new`, without
turning it into forces. Builds the AIC matrices, starts from `gamma_distribution` (or an
elliptical/zero guess when it is `nothing`) and iterates as `solver.solver_type` says. A
`LOOP` that fails to converge with a relaxation factor above 0.001 retries once with half
of it, or with 0.8 times the largest that is stable in attached flow where that is less;
`NONLIN` and `ANDERSON` hand over to it where their `_fallback_to_base` is set. The
circulation half of
[`solve!`](@ref), paired with [`calc_forces!`](@ref). Returns `nothing`.
"""
function solve_base!(solver::Solver{P, U, T}, body_aero::BodyAerodynamics,
        gamma_distribution=nothing; log=false) where {P, U, T}
    check_dimensions(solver, body_aero)
    (; va_vec_dist) = solver.sol
    for (i, panel) in enumerate(body_aero.panels)
        va_vec_dist[i, :] .= panel.va_vec
        solver.br.va_dist[i] = norm(panel.va_vec)
        solver.br.va_unit_dist[i, :] .= panel.va_vec ./ solver.br.va_dist[i]
    end

    panels, inflow = pack_panels(body_aero), pack_inflow(body_aero)
    induction = model_induction(body_aero, solver.aerodynamic_model_type, panels, inflow,
        pack_number(body_aero, :core_fraction, solver.core_radius_fraction))
    unpack_induction!(body_aero.AIC, induction)
    flow = WingFlow{T}(panels, pack_polars(body_aero), inflow, induction,
        pack_number(body_aero, :viscosity_factor, stall_viscosity(solver)))

    if isnothing(gamma_distribution)
        start_circulation!(solver.br.gamma_initial, solver, body_aero)
    else
        length(gamma_distribution) == P ||
            throw(ArgumentError("gamma_distribution length must match number of panels"))
        solver.br.gamma_initial .= plain_value.(gamma_distribution)
    end
    start = solver.br.gamma_initial

    gamma_loop!(solver, body_aero, flow, start; log)
    return nothing
end

"""
    start_circulation!(start, solver::Solver, body_aero::BodyAerodynamics) -> start
    start_circulation(solver, body_aero) -> Vector{Float64}

The circulation [m²/s] that the settings of `solver` start a solve from.
"""
function start_circulation!(start, solver::Solver, body_aero::BodyAerodynamics)
    if solver.type_initial_gamma_distribution == ELLIPTIC
        calculate_circulation_distribution_elliptical_wing(start, body_aero)
    else
        fill!(start, 0.0)
    end
    return start
end
start_circulation(solver::Solver{P}, body_aero::BodyAerodynamics) where {P} =
    start_circulation!(zeros(P), solver, body_aero)

"""
    circulation_settings(solver::Solver)

The library's settings of a solve by the loops of `solver`.
"""
function circulation_settings(solver::Solver)
    (; solver_type) = solver
    return CirculationSettings(;
        loop=solver_type == LOOP ? 0 : solver_type == ANDERSON ? 1 : 2,
        max_iterations=solver.max_iterations, anderson_iterations=solver.max_iterations,
        newton_iterations=solver.newton_max_iterations,
        tolerance=plain_value(solver.rtol),
        smallest_circulation=plain_value(solver.tol_reference_error),
        atol=plain_value(solver.atol),
        relaxation=isnothing(solver.relaxation_factor) ? 0.0 :
            plain_value(solver.relaxation_factor),
        at_aero_centre=solver.aerodynamic_model_type == LLT,
        patience=solver.stagnation_patience, improvement=solver.stagnation_rtol,
        anderson_depth=solver.anderson_depth, anderson_mixing=solver.anderson_beta,
        pseudo_time_step=solver.newton_pseudo_time_step,
        falls_back=solver_type == NONLIN ? solver.newton_fallback_to_base :
            solver.anderson_fallback_to_base)
end

"""
    gamma_loop!(solver::Solver, body_aero::BodyAerodynamics, flow::WingFlow, gamma_initial;
                log=false)

Solve the circulation of the panels in `flow` from `gamma_initial` [m²/s] by the loops of
`solver` and leave it with the flow it causes in `solver.lr`, see [`LoopResult`](@ref).

All loops converge on the fixed-point residual `F(gamma) - gamma` relative to the largest
circulation, below `solver.rtol`; `NONLIN` also accepts what adds `solver.atol` to that. A
root counts as converged only where it is physical: every panel's induced speed is below its
onset speed.
"""
function gamma_loop!(solver::Solver{P, U, T}, body_aero::BodyAerodynamics, flow::WingFlow,
        gamma_initial; log=false) where {P, U, T}
    (; lr) = solver
    (; arrays) = body_aero
    (; circulation, alpha, speed, report) = solve_circulation(flow,
        circulation_settings(solver), gamma_initial, arrays)
    unpack!(lr.gamma_new, circulation)
    unpack!(lr.alpha_dist, alpha)
    unpack!(lr.v_rel_dist, speed)
    velocity = copyto!(arrays(:velocity, 3P), flow.inflow)
    add_induced!(T, velocity, flow.induction, circulation)
    for i in 1:P
        lr.v_span_dist[i] = dot(packed_vector(T, velocity, i),
            packed_vector(T, flow.panels.y, i))
    end
    lr.iterations, lr.change = report.iterations, report.change
    lr.stagnated, lr.relaxation_factor = report.stagnated != 0, report.relaxation
    lr.physical, lr.converged = report.physical != 0, report.converged != 0
    log && report.retried != 0 &&
        @warn "Ran again with half the relaxation_factor or the stable one"
    if log && lr.converged
        @info "Converged after $(lr.iterations) iterations"
    elseif log
        @warn "NO convergence after $(lr.iterations) iterations"
    end
    return nothing
end

function section_with_eltype(section::Section, ::Type{TD}) where TD
    return Section{TD}(
        MVector{3, TD}(section.LE_point),
        MVector{3, TD}(section.TE_point),
        section.aero_model,
        section.aero_data,
        section.section_aero,
    )
end

function wing_with_eltype(wing::Wing{P, Float64}, ::Type{TD}) where {P, TD}
    return Wing{P, TD}(
        wing.n_panels,
        wing.n_unrefined_sections,
        wing.spanwise_distribution,
        PanelProperties{P, TD}(),
        MVector{3, TD}(wing.spanwise_direction),
        Section{TD}[section_with_eltype(section, TD)
                    for section in wing.unrefined_sections],
        Section{TD}[section_with_eltype(section, TD)
                    for section in wing.refined_sections],
        wing.remove_nan,
        wing.use_prior_polar,
        wing.billowing_percentage,
        TD(wing.crease_frac),
        copy(wing.refined_panel_mapping),
        copy(wing.refined_section_left_idx),
        Vector{TD}(wing.refined_section_weight),
        Section{TD}[section_with_eltype(section, TD)
                    for section in wing.non_deformed_sections],
        Vector{TD}(wing.theta_dist),
        Vector{TD}(wing.delta_dist),
        TD(wing.mass),
        TD(wing.gamma_tip),
        Matrix{TD}(wing.inertia_tensor),
        MVector{3, TD}(wing.T_cad_body),
        MMatrix{3, 3, TD, 9}(wing.R_cad_body),
        TD(wing.radius),
        wing.le_interp,
        wing.te_interp,
        wing.area_interp,
    )
end

"""
    make_dual_shadow(solver, body_aero, ::Type{TD}) where TD

Build a `BodyAerodynamics`/`Solver` pair whose mutating buffers carry element type
`TD` (typically a `ForwardDiff.Dual`). Wing geometry, polar coefficients and
interpolators are reused from the Float64 originals; circulation/AIC/scratch
buffers are freshly allocated as `TD`-typed.
"""
function make_dual_shadow(solver::Solver{P, U, Float64},
                          body_aero::BodyAerodynamics{P, W, Float64},
                          ::Type{TD}) where {P, U, W, TD}
    wings_d = [wing_with_eltype(wing, TD) for wing in body_aero.wings]
    (; aerodynamic_center_location, control_point_location, leg_direction, bridle_lines) =
        body_aero
    body_aero_d = BodyAerodynamics(wings_d; aerodynamic_center_location,
        control_point_location, leg_direction, bridle_lines)
    set_va!(body_aero_d, MVector{3, TD}(getfield(body_aero, :va_vec)),
            MVector{3, TD}(body_aero.omega); reference_point=body_aero.reference_point)
    solver_d = Solver(P, U, TD;
        solver_type = solver.solver_type,
        aerodynamic_model_type = solver.aerodynamic_model_type,
        density = TD(solver.density),
        max_iterations = solver.max_iterations,
        rtol = TD(solver.rtol),
        tol_reference_error = TD(solver.tol_reference_error),
        relaxation_factor =
            isnothing(solver.relaxation_factor) ? nothing : TD(solver.relaxation_factor),
        stagnation_patience = solver.stagnation_patience,
        stagnation_rtol = solver.stagnation_rtol,
        anderson_depth = solver.anderson_depth,
        anderson_beta = solver.anderson_beta,
        anderson_fallback_to_base = solver.anderson_fallback_to_base,
        newton_max_iterations = solver.newton_max_iterations,
        newton_pseudo_time_step = solver.newton_pseudo_time_step,
        newton_fallback_to_base = solver.newton_fallback_to_base,
        atol = TD(solver.atol),
        is_with_artificial_viscosity = solver.is_with_artificial_viscosity,
        artificial_viscosity_factor = TD(solver.artificial_viscosity_factor),
        type_initial_gamma_distribution = solver.type_initial_gamma_distribution,
        use_gamma_prev = false,
        core_radius_fraction = TD(solver.core_radius_fraction),
        mu = TD(solver.mu),
        is_only_f_and_gamma_output = solver.is_only_f_and_gamma_output,
        correct_aoa = solver.correct_aoa,
        flow_curvature = solver.flow_curvature,
        is_with_viscous_drag_correction = solver.is_with_viscous_drag_correction,
        is_with_attached_trailed_force = solver.is_with_attached_trailed_force,
        reference_point = MVector{3, TD}(solver.reference_point),
    )
    return body_aero_d, solver_d
end

"Tolerance of `NONLIN` between the small steps of finite differences."
const NEWTON_DIFFERENCE_TOLERANCE = 1e-13

"""
    linearize(solver, body_aero, y; theta_idxs=1:4, delta_idxs=nothing,
              va_vec_idxs=nothing, omega_idxs=nothing, aero_coeffs=false,
              backend=AutoForwardDiff(), kwargs...)

Jacobian of aerodynamic outputs w.r.t. control and kinematic inputs at `y`. Each `*_idxs`
selects which entries of `y` map to twist angles and trailing-edge deflections (one per
unrefined section, over all wings in order), apparent wind `(vx, vy, vz)`, and angular rate
`(ωx, ωy, ωz)` respectively.

`backend` accepts any `DifferentiationInterface` backend; with `AutoForwardDiff()` (the
default) the derivatives are those of the converged solution. `backend=nothing` builds an
`AutoFiniteDiff` from the `fd_absstep`/`fd_relstep` steps, which no other backend reads;
finite differences are as good as the solver's tolerance, which `NONLIN` tightens for them.

Returns `(jac, results, converged)` where `results` is `(F, M, moment_unrefined_dist...)`,
or the corresponding coefficients when `aero_coeffs=true`, and `converged` is `false` (with
a warning) if any internal solve missed the solver's tolerances.
"""
function linearize(solver::Solver{<:Any, U}, body_aero::BodyAerodynamics, y::Vector{T};
        theta_idxs=1:4,
        delta_idxs=nothing,
        va_vec_idxs=nothing,
        omega_idxs=nothing,
        aero_coeffs=false,
        backend = AutoForwardDiff(),
        fd_absstep::Float64=1e-8,
        fd_relstep::Float64=1e-8,
        kwargs...) where {U, T}

    for (name, idxs) in (("theta_idxs", theta_idxs), ("delta_idxs", delta_idxs))
        isnothing(idxs) || length(idxs) == U || throw(ArgumentError(
            "Length of $name ($(length(idxs))) must match number of unrefined sections " *
            "($U)"))
    end

    n_failed = Ref(0)
    shadow_ref = Ref{Any}(nothing)

    function calc_results!(results, y_in)
        TI = eltype(y_in)
        if TI === Float64
            body_aero_c = body_aero
            solver_c = solver
        else
            shadow = shadow_ref[]
            if shadow === nothing || eltype(getfield(shadow[1], :va_vec)) !== TI
                shadow_ref[] = make_dual_shadow(solver, body_aero, TI)
            end
            body_aero_c, solver_c = shadow_ref[]
        end

        @views theta_angles = isnothing(theta_idxs) ? nothing : y_in[theta_idxs]
        @views delta_angles = isnothing(delta_idxs) ? nothing : y_in[delta_idxs]

        if !isnothing(theta_angles) || !isnothing(delta_angles)
            unrefined_deform!(body_aero_c, theta_angles, delta_angles)
            reinit!(body_aero_c; init_aero=false)
        end

        va_vec = isnothing(va_vec_idxs) ? MVector{3, TI}(getfield(body_aero_c, :va_vec)) :
            y_in[va_vec_idxs]
        omega = isnothing(omega_idxs) ? MVector{3, TI}(body_aero_c.omega) : y_in[omega_idxs]
        set_va!(body_aero_c, va_vec, omega)

        solve!(solver_c, body_aero_c; kwargs...)
        solver_c.lr.converged || (n_failed[] += 1)
        if !aero_coeffs
            results[1:3] .= solver_c.sol.force
            results[4:6] .= solver_c.sol.moment
            results[7:end] .= solver_c.sol.moment_unrefined_dist
        else
            results[1:3] .= solver_c.sol.force_coeffs
            results[4:6] .= solver_c.sol.moment_coeffs
            results[7:end] .= solver_c.sol.moment_coeff_unrefined_dist
        end
        return nothing
    end

    n_results = 3 + 3 + U
    jac = zeros(n_results, length(y))
    results = zeros(n_results)
    ad_backend = backend === nothing ?
        AutoFiniteDiff(absstep=fd_absstep, relstep=fd_relstep) : backend
    (; rtol, atol) = solver
    if solver.solver_type == NONLIN && !(ad_backend isa AutoForwardDiff)
        solver.rtol, solver.atol = NEWTON_DIFFERENCE_TOLERANCE, zero(atol)
    end
    try
        prep = prepare_jacobian(calc_results!, results, ad_backend, y)
        jacobian!(calc_results!, results, jac, prep, ad_backend, y)
        calc_results!(results, y)
    finally
        solver.rtol, solver.atol = rtol, atol
    end
    converged = n_failed[] == 0
    if !converged
        @warn "linearize: $(n_failed[]) internal solve(s) did not converge; \
               jacobian columns may be unreliable"
    end
    return jac, results, converged
end
