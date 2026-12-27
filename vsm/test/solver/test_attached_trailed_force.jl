using VortexStepMethod
using VortexStepMethod: calc_forces!, solver_kwargs
using DifferentiationInterface
using LinearAlgebra
using Test

"""
    curved_elliptic_wing(; sweep, anhedral, aspect_ratio=4.0, n_sections=21)

Elliptic wing of unit semi-span whose quarter-chord line runs back by `sweep` and down
by `anhedral` at the tips, parabolic in span, with each section perpendicular to that
line.
"""
function curved_elliptic_wing(; sweep, anhedral, aspect_ratio=4.0, n_sections=21)
    max_chord = 8 / (π * aspect_ratio)
    wing = Wing(n_sections - 1; spanwise_distribution=UNCHANGED)
    for theta in range(0, π, length=n_sections)
        eta = cos(theta) * (1 - 1e-5)
        quarter_chord = [sweep * eta^2, eta, -anhedral * eta^2]
        tangent = normalize([2sweep * eta, 1.0, -2anhedral * eta])
        chordwise = normalize([1.0, 0.0, 0.0] .- tangent[1] .* tangent)
        chord = max_chord * sqrt(1 - eta^2)
        add_section!(wing, quarter_chord .- 0.25chord .* chordwise,
            quarter_chord .+ 0.75chord .* chordwise, INVISCID)
    end
    refine!(wing)
    return wing
end

@testset "Attached trailed vortex force" begin
    @testset "defaults to off and follows the solver settings" begin
        @test VortexStepMethod.SolverSettings().is_with_attached_trailed_force == false
        @test Solver(4, 2).is_with_attached_trailed_force == false
        settings = VortexStepMethod.SolverSettings(is_with_attached_trailed_force=true)
        @test solver_kwargs(settings).is_with_attached_trailed_force
    end

    wing = curved_elliptic_wing(; sweep=0.1, anhedral=0.25)
    va_vec = 20.0 .* [cosd(10), 0.0, sind(10)]

    @testset "the option adds the force on the legs without allocating" begin
        body_aero = BodyAerodynamics([wing])
        set_va!(body_aero, va_vec)
        solver_off, solver_on = map((false, true)) do is_with_attached_trailed_force
            Solver(wing.n_panels, wing.n_unrefined_sections; use_gamma_prev=false,
                is_with_attached_trailed_force)
        end
        force_off = copy(solve!(solver_off, body_aero).f_body_3D)
        @test all(iszero, solver_off.sol.F_attached_trailed_distribution)
        (; f_body_3D, F_attached_trailed_distribution) = solve!(solver_on, body_aero)
        @test sum(f_body_3D .- force_off; dims=2) ≈
              sum(F_attached_trailed_distribution; dims=2)
        @test (@allocated calc_forces!(solver_on, body_aero)) == 0
    end

    @testset "ForwardDiff matches FiniteDiff with the force on" begin
        body_aero = BodyAerodynamics([wing])
        set_va!(body_aero, va_vec)
        solver = Solver(wing.n_panels, wing.n_unrefined_sections; use_gamma_prev=false,
            type_initial_gamma_distribution=ELLIPTIC, is_with_attached_trailed_force=true)
        jac_fwd, _ = VortexStepMethod.linearize(solver, body_aero, va_vec;
            theta_idxs=nothing, va_vec_idxs=1:3, aero_coeffs=true,
            backend=AutoForwardDiff())
        jac_fd, _ = VortexStepMethod.linearize(solver, body_aero, va_vec;
            theta_idxs=nothing, va_vec_idxs=1:3, aero_coeffs=true,
            backend=AutoFiniteDiff(absstep=1e-5, relstep=1e-5))
        @test maximum(abs.(jac_fwd .- jac_fd)) / maximum(abs, jac_fwd) < 1e-3
    end
end
