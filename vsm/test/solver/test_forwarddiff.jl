using VortexStepMethod
using DifferentiationInterface
using ForwardDiff
using LinearAlgebra
using Test

relative_error(jac, reference) = maximum(abs.(jac .- reference)) / maximum(abs, reference)

@testset "ForwardDiff linearize" begin
    n_panels = 10
    span = 20.0
    chord = 1.0
    wing = Wing(n_panels, spanwise_distribution=LINEAR)
    add_section!(wing,
        [0.0, span/2, 0.0], [chord, span/2, 0.0], INVISCID)
    add_section!(wing,
        [0.0, -span/2, 0.0], [chord, -span/2, 0.0], INVISCID)
    refine!(wing)
    body_aero = BodyAerodynamics([wing])

    va_vec = [15.0, 1.0, 2.0]
    omega = [0.0, 0.0, 0.0]
    y0 = [va_vec; omega]

    turns = ((omega, zeros(3)), ([0.0, 0.0, 0.2], [0.5, 4.0, 0.0]))
    @testset "ForwardDiff matches FiniteDiff about $reference_point (INVISCID$with)" for
            (omega_op, reference_point) in turns,
            (with, corrects) in (("", false), (", forces corrected", true))
        pivot_body = BodyAerodynamics([wing])
        set_va!(pivot_body, va_vec, omega_op; reference_point)
        y_op = [va_vec; omega_op]
        solver = Solver(wing.n_panels, wing.n_unrefined_sections;
            use_gamma_prev=false, correct_aoa=corrects,
            is_with_attached_trailed_force=corrects,
            type_initial_gamma_distribution=ELLIPTIC)

        jac_fwd, _, fwd_converged = VortexStepMethod.linearize(
            solver, pivot_body, y_op;
            theta_idxs=nothing, va_vec_idxs=1:3, omega_idxs=4:6,
            aero_coeffs=true, backend=AutoForwardDiff())
        @test fwd_converged

        jac_fd, _, fd_converged = VortexStepMethod.linearize(
            solver, pivot_body, y_op;
            theta_idxs=nothing, va_vec_idxs=1:3, omega_idxs=4:6,
            aero_coeffs=true,
            backend=AutoFiniteDiff(absstep=1e-5, relstep=1e-5))
        @test fd_converged

        @test relative_error(jac_fd, jac_fwd) < 1e-3
    end

    @testset "$solver_type gives the derivatives of LOOP" for solver_type in
            (NONLIN, ANDERSON)
        derivatives(; kwargs...) = first(VortexStepMethod.linearize(
            Solver(wing.n_panels, wing.n_unrefined_sections; rtol=1e-10, atol=1e-12,
                max_iterations=20_000, kwargs...), body_aero, y0;
            theta_idxs=nothing, va_vec_idxs=1:3, omega_idxs=4:6, aero_coeffs=true))
        @test relative_error(derivatives(; solver_type), derivatives()) < 1e-6
    end

    @testset "derivatives by $property match central differences" for (property, value) in
            ((:density, 1.225), (:mu, 1.81e-5))
        line = ([0.2, 0.0, 0.0], [0.0, 0.0, -5.0], 0.01)
        body = BodyAerodynamics([wing]; bridle_lines=[line])
        set_va!(body, [15.0, 3.0, 2.0])
        flown = Solver(wing.n_panels, wing.n_unrefined_sections; rtol=1e-12,
            use_gamma_prev=false, is_with_viscous_drag_correction=true, correct_aoa=true,
            is_with_attached_trailed_force=true)
        function loads(value, solver, body)
            setproperty!(solver, property, value)
            sol = solve!(solver, body)
            return [sol.force; sol.moment]
        end
        one = ForwardDiff.Dual{:probe}(1.0, 1.0)
        body_dual, solver_dual = VortexStepMethod.make_dual_shadow(flown, body, typeof(one))
        derivative = ForwardDiff.partials.(loads(value * one, solver_dual, body_dual), 1)
        step = 1e-3
        difference = (loads(value * (1 + step), flown, body) .-
            loads(value * (1 - step), flown, body)) ./ 2step
        @test norm(difference) > 1e-4
        @test derivative ≈ difference rtol = 1e-5
    end

    stalling = Wing(n_panels, spanwise_distribution=LINEAR)
    alphas = deg2rad.(-20.0:2:30)
    lift = [abs(alpha) < 0.25 ? 6alpha : sign(alpha) * (1.8 - 1.2abs(alpha)) for alpha in alphas]
    for y in (5.0, 0.0, -5.0)
        leading_edge = [0.3abs(y), y, -0.02y^2]
        add_section!(stalling, leading_edge, leading_edge .+ [1.5 - 0.1abs(y), 0.0, 0.02abs(y)],
            POLAR_VECTORS, (alphas, lift, 0.01 .+ 0.1 .* alphas .^ 2, -0.05 .+ 0.02 .* alphas))
    end
    refine!(stalling)

    """The z force of the stalled wing with the solver's `field` at `value`, or in `va`."""
    function stalled_lift(field, value; va=[10.0, 0.0, 5.5])
        body = BodyAerodynamics([stalling])
        solver = Solver(stalling.n_panels, stalling.n_unrefined_sections; rtol=1e-12,
            max_iterations=40_000, use_gamma_prev=false, is_with_artificial_viscosity=true,
            correct_aoa=true, is_with_attached_trailed_force=true)
        number = promote_type(typeof(value), eltype(va))
        if number != Float64
            body, solver = VortexStepMethod.make_dual_shadow(solver, body, number)
        end
        set_va!(body, va)
        setproperty!(solver, field, value)
        return solve!(solver, body; throw_on_fail=true).force[3]
    end
    central(f, x, step) = (f(x + step) - f(x - step)) / 2step

    @testset "first and second derivatives by $field match central differences" for
            (field, value) in ((:core_radius_fraction, 0.05),
                (:artificial_viscosity_factor, 0.035), (:density, 1.225))
        slope(x) = ForwardDiff.derivative(y -> stalled_lift(field, y), x)
        step = 1e-4 * value
        @test abs(slope(value)) * value > 1e-3
        @test slope(value) ≈ central(x -> stalled_lift(field, x), value, step) rtol = 1e-6
        curvature = ForwardDiff.derivative(slope, value)
        field == :density || @test abs(curvature) * value^2 > 1e-3
        @test curvature ≈ central(slope, value, step) rtol = 1e-5 atol = 1e-8
    end

    @testset "second derivatives by the inflow match central differences" begin
        va = [10.0, 0.5, 5.5]
        slope(x) = ForwardDiff.gradient(y -> stalled_lift(:density, 1.225; va=y), x)
        hessian = ForwardDiff.hessian(y -> stalled_lift(:density, 1.225; va=y), va)
        step = 1e-4
        differences = reduce(hcat,
            [central(x -> slope(va .+ x .* (1:3 .== i)), 0.0, step) for i in 1:3])
        @test minimum(abs, hessian) > 1e-3
        @test hessian ≈ hessian'
        @test hessian ≈ differences rtol = 1e-6
    end

    @testset "AutoForwardDiff matches AutoFiniteDiff (LOOP, POLAR_MATRICES)" begin
        # At this operating point the LOOP solve converges the mid-span
        # panels' local alpha to ~6.5-9.1deg and the tip panels' to
        # ~14.9-15.0deg. The default 5deg-spaced alpha_range=-5:5:15 puts the
        # tip cluster within ulp-scale distance of the 15deg knot on some
        # platforms (Windows, Julia 1.12), so AutoForwardDiff and the FD
        # reference land on opposite sides of that non-differentiable kink
        # and disagree by several percent (#360). Offset the grid so no knot
        # is near either cluster (margin >0.8deg here vs <0.04deg before).
        ram_wing = ram_air_matrix_wing(; n_panels=8, n_sections=4,
            alpha_range=deg2rad.(-2:5:23),
            delta_range=deg2rad.(-3:3:3),
        )
        ram_body = BodyAerodynamics([ram_wing])
        ram_solver = Solver(ram_wing.n_panels, ram_wing.n_unrefined_sections;
            aerodynamic_model_type=VSM,
            rtol=1e-11,
            solver_type=LOOP,
            use_gamma_prev=false,
        )

        va = 15.0
        aoa_rad = deg2rad(7.5)
        y_op = [zeros(4);
                [cos(aoa_rad), 0.0, sin(aoa_rad)] * va;
                zeros(3)]

        jac_fwd, _, conv_fwd = VortexStepMethod.linearize(
            ram_solver, ram_body, y_op;
            theta_idxs=1:4, va_vec_idxs=5:7, omega_idxs=8:10,
            aero_coeffs=true, backend=AutoForwardDiff())
        @test conv_fwd

        jac_fd, _, conv_fd = VortexStepMethod.linearize(
            ram_solver, ram_body, y_op;
            theta_idxs=1:4, va_vec_idxs=5:7, omega_idxs=8:10,
            aero_coeffs=true, backend=nothing)
        @test conv_fd

        @test relative_error(jac_fd, jac_fwd) < 1e-4
    end
end
