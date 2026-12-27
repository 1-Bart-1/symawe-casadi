using VortexStepMethod
using VortexStepMethod: circulation_settings
using VortexStepMethod.AirfoilAero: lei_poly_coeffs
using ForwardDiff
using LinearAlgebra
using Test
if !@isdefined(test_data_path)
    include("../test_data_utils.jl")
end

@testset "Solver Constructor Tests" begin
    @testset "Solver Constructor with VSMSettings" begin
        # Use module-specific test data files
        settings_file = create_temp_wing_settings("solver", "solver_test_wing.yaml";
            alpha=5.0, beta=0.0, va=10.0)

        try
            # Test Solver constructor with VSMSettings
            settings = VSMSettings(settings_file)
            wing = Wing(settings)
            refine!(wing)
            body_aero = BodyAerodynamics([wing])
            solver = Solver(settings)

            # Verify solver properties match settings
            @test solver.aerodynamic_model_type == VSM
            @test solver.density == 1.225
            @test Solver(settings; density=1.0).density == 1.0

            # Test that the solver can solve
            va_vec = [10.0, 0.0, 0.0]
            set_va!(body_aero, va_vec)
            sol = solve!(solver, body_aero)
            @test sol isa VSMSolution

            @testset "body_aero constructors warn and match Solver(settings)" begin
                with_settings = r"`Solver\(body_aero, settings\)` is deprecated"
                solver_from_body = @test_logs((:warn, with_settings),
                    Solver(body_aero, settings))
                @test solver_from_body isa typeof(solver)
                @test solver_from_body.density == solver.density
                @test solve!(solver_from_body, body_aero).force ≈ sol.force

                with_kwargs = r"`Solver\(body_aero; kwargs...\)` is deprecated"
                solver_from_body = @test_logs((:warn, with_kwargs),
                    Solver(body_aero; density=1.0))
                @test solver_from_body isa typeof(solver)
                @test solver_from_body.density == 1.0
            end

            @testset "Solver from panel and section counts" begin
                n_sections = wing.n_unrefined_sections
                solver_from_counts = Solver(wing.n_panels, n_sections)
                @test solver_from_counts isa typeof(solver)
                @test solve!(solver_from_counts, body_aero).force ≈ sol.force
            end

            @testset "solve! refuses a body_aero sized for another solver" begin
                n_sections = wing.n_unrefined_sections
                for other in (Solver(wing.n_panels + 1, n_sections),
                              Solver(wing.n_panels, n_sections + 1))
                    @test_throws DimensionMismatch solve!(other, body_aero)
                    @test_throws "Solver built for" solve!(other, body_aero)
                end
            end
        finally
            # Cleanup
            rm(settings_file; force=true)
        end
    end
end

@testset "NONLIN solve! re-runs across calls" begin
    settings_file = create_temp_wing_settings(
        "solver", "solver_test_wing.yaml";
        alpha=5.0, beta=0.0, va=10.0,
    )
    try
        settings = VSMSettings(settings_file)
        wing = Wing(settings)
        refine!(wing)

        body_aero = BodyAerodynamics([wing])
        solver = Solver(
            wing.n_panels, wing.n_unrefined_sections;
            solver_type=NONLIN,
            aerodynamic_model_type=VSM,
            type_initial_gamma_distribution=ELLIPTIC,
        )

        set_va!(body_aero, [10.0, 0.0, 0.0])
        solve!(solver, body_aero)
        gamma_low = copy(solver.sol.gamma_distribution)

        set_va!(body_aero, [10.0, 0.0, 5.0])
        solve!(solver, body_aero)
        gamma_high = copy(solver.sol.gamma_distribution)

        @test !isapprox(gamma_low, gamma_high; atol=1e-6, rtol=1e-4)
        @test norm(gamma_high .- gamma_low) >
              1e-3 * max(norm(gamma_low), norm(gamma_high))
    finally
        rm(settings_file; force=true)
    end
end

calc_forces_allocs(solver, body_aero) =
    (calc_forces!(solver, body_aero); @allocated calc_forces!(solver, body_aero))

@testset "calc_forces! is zero-alloc" begin
    settings_file = create_temp_wing_settings(
        "solver", "solver_test_wing.yaml";
        alpha=5.0, beta=0.0, va=10.0,
    )
    try
        settings = VSMSettings(settings_file)
        wing = Wing(settings)
        refine!(wing)
        body_aero = BodyAerodynamics([wing])
        solver = Solver(settings)
        set_va!(body_aero, [10.0, 0.0, 0.0])
        solve!(solver, body_aero)

        @test calc_forces_allocs(solver, body_aero) == 0
    finally
        rm(settings_file; force=true)
    end
end

"""
    inviscid_plate_aero()

`BodyAerodynamics` of a flat inviscid rectangle of 8 m by 1 m with its leading edge on `x = 0`,
in a 5° inflow of 12 m/s.
"""
function inviscid_plate_aero()
    wing = Wing(10)
    add_section!(wing, [0.0, 4.0, 0.0], [1.0, 4.0, 0.0], INVISCID)
    add_section!(wing, [0.0, -4.0, 0.0], [1.0, -4.0, 0.0], INVISCID)
    refine!(wing)
    body_aero = BodyAerodynamics([wing])
    set_va!(body_aero, 12.0 .* [cosd(5), 0.0, sind(5)])
    return body_aero
end

@testset "solve! fills the reference inflow and the centers of pressure" begin
    body_aero = inviscid_plate_aero()
    solver = Solver(length(body_aero.panels), 2)
    sol = solve!(solver, body_aero)
    @test sol.va_ref_vec ≈ 12.0 .* [cosd(5), 0.0, sind(5)]
    @test sol.q_ref ≈ 0.5 * solver.density * 12.0^2
    @test sol.rey ≈ solver.density * 12.0 * body_aero.c_ref / solver.mu
    @test sol.alpha_uncorrected == solver.lr.alpha_dist
    # a flat plate carries no section moment, so each load acts at its quarter chord
    @test sol.center_of_pressure ≈ [0.25, 0.0, 0.0] atol = 1e-6
    for (location, panel) in zip(sol.panel_cp_locations, body_aero.panels)
        @test location ≈ panel.aero_center
    end

    # calc_only_f_and_gamma keeps the analysis fields at their last value
    cl, cl_distribution, lift = sol.cl, copy(sol.cl_distribution), sol.lift
    solver.is_only_f_and_gamma_output = true
    set_va!(body_aero, 12.0 .* [cosd(10), 0.0, sind(10)])
    skipped = solve!(solver, body_aero)
    @test skipped.force[3] > 1.5 * lift
    @test skipped.cl == cl
    @test skipped.lift == lift
    @test skipped.cl_distribution == cl_distribution
end

@testset "a solver that skips the analysis fields gives the same polar" begin
    polar(; kwargs...) = VortexStepMethod.generate_polar_data(Solver(10, 2; kwargs...),
        inviscid_plate_aero(), [0.0, 5.0]).polar_data
    @test polar(is_only_f_and_gamma_output=true) == polar()
end

"""
    flat_plate_wing(; n_panels=20, span=20.0, chord=1.0)

A rectangular wing with a Breukels flat-plate (zero-camber) LEI polar that genuinely
stalls: the local lift slope is positive in attached flow and turns negative past
stall, which is what the artificial-viscosity path keys on. The planar rectangular
planform keeps the stall behaviour predictable across the span, unlike a drooped kite.
"""
function flat_plate_wing(; n_panels=20, span=20.0, chord=1.0)
    wing = Wing(n_panels; spanwise_distribution=LINEAR)
    coeffs = lei_poly_coeffs(0.1, 0.0)
    add_section!(wing, [0.0,  span/2, 0.0], [chord,  span/2, 0.0],
                 LEI_AIRFOIL_BREUKELS, coeffs)
    add_section!(wing, [0.0, -span/2, 0.0], [chord, -span/2, 0.0],
                 LEI_AIRFOIL_BREUKELS, coeffs)
    refine!(wing)
    return wing
end
poststall_wing = flat_plate_wing()

solve_allocs(solver, body_aero) =
    (solve!(solver, body_aero); @allocated solve!(solver, body_aero))

@testset "solve! is allocation-free, artificial viscosity: $is_with_artificial_viscosity" for
        is_with_artificial_viscosity in (false, true)
    body_aero = BodyAerodynamics([poststall_wing])
    solver = Solver(poststall_wing.n_panels, poststall_wing.n_unrefined_sections;
        is_with_artificial_viscosity)
    set_va!(body_aero, [10.0, 0.0, 0.0])
    @test solve_allocs(solver, body_aero) == 0
end

@testset "artificial viscosity is off by default and changes a stalled solve" begin
    settings = SolverSettings()
    @test !settings.is_with_artificial_viscosity
    @test Solver(3, 2).is_with_artificial_viscosity == settings.is_with_artificial_viscosity
    @test Solver(3, 2).artificial_viscosity_factor == settings.artificial_viscosity_factor

    body_aero = BodyAerodynamics([poststall_wing])
    set_va!(body_aero, [10.0 * cosd(18), 0.0, 10.0 * sind(18)])
    n_panels, n_sections = poststall_wing.n_panels, poststall_wing.n_unrefined_sections
    plain, smoothed = map((false, true)) do is_with_artificial_viscosity
        solver = Solver(n_panels, n_sections; is_with_artificial_viscosity)
        copy(solve!(solver, body_aero).gamma_distribution)
    end
    @test !(plain ≈ smoothed)
end

@testset "solve! starts from the circulation it is handed" begin
    body_aero = BodyAerodynamics([poststall_wing])
    set_va!(body_aero, [10.0 * cosd(18), 0.0, 10.0 * sind(18)])
    n_panels, n_sections = poststall_wing.n_panels, poststall_wing.n_unrefined_sections
    cold = Solver(n_panels, n_sections; is_with_artificial_viscosity=false,
        use_gamma_prev=false)

    # Past stall the plain loop has two answers: a sawtooth from zero, a smooth one
    # from a uniform start.
    sawtooth = copy(solve!(cold, body_aero, zeros(n_panels)).gamma_distribution)
    uniform = fill(maximum(sawtooth), n_panels)
    smooth = copy(solve!(cold, body_aero, uniform).gamma_distribution)
    @test maximum(abs, smooth .- sawtooth) > 1

    # Handed nothing, use_gamma_prev decides between the last answer and a cold start.
    @test isapprox(solve!(cold, body_aero).gamma_distribution, sawtooth; rtol=1e-4)
    warm = Solver(n_panels, n_sections; is_with_artificial_viscosity=false)
    solve!(warm, body_aero, smooth)
    @test isapprox(solve!(warm, body_aero).gamma_distribution, smooth; rtol=1e-4)
end

@testset "solve! reports a solve that missed the tolerances" begin
    body_aero = BodyAerodynamics([poststall_wing])
    solver = Solver(poststall_wing.n_panels, poststall_wing.n_unrefined_sections;
        solver_type=LOOP, aerodynamic_model_type=VSM, max_iterations=1)
    set_va!(body_aero, [10.0, 0.0, 0.0])

    sol = solve!(solver, body_aero)
    @test !solver.lr.converged
    @test sol.solver_status == FAILURE

    @test_throws SolveFailure solve!(solver, body_aero; throw_on_fail=true)
    @test_throws "did not converge in 1 iterations" solve!(solver, body_aero;
        throw_on_fail=true)

    converged = Solver(poststall_wing.n_panels, poststall_wing.n_unrefined_sections;
        solver_type=LOOP, aerodynamic_model_type=VSM)
    @test solve!(converged, body_aero; throw_on_fail=true) isa VSMSolution
end

@testset "a circulation that turns the inflow around is infeasible" begin
    alphas = deg2rad.([-180.0, 0.0, 180.0])
    wing = Wing(4)
    for y in (2.0, -2.0)
        add_section!(wing, [0.0, y, 0.0], [1.0, y, 0.0], POLAR_VECTORS,
            (alphas, fill(12.0, 3), zeros(3), zeros(3)))
    end
    refine!(wing)
    body_aero = BodyAerodynamics([wing])
    set_va!(body_aero, [10.0, 0.0, 0.0])
    solver = Solver(4, 2; solver_type=ANDERSON)
    @test solve!(solver, body_aero).solver_status == INFEASIBLE
    @test !solver.lr.converged
    @test !solver.sol.gamma_converged
    @test_throws "induced speed exceeds" solve!(solver, body_aero; throw_on_fail=true)
end

@testset "the solver's options are the library's settings" begin
    loops = map((LOOP, ANDERSON, NONLIN)) do solver_type
        circulation_settings(Solver(3, 2; solver_type)).loop
    end
    @test loops == (0, 1, 2)
    settings = circulation_settings(Solver(3, 2; relaxation_factor=nothing, rtol=1e-9,
        aerodynamic_model_type=LLT, stagnation_patience=50, max_iterations=7,
        newton_max_iterations=8))
    @test settings.relaxation == 0
    @test settings.tolerance == 1e-9
    @test settings.at_aero_centre == 1
    @test settings.patience == 50
    @test (settings.max_iterations, settings.newton_iterations) == (7, 8)
    @test circulation_settings(Solver(3, 2)).relaxation == 0.03
end

@testset "a failed solve does not seed the next one" begin
    wing = flat_plate_wing()
    body_aero = BodyAerodynamics([wing])
    new_solver(; kwargs...) = Solver(wing.n_panels, wing.n_unrefined_sections; kwargs...)
    set_va!(body_aero, [10cosd(8), 0.0, 10sind(8)])
    unseeded = copy(solve!(new_solver(), body_aero).gamma_distribution)

    solver = new_solver()
    set_va!(body_aero, [10cosd(40), 0.0, 10sind(40)])
    solver.max_iterations = 1
    @test solve!(solver, body_aero).solver_status == FAILURE
    solver.max_iterations = 1500
    set_va!(body_aero, [10cosd(8), 0.0, 10sind(8)])
    @test solve!(solver, body_aero).gamma_distribution == unseeded
    seeded = solver.lr.iterations
    solve!(solver, body_aero)
    @test solver.lr.iterations < seeded
end

@testset "finite_full sees a Dual's partials, not just its value" begin
    @test VortexStepMethod.finite_full(1.0)
    @test !VortexStepMethod.finite_full(NaN)
    @test VortexStepMethod.finite_full(ForwardDiff.Dual(1.0, 2.0))
    @test !VortexStepMethod.finite_full(ForwardDiff.Dual(1.0, Inf))
end

@testset "alpha_geometric_dist is the crossflow angle of the wind alone" begin
    wing = Wing(8; spanwise_distribution=LINEAR)
    add_section!(wing, [1.5, 4.0, 0.3], [2.2, 4.0, 0.1], INVISCID)
    add_section!(wing, [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], INVISCID)
    add_section!(wing, [1.5, -4.0, 0.3], [2.2, -4.0, 0.1], INVISCID)
    refine!(wing)
    body_aero = BodyAerodynamics([wing])
    va = [15.0, 1.0, 1.5]
    set_va!(body_aero, va)
    sol = solve!(Solver(length(body_aero.panels), 3), body_aero)
    for (panel, alpha) in zip(body_aero.panels, sol.alpha_geometric_dist)
        @test alpha ≈ crossflow_alpha(va, panel.x_airf, panel.y_airf, panel.z_airf) atol = 1e-10
    end
end
