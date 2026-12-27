using VortexStepMethod
using VortexStepMethod: calculate_projected_area, calculate_AIC_matrices!
using LinearAlgebra
using Test

if !@isdefined(create_temp_wing_settings)
    include("../test_data_utils.jl")
end

"""
    inviscid_wing(section_y; n_panels=length(section_y) - 1)

A refined flat `INVISCID` wing of unit chord [m] in the plane z = 0, with one section at
each spanwise position in `section_y` [m].
"""
function inviscid_wing(section_y; n_panels=length(section_y) - 1)
    wing = Wing(n_panels)
    for y in section_y
        add_section!(wing, [0.0, y, 0.0], [1.0, y, 0.0], INVISCID)
    end
    refine!(wing)
    return wing
end

@testset "calculate_AIC_matrices! gives the induction a solve leaves" begin
    body_aero = BodyAerodynamics([inviscid_wing([0.0, 1.0, 3.0, 4.0])];
        va_vec=[10.0, 0.0, 1.0])
    solver = Solver(3, 4)
    solve!(solver, body_aero)
    solved = copy(body_aero.AIC)
    calculate_AIC_matrices!(body_aero, solver.aerodynamic_model_type,
        solver.core_radius_fraction, fill(norm(body_aero.va_vec), 3),
        repeat(normalize(body_aero.va_vec)', 3))
    @test norm(solved) > 0
    @test body_aero.AIC ≈ solved rtol = 1e-12
end

@testset "BodyAerodynamics moves its wings to kite_body_origin" begin
    wing = inviscid_wing([0.0, 1.0, 2.0])
    BodyAerodynamics([wing]; kite_body_origin=MVec3(1.0, 2.0, 3.0))
    for (section, y) in zip(wing.unrefined_sections, (0.0, -1.0, -2.0))
        @test section.LE_point ≈ [-1.0, y, -3.0]
        @test section.TE_point ≈ [0.0, y, -3.0]
    end
end

@testset "moment_dist is about a tenth of the chord" begin
    wing = inviscid_wing([2.0, 0.0, -2.0]; n_panels=6)
    body_aero = BodyAerodynamics([wing]; va_vec=[10.0, 0.0, 1.0])
    sol = solve!(Solver(6, 3; correct_aoa=true), body_aero)
    # of the force at a quarter of it
    normal_force = [force[3] for force in eachcol(sol.f_body_3D)]
    chords = [panel.chord for panel in body_aero.panels]
    @test sol.moment_dist ≈ (0.1 - 0.25) .* normal_force .* chords rtol=1e-12
    @test sol.moment_coeff_dist ≈ sol.moment_dist ./
        (sol.q_ref * calculate_projected_area(wing) * body_aero.c_ref) rtol=1e-12
    @test sol.force_coeffs ≈ sol.force ./ (sol.q_ref * calculate_projected_area(wing))
end

@testset "set_va! with VSMSettings applies the yaw rate about body z" begin
    settings_file = create_temp_wing_settings("body_aerodynamics", "test_wing.yaml";
                                              alpha=10.0, beta=5.0, va=15.0,
                                              yaw_rate=30.0)
    try
        settings   = VSMSettings(settings_file)
        wing       = Wing(settings)
        refine!(wing)
        body_aero = BodyAerodynamics([wing])

        set_va!(body_aero, settings)

        α, β, va = deg2rad(10.0), deg2rad(5.0), 15.0
        expected_va_vec = va .* [cos(α)*cos(β), sin(β), sin(α)*cos(β)]
        omega = [0.0, 0.0, deg2rad(30.0)]

        for p in body_aero.panels
            @test p.va_vec ≈ expected_va_vec .- omega × p.control_point atol=1e-10
        end
        @test body_aero.va_vec ≈ expected_va_vec atol=1e-10
        @test body_aero.omega ≈ omega
    finally
        isfile(settings_file) && rm(settings_file; force=true)
    end
end

@testset "set_va! with distributed inflow blocks body_aero.va_vec access" begin
    body_aero = BodyAerodynamics([inviscid_wing([0.0, 1.0, 2.0])])

    va_vec_dist = [
        10.0 0.0 0.0
        9.0 0.0 1.0
    ]
    set_va!(body_aero, va_vec_dist)

    @test body_aero.has_distributed_va
    try
        body_aero.va_vec
        @test false
    catch err
        @test err isa ArgumentError
        @test occursin("distributed inflow", sprint(showerror, err))
    end

    set_va!(body_aero, [11.0, 0.0, 0.0])
    @test !body_aero.has_distributed_va
    @test body_aero.va_vec ≈ [11.0, 0.0, 0.0]
end

@testset "body_aero.va and panel.va are removed" begin
    body_aero = BodyAerodynamics([inviscid_wing([0.0, 1.0, 2.0])])
    set_va!(body_aero, [10.0, 0.0, 0.0])
    @test_throws FieldError body_aero.va
    @test_throws FieldError body_aero.panels[1].va
end

@testset "set_va! with omega on multi-wing body" begin
    body_aero = BodyAerodynamics([inviscid_wing([0.0, 1.0, 2.0]),
                                  inviscid_wing([10.0, 11.0, 12.0])])

    va_vec = [10.0, 0.0, 0.0]
    omega = [0.0, 0.0, 1.0]
    set_va!(body_aero, va_vec, omega)

    for panel in body_aero.panels
        expected_va_vec = va_vec .+ (-omega × panel.control_point)
        @test panel.va_vec ≈ expected_va_vec atol=1e-12
    end
    @test body_aero.omega ≈ omega
    @test !body_aero.has_distributed_va
    @test body_aero.va_vec ≈ va_vec

    new_omega = [0.0, 0.0, 2.0]
    @test body_aero.va_vec ≈ va_vec
    body_aero.omega = new_omega

    for panel in body_aero.panels
        expected_va_vec = va_vec .+ (-new_omega × panel.control_point)
        @test panel.va_vec ≈ expected_va_vec atol=1e-12
    end
    @test body_aero.omega ≈ new_omega
end

"""
    test_rigid_body_inflow(body_aero, va_vec, omega, reference_point)

Test that every panel sees `va_vec` plus the inflow of a body turning at `omega` about
`reference_point`.
"""
function test_rigid_body_inflow(body_aero, va_vec, omega, reference_point)
    for panel in body_aero.panels
        expected_va_vec = va_vec .- omega × (panel.control_point .- reference_point)
        @test panel.va_vec ≈ expected_va_vec atol=1e-12
    end
end

@testset "set_va! rotates the body about reference_point" begin
    body_aero = BodyAerodynamics([inviscid_wing([0.0, 1.0, 2.0]),
                                  inviscid_wing([10.0, 11.0, 12.0])])
    va_vec = [10.0, 0.0, 1.0]
    omega = [0.1, 0.2, 1.0]
    reference_point = [0.25, 6.0, -0.5]

    set_va!(body_aero, va_vec, omega; reference_point)
    @test body_aero.reference_point ≈ reference_point
    test_rigid_body_inflow(body_aero, va_vec, omega, reference_point)

    body_aero.omega = 2 .* omega
    test_rigid_body_inflow(body_aero, va_vec, 2 .* omega, reference_point)

    reinit!(body_aero; va_vec, omega)
    test_rigid_body_inflow(body_aero, va_vec, omega, reference_point)

    body_aero.reference_point = zeros(3)
    test_rigid_body_inflow(body_aero, va_vec, omega, zeros(3))
end

"""
    solve_wings(wings)

The `BodyAerodynamics` built from `wings` in a 10 m/s inflow and its `solve!` solution.
"""
function solve_wings(wings)
    body_aero = BodyAerodynamics(wings; va_vec=[10.0, 0.0, 1.0])
    solver = Solver(sum(wing -> wing.n_panels, wings),
                    sum(wing -> wing.n_unrefined_sections, wings))
    return body_aero, solve!(solver, body_aero)
end

"""
    wing_pair(section_y, n_panels, offset)

Two `inviscid_wing`s of `n_panels` panels, the second shifted by `-offset` [m] in y.
"""
function wing_pair(section_y, n_panels, offset)
    return [inviscid_wing(section_y; n_panels),
            inviscid_wing(section_y .- offset; n_panels)]
end

"""
    linearize_body(body_aero; kwargs...)

`linearize` of `body_aero` at zero twist and deflection over the twist and the deflection of
every unrefined section, then the inflow and the angular rate.
"""
function linearize_body(body_aero; kwargs...)
    n_sections = sum(wing -> wing.n_unrefined_sections, body_aero.wings)
    solver = Solver(sum(wing -> wing.n_panels, body_aero.wings), n_sections;
                    use_gamma_prev=false, rtol=1e-10)
    y0 = [zeros(2n_sections); body_aero.va_vec; zeros(3)]
    return VortexStepMethod.linearize(solver, body_aero, y0;
        theta_idxs=1:n_sections, delta_idxs=n_sections+1:2n_sections,
        va_vec_idxs=2n_sections+1:2n_sections+3, omega_idxs=2n_sections+4:2n_sections+6,
        kwargs...)
end

@testset "solve! on a two-wing body" begin
    n_panels = 6
    section_y = [2.0, 0.0, -2.0]
    span = section_y[1] - section_y[end]
    single_aero, single = solve_wings([inviscid_wing(section_y; n_panels)])
    @test single.solver_status == FEASIBLE

    @testset "wings far apart each act as the isolated wing" begin
        body_aero, sol = solve_wings(wing_pair(section_y, n_panels, 1e4))

        @test length(body_aero.panels) == 2n_panels
        @test body_aero.projected_area ≈ 2single_aero.projected_area
        @test sol.gamma_distribution ≈ repeat(single.gamma_distribution, 2) rtol=1e-6
        @test sol.cl_unrefined_dist ≈ repeat(single.cl_unrefined_dist, 2) rtol=1e-6
    end

    @testset "ELLIPTIC starts each wing on its own ellipse" begin
        control_y = [panel.control_point[2] for panel in single_aero.panels]
        ellipse = sqrt.(1 .- (2control_y ./ span) .^ 2)
        fin = Wing(n_panels; spanwise_direction=[0.0, 0.0, 1.0])
        for z in section_y .+ 5.0
            add_section!(fin, [0.0, 0.0, z], [1.0, 0.0, z], INVISCID)
        end
        refine!(fin)
        body_aero = BodyAerodynamics([wing_pair(section_y, n_panels, span + 1.0); fin])
        gamma = zeros(3n_panels)
        VortexStepMethod.calculate_circulation_distribution_elliptical_wing(gamma,
            body_aero)

        @test gamma ≈ repeat(ellipse, 3)

        lone_wing_gamma = zeros(n_panels)
        VortexStepMethod.calculate_circulation_distribution_elliptical_wing(
            lone_wing_gamma, BodyAerodynamics([inviscid_wing(section_y .+ 5.0; n_panels)]))
        @test lone_wing_gamma ≈ ellipse
    end

    n_wing_sections = length(section_y)
    first_sections = 1:n_wing_sections
    second_sections = n_wing_sections+1:2n_wing_sections
    @testset "unrefined_deform! hands each wing its own run of angles" begin
        body_aero = BodyAerodynamics(wing_pair(section_y, n_panels, span + 1.0))
        isolated = wing_pair(section_y, n_panels, span + 1.0)
        theta = deg2rad.(1.0:2n_wing_sections)
        delta = -2theta
        VortexStepMethod.unrefined_deform!(body_aero, theta, delta)

        for (wing_idx, section_range) in enumerate((first_sections, second_sections))
            wing = isolated[wing_idx]
            VortexStepMethod.unrefined_deform!(wing, theta[section_range],
                delta[section_range])
            @test VortexStepMethod.unrefined_section_range(body_aero, wing_idx) ==
                  section_range
            @test body_aero.wings[wing_idx].theta_dist == wing.theta_dist
            @test body_aero.wings[wing_idx].delta_dist == wing.delta_dist
        end
    end

    @testset "linearize: theta of each wing moves that wing's sections" begin
        body_aero, _ = solve_wings(wing_pair(section_y, n_panels, 1e4))
        jac, _, converged = linearize_body(body_aero)
        own_first = jac[6 .+ first_sections, first_sections]

        @test converged
        @test norm(own_first) > 0
        @test jac[6 .+ second_sections, second_sections] ≈ own_first rtol=1e-9
        @test norm(jac[6 .+ first_sections, second_sections]) < 1e-7norm(own_first)
        @test norm(jac[6 .+ second_sections, first_sections]) < 1e-7norm(own_first)
    end

    @testset "linearize: AutoForwardDiff matches AutoFiniteDiff" begin
        body_aero, _ = solve_wings(wing_pair(section_y, n_panels, span + 1.0))
        jac_fwd, _, fwd_converged = linearize_body(body_aero)
        jac_fd, _, fd_converged = linearize_body(body_aero; backend=nothing,
            fd_absstep=1e-6, fd_relstep=1e-6)

        @test fwd_converged
        @test fd_converged
        @test norm(jac_fwd[:, 1:2n_wing_sections]) > 0
        @test jac_fwd ≈ jac_fd rtol=1e-4
    end
end
