using LinearAlgebra
using Test
using VortexStepMethod
using VortexStepMethod: rotate!, running_panels

if !@isdefined(swept_wing)
    include("../utils.jl")
end

const LEG_INFLOW = [15cosd(8), 1.0, 15sind(8)]
const LEG_RATES = [0.1, 0.2, 0.3]

"""
    solve_wings(wings; va_vec=LEG_INFLOW, omega=LEG_RATES, body...)

The solution of `wings` in one body with all forces on them, converged below the digits
compared here.
"""
function solve_wings(wings; va_vec=LEG_INFLOW, omega=LEG_RATES, body...)
    body_aero = BodyAerodynamics(wings; body...)
    set_va!(body_aero, va_vec, omega)
    solver = Solver(length(body_aero.panels), 5 * length(wings); rtol=1e-11,
        max_iterations=50_000, correct_aoa=true, is_with_attached_trailed_force=true)
    return solve!(solver, body_aero; throw_on_fail=true)
end

"""Move all sections of `wing` by `step` [m]."""
function shift!(wing, step)
    for sections in (wing.unrefined_sections, wing.refined_sections,
            wing.non_deformed_sections), section in sections
        section.LE_point .+= step
        section.TE_point .+= step
    end
    return wing
end

@testset "Trailed legs, and several wings" begin
    @testset "$leg_direction legs reach the trailing edge" for leg_direction in
            (RIB, PERPENDICULAR, STREAMWISE)
        body_aero = BodyAerodynamics([swept_wing(12)]; leg_direction)
        set_va!(body_aero, LEG_INFLOW)
        for (panel, next) in zip(body_aero.panels, body_aero.panels[2:end])
            @test panel.trailing_point_2 ≈ next.trailing_point_1
        end
        is_rib(panel) = panel.trailing_point_2 ≈ panel.TE_point_2
        @test all(is_rib, body_aero.panels) == (leg_direction == RIB)
        # half a wing away from kink and tips
        panel = body_aero.panels[3]
        leg = panel.trailing_point_2 - panel.bound_point_2
        if leg_direction == PERPENDICULAR
            @test abs(dot(normalize(leg), panel.y_airf)) < 1e-3
        elseif leg_direction == STREAMWISE
            # the inflow less its part square to the surface
            in_surface = LEG_INFLOW - dot(LEG_INFLOW, panel.z_airf) * panel.z_airf
            @test normalize(leg) ≈ normalize(in_surface) atol = 0.01
        end
    end

    @testset "streamwise legs turn with the inflow, and back" begin
        body_aero = BodyAerodynamics([swept_wing(12)]; leg_direction=STREAMWISE)
        ends() = [copy(panel.trailing_point_1) for panel in body_aero.panels]
        set_va!(body_aero, LEG_INFLOW)
        first_ends = ends()
        set_va!(body_aero, [15.0, -2.0, 1.0])
        @test !(ends() ≈ first_ends)
        set_va!(body_aero, LEG_INFLOW)
        @test ends() ≈ first_ends
    end

    @testset "a turned wing in a turned inflow carries the turned load" begin
        axis, angle = normalize([0.2, -0.5, 1.0]), 0.7
        turn = I * cos(angle) + (1 - cos(angle)) * axis * axis' +
            sin(angle) * [0 -axis[3] axis[2]; axis[3] 0 -axis[1]; -axis[2] axis[1] 0]
        sol = solve_wings([swept_wing(12)])
        wing = swept_wing(12)
        rotate!(wing, angle; axis)
        turned = solve_wings([wing]; va_vec=turn * LEG_INFLOW, omega=turn * LEG_RATES)
        @test turned.force ≈ turn * sol.force rtol = 1e-9
        @test turned.moment ≈ turn * sol.moment rtol = 1e-9
    end

    @testset "panels run from either tip" begin
        sol = solve_wings([swept_wing(12)])
        flipped = Wing(12; spanwise_direction=[0.0, -1.0, 0.0])
        for section in swept_wing(12).unrefined_sections
            add_section!(flipped, section.LE_point, section.TE_point, section.aero_model,
                section.aero_data)
        end
        refine!(flipped)
        body_aero = BodyAerodynamics([flipped])
        for i in running_panels(body_aero, 1)[1:end-1]
            following = i + step(running_panels(body_aero, 1))
            @test body_aero.panels[i].bound_point_2 ≈
                body_aero.panels[following].bound_point_1
        end
        @test solve_wings([flipped]).force ≈ sol.force rtol = 1e-9
    end

    @testset "wings far apart do not feel each other" begin
        alone = solve_wings([swept_wing(12)]; omega=zeros(3))
        pair = solve_wings([swept_wing(12), shift!(swept_wing(12), [0.0, 1e5, 0.0])];
            omega=zeros(3))
        @test pair.force ≈ 2 .* alone.force rtol = 1e-8
        @test pair.drag_induced_trefftz ≈ 2 * alone.drag_induced_trefftz rtol = 1e-8
        @test pair.f_body_3D ≈ [alone.f_body_3D alone.f_body_3D] rtol = 1e-8
        @test pair.F_attached_trailed_distribution ≈
              repeat(alone.F_attached_trailed_distribution, 1, 2) rtol = 1e-8
    end

    @testset "wings may come in any order" begin
        front(n) = swept_wing(n)
        tail() = shift!(swept_wing(6), [5.0, 0.3, 0.4])
        sol, swapped = solve_wings([front(12), tail()]), solve_wings([tail(), front(12)])
        @test swapped.force ≈ sol.force rtol = 1e-9
        @test swapped.moment ≈ sol.moment rtol = 1e-9
        @test swapped.alpha_dist ≈ sol.alpha_dist[[13:18; 1:12]] rtol = 1e-9
        # the wing behind flies in the downwash of the other
        alone = solve_wings([tail()])
        @test sum(sol.f_body_3D[3, 13:18]) < 0.95 * alone.force[3]
        # no Trefftz plane lies behind a body that turns
        @test isnan(sol.drag_induced_trefftz)
    end

    @testset "the wakes of two wings carry their induced drag" begin
        function plate(x, z)
            wing = Wing(40; spanwise_distribution=LINEAR)
            add_section!(wing, [x, 4.0, z], [x + 1.0, 4.0, z], INVISCID)
            add_section!(wing, [x, -4.0, z], [x + 1.0, -4.0, z], INVISCID)
            refine!(wing)
            return wing
        end
        body_aero = BodyAerodynamics([plate(0.0, 0.0), plate(6.0, 1.0)])
        set_va!(body_aero, [10cosd(5), 0.0, 10sind(5)])
        solver = Solver(80, 4; rtol=1e-11, max_iterations=50_000, correct_aoa=true,
            is_with_attached_trailed_force=true)
        sol = solve!(solver, body_aero; throw_on_fail=true)
        @test sol.drag_induced_trefftz ≈ sol.drag rtol = 1e-3
        alone = BodyAerodynamics([plate(0.0, 0.0)])
        set_va!(alone, [10cosd(5), 0.0, 10sind(5)])
        solver = Solver(40, 2; rtol=1e-11, max_iterations=50_000)
        # the wing behind flies in the downwash of the other, which costs drag
        @test sol.drag_induced_trefftz > 2.2 * solve!(solver, alone).drag_induced_trefftz
    end

    @testset "the drag of the far wake is found when it is read, as the solve left it" begin
        wing = swept_wing(12)
        body_aero = BodyAerodynamics([wing])
        set_va!(body_aero, [15.0, 1.0, 2.0])
        solver = Solver(12, wing.n_unrefined_sections)
        sol = solve!(solver, body_aero)
        @test !sol.wake.is_found
        drag = sol.drag_induced_trefftz
        @test sol.wake.is_found && drag > 0
        set_va!(body_aero, [10.0, 0.0, 3.0])
        @test sol.drag_induced_trefftz == drag
        @test solve!(solver, body_aero).drag_induced_trefftz != drag
        @test (solve!(solver, body_aero); !sol.wake.is_found)
    end

    @testset "$name have derivatives" for (body, name) in
            (((; leg_direction=STREAMWISE), "streamwise legs"),
            ((; bridle_lines=[([0.5, 1.0, -0.2], [0.3, 0.1, -4.0], 0.004)]), "bridle lines"))
        body_aero = BodyAerodynamics([swept_wing(6)]; body...)
        set_va!(body_aero, LEG_INFLOW)
        solver = Solver(6, 5; rtol=1e-12, max_iterations=50_000)
        at(inflow) = VortexStepMethod.linearize(solver, body_aero, inflow; va_vec_idxs=1:3,
            theta_idxs=nothing, omega_idxs=nothing)
        jacobian, _, converged = at(copy(LEG_INFLOW))
        step = 1e-5
        central = reduce(hcat, [(at(LEG_INFLOW .+ step .* (1:3 .== i))[2] .-
                                 at(LEG_INFLOW .- step .* (1:3 .== i))[2]) ./ 2step
            for i in 1:3])
        @test converged
        @test jacobian ≈ central rtol = 1e-7
    end
end
