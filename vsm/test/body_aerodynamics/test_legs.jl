using LinearAlgebra
using Test
using VortexStepMethod
using VortexStepMethod: rotate!, running_panels

if !@isdefined(swept_wing)
    include("../utils.jl")
end

const LEG_INFLOW = [15cosd(8), 1.0, 15sind(8)]

"""
    force_on(wing)

The force on `wing` turning in the wind, its circulation converged below the digits compared.
"""
function force_on(wing)
    body_aero = BodyAerodynamics([wing])
    set_va!(body_aero, LEG_INFLOW, [0.1, 0.2, 0.3])
    solver = Solver(length(body_aero.panels), 5; rtol=1e-11, max_iterations=50_000,
        correct_aoa=true, is_with_attached_trailed_force=true)
    return solve!(solver, body_aero; throw_on_fail=true).force
end

@testset "Trailed legs, and several wings" begin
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

    @testset "rotate! turns every section of a wing" begin
        axis, angle = normalize([0.2, -0.5, 1.0]), 0.7
        turn = I * cos(angle) + (1 - cos(angle)) * axis * axis' +
            sin(angle) * [0 -axis[3] axis[2]; axis[3] 0 -axis[1]; -axis[2] axis[1] 0]
        wing, turned = swept_wing(12), swept_wing(12)
        rotate!(turned, angle; axis)
        for (section, moved) in zip(wing.refined_sections, turned.refined_sections)
            @test moved.LE_point ≈ turn * section.LE_point rtol = 1e-12
            @test moved.TE_point ≈ turn * section.TE_point rtol = 1e-12
        end
        @test turned.spanwise_direction ≈ turn * wing.spanwise_direction rtol = 1e-12
    end

    @testset "panels run from either tip" begin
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
        @test force_on(flipped) ≈ force_on(swept_wing(12)) rtol = 1e-9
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
