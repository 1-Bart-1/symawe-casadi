using VortexStepMethod
using Test

@testset "the projected aspect ratio spans every wing" begin
    wings = map((0.0, 6.0)) do middle
        wing = Wing(10)
        for y in (middle + 3.0, middle - 3.0)
            add_section!(wing, [0.0, y, 0.0], [1.5, y, 0.0], INVISCID)
        end
        refine!(wing)
        wing
    end
    body_aero = BodyAerodynamics(collect(wings))
    set_va!(body_aero, [20.0, 0.0, 2.0])
    solver = Solver(length(body_aero.panels), 2length(body_aero.wings))
    sol = solve!(solver, body_aero)
    @test sol.wing_span ≈ 12.0
    @test sol.aspect_ratio_projected ≈ 12.0^2 / 18.0
end
