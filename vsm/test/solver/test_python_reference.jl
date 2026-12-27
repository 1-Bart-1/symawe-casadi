using LinearAlgebra
using StaticArrays
using Test
using VortexStepMethod
using VortexStepMethod.AirfoilAero: lei_poly_coeffs
using YAML

if !@isdefined(swept_wing)
    include("../utils.jl")
end

# Written by vsm/reference/solver_reference.py from the Python package's version 2.3.0
const PYTHON_REFERENCE = YAML.load_file(joinpath(@__DIR__, "python_reference.yaml"))
const REFERENCE_INFLOW = [15cosd(8), 1.0, 15sind(8)]
const REFERENCE_RATES = [0.1, 0.2, 0.3]
const REFERENCE_POINT = [0.3, 0.0, -0.1]

"""
    solve_like_python(wing, va_vec, omega=zeros(3); body=(;), kwargs...)

Solve `wing` to a residual that hides none of the digits compared, with the forces Python
adds by default.
"""
function solve_like_python(wing, va_vec, omega=zeros(3); body=(;), correct_aoa=true,
        is_with_attached_trailed_force=true, kwargs...)
    body_aero = BodyAerodynamics([wing]; body...)
    set_va!(body_aero, va_vec, omega; reference_point=REFERENCE_POINT)
    solver = Solver(wing.n_panels, wing.n_unrefined_sections; rtol=1e-11,
        max_iterations=50_000, reference_point=REFERENCE_POINT, correct_aoa,
        is_with_attached_trailed_force, kwargs...)
    return solve!(solver, body_aero; throw_on_fail=true)
end

"""
    test_against_python(sol::VSMSolution, name; rtol=1e-9)

Compare the forces, the circulation and the angles in `sol` with Python's case `name`.
"""
function test_against_python(sol::VSMSolution, name; rtol=1e-9)
    expected = PYTHON_REFERENCE[name]
    table(key) = reduce(hcat, expected[key])
    @test sol.force ≈ expected["force"] rtol = rtol
    @test sol.moment ≈ expected["moment"] rtol = rtol
    @test sol.gamma_distribution ≈ expected["gamma_distribution"] rtol = rtol
    @test sol.alpha_dist ≈ expected["alpha_at_ac"] rtol = rtol
    @test sol.f_body_3D ≈ table("F_distribution") rtol = rtol
    if isempty(expected["F_attached_trailed_distribution"])
        @test all(iszero, sol.F_attached_trailed_distribution)
    else
        @test sol.F_attached_trailed_distribution ≈
              table("F_attached_trailed_distribution") rtol = rtol
    end
    return nothing
end

@testset "The solver gives the Python package's answers" begin
    turning = (REFERENCE_INFLOW, REFERENCE_RATES)
    wing = swept_wing(12)
    for (name, leg_direction) in (("rib legs", RIB), ("perpendicular legs", PERPENDICULAR),
            ("streamwise legs", STREAMWISE))
        @testset "$name" begin
            test_against_python(solve_like_python(wing, turning...; body=(; leg_direction)),
                name)
        end
    end

    @testset "straight flight" begin
        sol = solve_like_python(wing, REFERENCE_INFLOW)
        test_against_python(sol, "straight flight")
        @test sol.drag_induced_trefftz ≈
              PYTHON_REFERENCE["straight flight"]["drag_induced_trefftz"] rtol = 1e-9
    end

    @testset "lifting line" begin
        test_against_python(solve_like_python(wing, turning...; aerodynamic_model_type=LLT),
            "lifting line")
    end

    @testset "another control point" begin
        body = (; control_point_location=0.8)
        test_against_python(solve_like_python(wing, turning...; body),
            "another control point")
    end

    @testset "friction along the span" begin
        test_against_python(solve_like_python(wing, turning...;
            is_with_viscous_drag_correction=true), "friction along the span")
    end

    @testset "forces turned at the control points" begin
        test_against_python(solve_like_python(wing, turning...; correct_aoa=false),
            "forces turned at the control points")
    end

    plain = (; correct_aoa=false, is_with_attached_trailed_force=false)
    @testset "plain forces" begin
        test_against_python(solve_like_python(wing, turning...; plain...), "plain forces")
    end

    @testset "bridle lines" begin
        bridle_lines = [([0.5, 1.0, -0.2], [0.3, 0.1, -4.0], 0.004),
            ([0.5, -1.0, -0.2], [0.3, -0.1, -4.0], 0.006)]
        sol = solve_like_python(wing, turning...; body=(; bridle_lines))
        test_against_python(sol, "bridle lines")
        expected = reduce(hcat, PYTHON_REFERENCE["bridle lines"]["bridle_line_forces"])
        @test sol.bridle_line_forces ≈ expected rtol = 1e-9
    end

    @testset "stalled plate" begin
        plate = Wing(4)
        for y in (2.0, -2.0)
            add_section!(plate, [0.0, y, 0.0], [1.0, y, 0.0], POLY,
                lei_poly_coeffs(0.1, 0.0))
        end
        refine!(plate)
        inflow = 10.0 .* [cosd(21), 0.0, sind(21)]
        # the two tabulate the polynomials at angles of their own
        test_against_python(solve_like_python(plate, inflow), "stalled plate"; rtol=3e-5)
        test_against_python(solve_like_python(plate, inflow; plain...),
            "stalled plate, plain forces"; rtol=3e-5)
    end
end
