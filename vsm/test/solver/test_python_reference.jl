using LinearAlgebra
using Test
using VortexStepMethod
using VortexStepMethod.AirfoilAero: lei_poly_coeffs

if !@isdefined(swept_wing)
    include("../utils.jl")
end

"""
    read_reference(path)

The numbers by case and quantity of a file whose lines hold these three.
"""
function read_reference(path)
    reference = Dict{String, Dict{String, Vector{Float64}}}()
    for line in eachline(path)
        name, quantity, values... = split(line, ',')
        get!(Dict{String, Vector{Float64}}, reference, name)[quantity] = parse.(Float64, values)
    end
    return reference
end

# Written by vsm/reference/solver_reference.py from the Python package's version 2.3.0
const PYTHON_REFERENCE = read_reference(
    joinpath(@__DIR__, "..", "..", "tests", "data", "solver_reference.csv"))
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
    @test sol.force ≈ expected["force"] rtol = rtol
    @test sol.moment ≈ expected["moment"] rtol = rtol
    @test sol.gamma_distribution ≈ expected["gamma_distribution"] rtol = rtol
    @test sol.alpha_dist ≈ expected["alpha_at_ac"] rtol = rtol
    @test vec(sol.f_body_3D) ≈ expected["F_distribution"] rtol = rtol
    @test vec(sol.F_attached_trailed_distribution) ≈
          expected["F_attached_trailed_distribution"] rtol = rtol
    return nothing
end

@testset "The solver gives the Python package's answers" begin
    wing = swept_wing(12)
    @testset "straight flight" begin
        sol = solve_like_python(wing, REFERENCE_INFLOW)
        test_against_python(sol, "straight flight")
        @test sol.drag_induced_trefftz ≈
              only(PYTHON_REFERENCE["straight flight"]["drag_induced_trefftz"]) rtol = 1e-9
    end

    @testset "lifting line" begin
        test_against_python(solve_like_python(wing, REFERENCE_INFLOW, REFERENCE_RATES;
            aerodynamic_model_type=LLT), "lifting line")
    end

    @testset "streamwise legs" begin
        test_against_python(solve_like_python(wing, REFERENCE_INFLOW, REFERENCE_RATES;
            body=(; leg_direction=STREAMWISE)), "streamwise legs")
    end

    @testset "bridle lines" begin
        bridle_lines = [([0.5, 1.0, -0.2], [0.3, 0.1, -4.0], 0.004),
            ([0.5, -1.0, -0.2], [0.3, -0.1, -4.0], 0.006)]
        sol = solve_like_python(wing, REFERENCE_INFLOW, REFERENCE_RATES;
            body=(; bridle_lines))
        test_against_python(sol, "bridle lines")
        @test vec(sol.bridle_line_forces) ≈
              PYTHON_REFERENCE["bridle lines"]["bridle_line_forces"] rtol = 1e-9
    end

    @testset "stalled plate" begin
        plate = Wing(4)
        for y in (2.0, -2.0)
            add_section!(plate, [0.0, y, 0.0], [1.0, y, 0.0], POLY,
                lei_poly_coeffs(0.1, 0.0))
        end
        refine!(plate)
        # the two tabulate the polynomials at angles of their own
        test_against_python(solve_like_python(plate, 10.0 .* [cosd(21), 0.0, sind(21)]),
            "stalled plate"; rtol=3e-5)
    end
end
