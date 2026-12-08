# Aerodynamic coefficients of the V3 wing from VortexStepMethod.jl.
# Usage: julia --project=<env with VortexStepMethod> run_julia.jl <code> <output csv>
using VortexStepMethod
using YAML

"""
    apparent_wind(speed, alpha, beta)

Inflow velocity [m/s] at `speed` [m/s], angle of attack `alpha` and sideslip `beta` [deg].
"""
function apparent_wind(speed, alpha, beta)
    speed .* [cosd(alpha) * cosd(beta), sind(beta), sind(alpha) * cosd(beta)]
end

"""
    solvers(wing, case)

The solver at its defaults and at the hand-matched settings of `case`.
"""
function solvers(wing, case)
    counts = (wing.n_panels, wing.n_unrefined_sections)
    physics = (; reference_point=case["reference_point"], density=case["density"],
               mu=case["viscosity"])
    matched = case["matched"]
    relaxation_factor = matched["relaxation_factor"]
    return Dict(
        "default" => Solver(counts...; physics...),
        "matched" => Solver(counts...;
            aerodynamic_model_type=VSM,
            solver_type=LOOP,
            type_initial_gamma_distribution=ZEROS,
            max_iterations=matched["max_iterations"],
            rtol=matched["allowed_error"] / relaxation_factor,
            relaxation_factor,
            core_radius_fraction=0.05,
            correct_aoa=true,
            is_with_attached_trailed_force=true,
            is_with_artificial_viscosity=false,
            is_with_viscous_drag_correction=false,
            physics...),
    )
end

"""
    coefficients(solver, body)

Cold-start solve; returns CL, CD, CS, CMx, CMy, CMz.
"""
function coefficients(solver, body)
    if Base.isexported(VortexStepMethod, :solve)
        results = solve(solver, body, nothing)
        return [results[key] for key in ("cl", "cd", "cs", "cmx", "cmy", "cmz")]
    end
    sol = solve!(solver, body, nothing)
    return [sol.cl, sol.cd, sol.cs, sol.moment_coeffs...]
end

function main(code, output)
    case = YAML.load_file(joinpath(@__DIR__, "case.yaml"))
    geometry = joinpath(pkgdir(VortexStepMethod), "data", "TUDELFT_V3_KITE",
                        "aero_geometry.yaml")
    wing = Wing(geometry; n_panels=case["n_panels"], spanwise_distribution=LINEAR)
    body = BodyAerodynamics([wing])
    speed, beta = case["inflow"]["speed"], case["inflow"]["beta"]
    open(output, "w") do file
        println(file, "code,settings,alpha,beta,cl,cd,cs,cmx,cmy,cmz")
        for (settings, solver) in sort(collect(solvers(wing, case)); by=first)
            for alpha in case["inflow"]["alpha_sweep"]
                set_va!(body, apparent_wind(speed, alpha, beta))
                values = coefficients(solver, body)
                println(file, join([code, settings, alpha, beta, values...], ","))
            end
        end
    end
end

main(ARGS...)
