"""
    stability_derivatives(solver, body_aero, alpha, beta, va)

Aerodynamic coefficients `[CFx, CFy, CFz, CMx, CMy, CMz]` of `body_aero` at angle of attack
`alpha` [rad], sideslip `beta` [rad], apparent wind speed `va` [m/s] and rotation rate
`body_aero.omega` [rad/s], and their derivatives, those of the solved flow itself: `dalpha`
and `dbeta` [1/rad], and `dp`, `dq`, `dr` with respect to p̂ = pb/2V, q̂ = q c_ref/2V and
r̂ = rb/2V, where p, q, r are the rates about body x, y, z, b the wing span, c_ref
`body_aero.c_ref` and V is `va`. Moments are about, and the body turns about,
`solver.reference_point`.
Leaves `body_aero` at this inflow with `body_aero.reference_point = solver.reference_point`.

Returns `(coeffs, dalpha, dbeta, dp, dq, dr, converged)`.
"""
function stability_derivatives(solver::Solver, body_aero::BodyAerodynamics, alpha, beta, va)
    (; coefficients, derivatives, report) =
        in_condition(solver, body_aero, alpha, beta, va) do flight...
            wing_derivatives(flight..., body_aero.wings[1].span, body_aero.c_ref,
                start_circulation(solver, body_aero))
        end
    dalpha, dbeta, dp, dq, dr = eachcol(derivatives)
    return (; coeffs=coefficients, dalpha, dbeta, dp, dq, dr,
        converged=report.converged != 0)
end

"""
    trim_angle(solver, body_aero, beta, va; alpha_range=deg2rad.(-5:2:15), alpha_tol=1e-5)

Angles of attack [rad] at which `CMy` of `body_aero` about `solver.reference_point` changes
sign between neighbouring entries of `alpha_range`, bisected to `alpha_tol` [rad], at
sideslip `beta` [rad], apparent wind speed `va` [m/s] and rotation rate `body_aero.omega`.
Returns one `(alpha, dCMy_dalpha)` per trim, with the slope [1/rad] there; a trim is
statically stable where `dCMy_dalpha < 0`. Throws a [`SolveFailure`](@ref) if a solve misses
the solver's tolerances.
Leaves `body_aero` at `alpha = 0` with `body_aero.reference_point = solver.reference_point`.
"""
function trim_angle(solver::Solver, body_aero::BodyAerodynamics, beta, va;
        alpha_range=deg2rad.(-5:2:15), alpha_tol=1e-5)
    trims, slopes = in_condition(solver, body_aero, 0.0, beta, va) do flight...
        trim_angles(flight..., alpha_range, alpha_tol, start_circulation(solver, body_aero))
    end
    return [(; alpha, dCMy_dalpha) for (alpha, dCMy_dalpha) in zip(trims, slopes)]
end

"""
    in_condition(action, solver, body_aero, alpha, beta, va)

What `action(wings, settings, condition)` returns for the library's view of `body_aero`, of
the settings of `solver` and of the [`Condition`](@ref) of these angles [rad] and speed
[m/s], at the rotation rate `body_aero.omega` about `solver.reference_point`. Leaves
`body_aero` in that condition.
"""
function in_condition(action, solver::Solver, body_aero::BodyAerodynamics, alpha, beta, va)
    (; reference_point) = solver
    omega = copy(body_aero.omega)
    is_streamwise = body_aero.leg_direction == STREAMWISE
    is_streamwise && reset_legs!(body_aero)
    found = GC.@preserve body_aero action(
        wings_pointers(body_aero; follow_wind=is_streamwise),
        settings_pointers(solver, body_aero, reference_point),
        Condition(va, alpha, beta, Tuple(omega), Tuple(reference_point)))
    set_va!(body_aero, apparent_wind(alpha, beta, va), omega; reference_point)
    return found
end
