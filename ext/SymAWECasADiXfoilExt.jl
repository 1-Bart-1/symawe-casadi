"""XFoil as what `check_live_polar` compares a live polar with."""
module SymAWECasADiXfoilExt

using SymAWECasADi, Xfoil

function SymAWECasADi.xfoil(section, angles)
    Xfoil.set_coordinates(section.x, section.y)
    polar = fill(NaN, length(angles), 3)
    for (k, alpha) in enumerate(angles)
        cl, cd, _, cm, converged = Xfoil.solve_alpha(
            rad2deg(alpha), section.reynolds; iter=100, reinit=k == 1, ncrit=section.n_crit,
            xtrip=(section.xtr_upper, section.xtr_lower))
        converged && (polar[k, :] .= (cl, cd, cm))
    end
    return polar
end

end
