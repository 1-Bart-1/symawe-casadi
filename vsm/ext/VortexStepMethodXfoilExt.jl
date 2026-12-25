module VortexStepMethodXfoilExt
using Xfoil
using VortexStepMethod.AirfoilAero: AirfoilAero, DeformedSection, SectionSolution,
    XFoilSolver

function AirfoilAero.xfoil_sweep(solver::XFoilSolver, def::DeformedSection, alpha_range, Re)
    Xfoil.set_coordinates(def.x, def.y)
    solver.repanel && Xfoil.pane(npan=solver.npan)
    sols = Vector{SectionSolution}(undef, length(alpha_range))
    neg = sort(findall(<(0.0), alpha_range); rev=true)
    pos = sort(findall(>=(0.0), alpha_range))
    for order in (neg, pos)
        reinit = true
        for ia in order
            cl, cd, _, cm, converged = Xfoil.solve_alpha(rad2deg(alpha_range[ia]), Re;
                iter=solver.max_iter, reinit=reinit, mach=solver.mach,
                xtrip=solver.xtrip, ncrit=solver.ncrit)
            reinit = false
            if converged
                _, cp = Xfoil.cpdump()
                _, xb, yb, _, _, _, cf = Xfoil.bldump()
                n = min(length(cp), length(cf))
                sols[ia] = SectionSolution(alpha_range[ia], cl, cd, cm, 1.0,
                                           xb[1:n], yb[1:n], cp[1:n], cf[1:n])
            else
                sols[ia] = SectionSolution(alpha_range[ia], NaN, NaN, NaN, NaN,
                                           Float64[], Float64[], Float64[], Float64[])
            end
        end
    end
    return sols
end

end
