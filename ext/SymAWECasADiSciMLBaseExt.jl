"""The model as a problem of SciML, for the solvers of OrdinaryDiffEq."""
module SymAWECasADiSciMLBaseExt

using SciMLBase, SymAWECasADi

"""
    ODEProblem(model, tspan; x=present_state(model), refresh_every=0.05, more...)

The flight x' = f(x) of a [`Model`](@ref) with its own parameters from the state `x`, with
its sparse Jacobian. The model is the problem's `p`, whose numbers callbacks may change as
in `integrator.p.system.winches[1].torque = 20.0`.

What the model holds over a step, the wing's circulation above all, is found anew every
`refresh_every` seconds, or at every call where that is 0. `more` goes to the problem; a
`callback` is joined with the one that refreshes.
"""
function SciMLBase.ODEProblem(model::Model, tspan; x=present_state(model),
                              refresh_every=0.05, callback=nothing, more...)
    solved = refresh_every == 0
    f!(dx, x, model, t) = rate!(dx, model, x; solved)
    jac!(jacobian, x, model, t) = jacobian!(jacobian, model, x; solved)
    f = ODEFunction{true}(f!; jac=jac!, jac_prototype=jacobian_prototype(model; solved),
                          tgrad=(dt, x, model, t) -> fill!(dt, 0))
    if holds_anything(model) && !solved
        callback = CallbackSet(refreshing(refresh_every), callback)
    end
    return ODEProblem(f, copy(x), Float64.(tspan), model; callback, more...)
end

"""A callback that refreshes the model at the start and every `interval` seconds."""
function refreshing(interval)
    times = Float64[]
    function start!(_, x, t, integrator)
        first, last = integrator.sol.prob.tspan
        append!(empty!(times), first+interval:interval:last)
        foreach(time -> add_tstop!(integrator, time), times)
        refresh!(integrator.p, x)
        derivative_discontinuity!(integrator, true)
    end
    function again!(integrator)
        refresh!(integrator.p, integrator.u)
        derivative_discontinuity!(integrator, true)
    end
    is_due(x, t, integrator) = insorted(t, times)
    return DiscreteCallback(is_due, again!; initialize=start!,
                            save_positions=(false, false))
end

end
