"""Time integration of a model with CVODES, the stiff BDF solver shipped inside CasADi, on
the MUMPS sparse LU it also ships."""

import casadi as ca
import numpy as np


class Simulator:
    """Steps a model forward by `dt` [s] at a time, holding the parameters over each step."""

    def __init__(self, model, dt, abstol=1e-6, reltol=1e-6):
        dae = {"x": model.x, "p": model.p, "ode": model.xdot}
        options = {"abstol": abstol, "reltol": reltol, "linear_solver": "mumps",
                   "newton_scheme": "direct", "max_num_steps": 100000}
        self.dt = dt
        self.integrator = ca.integrator("step", "cvodes", dae, 0.0, dt, options)

    def step(self, x, p):
        """State after one step from `x` with parameters `p`."""
        return np.asarray(self.integrator(x0=x, p=p)["xf"]).ravel()

    def fly(self, x, parameters, refresh=None):
        """States after each step from `x`, step `k` held at `parameters[k]`, or at what
        `refresh(x, parameters[k])` makes of them at the state the step starts from."""
        states = [np.asarray(x, float)]
        for p in parameters:
            p = p if refresh is None else refresh(states[-1], p)
            states.append(self.step(states[-1], p))
        return np.array(states)
