"""Time integration of a model with the BDF method of SUNDIALS' CVODE on a sparse LU,
continued from one step to the next as one flight, on the model's compiled right-hand side
and Jacobian."""

import numpy as np
from sksundae.cvode import CVODE

from .compiled import Derivatives


class Simulator:
    """Steps a model forward by `dt` [s] at a time, holding the parameters over each step.

    `start(x)` sets the state; each `step(p)` then continues the integration, its order,
    step size and Jacobian, from where the last one ended. `evaluations` counts the
    right-hand side and Jacobian evaluations since the start.
    """

    def __init__(self, model, dt, abstol=1e-6, reltol=1e-6):
        self.dt = dt
        self.derivatives = Derivatives(model)
        self.solver = CVODE(self.derivatives.rhs, jacfn=self.derivatives.jacobian,
                            linsolver="sparse", sparsity=self.derivatives.pattern,
                            method="BDF", atol=abstol, rtol=reltol, max_num_steps=100000)
        self.time = 0.0
        self.x = np.zeros(model.x.numel())
        self.evaluations = {"rhs": 0, "jacobian": 0}

    def start(self, x):
        """Start a new flight at state `x`."""
        self.time = 0.0
        self.x = np.array(x, float)
        self.solver.init_step(self.time, self.x)

    def step(self, p):
        """State after one more step, with parameters `p` held over it."""
        self.derivatives.hold(p)
        self.time += self.dt
        result = self.solver.step(self.time, tstop=self.time)
        if not result.success:
            raise RuntimeError(f"integration failed at t = {self.time} s: {result.message}")
        self.x = np.array(result.y)
        self.evaluations = {"rhs": result.nfev, "jacobian": result.njev}
        return self.x

    def fly(self, x, parameters, refresh=None):
        """States after each step from `x`, step `k` held at `parameters[k]`, or at what
        `refresh(x, parameters[k])` makes of them at the state the step starts from."""
        self.start(x)
        states = [self.x]
        for p in parameters:
            states.append(self.step(p if refresh is None else refresh(states[-1], p)))
        return np.array(states)
