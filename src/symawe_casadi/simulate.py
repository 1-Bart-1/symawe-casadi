"""Time integration of a model by the compiled driver, one flight continued from step to step
by a Rosenbrock method of order five on the model's sparse Jacobian."""

import ctypes

import numpy as np

from . import compiled
from .codegen import library

FIRST_STEP = 1e-4


class Simulator:
    """Steps a model's `network` forward by `dt` [s] at a time, holding the parameters over
    each step.

    `start(x)` sets the state; each `step(p)` then continues the integration, with the step
    size the last one ended on. `abstol` and `reltol` bound the local error of every state.
    """

    def __init__(self, network, dt, abstol=1e-6, reltol=1e-6):
        self.dt = dt
        self.compiled = compiled.compile_model(network, abstol, reltol)
        self.x = np.zeros(self.compiled.n_states)
        library()

    def start(self, x):
        """Start a new flight at state `x`."""
        self.x = np.array(x, float)
        self.compiled.step_size = min(FIRST_STEP, self.dt)
        for name in ("n_rates", "n_jacobians", "n_factorizations", "n_steps", "n_rejected"):
            setattr(self.compiled, name, 0)
        ctypes.memset(self.compiled.seconds, 0, ctypes.sizeof(self.compiled.seconds))

    def step(self, p, refresh=None):
        """State after one more step, with parameters `p` held over it; with a
        `vsm.Refresh` the wing's circulation is re-solved first."""
        return self.advance([p], refresh)[0]

    def fly(self, x, parameters, refresh=None):
        """The state `x` and those after each step from it, step `k` on `parameters[k]`,
        with a `vsm.Refresh` the wing's circulation re-solved at the start of each."""
        self.start(x)
        return np.vstack([self.x, self.advance(parameters, refresh)])

    def advance(self, parameters, refresh):
        wing = None if refresh is None else refresh.compiled
        states = compiled.fly(self.compiled, wing, self.x, self.dt, parameters)
        self.x = states[-1]
        return states

    @property
    def cpu_seconds(self):
        """CPU seconds since the start by `compiled.TIMERS`, counted while
        `compiled.timed` is set."""
        return dict(zip(compiled.TIMERS, self.compiled.seconds))

    @property
    def evaluations(self):
        """Evaluations, factorizations and integration steps since the start."""
        return {name: getattr(self.compiled, f"n_{field}") for name, field in (
            ("rhs", "rates"), ("jacobian", "jacobians"), ("factorizations", "factorizations"),
            ("steps", "steps"), ("rejected", "rejected"))}
