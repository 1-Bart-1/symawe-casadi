"""Time integration of a model with the BDF method of SUNDIALS' CVODE on a sparse LU,
continued from one step to the next as one flight, on the model's right-hand side and
Jacobian called through fixed buffers."""

import numpy as np
import scipy.sparse as sp
from sksundae.cvode import CVODE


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


class Bound:
    """A CasADi function called on fixed arrays: its inputs are bound once and its outputs
    land in arrays it owns."""

    def __init__(self, function, *inputs):
        self.buffer, self.run = function.buffer()
        self.inputs = list(inputs)
        for k, value in enumerate(self.inputs):
            self.bind(k, value)
        self.outputs = [np.zeros(function.nnz_out(k)) for k in range(function.n_out())]
        for k, value in enumerate(self.outputs):
            self.buffer.set_res(k, memoryview(value))

    def bind(self, k, value):
        """Read input `k` from the array `value` from now on."""
        self.inputs[k] = np.ascontiguousarray(value, float)
        self.buffer.set_arg(k, memoryview(self.inputs[k]))


class Derivatives:
    """The right-hand side of `model` and its sparse Jacobian as the callbacks an
    integrator takes, at the parameters last passed to `hold`.

    The Jacobian's nonzeros come in the compressed sparse column order of `pattern`, its
    sparsity with the diagonal added.
    """

    def __init__(self, model):
        n = model.x.numel()
        self.p = np.zeros(model.p.numel())
        state = np.zeros(n)
        self.rhs_call = Bound(model.rhs, state, self.p)
        self.jacobian_call = Bound(model.jacobian, state, self.p)
        sparsity = model.jacobian.sparsity_out(0)
        rows = np.r_[sparsity.row(), np.arange(n)]
        columns = np.r_[np.repeat(np.arange(n), np.diff(sparsity.colind())), np.arange(n)]
        order = np.r_[np.arange(sparsity.nnz()), np.full(n, sparsity.nnz())]
        entries = sp.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(n, n)).tocsc()
        entries.sort_indices()
        self.pattern = entries
        position = {(i, j): k for i, j, k in zip(rows[::-1], columns[::-1], order[::-1])}
        self.gather = np.array([position[i, j] for i, j in zip(
            entries.indices, np.repeat(np.arange(n), np.diff(entries.indptr)))])
        self.found = np.zeros(sparsity.nnz() + 1)

    def hold(self, p):
        """Evaluate at parameters `p` from now on."""
        self.p[:] = p

    def rhs(self, t, x, xdot):
        """Write the state derivative at `x` into `xdot`."""
        self.rhs_call.bind(0, x)
        self.rhs_call.buffer.set_res(0, memoryview(xdot))
        self.rhs_call.run()

    def jacobian(self, t, x, xdot, values):
        """Write the Jacobian's nonzeros at `x` into `values`, in `pattern`'s order."""
        self.jacobian_call.bind(0, x)
        self.jacobian_call.run()
        self.found[:-1] = self.jacobian_call.outputs[0]
        values[:] = self.found[self.gather]
