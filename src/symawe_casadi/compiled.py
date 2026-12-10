"""A model's right-hand side and Jacobian compiled to machine code, called from an integrator
through fixed buffers."""

import contextlib
import tempfile

import casadi as ca
import numpy as np
import scipy.sparse as sp


def compiled(name, inputs, outputs, input_names=None, output_names=None, flags=("-O1",)):
    """A CasADi function compiled to machine code by the C compiler, built in a temporary
    directory."""
    names = {} if input_names is None else {"input_names": input_names,
                                            "output_names": output_names}
    options = {"jit": True, "compiler": "shell", "jit_name": f"symawe_{name}",
               "jit_cleanup": False, "jit_options": {"flags": list(flags), "cleanup": False},
               **names}
    with tempfile.TemporaryDirectory() as build, contextlib.chdir(build):
        return ca.Function(name, inputs, outputs, options)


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
    sparsity with the diagonal added. With `compile` the right-hand side is compiled to
    machine code.
    """

    def __init__(self, model, compile=False):
        n = model.x.numel()
        self.p = np.zeros(model.p.numel())
        state = np.zeros(n)
        rhs = (compiled if compile else ca.Function)("rhs", [model.x, model.p], [model.xdot])
        self.rhs_call = Bound(rhs, state, self.p)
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
