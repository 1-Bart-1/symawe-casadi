"""The model of a kite system, x' = f(x, p): evaluated, flown, linearized and trimmed."""

import weakref
from ctypes import byref, c_int

import numpy as np
import scipy.sparse as sp

from .library import SparseMatrix, library


class Model:
    """The model of a `System`, which later changes of the system do not reach.

    With `VortexSettings` the wing's circulation is solved wherever the model is evaluated and
    at the start of every step; without, the parameters `p.induced_vel` and `p.chord_weight`
    give its effect.

    The model's quantities are fields by name, listed in `fields`: `x.*` make up the state, `p.*`
    the parameters and `d.*` the state's rate. A model is used by one thread at a time; give
    each its own `copy`.
    """

    def __init__(self, system, vortex=None):
        self.adopt(library.symawe_build_model(system.handle, vortex and byref(vortex)))

    def adopt(self, handle):
        """Take over the library's model `handle`."""
        self.handle = handle
        weakref.finalize(self, library.symawe_free_model, handle)
        self.n_states = library.symawe_n_states(handle)
        self.n_parameters = library.symawe_n_parameters(handle)
        self.fields = [library.symawe_field_name(handle, k).decode()
                       for k in range(library.symawe_n_fields(handle))]
        self.free_points = np.zeros(self.shape("x.pos")[0] if "x.pos" in self.fields else 0,
                                    np.intc)
        "Indices of the points that `x.pos` and `x.vel` hold."
        library.symawe_free_points(handle, self.free_points)
        n_segments, _ = self.shape("p.rest_length")
        self.segment_points = np.zeros((n_segments, 2), np.intc)
        "Indices of the two points that each segment joins."
        library.symawe_segment_points(handle, self.segment_points)
        self.segment_winches = np.zeros(n_segments, np.intc)
        "Index of the winch whose tether each segment belongs to, -1 where it has none."
        library.symawe_segment_winches(handle, self.segment_winches)
        self.tube_bodies = np.zeros((library.symawe_n_tubes(handle), 2), np.intc)
        "Indices of the two bodies that each tube joins."
        library.symawe_tube_bodies(handle, self.tube_bodies)

    def copy(self):
        """Another model of the same system, sharing what does not change."""
        model = Model.__new__(Model)
        model.adopt(library.symawe_copy_model(self.handle))
        return model

    def layout(self, field):
        """Rows and columns of a `field`, and where in the state or parameters it starts."""
        size, count, first = c_int(), c_int(), c_int()
        library.symawe_field_shape(self.handle, field.encode(), byref(size), byref(count),
                                   byref(first))
        return count.value, size.value, first.value

    def shape(self, field):
        """Rows and columns of a `field`, one row per component."""
        return self.layout(field)[:2]

    def part(self, vector, field):
        """The rows of the `field` `x.*` in the state, or `p.*` in the parameters, `vector`; what
        is written to them is written to the vector."""
        rows, columns, first = self.layout(field)
        if first < 0:
            raise KeyError(f"{field} is no part of the state or the parameters")
        return vector[..., first:first + rows * columns].reshape(
            *vector.shape[:-1], rows, columns)

    def state(self, **parts):
        """The state of the system as given, at rest, but for the `parts` given by name, such
        as `vel`; one number fills its part."""
        x = np.zeros(self.n_states)
        library.symawe_initial_state(self.handle, x)
        return self.with_parts(x, "x.", parts)

    def parameters(self, **parts):
        """The parameters of the system as given but for the `parts` given by name, such as
        `torque`; one number fills its part."""
        p = np.zeros(self.n_parameters)
        library.symawe_initial_parameters(self.handle, p)
        return self.with_parts(p, "p.", parts)

    def with_parts(self, vector, prefix, parts):
        for name, value in parts.items():
            part = self.part(vector, prefix + name)
            part[:] = np.reshape(value, part.shape) if np.ndim(value) == 1 else value
        return vector

    def evaluate(self, x, p, *fields):
        """The `fields` at state `x` and parameters `p`, by name."""
        library.symawe_evaluate(self.handle, self.checked_state(x), self.checked_parameters(p))
        values = {field: np.zeros(self.shape(field)) for field in fields}
        for field, value in values.items():
            library.symawe_read_field(self.handle, field.encode(), value)
        return values

    def rate(self, x, p):
        """The rate x' of the state."""
        rates = self.evaluate(x, p, *(f for f in self.fields if f.startswith("d.")))
        return np.concatenate([rate.ravel() for rate in rates.values()])

    def linearize(self, x, p):
        """The derivatives of the state's rate to the state and to the parameters, as scipy
        sparse matrices."""
        matrices = SparseMatrix(), SparseMatrix()
        library.symawe_linearize(self.handle, self.checked_state(x), self.checked_parameters(p),
                                 *map(byref, matrices))
        return tuple(map(copied, matrices))

    def find_trim(self, x_guess, p, tolerance=1e-6):
        """The state at rest near `x_guess` where every free point, pulley rope and body is in
        equilibrium to within an acceleration of `tolerance` [m/s^2]; the tethers keep their
        lengths."""
        x = np.zeros(self.n_states)
        library.symawe_find_trim(self.handle, self.checked_state(x_guess),
                                 self.checked_parameters(p), tolerance, x)
        return x

    def start(self, x, abstol=1e-6, reltol=1e-6):
        """Begin a flight at the state `x`; the tolerances bound the local error of every
        state."""
        library.symawe_start(self.handle, self.checked_state(x), abstol, reltol)

    def step(self, p, duration):
        """The state after `duration` [s] more, the parameters `p` held."""
        return self.fly([p], duration)[0]

    def fly(self, parameters, duration):
        """The state after each further step of `duration` [s], a row each, step k with
        `parameters[k]` held."""
        parameters = np.ascontiguousarray(parameters, float)
        if parameters.ndim != 2 or parameters.shape[1] != self.n_parameters:
            raise ValueError(f"each step takes {self.n_parameters} parameters")
        states = np.zeros((len(parameters), self.n_states))
        library.symawe_fly(self.handle, len(parameters), duration, parameters, states)
        return states

    def time(self, timed=True):
        """Count the CPU seconds of the flight's parts from here on, or no longer."""
        library.symawe_set_timed(self.handle, timed)

    @property
    def statistics(self):
        """Evaluations, steps and CPU seconds of the flight so far, by name."""
        taken = library.symawe_flight_statistics(self.handle)
        return {name: getattr(taken, name) for name, _ in taken._fields_}

    def checked_state(self, x):
        return checked_vector(x, self.n_states, "states")

    def checked_parameters(self, p):
        return checked_vector(p, self.n_parameters, "parameters")


def checked_vector(values, count, what):
    """`values` as a contiguous vector of `count` doubles."""
    vector = np.ascontiguousarray(values, float)
    if vector.shape != (count,):
        raise ValueError(f"the model has {count} {what}, not {vector.shape}")
    return vector


def copied(matrix):
    """A sparse matrix of the library as scipy's own."""
    as_array = np.ctypeslib.as_array
    starts = as_array(matrix.column_start, (matrix.n_columns + 1,)).copy()
    shape = (matrix.n_rows, matrix.n_columns)
    if not starts[-1]:
        return sp.csc_matrix(shape)
    row, value = (as_array(array, (starts[-1],)).copy() for array in (matrix.row, matrix.value))
    return sp.csc_matrix((value, row, starts), shape)
