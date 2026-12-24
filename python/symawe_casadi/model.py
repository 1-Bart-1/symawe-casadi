"""The model of a kite system, x' = f(x, p): evaluated, flown, linearized and put in
balance."""

import weakref
from ctypes import byref, c_char_p, c_int
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .library import Equilibrium, EquilibriumSettings, SparseMatrix, library, taken
from .system import transform_text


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

    def copy(self):
        """Another model of the same system, sharing what does not change."""
        model = Model.__new__(Model)
        model.adopt(library.symawe_copy_model(self.handle))
        return model

    @property
    def run(self):
        """How the model is flown, `RunSettings` of its own that a copy starts with."""
        run = library.symawe_run(self.handle).contents
        run.model = self  # whose memory it is
        return run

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

    def names(self, field):
        """The names of the components that the rows of a `field` belong to, in order."""
        return [library.symawe_column_name(self.handle, field.encode(), k).decode()
                for k in range(self.shape(field)[0])]

    def row(self, vector, field, name):
        """As `part`, the one row of the component `name`."""
        return self.part(vector, field)[..., self.names(field).index(name), :]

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

    def linearize(self, x, p, *fields):
        """The derivatives of the `fields`, their numbers one after the other, or else of the
        state's rate, to the state and to the parameters, as scipy sparse matrices."""
        matrices = SparseMatrix(), SparseMatrix()
        names = (c_char_p * len(fields))(*(field.encode() for field in fields))
        library.symawe_linearize(self.handle, self.checked_state(x), self.checked_parameters(p),
                                 names, len(fields), *map(byref, matrices))
        return tuple(map(copied, matrices))

    def find_equilibrium(self, x_guess, p, base_point=None, hold_pose=True, flying=False,
                         turn_rate=0.0, branch=None, rtol=1e-4, max_iterations=200):
        """The quasi-steady state near `x_guess` and an `Equilibrium` that says how it went.

        The kite's pose, its elevation, azimuth and heading, is held about the `base_point`, by
        default the one the wing flies about; without `hold_pose` everything is in balance. The
        kite is at rest or, `flying`, moves as one piece at the velocity that keeps it from
        speeding up, starting from that in `x_guess`, while it turns about its tether at
        `turn_rate` [rad/s], 0 on a great circle. The tethers keep their lengths, so a held pose
        needs the winches' brakes on; damping against the ground and the wing's lag take no part.

        Where the wing's circulation has several solutions, `branch` `attached` or `stalled`
        starts the search from that of the wing as given at 5 or 20 degrees angle of attack, and
        again where it has found balance; each other solve follows on from the last, without a
        branch the first from what the model holds. It is converged where no load is left of more
        than `rtol` times the kite's weight, the air's load and the external loads."""
        settings = EquilibriumSettings(hold_pose, base_point and base_point.encode(), flying,
                                       turn_rate, branch and branch.encode(), rtol,
                                       max_iterations)
        x, found = np.zeros(self.n_states), Equilibrium()
        library.symawe_find_equilibrium(self.handle, self.checked_state(x_guess),
                                        self.checked_parameters(p), byref(settings), x,
                                        byref(found))
        return x, found

    def steer(self, x, p, moment, base_point=None):
        """The parameters `p` with external loads added that turn the kite with the `moment`
        [N m] about the line from the `base_point`, by default the one the wing flies about, to
        its centre of mass in the state `x`, shared by inertia.

        The `steering_moment` of an `Equilibrium`, applied anew at every step, flies the kite
        along its path."""
        steered = np.array(self.checked_parameters(p))
        library.symawe_steer(self.handle, self.checked_state(x),
                             base_point and base_point.encode(), moment, steered)
        return steered

    def find_steady_state(self, x, p, duration=2.0, dt=None):
        """The state after flying for `duration` [s] in steps of `dt`, by default a tenth of it,
        with every winch braked and a rigid wing held on its sphere about the world's origin."""
        after = np.zeros(self.n_states)
        library.symawe_find_steady_state(self.handle, self.checked_state(x),
                                         self.checked_parameters(p), duration,
                                         duration / 10 if dt is None else dt, after)
        return after

    def reposition(self, x, *transforms, update_vel=False):
        """The state `x` turned to where the `transforms` of `System.place` put it, each about its
        base where it stands. The velocities turn along or, with `update_vel`, are those of
        turning at the rates `elevation_vel`, `azimuth_vel` and `turn_rate` [deg/s] of the
        transforms."""
        turned = np.array(self.checked_state(x))
        library.symawe_reposition(self.handle, transform_text(transforms), update_vel, turned)
        return turned

    def simulate(self, x, p, torque=None, dt=None, torque_damp=0.9, reposition_every=0,
                 transforms=()):
        """The states after each step of `dt` [s] from `x`, a row each. Every winch gets the
        torque that holds it, of which the share `torque_damp` is that of the step before, and
        its number of the step's row of `torque` [N m]. After every `reposition_every` steps,
        unless that is 0, the kite is put back where the `transforms` say, as by
        `reposition`.

        By default `dt` is that of the `sample_freq` of `run` and `torque` nothing for its
        `sim_time`."""
        n_winches = self.shape("p.torque")[0]
        dt = 1 / self.run.sample_freq if dt is None else dt
        if torque is None:
            torque = np.zeros((round(self.run.sim_time / dt), n_winches))
        torque = np.ascontiguousarray(torque, float)
        if torque.ndim != 2 or torque.shape[1] != n_winches:
            raise ValueError(f"each step takes {n_winches} torques")
        states = np.zeros((len(torque), self.n_states))
        library.symawe_simulate(self.handle, self.checked_state(x), self.checked_parameters(p),
                                len(torque), dt, torque, torque_damp, reposition_every,
                                transform_text(transforms), states)
        return states

    def check_run(self, x, p):
        """Refuse a state and parameters that would break a run, all that is wrong with them in
        one message; return a line for each number that is only suspicious."""
        return taken(library.symawe_check_run(self.handle, self.checked_state(x),
                                              self.checked_parameters(p))).splitlines()

    def save_state(self, path, x, p):
        """Write a state and parameters as a JSON file that names whose each number is."""
        Path(path).write_text(taken(library.symawe_write_state(
            self.handle, self.checked_state(x), self.checked_parameters(p))))

    def load_state(self, path):
        """The state and the parameters of a file of `save_state`, refused unless it is of the
        same fields and components."""
        x, p = np.zeros(self.n_states), np.zeros(self.n_parameters)
        library.symawe_read_state(self.handle, Path(path).read_bytes(), x, p)
        return x, p

    def start(self, x, abstol=None, reltol=None, warm=False):
        """Begin a flight at the state `x`; the tolerances bound the local error of every
        state and are by default those of `run`. A `warm` one takes the wing's circulation
        from where the model was last evaluated, as at the state that `find_equilibrium` found;
        others solve it from none."""
        library.symawe_start(self.handle, self.checked_state(x),
                             self.run.abs_tol if abstol is None else abstol,
                             self.run.rel_tol if reltol is None else reltol, warm)

    def step(self, p, duration=None):
        """The state after `duration` [s] more, by default a step of the `sample_freq` of `run`,
        the parameters `p` held."""
        return self.fly([p], duration)[0]

    def fly(self, parameters, duration=None):
        """The state after each further step of `duration` [s], a row each, step k with
        `parameters[k]` held; by default a step of the `sample_freq` of `run`."""
        duration = 1 / self.run.sample_freq if duration is None else duration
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
