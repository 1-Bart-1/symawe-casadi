"""The model of a kite system, x' = f(x, p): evaluated, flown, linearized and put in
balance."""

import warnings
import weakref
from collections import namedtuple
from ctypes import byref, c_char_p, c_int
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .library import (Equilibrium, EquilibriumSettings, FlightFailed, FlightWarning,
                      LibraryError, LivePanel, SparseMatrix, VortexSettings, library, taken)
from .log import Log
from .system import System, transform_text

LiveSection = namedtuple("LiveSection", "x y reynolds n_crit xtr_upper xtr_lower")
LivePolarCheck = namedtuple("LivePolarCheck",
                            "panel alpha requested reynolds confidence cl cd cm")


class Model:
    """The model of a `System`, which later changes of the system do not reach.

    With `VortexSettings` as `vortex`, one for all wings or a list of one for each wing of the
    system in turn, the wings' circulation is solved wherever the model is evaluated and at the
    start of every step; without, the parameters `p.induced_vel`, `p.chord_weight`,
    `p.induced_gap` and `p.leg_force` give its effect.

    The model's quantities are fields by name, listed in `fields`: `x.*` make up the state, `p.*`
    the parameters, `c.*` further constants and `d.*` the state's rate. A model is used by one
    thread at a time; give each its own `copy`.

    A model has numbers of its own: the state its flight is at, its parameters and constants. They
    are read and changed where they are through its `system`, as in
    `model.system.segments[0].unit_stiffness = 5e4`, which the next step goes by. Wherever a state
    `x` or parameters `p` are taken, None stands for the model's own; others that are given
    leave the model's own alone.

    `aero_solve` says when a step solves what it holds of the wing's aerodynamics, the circulation
    above all: "now", at its start; "lagged", at the start of the step before it; or "threaded",
    the same on another core while that step is flown, with the same flight to the last bit. It
    is an attribute that can be set between steps.

    A flight of several steps that fails raises `FlightFailed` with the states flown until then.
    What a flight warns of, once for each kind of thing, is a `FlightWarning`.
    """

    AERO_SOLVES = ("now", "lagged", "threaded")

    def __init__(self, system, vortex=None, aero_solve="now"):
        each = [] if vortex is None else vortex if isinstance(vortex, (list, tuple)) else [vortex]
        self.adopt(library.symawe_build_model(
            system.handle, (VortexSettings * len(each))(*each), len(each)))
        self.aero_solve = aero_solve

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
    def system(self):
        """The `System` whose numbers are the model's own."""
        return System.of_model(self)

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

    def wing_columns(self, wing, part):
        """The rows that the wing number `wing` has in the fields of a `part` of all wings, which
        hold those of one wing after the other: `panels`, `sections`, the edges between and
        beside the panels, `struts` or `pairs`, of a panel and a point its surface loads."""
        first = c_int()
        count = library.symawe_wing_columns(self.handle, wing, part.encode(), byref(first))
        return range(first.value, first.value + count)

    def row(self, vector, field, name):
        """As `part`, the one row of the component `name`."""
        return self.part(vector, field)[..., self.names(field).index(name), :]

    def state(self, **parts):
        """The state of the system as given but for the `parts` given by name, such as `vel`; one
        number fills its part."""
        x = np.zeros(self.n_states)
        library.symawe_initial_state(self.handle, x)
        return self.with_parts(x, "x.", parts)

    def present_state(self):
        """The state that the model's flight is at."""
        x = np.zeros(self.n_states)
        library.symawe_present_state(self.handle, x)
        return x

    def parameters(self, **parts):
        """The parameters that the model now has but for the `parts` given by name, such as
        `torque`; one number fills its part."""
        p = np.zeros(self.n_parameters)
        library.symawe_parameters(self.handle, p)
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

    def rate(self, x=None, p=None):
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

    def right_hand_side(self, solved=False):
        """The `RightHandSide` x' = f(x) with the model's own parameters, for a solver of others,
        what a step holds `solved` at every call or held until it is refreshed."""
        return RightHandSide(self, solved)

    def find_equilibrium(self, x_guess, p, base_point=None, hold_pose=True, flying=False,
                         turn_rate=0.0, branch=None, rtol=1e-4, max_iterations=200):
        """The quasi-steady state near `x_guess` and an `Equilibrium` that says how it went, or
        with several wings a list of one for each wing's kite.

        The pose of every kite, its elevation, azimuth and heading, is held about the
        `base_point`, by default the one its wing flies about; without `hold_pose` everything is
        in balance. What moves belongs to the kite of the wing nearest to it along segments,
        bodies and tubes. A kite is at rest or, `flying`, moves as one piece at the velocity that
        keeps it from speeding up, starting from that in `x_guess`, while it turns about its
        tether at `turn_rate` [rad/s], 0 on a great circle. The tethers keep their lengths, so a
        held pose needs the winches' brakes on; damping against the ground and the wing's lag
        take no part.

        Where the wing's circulation has several solutions, `branch` `attached` or `stalled`
        starts the search from that of the wing as given at 5 or 20 degrees angle of attack, and
        again where it has found balance; each other solve follows on from the last, without a
        branch the first from what the model holds. It is converged where no load is left of more
        than `rtol` times the kite's weight, the air's load and the external loads."""
        settings = EquilibriumSettings(hold_pose, base_point and base_point.encode(), flying,
                                       turn_rate, branch and branch.encode(), rtol,
                                       max_iterations)
        n_kites = max(len(self.system.wings), 1)
        x, found = np.zeros(self.n_states), (Equilibrium * n_kites)()
        library.symawe_find_equilibrium(self.handle, self.checked_state(x_guess),
                                        self.checked_parameters(p), byref(settings), x, found)
        return x, found[0] if n_kites == 1 else list(found)

    def steer(self, x, p, moment, base_point=None, wing=0):
        """The parameters `p` with external loads added that turn the kite of the wing number
        `wing` with the `moment` [N m] about the line from the `base_point`, by default the one
        the wing flies about, to its centre of mass in the state `x`, shared by inertia.

        The `steering_moment` of an `Equilibrium`, applied anew at every step, flies the kite
        along its path."""
        steered = np.array(self.checked_parameters(p))
        library.symawe_steer(self.handle, self.checked_state(x),
                             base_point and base_point.encode(), wing, moment, steered)
        return steered

    def find_steady_state(self, x, p, duration=2.0, dt=None):
        """The state after flying for `duration` [s] in steps of `dt`, by default a tenth of it,
        with every winch braked and a rigid wing held on its sphere about the world's origin, the
        aerodynamics solved at every step."""
        after = np.zeros(self.n_states)
        library.symawe_find_steady_state(self.handle, self.checked_state(x),
                                         self.checked_parameters(p), duration,
                                         duration / 10 if dt is None else dt, after)
        return after

    def reposition(self, x, *transforms, update_vel=False):
        """The state `x` turned to where the `transforms` of `System.place` put it, each about its
        base where it stands. The velocities turn along or, with `update_vel`, are those of
        turning at the rates `elevation_vel`, `azimuth_vel` and `turn_rate` [deg/s] of the
        transforms. A fixed point among the `points` of a transform moves where the model holds
        it, as `system.points[...].pos` set by hand would."""
        turned = self.present_state() if x is None else np.array(self.checked_state(x))
        library.symawe_reposition(self.handle, transform_text(transforms), update_vel, turned)
        return turned

    def simulate(self, x, p, torque=None, dt=None, torque_damp=0.9, reposition_every=0,
                 transforms=(), go_on=False):
        """The states after each step of `dt` [s] from `x`, a row each. Every winch gets the
        torque that holds it, of which the share `torque_damp` is that of the step before, and
        its number of the step's row of `torque` [N m]. After every `reposition_every` steps,
        unless that is 0, the kite is put back where the `transforms` say, as by
        `reposition`. It is a flight begun at `x`, with a log of its own where one is kept, and
        checked first as by `check_run`, whose lines it warns of. With `go_on` it is the model's
        flight that is gone on with, one that `simulate` flew or `load_flight` put there, as that
        call would have with more steps: `x` is not read and the run not checked.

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
        return self.flown(states, library.symawe_simulate, self.checked_state(x),
                          self.checked_parameters(p), len(torque), dt, torque, torque_damp,
                          reposition_every, transform_text(transforms), go_on, states)

    def flown(self, states, fly, *arguments):
        """The `states` that the library's `fly` stores, those of a flight that fails raised
        with why it did."""
        try:
            fly(self.handle, *arguments)
        except LibraryError as failure:
            flown = states[:library.symawe_n_stored(self.handle)]
            raise FlightFailed(str(failure), flown) from None
        finally:
            for warning in taken(library.symawe_warnings(self.handle)).splitlines():
                warnings.warn(warning, FlightWarning, stacklevel=4)
        return states

    def check_run(self, x, p):
        """Refuse a state and parameters that would break a run, all that is wrong with them in
        one message; return a line for each number that is only suspicious."""
        return taken(library.symawe_check_run(self.handle, self.checked_state(x),
                                              self.checked_parameters(p))).splitlines()

    def check_live_polar(self, reference, panel=None, ramp_step=np.radians(1.0)):
        """Another solver against the live polar that one panel flies by in the model's own
        state: the `panel` given, or the one whose polar the network trusts least.

        `reference(section, angles)` solves the panel's section as it is bent, a `LiveSection`
        of `x` and `y` in chords from the trailing edge over the upper side and back, with its
        `reynolds`, `n_crit`, `xtr_upper` and `xtr_lower`, and returns a row of lift, drag and
        moment coefficient for each of the `angles` [rad], NaN where it found none. The angles go
        from zero to the panel's in steps of `ramp_step`, as a viscous solver is marched, and the
        polars are compared at the nearest it solved.

        Returns a `LivePolarCheck`: the `panel`, the `alpha` [rad] compared at and the one
        `requested`, `reynolds`, the network's `confidence`, and `cl`, `cd` and `cm`, each the
        live polar's and the reference's."""
        found = LivePanel()
        library.symawe_check_live_polar(self.handle, -1 if panel is None else panel, byref(found))
        x, y = np.zeros(found.n_nodes), np.zeros(found.n_nodes)
        library.symawe_live_contour(self.handle, x, y)
        section = LiveSection(x, y, found.reynolds, found.n_crit, found.xtr_upper,
                              found.xtr_lower)
        ramp = np.sign(found.alpha) * np.arange(0, abs(found.alpha), abs(ramp_step))
        angles = np.append(ramp, found.alpha)
        solved = np.reshape(reference(section, angles), (len(angles), 3))
        usable = np.flatnonzero(~np.isnan(solved[:, 0]))
        at = usable[abs(angles[usable] - found.alpha).argmin()] if len(usable) else -1
        live = np.zeros(3)
        library.symawe_live_coefficients(self.handle, angles[[at]], 1, live)
        return LivePolarCheck(found.panel, angles[at], found.alpha, found.reynolds,
                              found.confidence, *zip(live, solved[at]))

    def segment_stretch_stats(self, x, p):
        """The largest and the mean stretch of the segments in tension at a state, as shares of
        their rest lengths, and the name of the most stretched one, None where none is in
        tension. The segments of a pulley's rope count as one, the first."""
        stretch, segment = np.zeros(2), np.zeros(1, np.int32)
        library.symawe_segment_stretch_stats(self.handle, self.checked_state(x),
                                             self.checked_parameters(p), stretch, segment)
        name = self.names("tension")[segment[0]] if segment[0] >= 0 else None
        return stretch[0], stretch[1], name

    def save_state(self, path, x, p):
        """Write a state and parameters as a JSON file that names whose each number is."""
        written = library.symawe_write_state(self.handle, self.checked_state(x),
                                             self.checked_parameters(p))
        Path(path).write_text(taken(written), encoding="utf-8")

    def load_state(self, path):
        """The state and the parameters of a file of `save_state`, refused unless it is of the
        same fields and components."""
        x, p = np.zeros(self.n_states), np.zeros(self.n_parameters)
        library.symawe_read_state(self.handle, Path(path).read_bytes(), x, p)
        return x, p

    def start(self, x=None, abstol=None, reltol=None, warm=False):
        """Begin a flight at the state `x`, by default the one the model is at; the
        tolerances, by default those of `run`, bound the error of a step as the `solver` of
        `run` takes them. A `warm` one
        takes the wing's circulation from where the model was last evaluated, as at the state
        that `find_equilibrium` found; others solve it from none."""
        library.symawe_start(self.handle, self.checked_state(x),
                             self.run.abs_tol if abstol is None else abstol,
                             self.run.rel_tol if reltol is None else reltol, warm)

    def step(self, *p_and_duration):
        """`step()`, `step(duration)`, `step(p)` or `step(p, duration)`: the state after
        `duration` [s] more, by default a step of the `sample_freq` of `run`, the parameters `p`
        held, by default the model's own."""
        own = not p_and_duration or np.ndim(p_and_duration[0]) == 0
        return self.fly(*((1,) if own else ([p_and_duration[0]],)), *p_and_duration[not own:])[0]

    def fly(self, parameters, duration=None):
        """The state after each further step of `duration` [s], a row each, step k with
        `parameters[k]` held; or of that many steps with the model's own, where `parameters` is
        their number. By default a step is one of the `sample_freq` of `run`."""
        duration = 1 / self.run.sample_freq if duration is None else duration
        if np.ndim(parameters) == 0:
            n_steps, parameters = parameters, None
        else:
            parameters = np.ascontiguousarray(parameters, float)
            n_steps = len(parameters)
            if parameters.ndim != 2 or parameters.shape[1] != self.n_parameters:
                raise ValueError(f"each step takes {self.n_parameters} parameters")
        states = np.zeros((n_steps, self.n_states))
        return self.flown(states, library.symawe_fly, n_steps, duration, parameters, states)

    @property
    def flight_time(self):
        """The time [s] of the flight since its start."""
        return library.symawe_flight_time(self.handle)

    def keep_log(self, *fields):
        """Keep a `Log` of the flight from here on, empty at first and whenever a flight starts:
        the time, the state and the `fields` after every step, each as it is at the new state
        with what the step held; without `fields`, every property that a model works out. It
        stays when a step fails."""
        names = (c_char_p * len(fields))(*(field.encode() for field in fields))
        library.symawe_keep_log(self.handle, names if fields else None, len(fields))
        return self.log

    @property
    def log(self):
        """The `Log` that the model keeps, without steps unless `keep_log` began one."""
        return Log(library.symawe_log_of(self.handle), self)

    def save_flight(self, path):
        """Write where the flight is as a JSON file: a file of `save_state` that also holds the
        constants, the time, the wing's circulation and whatever else going on depends on."""
        Path(path).write_text(taken(library.symawe_write_flight(self.handle)), encoding="utf-8")

    def load_flight(self, path):
        """Put the model where a file of `save_flight` says, refused unless it is of the same
        fields and components. It flies on as the model that wrote it would have, to the last
        bit; its log stays as it is."""
        library.symawe_read_flight(self.handle, Path(path).read_bytes())

    @property
    def aero_solve(self):
        """When a step solves what it holds of the aerodynamics: "now", "lagged" or "threaded"."""
        return self.AERO_SOLVES[library.symawe_aero_solve_of(self.handle)]

    @aero_solve.setter
    def aero_solve(self, when):
        if when not in self.AERO_SOLVES:
            raise ValueError(f"aero_solve is one of {self.AERO_SOLVES}")
        library.symawe_set_aero_solve(self.handle, self.AERO_SOLVES.index(when))

    def snapshot_aero(self):
        """Take the state the flight is at and the model's own numbers as what `solve_aero`
        starts from."""
        library.symawe_snapshot_aero(self.handle)

    def solve_aero(self):
        """What a step holds of the wing's aerodynamics, solved at the snapshot. It works in
        memory of its own, so another thread may call it while the model flies on."""
        solved = np.zeros(library.symawe_n_solved(self.handle))
        library.symawe_solve_aero(self.handle, solved)
        return solved

    def use_aero(self, solved):
        """Let the next step go by what `solve_aero` gave in place of a solve of its own."""
        solved = np.ascontiguousarray(solved, float)
        if solved.shape != (library.symawe_n_solved(self.handle),):
            raise ValueError("these are not the numbers of a solve of this model")
        library.symawe_use_aero(self.handle, solved)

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


class RightHandSide:
    """The rate x' = f(x) of a `model` with its own parameters, and its Jacobian, as the solvers
    of scipy take them: `solve_ivp(side.rate, span, x, method="BDF", jac=side.jacobian)`.

    What the model holds over a step, the wing's circulation above all, is `solved` at every
    call, or stays as `refresh` last found it. The state of the model itself stays as it is.
    """

    def __init__(self, model, solved=False):
        self.model, self.solved = model, solved
        pattern = SparseMatrix()
        library.symawe_jacobian_pattern(model.handle, solved, byref(pattern))
        starts = np.ctypeslib.as_array(pattern.column_start, (model.n_states + 1,)).copy()
        self.pattern = (np.ctypeslib.as_array(pattern.row, (starts[-1],)).copy(), starts)

    def refresh(self, x):
        """Find what the model holds anew, at the state `x`."""
        library.symawe_refresh(self.model.handle, self.model.checked_state(x))

    def rate(self, t, x):
        """The rate of the state at `x`; it does not depend on the time `t`."""
        rate = np.empty(self.model.n_states)
        library.symawe_rate(self.model.handle, self.model.checked_state(x), self.solved, rate)
        return rate

    def jacobian(self, t, x):
        """The Jacobian of the rate at `x`, a scipy sparse matrix always of one pattern."""
        values = np.empty(len(self.pattern[0]))
        library.symawe_jacobian(self.model.handle, self.model.checked_state(x), self.solved,
                                values)
        return sp.csc_matrix((values, *self.pattern), (self.model.n_states,) * 2)


def checked_vector(values, count, what):
    """`values` as a contiguous vector of `count` doubles, or None."""
    if values is None:
        return None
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
