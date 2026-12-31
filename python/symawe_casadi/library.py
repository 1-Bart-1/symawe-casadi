"""The compiled library's C interface, `include/symawe_casadi.h`, declared for ctypes."""

import ctypes
from ctypes import POINTER, c_char_p, c_double, c_int, c_long, c_void_p
from importlib import resources
import sys

import numpy as np


LIBRARY_KIND = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
"""What a shared library's file name ends in on this system."""


class LibraryError(RuntimeError):
    """What the library reports of a call that failed."""


class FlightFailed(LibraryError):
    """A step of a flight failed, for the reason the library gives. `states` holds the states
    after the steps before it, a row each; the model is where that step began."""

    def __init__(self, message, states):
        super().__init__(message)
        self.states = states


class VortexSettings(ctypes.Structure):
    """How a wing's circulation is solved.

    `relaxation` is the factor of each update of the relaxed loop, 0 for 0.8 of the largest that is
    stable in attached flow, `rtol` the unrelaxed change to stop at over the largest circulation or
    `smallest_circulation` [m^2/s], and `core_fraction` the core radius of a bound vortex over its
    length. `loop` is 0 for relaxed fixed-point iteration, 1 for the same accelerated (Anderson,
    mixing `anderson_depth` updates and taking the share `anderson_mixing` of that) and 2 for
    Newton's method (of `newton_iterations` and a `pseudo_time_step` where it stalls, which may also
    stop at a change of `atol` [m^2/s] on top of `rtol`), both with a relaxation of 0.03 as in
    VortexStepMethod.jl; with `anderson_falls_back` or `newton_falls_back` the relaxed loop follows
    where they fail, and a relaxed loop that fails runs once more with half the relaxation or the
    stable one. What a loop finds counts only where every panel induces less than the inflow it
    meets. A loop stops where the change has not fallen by the share `improvement` in `patience`
    iterations, 0 for never. `viscosity` is the factor of the artificial viscosity along the span
    where a panel is past stall, 0 for none. A solve starts from the circulation of the last one
    unless `from_last` is 0, and with `elliptic_start` one from no circulation starts from an
    elliptic one. With `lifting_line` the panels see the flow at their aerodynamic centres, of the
    trailed vortices alone, and with `correct_aoa` the forces turn by the angle of attack at the
    aerodynamic centres, in the flow of the curved bound vortex as well. With `leg_force` the
    vortices' legs from the bound vortex to the trailing edge carry their force, and in air of the
    dynamic viscosity `span_friction` [Pa s], unless that is 0, the flow along the span adds to the
    friction of the panels. What is not given takes the library's default, or with `of` a system
    what the `solver_settings` of the VortexStepMethod settings of its wing `wing`, from 0, say:
    without one, of the first wing that has a mesh.
    """

    _fields_ = [("relaxation", c_double), ("rtol", c_double), ("max_iterations", c_int),
                ("core_fraction", c_double), ("loop", c_int), ("viscosity", c_double),
                ("elliptic_start", c_int), ("lifting_line", c_int), ("correct_aoa", c_int),
                ("smallest_circulation", c_double), ("patience", c_int),
                ("improvement", c_double), ("anderson_depth", c_int),
                ("anderson_mixing", c_double), ("anderson_falls_back", c_int),
                ("newton_iterations", c_int), ("pseudo_time_step", c_double),
                ("newton_falls_back", c_int), ("atol", c_double), ("from_last", c_int),
                ("leg_force", c_int),
                ("span_friction", c_double)]

    def __init__(self, of=None, wing=None, **given):
        defaults = (library.symawe_vortex_settings_of(of.handle, -1 if wing is None else wing)
                    if of else library.symawe_default_vortex_settings())
        super().__init__(*(given.pop(name, getattr(defaults, name))
                           for name, _ in self._fields_))
        if given:
            raise TypeError(f"VortexSettings has no {', '.join(given)}")


class EquilibriumSettings(ctypes.Structure):
    _fields_ = [("hold_pose", c_int), ("base_point", c_char_p), ("flying", c_int),
                ("turn_rate", c_double), ("branch", c_char_p), ("rtol", c_double),
                ("max_iterations", c_int)]


class Equilibrium(ctypes.Structure):
    """How `Model.find_equilibrium` went: whether it `converged`, its Newton `iterations` and the
    largest load left unbalanced, `residual` [N], [N m]; and what holds one kite there.

    The pose is held against the `moment` [N m] about the base point, of which steering has to
    supply the `steering_moment` about the tether. The kite's centre of mass has the `velocity`
    [m/s], and the `sideslip` [rad] is from where a flying wing's nose points to its course, else
    not a number."""

    _fields_ = [("converged", c_int), ("iterations", c_int), ("residual", c_double),
                ("moment", c_double * 3), ("velocity", c_double * 3),
                ("steering_moment", c_double), ("sideslip", c_double)]


class Property(ctypes.Structure):
    TYPES = (float, bool, int)
    _fields_ = [("numbers", POINTER(c_double)), ("size", c_int), ("count", c_int),
                ("kind", c_int), ("refusal", c_char_p)]


class RunSettings(ctypes.Structure):
    """How a model is flown, from the settings until it is changed: the tolerances `abs_tol`
    and `rel_tol` of every state, the steps per second `sample_freq` [Hz] and the time `sim_time`
    [s] of a simulation.

    The steps from the next on are those of the `solver`, one of `SOLVERS`: "BDF", backward
    differentiation formulas of order one to five, "Rodas5P", a Rosenbrock method of order five,
    or "Euler", implicit Euler steps of `fixed_step` [s] that hardly damp motions slower than
    20 Hz, for flights that are watched live. The tolerances bound the error of a step of
    Rodas5P, and a tenth of them that of BDF; Euler steps go by none.

    A step solves what it holds of the wing's aerodynamics where it is the first of its flight
    or `aero_interval` steps after the last that did, 0 for never again; others go by that last
    solve. So does, with `aero_keep_last`, a step whose solve fails, with a `FlightWarning` once
    a flight. From a mean apparent wind of `min_wind` [m/s] on a wing has all of its wake, below
    half of it none, and no forces where it holds them, and in between a share that rises
    smoothly."""

    _fields_ = [(name, c_double) for name in ("abs_tol", "rel_tol", "sample_freq", "sim_time",
                                              "aero_interval", "aero_keep_last", "min_wind",
                                              "solver_number", "fixed_step")]
    SOLVERS = ("BDF", "Rodas5P", "Euler")

    @property
    def solver(self):
        """What steps the flight, one of `SOLVERS`."""
        return self.SOLVERS[int(self.solver_number)]

    @solver.setter
    def solver(self, name):
        if name not in self.SOLVERS:
            raise ValueError(f"solver is one of {self.SOLVERS}")
        self.solver_number = self.SOLVERS.index(name)


class FlightWarning(UserWarning):
    """What a model warns of as it flies, once a flight for each kind of thing."""


class LivePanel(ctypes.Structure):
    _fields_ = [("panel", c_int)]
    _fields_ += [(name, c_double) for name in
                 ("alpha", "reynolds", "confidence", "n_crit", "xtr_upper", "xtr_lower")]
    _fields_ += [("n_nodes", c_int), ("n_samples", c_int)]


class TubeLaw(ctypes.Structure):
    """How one mode of an inflated tube, its torsion or its bending, resists its strain [1/m]:
    with the `rigidity` [N m²] as it begins to deform, softening up to a moment of the `limit`
    [N m] as its `softening` says: `none`, `arctangent`, which passes the limit by pi/2,
    `exponential`, or `power`, linear up to the moment `knee`, from where its lack to the limit
    decays with the `exponent`, at first at `knee_slope` over the curvature of the knee.

    Called with strains it gives the rigidity there, the moment over the strain. `as_map` is
    the law as the `torsion_law` or `bending_law` of a tube in a structure document takes it."""

    SOFTENINGS = ("none", "arctangent", "exponential", "power")
    _fields_ = [("rigidity", c_double), ("kind", c_int), ("limit", c_double),
                ("knee", c_double), ("exponent", c_double), ("knee_slope", c_double)]

    @property
    def softening(self):
        return self.SOFTENINGS[self.kind]

    def as_map(self):
        return {"softening": self.softening,
                **{name: getattr(self, name) for name, _ in self._fields_[2:]}}

    def moment(self, strain):
        """The moment [N m] at each `strain` [1/m]."""
        strains = np.ascontiguousarray(strain, float)
        moments = np.empty(strains.size)
        library.symawe_tube_law_moment(self, strains.size, strains.ravel(), moments)
        return moments.reshape(strains.shape)[()]

    def __call__(self, strain):
        strains = np.asarray(strain, float)
        with np.errstate(invalid="ignore"):
            return np.where(strains == 0, self.rigidity, self.moment(strains) / strains)[()]

    def __repr__(self):
        return f"TubeLaw(rigidity={self.rigidity}, {self.as_map()})"


class SparseMatrix(ctypes.Structure):
    _fields_ = [("n_rows", c_int), ("n_columns", c_int), ("column_start", POINTER(c_int)),
                ("row", POINTER(c_int)), ("value", POINTER(c_double))]


class Statistics(ctypes.Structure):
    _fields_ = [(name, c_long) for name in
                ("rates", "jacobians", "factorizations", "steps", "rejected")]
    _fields_ += [(f"{part}_seconds", c_double) for part in
                 ("right_hand_side", "jacobian", "factorization", "solve", "circulation",
                  "total")]


def checked(result, function, arguments):
    """`result` of a call, or the library's message raised where it says that it failed."""
    if result is None or result == -1:
        raise LibraryError(library.symawe_last_error().decode())
    return result


def taken(text):
    """A text that the library handed over, as a string."""
    try:
        return ctypes.cast(text, c_char_p).value.decode()
    finally:
        library.symawe_free_text(text)


def array_of(number, name):
    """The type of an argument that takes a contiguous array of `number`s, or None."""

    class Array:
        @staticmethod
        def from_param(array):
            if array is None:
                return None
            if array.dtype != number or not (array.flags.c_contiguous
                                             or array.flags.f_contiguous):
                raise TypeError(f"the library takes a contiguous array of {name}")
            return array.ctypes.data_as(c_void_p)

    return Array


def load():
    """The library beside this file, its functions declared."""
    path = resources.files(__package__).joinpath(f"libsymawe_casadi.{LIBRARY_KIND}")
    with resources.as_file(path) as file:
        loaded = ctypes.CDLL(str(file))
    doubles, ints = array_of(float, "doubles"), array_of(np.intc, "ints")
    handle, settings = c_void_p, POINTER(VortexSettings)
    signatures = {
        "last_error": (c_char_p,),
        "definition": (c_char_p, c_char_p),
        "add_laws": (c_int, c_void_p),
        "read_system": (handle, c_char_p, c_char_p, c_char_p, c_int),
        "free_system": (None, handle),
        "write_system": (c_void_p, handle, c_char_p),
        "free_text": (None, c_void_p),
        "add_mesh": (c_int, handle, c_char_p, c_char_p, c_char_p),
        "add_project_mesh": (c_int, handle, c_char_p, c_char_p),
        "split_lines": (c_int, handle, c_int),
        "split_tubes": (c_int, handle, c_int),
        "remove_wing": (c_int, handle),
        "use_live_polars": (c_int, handle, c_char_p, c_char_p),
        "place": (c_int, handle, c_char_p),
        "count": (c_int, handle, c_char_p),
        "name": (c_char_p, handle, c_char_p, c_int),
        "ends": (c_int, handle, c_char_p, c_int, ints),
        "n_properties": (c_int, c_char_p),
        "property_name": (c_void_p, c_char_p, c_int),
        "n_own_properties": (c_int, c_void_p, c_char_p, c_int),
        "own_property_name": (c_void_p, c_void_p, c_char_p, c_int, c_int),
        "find_property": (c_int, handle, c_char_p, c_int, c_char_p, POINTER(Property)),
        "default_vortex_settings": (VortexSettings,),
        "vortex_settings_of": (VortexSettings, handle, c_int),
        "build_model": (handle, handle, settings, c_int),
        "copy_model": (handle, handle),
        "free_model": (None, handle),
        "model_system": (handle, handle),
        "n_states": (c_int, handle),
        "n_parameters": (c_int, handle),
        "initial_state": (c_int, handle, doubles),
        "present_state": (c_int, handle, doubles),
        "parameters": (c_int, handle, doubles),
        "n_fields": (c_int, handle),
        "field_name": (c_char_p, handle, c_int),
        "field_shape": (c_int, handle, c_char_p, *[POINTER(c_int)] * 3),
        "column_name": (c_char_p, handle, c_char_p, c_int),
        "wing_columns": (c_int, handle, c_int, c_char_p, POINTER(c_int)),
        "free_points": (c_int, handle, ints),
        "evaluate": (c_int, handle, doubles, doubles),
        "read_field": (c_int, handle, c_char_p, doubles),
        "linearize": (c_int, handle, doubles, doubles, POINTER(c_char_p), c_int,
                      *[POINTER(SparseMatrix)] * 2),
        "rate": (c_int, handle, doubles, c_int, doubles),
        "refresh": (c_int, handle, doubles),
        "holds_anything": (c_int, handle),
        "jacobian_pattern": (c_int, handle, c_int, POINTER(SparseMatrix)),
        "jacobian": (c_int, handle, doubles, c_int, doubles),
        "find_equilibrium": (c_int, handle, doubles, doubles, POINTER(EquilibriumSettings),
                             doubles, POINTER(Equilibrium)),
        "steer": (c_int, handle, doubles, c_char_p, c_int, c_double, doubles),
        "find_steady_state": (c_int, handle, doubles, doubles, c_double, c_double, doubles),
        "reposition": (c_int, handle, c_char_p, c_int, doubles),
        "simulate": (c_int, handle, doubles, doubles, c_int, c_double, doubles, c_double, c_int,
                     c_char_p, c_int, doubles),
        "check_run": (c_void_p, handle, doubles, doubles),
        "segment_stretch_stats": (c_int, handle, doubles, doubles, doubles, ints),
        "write_state": (c_void_p, handle, doubles, doubles),
        "read_state": (c_int, handle, c_char_p, doubles, doubles),
        "project_file": (c_void_p, c_char_p, c_char_p),
        "convert_settings": (c_int, c_char_p, c_char_p, c_char_p, doubles,
                             *[POINTER(c_void_p)] * 3),
        "tube_lines": (c_int, handle, doubles, doubles, c_int, doubles),
        "tube_mass": (c_double, c_double, c_double, c_double),
        "tube_stiffness": (c_int, c_double, c_double, doubles, c_double, doubles),
        "tube_law": (c_int, c_char_p, c_int, c_double, c_double, doubles, c_double,
                     POINTER(TubeLaw)),
        "tube_law_moment": (c_int, POINTER(TubeLaw), c_int, doubles, doubles),
        "breukels_tip_force": (c_int, c_double, c_double, doubles, c_int, doubles, doubles),
        "breukels_collapse": (c_double, c_double, c_double, doubles),
        "plate_polar": (c_int, c_char_p, c_int, doubles, doubles, doubles),
        "frame_quaternion": (c_int, doubles, doubles, c_int, doubles),
        "run": (POINTER(RunSettings), handle),
        "start": (c_int, handle, doubles, c_double, c_double, c_int),
        "fly": (c_int, handle, c_int, c_double, doubles, doubles),
        "warnings": (c_void_p, handle),
        "check_live_polar": (c_int, handle, c_int, POINTER(LivePanel)),
        "live_contour": (c_int, handle, doubles, doubles),
        "live_coefficients": (c_int, handle, doubles, c_int, doubles),
        "n_stored": (c_int, handle),
        "steps_flown": (c_long, handle),
        "flight_time": (c_double, handle),
        "write_flight": (c_void_p, handle),
        "read_flight": (c_int, handle, c_char_p),
        "keep_log": (c_int, handle, POINTER(c_char_p), c_int),
        "log_of": (handle, handle),
        "log_n_steps": (c_int, handle),
        "log_n_fields": (c_int, handle),
        "log_field_name": (c_char_p, handle, c_int),
        "log_field_shape": (c_int, handle, c_char_p, *[POINTER(c_int)] * 2),
        "log_column_name": (c_char_p, handle, c_char_p, c_int),
        "log_time": (c_int, handle, doubles),
        "log_read": (c_int, handle, c_char_p, doubles),
        "write_log": (c_void_p, handle),
        "read_log": (handle, c_char_p),
        "free_log": (None, handle),
        "set_aero_solve": (c_int, handle, c_int),
        "aero_solve_of": (c_int, handle),
        "n_solved": (c_int, handle),
        "snapshot_aero": (c_int, handle),
        "solve_aero": (c_int, handle, doubles),
        "use_aero": (c_int, handle, doubles),
        "set_timed": (None, handle, c_int),
        "flight_statistics": (Statistics, handle),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(loaded, f"symawe_{name}")
        function.restype, function.argtypes = result, arguments
        if name not in ("last_error", "flight_time") \
                and result not in (None, Statistics, VortexSettings):
            function.errcheck = checked
    return loaded


library = load()
law_libraries = []


def cmake_dir():
    """The folder of the CMake package that a library of laws of one's own is built with:
    `cmake -Dsymawe_casadi_DIR=<folder>` lets its `find_package(symawe_casadi)` find it."""
    return str(resources.files(__package__).joinpath("cmake"))


def load_laws(path):
    """Let the structure documents read from now on name the laws of the library at `path`, one
    built as `examples/own_laws` is: a winch's under `model` of its `dynamics`, a line's as the
    `law` of its material, a tube's as its `model`, a rigid wing's as its `aero_mode`, that of a
    wing's panels as the `panel_law` of that."""
    laws = ctypes.CDLL(str(path))
    library.symawe_add_laws(ctypes.addressof(ctypes.c_char.in_dll(laws, "symawe_laws")))
    law_libraries.append(laws)
