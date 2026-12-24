"""The compiled library's C interface, `include/symawe_casadi.h`, declared for ctypes."""

import ctypes
from ctypes import POINTER, c_char_p, c_double, c_int, c_long, c_void_p
from importlib import resources

import numpy as np


class LibraryError(RuntimeError):
    """What the library reports of a call that failed."""


class VortexSettings(ctypes.Structure):
    """How a wing's circulation is solved, by relaxed fixed-point iteration.

    `relaxation` is the factor of each update, `rtol` the unrelaxed change to stop at over the
    largest circulation, and `core_fraction` the core radius of a bound vortex over its length.
    What is not given takes the library's default.
    """

    _fields_ = [("relaxation", c_double), ("rtol", c_double), ("max_iterations", c_int),
                ("core_fraction", c_double)]

    def __init__(self, **given):
        defaults = library.symawe_default_vortex_settings()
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
    largest load left unbalanced, `residual` [N], [N m].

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
    """How a model is flown, from the settings until it is changed: the bounds `abs_tol` and
    `rel_tol` of the local error of every state, the steps per second `sample_freq` [Hz] and the
    time `sim_time` [s] of a simulation."""

    _fields_ = [(name, c_double) for name in ("abs_tol", "rel_tol", "sample_freq", "sim_time")]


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
    path = resources.files(__package__).joinpath("libsymawe_casadi.so")
    with resources.as_file(path) as file:
        loaded = ctypes.CDLL(str(file))
    doubles, ints = array_of(float, "doubles"), array_of(np.intc, "ints")
    handle, settings = c_void_p, POINTER(VortexSettings)
    signatures = {
        "last_error": (c_char_p,),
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
        "build_model": (handle, handle, settings),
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
        "steer": (c_int, handle, doubles, c_char_p, c_double, doubles),
        "find_steady_state": (c_int, handle, doubles, doubles, c_double, c_double, doubles),
        "reposition": (c_int, handle, c_char_p, c_int, doubles),
        "simulate": (c_int, handle, doubles, doubles, c_int, c_double, doubles, c_double, c_int,
                     c_char_p, doubles),
        "check_run": (c_void_p, handle, doubles, doubles),
        "segment_stretch_stats": (c_int, handle, doubles, doubles, doubles, ints),
        "write_state": (c_void_p, handle, doubles, doubles),
        "read_state": (c_int, handle, c_char_p, doubles, doubles),
        "project_file": (c_void_p, c_char_p, c_char_p),
        "tube_mass": (c_double, c_double, c_double, c_double),
        "run": (POINTER(RunSettings), handle),
        "start": (c_int, handle, doubles, c_double, c_double, c_int),
        "fly": (c_int, handle, c_int, c_double, doubles, doubles),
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
        if name not in ("last_error", "default_vortex_settings") and result is not None \
                and result is not Statistics:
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
