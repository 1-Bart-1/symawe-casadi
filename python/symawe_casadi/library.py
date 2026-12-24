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


def array_of(number, name):
    """The type of an argument that takes a contiguous array of `number`s."""

    class Array:
        @staticmethod
        def from_param(array):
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
        "read_system": (handle, c_char_p, c_char_p, c_char_p),
        "free_system": (None, handle),
        "write_system": (c_void_p, handle, c_char_p),
        "free_text": (None, c_void_p),
        "split_lines": (c_int, handle, c_int),
        "split_tubes": (c_int, handle, c_int),
        "remove_wing": (c_int, handle),
        "count": (c_int, handle, c_char_p),
        "name": (c_char_p, handle, c_char_p, c_int),
        "default_vortex_settings": (VortexSettings,),
        "build_model": (handle, handle, settings),
        "copy_model": (handle, handle),
        "free_model": (None, handle),
        "n_states": (c_int, handle),
        "n_parameters": (c_int, handle),
        "initial_state": (c_int, handle, doubles),
        "initial_parameters": (c_int, handle, doubles),
        "n_fields": (c_int, handle),
        "field_name": (c_char_p, handle, c_int),
        "field_shape": (c_int, handle, c_char_p, *[POINTER(c_int)] * 3),
        "free_points": (c_int, handle, ints),
        "segment_points": (c_int, handle, ints),
        "segment_winches": (c_int, handle, ints),
        "n_tubes": (c_int, handle),
        "tube_bodies": (c_int, handle, ints),
        "evaluate": (c_int, handle, doubles, doubles),
        "read_field": (c_int, handle, c_char_p, doubles),
        "linearize": (c_int, handle, doubles, doubles, *[POINTER(SparseMatrix)] * 2),
        "find_trim": (c_int, handle, doubles, doubles, c_double, doubles),
        "start": (c_int, handle, doubles, c_double, c_double),
        "fly": (c_int, handle, c_int, c_double, doubles, doubles),
        "set_timed": (None, handle, c_int),
        "flight_statistics": (Statistics, handle),
        "build_wing": (handle, c_int, c_int, *[doubles] * 4, settings),
        "free_wing": (None, handle),
        "solve_wing": (c_int, handle, *[doubles] * 6),
        "wing_sensitivity": (c_int, handle, doubles),
        "wing_coefficients": (c_int, handle, c_double, doubles, c_double, doubles, doubles),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(loaded, f"symawe_{name}")
        function.restype, function.argtypes = result, arguments
        if name not in ("last_error", "default_vortex_settings") and result is not None \
                and result is not Statistics:
            function.errcheck = checked
    return loaded


library = load()
