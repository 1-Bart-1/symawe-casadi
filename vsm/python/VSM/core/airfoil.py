"""The compiled airfoil tools, `vsm_airfoil.h`: NeuralFoil and polynomial polars."""

import ctypes
import re
import weakref
from ctypes import byref, c_char_p, c_void_p
from functools import lru_cache
from pathlib import Path

import numpy as np

from .library import NO_DIRECTIONS, call, library, numbers

SIZE = 18
FOREMOST_TO_REAREST, TO_MIDDLE_OF_ENDS = range(2)
library.vsm_free_neuralfoil.restype = None
library.vsm_free_neuralfoil.argtypes = [c_void_p]


class AirfoilFlow(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in
                ("alpha", "reynolds", "n_crit", "xtr_upper", "xtr_lower")]


class AirfoilResponse(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in
                ("cl", "cd", "cm", "confidence", "xtr_upper", "xtr_lower", "theta_upper",
                 "theta_lower", "shape_factor_upper", "shape_factor_lower",
                 "edge_velocity_upper", "edge_velocity_lower")]


def find_networks():
    """The folder of the networks: beside an installed package, else in the source tree."""
    installed = Path(__file__).parents[1] / "neuralfoil"
    return installed if installed.is_dir() else Path(__file__).parents[3] / "data/neuralfoil"


class NeuralFoil:
    """The network `model_size`, "xxsmall" to "xxxlarge" (Sharpe and Hansman, NeuralFoil)."""

    def __init__(self, model_size="xlarge"):
        self.handle = c_void_p()
        call("vsm_load_neuralfoil", c_char_p(str(find_networks()).encode()),
             c_char_p(model_size.encode()), byref(self.handle))
        weakref.finalize(self, library.vsm_free_neuralfoil, self.handle)

    def evaluate(self, airfoil, alpha, reynolds, n_crit=9.0, xtr_upper=1.0, xtr_lower=1.0):
        """Coefficients and confidence by name of an `airfoil` (`fit`) at the angles `alpha`
        [rad]."""
        alpha = numbers(alpha)
        n = len(alpha)
        flow = [alpha, *(np.full(n, float(value))
                         for value in (reynolds, n_crit, xtr_upper, xtr_lower))]
        found = {name: np.zeros(n) for name in ("cl", "cd", "cm", "confidence")}
        call("vsm_evaluate_neuralfoil", self.handle, n,
             np.tile(np.asarray(airfoil, float), (n, 1)),
             byref(AirfoilFlow(*(array.ctypes.data for array in flow))),
             byref(AirfoilResponse(**{name: array.ctypes.data for name, array in found.items()})))
        return found

    def evaluate_contour(self, contour, alpha, reynolds, **flow):
        """As `evaluate` for a `contour` (nodes, 2) as it lies: the flow comes at `alpha` to the
        x axis and the moment is about a quarter of the unit chord."""
        unit, (x, y, chord, angle) = normalize(contour, TO_MIDDLE_OF_ENDS)
        found = self.evaluate(fit(unit, TO_MIDDLE_OF_ENDS), np.asarray(alpha) - angle,
                              reynolds * chord, **flow)
        ahead = x + 0.25 * chord * np.cos(angle) - 0.25
        above = y + 0.25 * chord * np.sin(angle)
        found["cm"] += found["cd"] * above - found["cl"] * ahead
        return found


@lru_cache(maxsize=None)
def network(model_size):
    """The network, read once."""
    return NeuralFoil(model_size)


def normalize(contour, chord=FOREMOST_TO_REAREST):
    """The contour with its chord from (0, 0) to (1, 0), and the x and y of the leading edge,
    chord and angle [rad] it had."""
    x, y = np.ascontiguousarray(np.asarray(contour, float).T)
    out, frame = np.zeros((2, len(x))), np.zeros(4)
    call("vsm_normalize_contour", len(x), x, y, chord, *out, frame)
    return out.T, frame


def fit(contour, chord=FOREMOST_TO_REAREST):
    """The class-shape weights of the airfoil closest to a contour."""
    x, y = np.ascontiguousarray(np.asarray(contour, float).T)
    airfoil = np.zeros(SIZE)
    call("vsm_fit_airfoil", len(x), x, y, (SIZE - 2) // 2, chord, airfoil, None)
    return airfoil


def read_contour(path):
    """The nodes (nodes, 2) of a .dat file: its lines of two numbers."""
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            row = [float(item) for item in re.split(r"[;,\s]+", line.strip())]
        except ValueError:
            continue
        if len(row) == 2:
            rows.append(row)
    if not rows:
        raise ValueError(f"there are no coordinates in {path}")
    return np.array(rows)


def breukels(t, kappa, alpha):
    """Breukels' regression for an inflated leading edge of diameter `t` and an airfoil of camber
    `kappa`: lift, drag and moment coefficient at `alpha` [rad]."""
    coefficients, found = np.zeros((3, 4)), np.zeros((3, len(alpha)))
    call("vsm_breukels_polynomial", float(t), float(kappa), coefficients)
    call("vsm_stalling_polynomial", len(alpha), NO_DIRECTIONS, 4, coefficients,
         float(np.deg2rad(20.0)), numbers(alpha), *found)
    return found
