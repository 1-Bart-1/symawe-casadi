"""Answers of the Python packages `neuralfoil`, `aerosandbox` and VSM on airfoils.

    python vsm/reference/airfoil_reference.py <src of Vortex-Step-Method>

Writes airfoil_python.npz, which tests/cpp/test_airfoil.cpp holds the C++ library to.
"""

import sys
from pathlib import Path

import neuralfoil
import numpy as np
from aerosandbox import Airfoil
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_kulfan_coordinates,
    get_kulfan_parameters,
    get_NACA_coordinates,
)

sys.path.insert(0, sys.argv[1])
from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics

SIZES = ["xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge"]
N_CASES = 5

reference = {}


def airfoil_of(kulfan):
    """The numbers of an airfoil in the order of the C interface."""
    return np.concatenate(
        [
            kulfan["upper_weights"],
            kulfan["lower_weights"],
            [kulfan["leading_edge_weight"], kulfan["TE_thickness"]],
        ]
    )


def add_network_cases():
    random = np.random.default_rng(15)
    kulfan = {
        "upper_weights": 0.18 + 0.05 * random.standard_normal((8, N_CASES)),
        "lower_weights": -0.08 + 0.05 * random.standard_normal((8, N_CASES)),
        "leading_edge_weight": 0.1 * random.standard_normal(N_CASES),
        "TE_thickness": 0.01 * random.random(N_CASES),
    }
    flow = {
        "alpha": np.array([-15.0, -2.0, 3.0, 9.0, 24.0]),
        "Re": np.array([2e5, 1e6, 3e6, 8e6, 5e5]),
        "n_crit": np.array([9.0, 4.0, 9.0, 12.0, 7.0]),
        "xtr_upper": np.array([1.0, 0.05, 1.0, 0.3, 0.6]),
        "xtr_lower": np.array([1.0, 0.05, 0.5, 1.0, 0.2]),
    }
    reference["airfoils"] = np.vstack([np.atleast_2d(rows) for rows in kulfan.values()])
    reference["flow"] = np.vstack(list(flow.values()))
    for size in SIZES:
        answer = neuralfoil.get_aero_from_kulfan_parameters(kulfan, model_size=size, **flow)
        reference[size] = np.vstack(list(answer.values()))


def add_fits():
    thick = {
        "upper_weights": np.linspace(0.2, 0.3, 8),
        "lower_weights": np.linspace(-0.1, 0.05, 8),
        "leading_edge_weight": 0.1,
    }
    contours = {
        "naca": get_NACA_coordinates("naca2412", n_points_per_side=60),
        "blunt": get_kulfan_coordinates(**thick, TE_thickness=0.01, n_points_per_side=60),
        "crossed": get_kulfan_coordinates(**thick, TE_thickness=-0.004, n_points_per_side=60),
    }
    for name, contour in contours.items():
        reference[f"{name}_contour"] = contour
        unit = Airfoil(name=name, coordinates=contour).normalize().coordinates
        unit[:, 0] = unit[:, 0].clip(0, 1)  # as the library does with nodes beyond the chord
        fit = get_kulfan_parameters(unit, normalize_coordinates=False)
        reference[f"{name}_fit"] = airfoil_of(fit)


def add_breukels():
    polar = AirfoilAerodynamics.from_yaml_entry(
        "breukels_regression", {"t": 0.11, "kappa": 0.08}, alpha_range=[-40, 40, 2.5]
    )
    reference["breukels"] = polar.to_polar_array()


add_network_cases()
add_fits()
add_breukels()
np.savez(Path(__file__).parent / "airfoil_python.npz", **reference)
