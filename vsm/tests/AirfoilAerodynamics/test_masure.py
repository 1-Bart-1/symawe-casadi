"""Airfoils of type `masure_regression`, which LeadingFoil evaluates."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics
from VSM.core.BodyAerodynamics import BodyAerodynamics

V3 = Path(__file__).parents[2] / "data/TUDELFT_V3_KITE/CAD_derived_geometry"
PROFILE = {"t": 0.1, "eta": 0.2, "kappa": 0.1, "delta": -2, "lambda": 0.2, "phi": 0.65}


def polar(profile, alpha_range=(-5, 15, 10), reynolds=5e6):
    return AirfoilAerodynamics.from_yaml_entry("masure_regression", profile, alpha_range,
                                               reynolds)


def test_it_has_the_coefficients_of_leadingfoil():
    found = polar(PROFILE).to_polar_array()
    np.testing.assert_allclose(found[:, 0], np.deg2rad([-5, 5, 15]))
    np.testing.assert_allclose(  # of LeadingFoil.jl
        found[:, 1:], [[-0.10242865, 0.0593004, 0.03607905], [1.071059, 0.01684575, -0.09063102],
                       [1.96585613, 0.05074344, -0.08730754]], atol=2e-6)


def test_it_warns_of_airfoils_unlike_those_of_the_training():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        polar(PROFILE)
        polar(PROFILE, alpha_range=(60, 90, 10))  # stalled, but the airfoil is a known one
    with pytest.warns(UserWarning, match="not trained on airfoils like"):
        polar(PROFILE | {"phi": 0.25})


def test_the_tension_of_the_leading_edge_may_be_left_out():
    without = {name: value for name, value in PROFILE.items() if name != "phi"}
    np.testing.assert_array_equal(polar(without).to_polar_array(),
                                  polar(PROFILE).to_polar_array())


def test_a_wing_of_such_airfoils_needs_no_downloaded_models():
    body = BodyAerodynamics.instantiate(
        n_panels=18, file_path=V3 / "aero_geometry_CAD_masure_regression.yaml")
    assert len(body.panels) == 18
    assert all(panel.compute_cl(np.deg2rad(6)) > 0.5 for panel in body.panels)
