"""The functions of `VSM.core.utils` for curved bound vortices: the order and shape of their arrays,
their arguments and what they refuse."""

import inspect
from pathlib import Path

import numpy as np
import pytest

from VSM.core import utils
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.WingGeometry import Wing
from VSM.core import library
from VSM.core.Panel import row_of

_alpha = np.radians(np.linspace(-25, 25, 101))
INVISCID = np.column_stack((_alpha, 2 * np.pi * _alpha, 0 * _alpha, 0 * _alpha))


def _arc(n_panels, radius=4.0, half_angle_deg=55.0):
    """Circular-arc wing (kite-like anhedral), constant chord 1 along x."""
    wing = Wing(n_panels=n_panels, spanwise_panel_distribution="uniform")
    for th in np.radians(np.linspace(-half_angle_deg, half_angle_deg, n_panels + 1)):
        le = np.array([0.0, radius * np.sin(th), radius * np.cos(th)])
        wing.add_section(le, le + np.array([1.0, 0.0, 0.0]), INVISCID)
    body = BodyAerodynamics([wing], leg_direction="rib")
    body.va_initialize(10.0, 8.0, 0.0)
    return body


REFERENCE = np.load(Path(__file__).parent / "data" / "curved_bound_reference.npz")
ARGUMENTS = ("eval_points", "bound_point_1", "bound_point_2", "TE_point_1", "TE_point_2",
             "chord_dir", "chords", "va_norm", "ac_fraction", "core_radius_fraction", "strip_x",
             "strip_w")


def arguments_of(case):
    stored = {name: REFERENCE[f"{case}/{name}"] for name in ARGUMENTS}
    return {name: value.item() if value.size == 1 else value for name, value in stored.items()}


@pytest.mark.parametrize("case", ["arc", "arc_forward"])
def test_the_correction_of_given_rings_is_that_of_vsm_2_3_0(case):
    """For panels in either order, as rows of the matrix of each axis."""
    correction = utils.assemble_curved_bound_correction_AIC(*arguments_of(case).values())
    expected = REFERENCE[f"{case}/correction"].reshape(correction.shape)
    assert correction.shape == (3, 8, 8)
    np.testing.assert_allclose(correction, expected, rtol=1e-9, atol=1e-13)


def test_the_correction_takes_the_arguments_of_vsm_2_3_0_by_name():
    given = arguments_of("arc")
    np.testing.assert_array_equal(
        utils.assemble_curved_bound_correction_AIC(**given),
        utils.assemble_curved_bound_correction_AIC(*given.values()))
    assert list(inspect.signature(utils.assemble_curved_bound_correction_AIC).parameters) \
        == list(ARGUMENTS)


def test_the_strips_of_a_thin_airfoil_are_those_of_vsm_2_3_0():
    stations, weights = utils.thin_airfoil_strips()
    np.testing.assert_allclose(stations, REFERENCE["strips/24/x"], rtol=1e-14)
    np.testing.assert_allclose(weights, REFERENCE["strips/24/w"], rtol=1e-14)


def test_the_solver_spreads_the_bound_vorticity_over_the_strips_of_thin_airfoil_strips():
    row = row_of(_arc(8).panels)
    given = (row["aero_centre"], row["bound_1"], row["bound_2"], row["te_1"], row["te_2"],
             row["x"], row["chord"], np.full(8, 20.0), 0.25, 0.05)
    np.testing.assert_allclose(
        utils.assemble_curved_bound_correction_AIC(*given, *utils.thin_airfoil_strips()),
        library.curved_bound_induction(row, 20.0 * row["x"], 0.25, 0.05), rtol=1e-9, atol=1e-12)


def test_weights_that_are_not_shares_of_the_vorticity_are_refused():
    given = arguments_of("arc")
    given["strip_w"] = 2 * given["strip_w"]
    with pytest.raises(ValueError, match="add up to 1"):
        utils.assemble_curved_bound_correction_AIC(**given)
