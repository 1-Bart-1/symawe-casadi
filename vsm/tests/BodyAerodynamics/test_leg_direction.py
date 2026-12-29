"""`BodyAerodynamics(leg_direction=...)`: along the ribs, square to the quarter-chord line or along
the mean flow, which the legs then follow."""

import numpy as np
import pytest

from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.WingGeometry import Wing
from VSM.core.utils import perpendicular_leg_end_points

_alpha = np.radians(np.linspace(-25, 25, 101))
INVISCID = np.column_stack((_alpha, 2 * np.pi * _alpha, 0 * _alpha, 0 * _alpha))


def _straight(n, skew=0.0, **kw):
    wing = Wing(n_panels=n, spanwise_panel_distribution="uniform")
    for y in np.linspace(-4.0, 4.0, n + 1):
        wing.add_section(np.array([0.0, y, 0.0]), np.array([1.0, y + skew, 0.0]), INVISCID)
    body = BodyAerodynamics([wing], **{"leg_direction": "rib", **kw})
    body.va_initialize(20.0, 5.0, 0.0)
    return body


def _swept(n, sweep_deg, **kw):
    """Kinked swept wing, chord 1, ribs along the freestream."""
    wing = Wing(n_panels=n, spanwise_panel_distribution="uniform")
    for y in np.linspace(-4.0, 4.0, n + 1):
        x = abs(y) * np.tan(np.radians(sweep_deg))
        wing.add_section(np.array([x, y, 0.0]), np.array([x + 1.0, y, 0.0]), INVISCID)
    body = BodyAerodynamics([wing], **{"leg_direction": "rib", **kw})
    body.va_initialize(20.0, 5.0, 0.0)
    return body


def test_unknown_leg_direction_raises():
    with pytest.raises(ValueError):
        _straight(8, leg_direction="diagonal")


def test_perpendicular_legs_do_not_follow_skewed_ribs():
    body = _straight(20, skew=0.4, leg_direction="perpendicular")
    assert body.leg_direction == "perpendicular"
    for panel in body.panels:
        for bound, end in ((panel.bound_point_1, panel.TE_point_1),
                           (panel.bound_point_2, panel.TE_point_2)):
            assert np.allclose(end, [1.0, bound[1], 0.0], atol=1e-10)


def test_crossing_legs_raise():
    with pytest.raises(ValueError, match="cross|does not reach"):
        _swept(40, 60.0, leg_direction="perpendicular")


def test_leg_end_points_function_on_a_uniformly_swept_line():
    """On a line of constant sweep the legs are the plain perpendiculars."""
    sweep = np.radians(30.0)
    n = 10
    s = np.linspace(0.0, 5.0, n + 1)
    bound = np.column_stack((s * np.sin(sweep), s * np.cos(sweep), 0 * s))
    perp = np.array([np.cos(sweep), -np.sin(sweep), 0.0])
    te = bound + 0.75 * perp
    chord_dir = np.tile(perp, (n, 1))
    ends = perpendicular_leg_end_points(bound, te, chord_dir, np.ones(n), 0.25)
    assert np.allclose(ends, te, atol=1e-10)


def test_streamwise_legs_follow_the_inflow():
    """Setting a sideslip rebuilds the legs along the new apparent velocity."""
    body = _straight(16, skew=0.4, leg_direction="streamwise")
    te_0 = np.array([p.TE_point_1 for p in body.panels])
    body.va_initialize(20.0, 5.0, 15.0)
    te_1 = np.array([p.TE_point_1 for p in body.panels])
    bound = np.array([p.bound_point_1 for p in body.panels])
    legs = te_1 - bound
    # legs lie in the plane of the flat wing and point along the yawed flow
    assert np.allclose(legs[:, 2], 0.0, atol=1e-12)
    va = np.atleast_2d(body.va)[0]
    expected_yaw = np.degrees(np.arctan2(va[1], va[0]))
    yaw = np.degrees(np.arctan2(legs[:, 1], legs[:, 0]))
    assert np.allclose(yaw, expected_yaw, atol=1e-9)
    assert not np.allclose(te_0, te_1)


def test_streamwise_legs_fall_back_to_ribs_for_pure_rotation(caplog):
    """A body that only rotates has no mean inflow direction: the rib legs
    are used, with a warning, and the solve goes through."""
    import logging

    body = _straight(12, skew=0.4, leg_direction="streamwise")
    rib_te = np.array([p.corner_points[1] for p in body.panels])
    centre = np.mean([p.control_point for p in body.panels], axis=0)
    with caplog.at_level(logging.WARNING):
        body.va_initialize(Umag=0.0, angle_of_attack=0.0, side_slip=0.0,
                           body_rates=[0.3, -0.2, 0.1],
                           body_axis=[[0, 0, 1], [0, 1, 0], [1, 0, 0]],
                           reference_point=centre)
    assert any("rib legs" in m for m in caplog.messages)
    assert np.allclose(np.array([p.TE_point_1 for p in body.panels]), rib_te)
    # a proper inflow restores the streamwise legs
    body.va_initialize(20.0, 5.0, 0.0)
    assert not np.allclose(np.array([p.TE_point_1 for p in body.panels]), rib_te)
