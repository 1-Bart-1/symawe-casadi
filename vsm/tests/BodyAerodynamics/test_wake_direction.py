"""The frozen wake of every ring follows that panel's own apparent velocity:
identical to the classical straight wake in a uniform inflow, locally aligned
under body rates or a distributed inflow."""
import numpy as np
import pytest
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.WingGeometry import Wing


def _wing(n_panels=12, span=8.0):
    alpha = np.radians(np.linspace(-25, 25, 101))
    polar = np.column_stack((alpha, 2 * np.pi * alpha, 0 * alpha, 0 * alpha))
    wing = Wing(n_panels=n_panels, spanwise_panel_distribution="uniform")
    for y in np.linspace(-span / 2, span / 2, n_panels + 1):
        wing.add_section(np.array([0.0, y, 0.0]), np.array([1.0, y, 0.0]), polar)
    return BodyAerodynamics([wing])


def _va_arrays(body):
    va = np.array([p.va for p in body.panels], dtype=float)
    norm = np.linalg.norm(va, axis=1)
    return norm, va / norm[:, None]


def test_wakes_follow_each_panel_apparent_velocity():
    body = _wing()
    for rates in (np.zeros(3), np.array([0.0, 0.0, 0.3])):
        body.va_initialize(10.0, 5.0, 0.0, body_rates=rates)
        units = np.array([panel.filaments[3].end for panel in body.panels])
        np.testing.assert_allclose(units, _va_arrays(body)[1])
        angle = np.degrees(np.arccos(np.clip(units[0] @ units[-1], -1.0, 1.0)))
        assert (angle > 0.5) == np.any(rates)


def test_wake_directions_reject_non_positive_speed():
    body = _wing(4)
    body.va_initialize(10.0, 5.0, 0.0)
    norm, unit = _va_arrays(body)
    norm = norm.copy()
    norm[1] = 0.0
    with pytest.raises(ValueError):
        body.compute_AIC_matrices("VSM", 0.05, norm, unit)
