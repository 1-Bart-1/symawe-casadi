"""What a body tells of its bridle lines and of the point it turns about."""

import numpy as np

from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver
from VSM.core.WingGeometry import Wing


def _body(with_bridle=True):
    alpha_rad = np.deg2rad(np.arange(-10.0, 31.0, 1.0))
    polar_data = np.column_stack(
        (
            alpha_rad,
            2 * np.pi * alpha_rad,
            np.full_like(alpha_rad, 0.01),
            np.zeros_like(alpha_rad),
        )
    )
    n_panels, span = 12, 8.0
    wing = Wing(n_panels=n_panels, spanwise_panel_distribution="uniform")
    for y in np.linspace(-span / 2, span / 2, n_panels + 1):
        wing.add_section(
            np.array([0.0, y, 6.0]), np.array([1.2, y, 6.0]), polar_data
        )
    # A bridle fanning from the origin (the confluence point) up to the wing,
    # i.e. spread along the rotation axis, where the wing's own inflow is a
    # poor proxy for any individual segment's.
    bridle = None
    if with_bridle:
        bridle = [
            [np.array([0.0, 0.0, 0.0]), np.array([0.0, y, 6.0]), 0.004]
            for y in (-3.0, -1.0, 1.0, 3.0)
        ]
    return BodyAerodynamics([wing], bridle_line_system=bridle)


def _solved(omega, reference_point=np.zeros(3)):
    body = _body()
    magnitude = float(np.linalg.norm(omega))
    body.va_initialize(
        Umag=15.0,
        angle_of_attack=6.0,
        side_slip=0.0,
        body_rates=magnitude,
        body_axis=(omega / magnitude) if magnitude > 0 else np.array([0.0, 0.0, 1.0]),
        reference_point=reference_point,
        rates_in_body_frame=True,
    )
    return body, Solver(reference_point=reference_point).solve(body)


def test_reference_point_is_stored_for_consumers():
    """Needed to evaluate the inflow anywhere else; used to live on the stack."""
    body = _body()
    assert np.allclose(body.reference_point, 0.0)
    body.va_initialize(Umag=10.0, angle_of_attack=4.0, reference_point=[0.0, 1.0, 2.0])
    assert np.allclose(body.reference_point, [0.0, 1.0, 2.0])


def test_reference_point_is_stored_even_without_body_rates():
    """It is not a property of the rotating branch, so it is set unconditionally."""
    body = _body()
    body.va_initialize(Umag=10.0, angle_of_attack=4.0, reference_point=[3.0, 0.0, 0.0])
    assert np.allclose(body.body_rates, 0.0)
    assert np.allclose(body.reference_point, [3.0, 0.0, 0.0])


def test_published_forces_are_one_row_per_segment():
    body, results = _solved(np.array([0.0, 0.1, -0.6]))
    forces = np.asarray(results["bridle_line_forces"], dtype=float)
    midpoints = np.asarray(results["bridle_line_midpoints"], dtype=float)
    assert forces.shape == (len(body._bridle_line_system), 3)
    assert midpoints.shape == forces.shape
    assert np.all(np.isfinite(forces))
    for line, midpoint in zip(body._bridle_line_system, midpoints):
        assert np.allclose(midpoint, 0.5 * (line[0] + line[1]))


def test_a_body_without_bridles_publishes_empty_arrays():
    body = _body(with_bridle=False)
    body.va_initialize(Umag=15.0, angle_of_attack=6.0)
    results = Solver().solve(body)
    assert len(np.asarray(results["bridle_line_forces"])) == 0
