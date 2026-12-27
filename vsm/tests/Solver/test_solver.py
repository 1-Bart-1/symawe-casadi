"""What this package adds to a solve; what a solve has to give is tested in C++."""

import numpy as np
import pytest

from VSM.core import library
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver
from VSM.core.WingGeometry import Wing


@pytest.fixture
def inviscid_polar_data():
    """Create inviscid polar data for testing."""
    alpha_deg = np.arange(-10, 31, 1)
    alpha_rad = np.deg2rad(alpha_deg)
    cl = 2 * np.pi * alpha_rad
    cd = np.zeros_like(alpha_rad)
    cm = np.zeros_like(alpha_rad)
    polar_data = np.column_stack((alpha_rad, cl, cd, cm))
    return polar_data


@pytest.fixture
def simple_wing(inviscid_polar_data):
    """Create a simple rectangular wing for testing."""
    wing = Wing(n_panels=4, spanwise_panel_distribution="uniform")

    # Add sections to create a rectangular wing
    sections = [
        ([0, -2, 0], [1, -2, 0]),  # Root left
        ([0, -1, 0], [1, -1, 0]),  # Mid left
        ([0, 0, 0], [1, 0, 0]),  # Center
        ([0, 1, 0], [1, 1, 0]),  # Mid right
        ([0, 2, 0], [1, 2, 0]),  # Root right
    ]

    for le, te in sections:
        wing.add_section(np.array(le), np.array(te), inviscid_polar_data)

    return wing


@pytest.fixture
def body_aero(simple_wing):
    """Create a BodyAerodynamics object for testing."""
    return BodyAerodynamics([simple_wing])


def _stalled_polar_data():
    """Synthetic polar with a genuine stall: thin-airfoil slope up to 10 deg,
    then a constant negative post-stall slope (-2 /rad). Constant small cd."""
    alpha_rad = np.deg2rad(np.arange(-10.0, 41.0, 1.0))
    alpha_stall = np.deg2rad(10.0)
    cl = np.where(
        alpha_rad <= alpha_stall,
        2 * np.pi * alpha_rad,
        2 * np.pi * alpha_stall - 2.0 * (alpha_rad - alpha_stall),
    )
    cd = np.full_like(alpha_rad, 0.01)
    cm = np.zeros_like(alpha_rad)
    return np.column_stack((alpha_rad, cl, cd, cm))


def _rectangular_body(n_panels, polar_data, span=8.0, chord=1.0):
    """Uniform rectangular wing where every section carries polar_data."""
    wing = Wing(n_panels=n_panels, spanwise_panel_distribution="uniform")
    for y in np.linspace(-span / 2, span / 2, n_panels + 1):
        wing.add_section(np.array([0.0, y, 0.0]), np.array([chord, y, 0.0]), polar_data)
    return BodyAerodynamics([wing])


def test_solver_allows_distributed_va_input(body_aero):
    """Distributed apparent velocity (n_panels, 3) should solve end-to-end."""
    n = body_aero.n_panels
    base_va = np.array([10.0, 0.0, 1.0])
    scale = np.linspace(0.9, 1.1, n)[:, None]
    distributed_va = scale * base_va
    body_aero.va = distributed_va

    solver = Solver()
    results = solver.solve(body_aero)

    panel_areas = np.array([p.chord * p.width for p in body_aero.panels], dtype=float)
    speeds = np.linalg.norm(distributed_va, axis=1)
    expected_speed = np.sqrt(np.sum(panel_areas * speeds**2) / np.sum(panel_areas))
    direction = np.mean(distributed_va, axis=0)
    direction /= np.linalg.norm(direction)
    expected_va_ref = direction * expected_speed
    expected_q_ref = 0.5 * solver.rho * expected_speed**2

    np.testing.assert_allclose(results["va_ref"], expected_va_ref)
    assert np.isclose(results["q_ref"], expected_q_ref)
    assert np.isfinite(results["cl"])
    assert np.isfinite(results["cd"])


def test_body_rates_affect_panel_velocity(body_aero):
    """Rotational rates should induce the expected velocity field."""
    yaw_rate = 0.3
    pitch_rate = -0.2
    roll_rate = 0.1
    body_aero.va_initialize(
        Umag=0.0,
        angle_of_attack=0.0,
        side_slip=0.0,
        body_rates=[yaw_rate, pitch_rate, roll_rate],
        body_axis=[[0, 0, 1], [0, 1, 0], [1, 0, 0]],
    )

    expected_rates = np.array([roll_rate, pitch_rate, yaw_rate])
    assert np.allclose(body_aero.body_rates, expected_rates)

    for panel in body_aero.panels:
        expected_velocity = -np.cross(expected_rates, panel.control_point)
        np.testing.assert_allclose(panel.va, expected_velocity, atol=1e-12)


def test_gamma_loop_type_defaults_to_base():
    assert Solver().gamma_loop_type == "base"


def test_options_are_the_librarys_settings():
    loops = {kind: Solver(gamma_loop_type=kind).loop_settings().loop
             for kind in ("base", "anderson", "non_linear", "casadi_newton")}
    assert loops == {"base": library.RELAXED, "anderson": library.ANDERSON,
                     "non_linear": library.NEWTON, "casadi_newton": library.NEWTON}
    settings = Solver(aerodynamic_model_type="LLT", max_iterations=7, allowed_error=1e-9,
                      newton_max_iterations=8, stagnation_patience=50).loop_settings()
    assert (settings.at_aero_centre, settings.max_iterations, settings.newton_iterations,
            settings.tolerance, settings.patience) == (1, 7, 8, 1e-9, 50)
    assert Solver().viscosity() == 0.0
    assert Solver(is_with_artificial_viscosity=True).viscosity() == 0.035


def test_relaxation_factor_used_is_the_one_given_or_from_the_limit(body_aero):
    body_aero.va_initialize(10.0, 5.0, 0.0)
    solver = Solver()
    solver.solve(body_aero)
    limit = solver.compute_relaxation_factor_limit()
    assert solver.relaxation_factor_used == pytest.approx(0.8 * limit, rel=1e-12)
    lifting_line = Solver(aerodynamic_model_type="LLT")
    lifting_line.solve(body_aero)
    assert lifting_line.compute_relaxation_factor_limit() == pytest.approx(2 * limit, rel=1e-12)
    explicit = Solver(relaxation_factor=0.02)
    explicit.solve(body_aero)
    assert explicit.relaxation_factor_used == 0.02


def test_a_wing_without_sections_is_refused():
    with pytest.raises((ValueError, IndexError, AttributeError)):
        BodyAerodynamics([Wing(n_panels=1, spanwise_panel_distribution="uniform")])


def test_trefftz_plane_drag_is_none_without_uniform_inflow(body_aero):
    body_aero.va_initialize(20.0, 5.0, 0.0, body_rates=np.array([0.0, 0.0, 0.1]))
    assert Solver().solve(body_aero)["drag_induced_trefftz"] is None
