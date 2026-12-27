"""Stability derivatives and trims as this package gives them; what they are is tested in C++."""

import numpy as np
import pytest

from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver
from VSM.core.WingGeometry import Wing
from VSM.core.library import LibraryError
from VSM.stability_derivatives import (
    build_malz_coeff_table_from_solver, compute_aircraft_frame_coeffs_from_solver,
    compute_rigid_body_stability_derivatives, map_derivatives_to_aircraft_frame)
from VSM.trim_angle import compute_trim_angle

RATES = {"roll_rate": 0.1, "pitch_rate": 0.2, "yaw_rate": 0.3}


def body_and_solver(cm=0.05, **settings):
    alpha = np.deg2rad(np.arange(-20.0, 25.0, 5.0))
    polar = np.column_stack([alpha, 2 * np.pi * alpha + 0.1, 0.02 + alpha**2,
                             np.full(len(alpha), cm)])
    wing = Wing(n_panels=8, spanwise_panel_distribution="uniform")
    for y in (3.0, -3.0):
        wing.add_section([0.0, y, 0.0], [1.0, y, 0.0], polar)
    return BodyAerodynamics([wing]), Solver(gamma_loop_type="casadi_newton", allowed_error=1e-12,
                                            **settings)


def coefficients(body, solver, alpha=5.0, beta=2.0, p=0.1, q=0.2, r=0.3):
    body.va_initialize(20.0, alpha, beta, body_rates=[p, q, r], body_axis=np.eye(3),
                       reference_point=solver.reference_point)
    results = solver.solve(body)
    load = results["q_ref"] * results["projected_area"]
    return np.array([*(results[name] / load for name in ("Fx", "Fy", "Fz")),
                     results["cmx"], results["cmy"], results["cmz"]])


@pytest.mark.parametrize("way, unit", [("alpha", np.pi / 180), ("beta", np.pi / 180), ("p", 1.0),
                                       ("q", 1.0), ("r", 1.0)])
def test_derivatives_are_those_of_solves(way, unit):
    body, solver = body_and_solver(reference_point=[0.3, 0.1, 0.0])
    found = compute_rigid_body_stability_derivatives(body, solver, 5.0, 2.0, 20.0, **RATES,
                                                     nondimensionalize_rates=False)
    at = {"alpha": 5.0, "beta": 2.0, "p": 0.1, "q": 0.2, "r": 0.3}
    step = 1e-4
    ahead, behind = (coefficients(body, solver, **{**at, way: at[way] + sign * step})
                     for sign in (1, -1))
    own = [found[f"d{name}_d{way}"] for name in ("Cx", "Cy", "Cz", "CMx", "CMy", "CMz")]
    np.testing.assert_allclose(own, (ahead - behind) / (2 * step * unit), atol=1e-6)


def test_rates_are_over_twice_the_speed_by_span_and_mean_chord():
    body, solver = body_and_solver()
    plain, scaled = (compute_rigid_body_stability_derivatives(
        body, solver, 5.0, 0.0, 20.0, nondimensionalize_rates=is_scaled)
        for is_scaled in (False, True))
    for way, length in (("p", 6.0), ("q", 1.0), ("r", 6.0)):
        assert scaled[f"dCMy_d{way}"] == pytest.approx(plain[f"dCMy_d{way}"] * 40 / length)
        assert scaled[f"dCMx_d{way}"] == pytest.approx(plain[f"dCMx_d{way}"] * 40 / length)


def test_the_aircraft_frame_is_half_a_turn_about_y():
    body, solver = body_and_solver()
    found = map_derivatives_to_aircraft_frame(
        compute_rigid_body_stability_derivatives(body, solver, 5.0, 0.0, 20.0))
    b, c, step = 6.0, 1.0, 1e-4
    ahead, behind = (compute_aircraft_frame_coeffs_from_solver(
        body, solver, np.deg2rad(5.0), sign * step, 20.0)[0] for sign in (1, -1))
    for ours, theirs in (("CY", "Cy"), ("Cl", "CMx"), ("Cn", "CMz")):
        assert (ahead[ours] - behind[ours]) / (2 * step) == pytest.approx(
            found[f"d{theirs}_dbeta"], abs=1e-6)
    table = build_malz_coeff_table_from_solver(body, solver, 20.0, b, c, (4.0, 5.0, 6.0))
    for ours, theirs in (("CXq", "dCx_dq"), ("Clp", "dCMx_dp"), ("Cnr", "dCMz_dr"),
                         ("CYb", "dCy_dbeta")):
        assert np.polyval(table[ours], np.deg2rad(5.0)) == pytest.approx(found[theirs], abs=1e-9)


def test_a_trim_is_stable_ahead_of_the_wing_and_not_behind():
    body, solver = body_and_solver()
    trim = compute_trim_angle(body, solver, velocity_magnitude=20.0, fine_tolerance=1e-7)
    assert trim["is_stable"] and trim["notes"] == "sign change"
    assert abs(coefficients(body, solver, trim["trim_angle"], 0, 0, 0, 0)[4]) < 1e-8
    slope = compute_rigid_body_stability_derivatives(body, solver, trim["trim_angle"], 0.0, 20.0)
    assert trim["dCMy_dalpha"] == pytest.approx(slope["dCMy_dalpha"])
    body, solver = body_and_solver(cm=-0.05, reference_point=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="No stable trim"):
        compute_trim_angle(body, solver)


def test_without_a_trim_the_least_moment_is_given():
    trim = compute_trim_angle(*body_and_solver(), alpha_min=4.0, alpha_max=10.0)
    assert trim["trim_angle"] == pytest.approx(4.0) and trim["notes"] == "closest to zero"


def test_solves_that_fail_raise():
    body, solver = body_and_solver(newton_max_iterations=1, newton_fallback_to_base=False)
    with pytest.raises(LibraryError, match="converge"):
        compute_trim_angle(body, solver)
    with pytest.raises(RuntimeError, match="converge"):
        compute_rigid_body_stability_derivatives(body, solver, 5.0, 0.0, 20.0)
