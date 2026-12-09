import casadi as ca
import numpy as np
import pytest

from symawe_casadi import vsm

REFERENCE = "tests/data/vsm/v3_wing_python_vsm.npz"


@pytest.fixture(scope="module")
def reference():
    return np.load(REFERENCE)


@pytest.fixture(scope="module")
def wing(reference):
    polar = reference["polar"]
    matched = vsm.Settings(relaxation=0.03, rtol=1e-12 / 0.03, max_iterations=400000,
                           block=50)
    return vsm.Wing(polar.shape[0], polar[0, :, 0], *(polar[:, :, k] for k in (1, 2, 3)),
                    matched)


def test_v3_wing_matches_the_python_vsm_in_circulation_and_coefficients(reference, wing):
    sideslip = np.deg2rad(reference["sideslip_deg"])
    for k, alpha in enumerate(np.deg2rad(reference["alpha_deg"])):
        va = reference["speed"] * np.array([np.cos(alpha) * np.cos(sideslip),
                                            np.sin(sideslip), np.sin(alpha) * np.cos(sideslip)])
        le, te = reference["le"], reference["te"]
        gamma, aic, _ = wing.solve(le, te, np.tile(va[:, None], (1, wing.n)))
        np.testing.assert_allclose(np.ravel(gamma), reference["gamma"][k], rtol=0, atol=1e-8)
        found = vsm.coefficients(wing, le, te, va, gamma, aic, 1.225,
                                 reference["reference_point"], reference["projected_area"])
        for key, value in found.items():
            assert value == pytest.approx(reference[key][k], abs=1e-10), (key, alpha)


def test_circulation_derivative_from_the_implicit_function_theorem_matches_finite_differences(
        reference, wing):
    le, te = reference["le"], reference["te"]
    alpha = np.deg2rad(8.0)
    va = np.tile((10 * np.array([np.cos(alpha), 0.5, np.sin(alpha)]))[:, None], (1, wing.n))
    circulation = vsm.Circulation(wing)
    inflow = ca.MX.sym("va", 3, wing.n)
    derivative = ca.Function("derivative", [inflow],
                             [ca.jacobian(circulation(le, te, inflow), inflow)])
    analytic = derivative(va).full()
    gamma, _, _ = wing.solve(le, te, va)
    step = 1e-5
    for panel, axis in ((0, 2), (17, 0), (39, 1)):
        nudged = va.copy()
        nudged[axis, panel] += step
        finite = (wing.solve(le, te, nudged)[0] - gamma).ravel() / step
        np.testing.assert_allclose(analytic[:, 3 * panel + axis], finite, rtol=0,
                                   atol=1e-6 * np.abs(finite).max())
