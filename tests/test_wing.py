import numpy as np
import pytest

from symawe_casadi import LibraryError, VortexSettings, Wing

REFERENCE = "tests/data/vsm/v3_wing_python_vsm.npz"


@pytest.fixture(scope="module")
def reference():
    return np.load(REFERENCE)


def wing_of(reference, **settings):
    polar = reference["polar"]
    return Wing(polar[0, :, 0], *(polar[:, :, k] for k in (1, 2, 3)), VortexSettings(**settings))


@pytest.fixture(scope="module")
def wing(reference):
    return wing_of(reference, relaxation=0.03, rtol=1e-12 / 0.03, max_iterations=400000)


def test_v3_wing_matches_the_python_vsm_in_circulation_and_coefficients(reference, wing):
    sideslip = np.deg2rad(reference["sideslip_deg"])
    for k, alpha in enumerate(np.deg2rad(reference["alpha_deg"])):
        inflow = reference["speed"] * np.array([np.cos(alpha) * np.cos(sideslip),
                                                np.sin(sideslip),
                                                np.sin(alpha) * np.cos(sideslip)])
        wing.circulation[:] = 0
        wing.solve(reference["le"].T, reference["te"].T, np.tile(inflow, (wing.n_panels, 1)))
        np.testing.assert_allclose(wing.circulation, reference["gamma"][k], rtol=0, atol=1e-8)
        found = wing.coefficients(1.225, reference["reference_point"],
                                  reference["projected_area"])
        for key, value in found.items():
            assert value == pytest.approx(reference[key][k], abs=1e-10), (key, alpha)


def test_sensitivity_from_the_implicit_function_theorem_matches_finite_differences(reference):
    wing = wing_of(reference, relaxation=0.03, rtol=1e-14, max_iterations=400000)
    alpha, n = np.deg2rad(8.0), wing.n_panels
    inflow = np.tile(10 * np.array([np.cos(alpha), 0.5, np.sin(alpha)]), (n, 1))
    flow = np.r_[reference["le"].T.ravel(), reference["te"].T.ravel(), inflow.ravel()]

    def solved(flow):
        le, te, inflow = np.split(flow.reshape(-1, 3), [n + 1, 2 * n + 2])
        wing.solve(le, te, inflow)
        return np.r_[wing.induced_vel.ravel(), wing.chord_weight]

    solved(flow)
    analytic = wing.sensitivity()
    step = 1e-4
    for column in (3 * 5 + 1, 3 * (n + 1) + 7, 6 * (n + 1) + 2, 6 * (n + 1) + 3 * 39 + 1):
        nudge = step * (np.arange(len(flow)) == column)
        finite = (solved(flow + nudge) - solved(flow - nudge)) / (2 * step)
        np.testing.assert_allclose(analytic[:, column], finite, rtol=0,
                                   atol=1e-6 * np.abs(finite).max())


def test_a_circulation_that_does_not_converge_is_an_error(reference):
    hurried = wing_of(reference, max_iterations=3)
    with pytest.raises(LibraryError, match="did not converge in 3 iterations"):
        hurried.solve(reference["le"].T, reference["te"].T, np.ones((hurried.n_panels, 3)))


def test_results_of_a_wing_that_is_not_solved_are_refused(reference):
    wing = wing_of(reference, max_iterations=3)

    def assert_refused():
        for result in (wing.sensitivity, lambda: wing.coefficients(1.225, (0, 0, 0), 1.0)):
            with pytest.raises(LibraryError, match="not been solved"):
                result()

    assert_refused()
    with pytest.raises(LibraryError, match="did not converge"):
        wing.solve(reference["le"].T, reference["te"].T, np.ones((wing.n_panels, 3)))
    assert_refused()
