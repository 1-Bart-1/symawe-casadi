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
