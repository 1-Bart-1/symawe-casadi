import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from symawe_casadi import Model
from test_flaps import CIRCULATION
from test_properties import SYSTEMS, in_motion, moved, tube


def model_of(which):
    """A model of one of the systems in motion, the wing's circulation solved."""
    winged = "wing" in which
    model = Model(SYSTEMS[which](), CIRCULATION if winged else None)
    x = moved(model)
    if "tied" in model.names("x.pos"):  # off the kink of a line at its rest length
        model.row(x, "x.pos", "tied")[2] += 1e-3
    if "aft" in model.names("x.body_quat"):  # off the node of the polars at no deflection
        quat = model.row(x, "x.body_quat", "aft")
        turned = Rotation.from_quat(quat, scalar_first=True) * Rotation.from_rotvec([0, 0.03, 0])
        quat[:] = turned.as_quat(scalar_first=True)
    model.start(x)
    return model


@pytest.mark.parametrize("solved", [False, True])
@pytest.mark.parametrize("which", [which for which in SYSTEMS if which != "wing with flaps"])
def test_the_rate_and_jacobian_are_those_of_the_model(which, solved):
    model = model_of(which)
    side = model.right_hand_side(solved)
    x = model.present_state()
    side.refresh(x)
    np.testing.assert_allclose(side.rate(0, x), model.rate(x), rtol=1e-6, atol=1e-6)
    direction = np.random.default_rng(1).standard_normal(len(x)) * 1e-6
    change = side.rate(0, x + direction) - side.rate(0, x - direction)
    jacobian = side.jacobian(0, x)
    np.testing.assert_allclose(2 * jacobian @ direction, change, rtol=1e-3,
                               atol=1e-4 * abs(change).max())
    elsewhere = side.jacobian(0, x + 0.01)
    np.testing.assert_array_equal(jacobian.indices, elsewhere.indices)
    np.testing.assert_array_equal(jacobian.indptr, elsewhere.indptr)
    if solved:
        expected = model.linearize(x, None)[0].toarray()
        np.testing.assert_allclose(jacobian.toarray(), expected, rtol=1e-6,
                                   atol=1e-8 * abs(expected).max())


def test_scipy_flies_as_the_library():
    model = in_motion(tube)
    model.system.environment.wind_ground[1] = 3.0
    side, x = model.right_hand_side(), model.present_state()
    gaps = []
    for tolerance in (1e-4, 1e-6, 1e-8):
        options = dict(rtol=tolerance, atol=tolerance)
        theirs = solve_ivp(side.rate, (0, 0.2), x, method="BDF", jac=side.jacobian, **options)
        ours = model.copy()
        ours.start(x, tolerance, tolerance)
        gaps.append(abs(theirs.y[:, -1] - ours.step(0.2)).max())
        quat = model.part(theirs.y[:, -1], "x.body_quat")
        np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1, atol=100 * tolerance)
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-4
    np.testing.assert_array_equal(model.present_state(), x)
