import numpy as np
from scipy.integrate import solve_ivp

from test_properties import in_motion, tube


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
