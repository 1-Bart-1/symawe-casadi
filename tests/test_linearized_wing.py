import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import HIGH, RIBS, ribbed_mesh, ribbed_wing
from symawe_casadi import LibraryError, Model
from test_flaps import CIRCULATION

TURNED = Rotation.from_euler("xyz", [0.2, -0.1, 0.6])
WIND_B = np.array([14.0, 1.5, 2.0])
CHORD = 1.2
AREA = CHORD * (RIBS[0] - RIBS[-1])


def rigid_model(mode="linearized", vortex=CIRCULATION, wind=WIND_B,
                types=("DYNAMIC", "STATIC", "DYNAMIC"), **wing):
    """A `ribbed_wing` that is a body, its ribs stations, with what else its row says of the
    `wing`."""
    stations = [dict(name=f"rib{k}", wing="wing", type=type, moment_frac=0.3, stiffness=40.0,
                     points=[f"rib{k}_0", f"rib{k}_1", f"rib{k}_te"])
                for k, type in enumerate(types)]
    kite = dict(name="kite", pos_ENU=(HIGH + TURNED.apply([0.3, 0, -0.2])).tolist(),
                Q_KA2ENU=np.roll(TURNED.as_quat(), 1).tolist(), extra_mass=5.0,
                extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist())
    return Model(ribbed_wing(TURNED, ribbed_mesh(), wind=wind, stations=stations, bodies=[kite],
                             conditions=dict(aero_mode=mode), chord=CHORD, body="kite",
                             dynamics_type="RIGID_DYNAMICS", **wing), vortex)


def moving_state(model, vel_b=(0, 0, 0), omega=(0.1, -0.2, 0.15), twist=(0.05, -0.03)):
    x = model.state(body_vel=TURNED.apply(vel_b)[None], body_omega=np.array([omega]))
    model.part(x, "x.station_twist")[:, 0] = twist
    return x


@pytest.mark.parametrize("vortex", [None, CIRCULATION])
def test_where_it_is_linearized_a_wing_is_loaded_as_by_its_panels(vortex):
    rates, loads = [], []
    for mode in ("linearized", "continuous"):
        model = rigid_model(mode, vortex)
        x, p = moving_state(model), model.parameters()
        rates.append(model.rate(x, p))
        loads.append(np.hstack(list(model.evaluate(x, p, "aero_force_b", "aero_moment_b")
                                    .values())))
    np.testing.assert_allclose(*loads, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(*rates, rtol=1e-9, atol=1e-9)


def test_the_coefficients_are_those_of_the_wind_axes():
    model = rigid_model()
    x, p = moving_state(model), model.parameters()
    out = model.evaluate(x, p, "aero_force_b", "aero_moment_b", "aero_coefficients", "rho",
                         "aero_inputs")
    drag = WIND_B / np.linalg.norm(WIND_B)
    lift = np.cross(drag, [0, 1, 0]) / np.linalg.norm(np.cross(drag, [0, 1, 0]))
    load = 0.5 * out["rho"][model.names("rho").index("rib1_0"), 0] * WIND_B @ WIND_B * AREA
    expected = [*(np.array([lift, drag, np.cross(lift, drag)]) @ out["aero_force_b"][0] / load),
                *(out["aero_moment_b"][0] / (load * CHORD))]
    np.testing.assert_allclose(out["aero_coefficients"].ravel()[:6], expected, rtol=1e-4)
    angles = [np.arctan2(WIND_B[2], WIND_B[0]),
              np.arctan2(WIND_B[1], np.hypot(WIND_B[0], WIND_B[2]))]
    np.testing.assert_allclose(out["aero_inputs"].ravel(),
                               [*angles, 0.1, -0.2, 0.15, 0.05, 0, -0.03], atol=1e-12)


@pytest.mark.parametrize("vortex", [None, CIRCULATION])
def test_the_slopes_of_the_coefficients_are_their_finite_differences(vortex):
    model = rigid_model(vortex=vortex)
    p = model.parameters()
    inputs = np.array([np.arctan2(2.0, 14.0), 0.1, 0.1, -0.2, 0.15, 0.05, -0.02, -0.03])

    def coefficients(at, field="p.aero_coefficients"):
        alpha, beta, *omega = at[:5]
        inflow = np.linalg.norm(WIND_B) * np.array(
            [np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)])
        x = moving_state(model, WIND_B - inflow, omega, at[[5, 7]])
        model.row(p, "p.station_twist", "rib1")[:] = at[6]
        return model.evaluate(x, p, field)[field].ravel()

    slopes = coefficients(inputs, "p.aero_jacobian").reshape(len(inputs), -1)
    for k, slope in enumerate(slopes):
        step = 1e-6 * np.eye(len(inputs))[k]
        expected = (coefficients(inputs + step) - coefficients(inputs - step)) / 2e-6
        np.testing.assert_allclose(slope, expected, atol=2e-5 * np.abs(slopes).max())


def test_a_linearized_wing_is_solved_as_if_its_stations_stood_still():
    """As `AeroLinearized` of SymbolicAWEModels.jl, whose inputs are the flow's angles, the
    wing's turning and the twists."""
    model = rigid_model()
    still, p = moving_state(model), model.parameters()
    turning = model.state(station_twist_vel=[[0.8], [-0.5]]) - model.state() + still
    held = [model.evaluate(x, p, "p.aero_coefficients", "p.aero_jacobian")
            for x in (still, turning)]
    for field, coefficients in held[0].items():
        assert np.abs(coefficients).max() > 0.1
        np.testing.assert_allclose(held[1][field], coefficients, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("twist_rates", [(0.0, 0.0), (0.8, -0.5)])
def test_a_linearized_wing_is_linearized_through_all_it_holds(twist_rates):
    model = rigid_model()
    x, p = moving_state(model), model.parameters()
    model.part(x, "x.station_twist_vel")[:, 0] = twist_rates
    noise = np.random.default_rng(3)
    dx, dp = np.zeros_like(x), np.zeros_like(p)
    for part in ("x.body_vel", "x.body_omega", "x.station_twist", "x.station_twist_vel"):
        model.part(dx, part)[:] = noise.standard_normal(model.part(dx, part).shape)
    model.part(dp, "p.wind_ground")[:] = noise.standard_normal(3)
    model.part(dp, "p.station_twist")[:] = 0.1
    by_state, by_parameters = model.linearize(x, p)
    for found, change in ((by_state @ dx, (dx, 0 * dp)), (by_parameters @ dp, (0 * dx, dp))):
        ahead, behind = (model.rate(x + step * change[0], p + step * change[1])
                         for step in (1e-6, -1e-6))
        expected = (ahead - behind) / 2e-6
        assert np.abs(found - expected).max() < 1e-5 * np.abs(expected).max()


def test_over_a_step_the_linearized_loads_follow_the_flow():
    velocities = {}
    for mode in ("continuous", "direct", "linearized"):
        # the coefficients do not know of the rate that a station turns at
        model = rigid_model(mode, vortex=None, types=3 * ["STATIC"])
        model.start(model.state(body_omega=np.array([[0.1, -0.2, 0.15]])), 1e-10, 1e-10)
        velocities[mode] = np.array(model.part(model.step(model.parameters(), 0.01), "x.body_vel"))
    held, linear = (np.abs(velocities[mode] - velocities["continuous"]).max()
                    for mode in ("direct", "linearized"))
    assert linear < 0.02 * held


@pytest.mark.parametrize("mode, motion", [
    ("linearized", {}),
    ("direct", dict(omega=(0, 0, 0), twist=(0, 0)))])  # each strut holds the drag of its own flow
def test_the_drag_of_a_rigid_wing_is_scaled(mode, motion):
    model = rigid_model(mode)
    x = moving_state(model, **motion)
    drag = WIND_B / np.linalg.norm(WIND_B)
    plain, half = (model.evaluate(x, model.parameters(wing_drag_frac=frac),
                                  "aero_force_b")["aero_force_b"][0] for frac in (1.0, 0.5))
    np.testing.assert_allclose(half, plain - 0.5 * plain @ drag * drag, rtol=1e-9)


def test_the_drag_share_of_a_wing_that_holds_its_forces_moves_it_alike_about_any_origin():
    """A share of each strut's drag is left where it acts, so that the moment is that of the
    forces left; SymbolicAWEModels.jl scales the drag of the whole and leaves its moment."""
    moved = []
    for origin in ("rib1_0", "rib1_te", "mast"):
        model = rigid_model("direct", types=3 * ["STATIC"], origin_idx=origin)
        x = model.state()
        moved.append([model.evaluate(x, model.parameters(wing_drag_frac=frac), "acc")["acc"]
                      for frac in (1.0, 0.5)])
    for whole, half in moved[1:]:
        np.testing.assert_allclose(whole, moved[0][0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(half, moved[0][1], rtol=1e-9, atol=1e-9)
    assert np.abs(moved[0][1] - moved[0][0]).max() > 0.1


def test_a_calm_leaves_no_coefficients():
    model = rigid_model(wind=(0.1, 0, 0))
    out = model.evaluate(model.state(), model.parameters(), "aero_force_b", "p.aero_jacobian")
    assert not out["aero_force_b"].any() and not out["p.aero_jacobian"].any()


def test_a_wing_of_points_is_not_linearized():
    with pytest.raises(LibraryError, match="needs a rigid wing"):
        ribbed_wing(TURNED, ribbed_mesh(), conditions=dict(aero_mode="AeroLinearized"))
