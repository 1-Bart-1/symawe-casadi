from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import hanging_line, rates, system_of
from symawe_casadi import Model
from v3_run import logged_parameters, logged_state, read_flight, read_run

RUN = Path(__file__).parent / "data" / "v3"


def wing_on_a_body(pos=(30.0, 10.0, 40.0), turned=Rotation.identity(), wind=(8.0, 0.0, 0.0)):
    """A wing whose frame is that of the body its points ride, on a winched line."""
    at = {"nose": [1, 0, 0], "tail": [0, 0, 0], "left": [0, 1, 0], "right": [0, -1, 0],
          "top": [0, 0, 1]}
    line = dict(name="line", law="linear", parameters=dict(density=1.0, youngs_modulus=1e9))
    return system_of(
        wind, materials=[line],
        points=[dict(name="ground", pos_ENU=[0, 0, 0], fixed=True, body=None, extra_mass=0.0)]
        + [dict(name=name, pos_ENU=(turned.apply(offset) + pos).tolist(), fixed=False,
                body="body", extra_mass=0.0) for name, offset in at.items()],
        segments=[dict(name="tether", points=["ground", "tail"], diameter=0.001,
                       rest_length=float(np.linalg.norm(pos)), material="line")],
        tethers=[dict(name="tether", segments=["tether"])],
        winches=[dict(name="drum", tethers=["tether"], winch_point="ground")],
        bodies=[dict(name="body", pos_ENU=list(pos), Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist(),
                     extra_mass=2.0, extra_inertia_KA=np.diag([1.0, 2.0, 3.0]).tolist())],
        wings=[dict(name="kite", dynamics_type="PARTICLE_DYNAMICS", origin_idx="tail",
                    z_ref_points=["tail", "top"], y_ref_points=["right", "left"])])


def tangential(radial):
    """Down the sphere, along the azimuth and radially out at `radial`."""
    z = radial / np.linalg.norm(radial)
    y = np.array([-z[1], z[0], 0]) / np.hypot(z[0], z[1])
    return np.array([np.cross(y, z), y, z])


def slope(model, x, p, field, step=1e-6):
    """The rate of a `field` along the motion of the model at `x`."""
    rate = model.rate(x, p)
    ahead, behind = (model.evaluate(x + sign * step * rate, p, field)[field] for sign in (1, -1))
    return (ahead - behind) / (2 * step)


@pytest.fixture(scope="module")
def flying_v3():
    model, flight = Model(read_run(RUN)[0]), read_flight(RUN)
    return model, logged_state(model, flight, 250), logged_parameters(model, flight, 250, True)


@pytest.fixture(scope="module")
def flying_body():
    model = Model(wing_on_a_body(turned=Rotation.from_euler("xyz", [0.3, -0.7, 1.0])))
    x = model.state(body_vel=np.array([3.0, -8.0, 5.0]), body_omega=np.array([0.5, -1.0, 2.0]))
    return model, x, model.parameters(body_external_moment_b=np.array([5.0, 3.0, -4.0]))


@pytest.fixture(params=["flying_v3", "flying_body"])
def flying(request):
    return request.getfixturevalue(request.param)


def test_a_wing_is_where_its_spherical_coordinates_say(flying):
    model, x, p = flying
    out = {name: value[0] for name, value in model.evaluate(
        x, p, "wing_pos", "elevation", "azimuth", "distance").items()}
    elevation, azimuth, distance = (out[k][0] for k in ("elevation", "azimuth", "distance"))
    np.testing.assert_allclose(out["wing_pos"], distance * np.array(
        [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
         np.sin(elevation)]), rtol=1e-12)


@pytest.mark.parametrize("quantity", ["elevation", "azimuth", "distance"])
def test_the_velocities_of_a_wing_are_the_rates_of_its_coordinates(flying, quantity):
    rate = slope(*flying, quantity)
    np.testing.assert_allclose(flying[0].evaluate(*flying[1:], quantity + "_vel")
                               [quantity + "_vel"], rate, rtol=1e-6)


@pytest.mark.parametrize("quantity, rate", [("wing_vel", "wing_acc"), ("omega_b", "omega_rate"),
                                            ("vel", "acc")])
def test_accelerations_are_the_rates_of_the_velocities(flying, quantity, rate):
    found = flying[0].evaluate(*flying[1:], rate)[rate]
    np.testing.assert_allclose(found, slope(*flying, quantity), rtol=0,
                               atol=1e-5 * np.abs(found).max())


def test_heading_course_and_turn_rate_are_seen_along_the_tether(flying):
    model, x, p = flying
    out = {name: value[0] for name, value in model.evaluate(
        x, p, "wing_pos", "wing_vel", "axes", "omega_b", "heading", "course", "turn_rate").items()}
    down, sideways, radial = tangential(out["wing_pos"])
    axes = out["axes"].reshape(3, 3)  # rows: the body's axes in the world
    for angle, direction in (("heading", axes[0]), ("course", out["wing_vel"])):
        expected = np.arctan2(direction @ sideways, direction @ down)
        assert out[angle][0] == pytest.approx(expected)
    assert out["turn_rate"][2] == pytest.approx(axes.T @ out["omega_b"] @ radial)


def test_a_nose_down_the_sphere_heads_zero_and_one_along_the_azimuth_a_quarter_turn():
    pos = np.array([30.0, 10.0, 40.0])
    down, sideways, radial = tangential(pos)
    for nose, side, heading in ((down, sideways, 0), (sideways, -down, np.pi / 2)):
        turned = Rotation.from_matrix(np.column_stack([nose, side, radial]))
        out = rates(wing_on_a_body(pos, turned), "heading")
        assert out["heading"][0, 0] == pytest.approx(heading, abs=1e-9)


def test_the_air_meets_a_wing_at_its_angles_of_attack_and_side_slip():
    out = rates(wing_on_a_body(), "angle_of_attack", "side_slip", "apparent_wind_b",
                state=dict(body_vel=np.array([-2.0, -1.0, -3.0])),
                wing_wind_disturbance=np.array([0, 0.5, 0]))
    assert out["apparent_wind_b"][0].tolist() == pytest.approx([10.0, 1.5, 3.0])
    assert out["angle_of_attack"][0, 0] == pytest.approx(np.arctan2(3, 10))
    assert out["side_slip"][0, 0] == pytest.approx(np.arctan2(1.5, np.hypot(10, 3)))


def test_the_aerodynamic_load_of_a_wing_is_that_on_its_points(flying_v3):
    model, x, p = flying_v3
    out = model.evaluate(x, p, "strut_force_le", "strut_force_te", "strut_le", "strut_te",
                         "aero_force_b", "aero_moment_b")
    force = out["strut_force_le"].sum(0) + out["strut_force_te"].sum(0)
    moment = sum(np.cross(out[f"strut_{edge}"], out[f"strut_force_{edge}"]).sum(0)
                 for edge in ("le", "te"))
    np.testing.assert_allclose(out["aero_force_b"][0], force)
    np.testing.assert_allclose(out["aero_moment_b"][0], moment)
    assert np.linalg.norm(force) > 100


def test_a_tether_has_the_length_of_its_segments_and_their_mean_tension():
    line = hanging_line(4, tethers=[dict(name="line", segments=["0", "1", "2", "3"])])
    out = rates(line, "stretched_length", "tether_force", "tension")
    assert out["stretched_length"][0, 0] == pytest.approx(4 * 1.01)
    assert out["tether_force"][0, 0] == pytest.approx(out["tension"].mean())
