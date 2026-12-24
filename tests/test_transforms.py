from pathlib import Path

import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from conftest import system_of
from symawe_casadi import LibraryError, Model, frame_quaternion, frame_quaternion_xy
from test_wing_outputs import wing_on_a_body
from v3_run import logged_parameters, logged_state, read_flight, read_run

RUN = Path(__file__).parent / "data" / "v3"
THERE = dict(elevation=50.0, azimuth=-30.0, heading=20.0)
RATES = dict(elevation_vel=3.0, azimuth_vel=-5.0, turn_rate=10.0)


@pytest.fixture(scope="module")
def flying_v3():
    model, flight = Model(read_run(RUN)[0]), read_flight(RUN)
    return model, logged_state(model, flight, 250), logged_parameters(model, flight, 250, True)


@pytest.fixture(scope="module")
def flying_body():
    model = Model(wing_on_a_body())
    x = model.state(body_vel=np.array([3.0, -8.0, 5.0]), body_omega=np.array([0.5, -1.0, 2.0]))
    return model, x, model.parameters()


@pytest.fixture(params=["flying_v3", "flying_body"])
def flying(request):
    return request.getfixturevalue(request.param)


def distances(points):
    return np.linalg.norm(points[:, None] - points[None], axis=2)


def outputs(model, x, p, *fields):
    return {name: value[0, 0] for name, value in model.evaluate(x, p, *fields).items()}


def test_a_repositioned_wing_has_its_direction_and_heading_and_its_shape(flying):
    model, x, p = flying
    turned = model.reposition(x, THERE)
    out = outputs(model, turned, p, "elevation", "azimuth", "heading")
    assert {name: np.rad2deg(angle) for name, angle in out.items()} == pytest.approx(THERE)
    before, after = (model.evaluate(state, p, "pos")["pos"] for state in (x, turned))
    np.testing.assert_allclose(distances(after), distances(before), atol=1e-9)
    assert np.abs(after - before).max() > 1


def test_a_repositioned_kite_moves_and_feels_the_same_seen_from_its_tether(flying):
    model, x, p = flying
    calm = p.copy()
    model.part(calm, "p.wind_ground")[:] = 0
    fields = ("omega_b", "turn_rate", "distance_vel", "tension")
    before, after = (model.evaluate(state, calm, *fields)
                     for state in (x, model.reposition(x, THERE)))
    for name in fields:
        scale = np.abs(before[name]).max()
        np.testing.assert_allclose(after[name], before[name], rtol=0, atol=1e-8 * scale + 1e-9)


def test_a_repositioned_wing_moves_at_the_rates_it_is_given(flying):
    model, x, p = flying
    turned = model.reposition(x, dict(**THERE, **RATES), update_vel=True)
    out = outputs(model, turned, p, "elevation_vel", "azimuth_vel", "distance_vel")
    expected = {"elevation_vel": 3.0, "azimuth_vel": -5.0, "distance_vel": 0}
    assert {name: np.rad2deg(rate) for name, rate in out.items()} == pytest.approx(expected,
                                                                                  abs=1e-9)
    about_radial = model.evaluate(turned, p, "turn_rate")["turn_rate"][0, 2]
    # the azimuth's rate about the vertical has a part about the radial
    expected = 10.0 - 5.0 * np.sin(np.deg2rad(THERE["elevation"]))
    assert np.rad2deg(about_radial) == pytest.approx(expected)


def chain():
    """Two weights above each other on a line of points, and a body beside them."""
    row = dict(extra_mass=1.0)
    return system_of(
        points=[dict(name=name, pos_ENU=pos, fixed=name == "ground", **row) for name, pos in
                (("ground", [0, 0, 0]), ("low", [0, 0, 5]), ("high", [0, 0, 8]))],
        bodies=[dict(name="body", pos_ENU=[0, 3, 0], Q_KA2ENU=[1, 0, 0, 0], extra_mass=1.0,
                     extra_inertia_KA=np.eye(3).tolist(), com_offset_b=[1.0, 0, 0])])


def test_a_transform_can_turn_about_what_another_turns():
    system = chain()
    system.place(
        dict(name="lower", elevation=0, azimuth=90, base_point="ground", base_pos=[1, 0, 0],
             rot_point="low", points=["ground", "low"]),
        dict(elevation=0, azimuth=0, base_transform="lower", rot_point="high",
             points=["high"]))
    model = Model(system)
    out = model.evaluate(model.state(), model.parameters(), "pos")["pos"]
    np.testing.assert_allclose(out, [[1, 0, 0], [1, 5, 0], [4, 5, 0]], atol=1e-12)


def test_a_body_is_turned_by_its_centre_of_mass_and_heads_with_its_nose():
    system = chain()
    system.place(dict(elevation=0, azimuth=0, heading=180, base_point="ground", body="body",
                      bodies=["body"]))
    model = Model(system)
    centre = model.evaluate(model.state(), model.parameters(), "com_offset", "x.body_pos",
                            "x.body_quat")
    w, x, y, z = centre["x.body_quat"][0]
    nose = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    np.testing.assert_allclose(nose, [0, 0, 1], atol=1e-12)  # up the sphere, from the east
    np.testing.assert_allclose(centre["x.body_pos"][0] + nose, [3, 0, 0], atol=1e-12)


@pytest.mark.parametrize("transform, message", [
    (dict(azimuth=0, base_point="ground", rot_point="low"), "elevation is missing"),
    (dict(elevation=0, azimuth=0, rot_point="low"), "base_point"),
    (dict(elevation=0, azimuth=0, base_point="ground"), "rot_point or the body"),
    (dict(elevation=0, azimuth=0, base_point="ground", rot_point="ground"), "at its base")])
def test_a_transform_that_cannot_be_is_refused(transform, message):
    model = Model(chain())
    with pytest.raises(LibraryError, match=message):
        model.reposition(model.state(), transform)


def test_a_fixed_point_that_a_transform_names_is_moved_where_the_model_holds_it():
    """As `reposition!` of SymbolicAWEModels.jl moves every point a transform has."""
    model = Model(chain())
    turned = model.reposition(model.state(), dict(elevation=0, azimuth=90, base_point="low",
                                                  rot_point="ground", points=["ground", "high"]))
    out = model.evaluate(turned, model.parameters(), "pos")["pos"]
    np.testing.assert_allclose(out, [[0, 5, 5], [0, 0, 5], [0, -3, 5]], atol=1e-12)
    np.testing.assert_allclose(model.system.points["ground"].pos, [0, 5, 5], atol=1e-12)
    model.start(turned)
    model.step(0.1)
    np.testing.assert_allclose(model.system.points["ground"].pos, [0, 5, 5], atol=1e-12)
    left = Model(chain())
    left.reposition(left.state(), dict(elevation=0, azimuth=90, base_point="ground",
                                       rot_point="low"))
    np.testing.assert_array_equal(left.system.points["ground"].pos, [0, 0, 0])


@pytest.mark.parametrize("frame_of, columns", [(frame_quaternion, (0, 2)),
                                               (frame_quaternion_xy, (0, 1))])
def test_the_frame_along_a_line_has_its_other_axis_toward_the_reference(frame_of, columns):
    x_dir, ref = np.array([1.0, 2.0, -0.5]), np.array([0.3, -0.2, 4.0])
    axes = Rotation.from_quat(np.roll(frame_of(3 * x_dir, ref), -1)).as_matrix()
    along = x_dir / np.linalg.norm(x_dir)
    square = ref - ref @ along * along
    np.testing.assert_allclose(axes[:, columns[0]], along, atol=1e-14)
    np.testing.assert_allclose(axes[:, columns[1]], square / np.linalg.norm(square), atol=1e-14)
    assert np.linalg.det(axes) == pytest.approx(1)
    np.testing.assert_allclose(frame_quaternion([1, 0, 0], [0, 0, 2]), [1, 0, 0, 0], atol=1e-15)
    with pytest.raises(LibraryError, match="not along it"):
        frame_of(x_dir, -2 * x_dir)

