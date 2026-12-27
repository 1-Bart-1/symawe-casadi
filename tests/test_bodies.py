import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import SETTINGS, rates, system_of
from symawe_casadi import Model

G = SETTINGS["system"]["g_earth"]
TENSOR = np.array([[2.0, 0.3, -0.2], [0.3, 3.0, 0.1], [-0.2, 0.1, 4.0]])


def scalar_first(rotation):
    return np.roll(rotation.as_quat(), 1).tolist()


def body_of(points=(), pos=(0.0, 0.0, 0.0), turned=Rotation.identity(), **row):
    """A body, by its row, and the points riding it, given in the world."""
    return system_of(
        points=[dict(name="ground", pos_ENU=[0, 0, 0], fixed=True, body=None, extra_mass=0.0)]
        + [dict(name=f"rider_{k}", pos_ENU=list(at), fixed=False, body="body", extra_mass=mass)
           for k, (at, mass) in enumerate(points)],
        bodies=[{"name": "body", "pos_ENU": list(pos), "Q_KA2ENU": scalar_first(turned), **row}])


def flown(system, duration=1.0, n_steps=20, **state):
    """The states of a system's flight from its place with the parts `state` of its motion."""
    model = Model(system)
    model.start(model.state(**state), 1e-10, 1e-10)
    states = model.fly([model.parameters(g=0.0)] * n_steps, duration / n_steps)
    return {name: model.part(states, f"x.{name}")[:, 0]
            for name in ("body_pos", "body_vel", "body_quat", "body_omega")}


def test_a_tumbling_body_keeps_its_angular_momentum_and_energy():
    system = body_of(extra_mass=2.0, extra_inertia_KA=TENSOR.tolist())
    omega = np.array([1.0, 5.0, 0.5])
    flight = flown(system, duration=3.0, body_omega=omega)
    momentum = [Rotation.from_quat(np.roll(q, -1)).apply(TENSOR @ w)
                for q, w in zip(flight["body_quat"], flight["body_omega"])]
    energy = np.einsum("ki,ij,kj->k", flight["body_omega"], TENSOR, flight["body_omega"])
    np.testing.assert_allclose(momentum, np.tile(TENSOR @ omega, (20, 1)), rtol=0, atol=1e-6)
    np.testing.assert_allclose(energy, omega @ TENSOR @ omega, rtol=1e-7)
    assert np.ptp(flight["body_omega"], axis=0).max() > 1


def test_a_body_made_of_points_moves_as_one_given_their_mass_centre_and_inertia():
    masses = np.array([1.0, 2.0, 0.5, 1.5])
    places = np.array([[1.0, 0, 0], [0, 0.8, 0.1], [-0.5, 0.2, 1.0], [0.3, -1.0, -0.4]])
    centre = masses @ places / masses.sum()
    arms = places - centre
    inertia = sum(m * (r @ r * np.eye(3) - np.outer(r, r)) for m, r in zip(masses, arms))
    of_points = body_of(list(zip(places, masses)), extra_mass=0.0)
    lumped = body_of(pos=centre, extra_mass=masses.sum(), extra_inertia_KA=inertia.tolist(),
                     com_offset_b=centre.tolist())
    motion = dict(body_vel=np.array([0.1, 0.2, 0.3]), body_omega=np.array([1.0, -2.0, 0.7]))
    flights = [flown(system, **motion) for system in (of_points, lumped)]
    for name in flights[0]:
        np.testing.assert_allclose(flights[0][name], flights[1][name], atol=1e-7)


def test_the_centre_of_mass_of_a_spinning_body_flies_straight():
    offset = np.array([0.5, 0.2, -0.3])
    system = body_of(pos=offset, extra_mass=2.0, extra_inertia_KA=TENSOR.tolist(),
                     com_offset_b=offset.tolist())
    flight = flown(system, body_omega=np.array([0.0, 3.0, 1.0]))
    centres = np.array([p + Rotation.from_quat(np.roll(q, -1)).apply(offset)
                        for p, q in zip(flight["body_pos"], flight["body_quat"])])
    speed = np.cross([0.0, 3.0, 1.0], offset)
    expected = offset + np.outer(np.linspace(0.05, 1, 20), speed)
    np.testing.assert_allclose(centres, expected, atol=1e-7)
    assert np.abs(flight["body_pos"] - np.outer(np.linspace(0.05, 1, 20), speed)).max() > 0.1


def test_the_axes_a_body_is_described_in_do_not_change_its_motion():
    turn = Rotation.from_euler("xyz", [0.4, -0.8, 1.1])
    about = turn.as_matrix()
    force, moment = np.array([1.0, 2.0, 3.0]), np.array([0.3, -0.2, 0.5])
    plain = body_of(extra_mass=2.0, extra_inertia_KA=TENSOR.tolist(),
                    ext_force_b=force.tolist(), ext_moment_b=moment.tolist())
    turned = body_of(turned=turn, extra_mass=2.0,
                     extra_inertia_KA=(about.T @ TENSOR @ about).tolist(),
                     ext_force_b=(about.T @ force).tolist(),
                     ext_moment_b=(about.T @ moment).tolist())
    flights = [flown(system) for system in (plain, turned)]
    np.testing.assert_allclose(flights[0]["body_pos"], flights[1]["body_pos"], atol=1e-8)
    in_plain_axes = flights[1]["body_omega"] @ about.T
    np.testing.assert_allclose(flights[0]["body_omega"], in_plain_axes, atol=1e-8)


def test_a_body_hung_off_its_centre_of_mass_falls_without_turning():
    system = body_of([([1.0, 0, 0], 3.0)], extra_mass=1.0, extra_inertia_KA=TENSOR.tolist())
    out = rates(system, "d.body_vel", "d.body_omega")
    assert out["d.body_vel"][0].tolist() == pytest.approx([0, 0, -G])
    assert np.abs(out["d.body_omega"]).max() < 1e-12


def test_angular_damping_stops_a_body_spinning_at_its_rate():
    system = body_of(extra_mass=1.0, extra_inertia_KA=np.diag([1.0, 1.0, 1.0]).tolist(),
                     angular_damping=[2.0, 0.0, 0.0])
    spin = flown(system, body_omega=np.array([3.0, 0, 0]))["body_omega"][:, 0]
    np.testing.assert_allclose(spin, 3 * np.exp(-2 * np.linspace(0.05, 1, 20)), rtol=1e-7)


def test_a_body_on_its_sphere_neither_drifts_sideways_nor_turns_about_its_radial():
    radial = np.array([0.6, 0, 0.8])
    model = Model(body_of(pos=5 * radial, extra_mass=1.0, extra_inertia_KA=np.eye(3).tolist()))
    model.start(model.state(body_vel=np.array([1.0, 2.0, 1.0])), 1e-9, 1e-9)
    p = model.parameters(body_fix_sphere=1.0, body_external_moment_b=2 * radial)
    states = model.fly([p] * 10, 0.1)
    pos = model.part(states, "x.body_pos")[:, 0]
    np.testing.assert_allclose(np.cross(pos, radial), 0, atol=1e-7)
    assert abs(np.linalg.norm(pos[-1]) - 5) > 1
    np.testing.assert_allclose(model.part(states, "x.body_quat")[-1, 0], [1, 0, 0, 0], atol=1e-9)
