from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from conftest import at_rest, system_of
from symawe_casadi import LibraryError, Model, VortexSettings, read_project
from test_aerodynamics import at_step, flight, v3_with  # noqa: F401
from test_tube_models import TIMOSHENKO, two_bodies

G = 9.81
EXAMPLES = Path(__file__).parents[1] / "examples"


def tied_kite():
    """A tetrahedron of lines, 1 to 4 kg at its corners, on a tether of three segments."""
    up = np.array([1, 0, 1]) / np.sqrt(2)
    turned = Rotation.align_vectors([up], [[0, 0, 1.0]])[0]
    corners = 30 * up + turned.apply([[0, 0, 0], [2, 0, 3], [-1, 2, 3], [-1, -2, 3]])
    places = np.vstack([[10 * k * up for k in range(3)], corners])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (3, 6), (4, 5), (5, 6), (6, 4)]
    return system_of(
        materials=[dict(name="line", law="linear",
                        parameters=dict(density=700.0, youngs_modulus=1e9))],
        points=[dict(name=str(k), pos_ENU=place.tolist(), fixed=k == 0,
                     extra_mass=max(k - 2.0, 0.0)) for k, place in enumerate(places)],
        segments=[dict(name=f"{a}-{b}", points=[str(a), str(b)], material="line", diameter=0.002,
                       rest_length=float(np.linalg.norm(places[a] - places[b])),
                       compression_frac=0.1) for a, b in pairs],
        tethers=[dict(name="tether", segments=["0-1", "1-2", "2-3"])],
        winches=[dict(name="winch", tethers=["tether"], winch_point="0", brake=True)])


def test_a_held_kite_is_out_of_balance_by_a_turn_as_one_piece():
    model = Model(tied_kite())
    p = model.parameters()
    for name, lift in zip("3456", (0.0, 60.0, 80.0, 100.0)):
        model.row(p, "p.external_force", name)[:] = [20.0, 0, lift]
    x = model.state()
    model.part(x, "x.pos")[:] += 0.1 * np.random.default_rng(0).standard_normal((6, 3))
    rest, found = model.find_equilibrium(x, p, base_point="0", rtol=1e-8)
    assert found.converged
    pos = model.part(rest, "x.pos")
    acc = model.part(model.rate(rest, p), "x.vel")
    # only the points off the tether accelerate, along one turn about the base
    np.testing.assert_allclose(acc[:3], 0, atol=1e-3)
    by_turn = np.vstack([np.cross(np.eye(3), r).T for r in pos[3:]])
    turn = np.linalg.lstsq(by_turn, acc[3:].ravel(), rcond=None)[0]
    np.testing.assert_allclose(acc[3:], np.cross(turn, pos[3:]), atol=1e-4)
    assert np.linalg.norm(turn) > 0.01
    mass = model.evaluate(rest, p, "mass")["mass"][1:, 0]
    loads = model.part(p, "p.external_force")[1:] - np.outer(mass, [0, 0, G])
    np.testing.assert_allclose(found.moment, np.cross(pos, loads).sum(0), rtol=1e-6)


def test_the_shape_of_a_held_kite_does_not_depend_on_where_it_starts():
    model = Model(tied_kite())
    p = model.parameters()
    for name in "456":
        model.row(p, "p.external_force", name)[:] = [30.0, 0, 90.0]
    x = model.state()

    def at_rest(start):
        rest, found = model.find_equilibrium(start, p, base_point="0", rtol=1e-9)
        assert found.converged
        return rest

    stretched = x.copy()
    model.part(stretched, "x.pos")[:] *= 1.03
    rest, other = at_rest(x), at_rest(stretched)
    # the pose is held step by step, so the two ways end a small turn apart, which the loads see
    turn = Rotation.align_vectors(model.part(rest, "x.pos"), model.part(other, "x.pos"))[0]
    assert turn.magnitude() < 1e-3
    model.part(other, "x.pos")[:] = turn.apply(model.part(other, "x.pos"))
    shapes = [pdist(np.vstack([[0, 0, 0], model.part(found, "x.pos")]))
              for found in (rest, at_rest(other))]
    np.testing.assert_allclose(*shapes, atol=1e-5)


def test_a_state_in_balance_is_an_equilibrium_whose_pose_takes_no_moment():
    model = Model(two_bodies(anchor_b=[-0.2, 0, 0.1], **TIMOSHENKO))
    p = model.parameters()
    balanced = at_rest(model, p)
    rest, found = model.find_equilibrium(balanced, p, base_point="ground")
    assert found.converged and found.iterations == 0
    np.testing.assert_allclose(rest, balanced)
    np.testing.assert_allclose(found.moment, 0, atol=1e-6)


def test_the_v3_settles_under_the_aerodynamics_of_its_own_shape():
    model = v3_with("continuous", VortexSettings())
    p = model.parameters(wind_ground=[[15.51, 0, 0]])
    x = model.reposition(model.state(), dict(elevation=50.0, azimuth=0.0, heading=0.0))
    stretched = x.copy()
    model.part(stretched, "x.pos")[:] *= 1.01
    shapes = []
    for start in (x, stretched):
        rest, found = model.find_equilibrium(start, p)
        assert found.converged
        assert not any(model.part(rest, f"x.{name}").any() for name in ("vel", "pulley_vel"))
        shapes.append(pdist(model.part(rest, "x.pos")))
    np.testing.assert_allclose(*shapes, atol=2e-3)
    again, repeated = model.find_equilibrium(rest, p)
    assert repeated.iterations == 0
    np.testing.assert_array_equal(again, rest)


def test_a_steady_state_is_flown_to_with_the_winches_braked(flight):  # noqa: F811
    model = v3_with("continuous")
    model.run.abs_tol = model.run.rel_tol = 1e-8
    x, p = at_step(model, flight)
    model.part(p, "p.winch_brake")[:] = 0
    before = p.copy()
    found = model.find_steady_state(x, p, duration=0.2, dt=0.05)
    np.testing.assert_array_equal(p, before)
    flown = {}
    for brake in (0, 1):
        model.part(p, "p.winch_brake")[:] = brake
        model.start(x)
        flown[brake] = model.fly([p] * 4, 0.05)[-1]
    np.testing.assert_allclose(found, flown[1], rtol=0, atol=2e-5)
    assert np.abs(found - flown[0]).max() > 1e-2


def test_a_steady_state_is_flown_to_with_the_wing_solved_at_every_step():
    """As `find_steady_state!` of SymbolicAWEModels.jl, whose `vsm_interval` is 1 unless given."""
    system = read_project(EXAMPLES / "data" / "2plate_kite" / "rigid_system.yaml")
    model = Model(system, VortexSettings(of=system))
    x, p = model.state(), model.parameters()
    found = model.find_steady_state(x, p)
    model.run.aero_interval = 200
    np.testing.assert_array_equal(model.find_steady_state(x, p), found)
    assert model.run.aero_interval == 200
    held = model.parameters(winch_brake=1.0, body_fix_sphere=1.0)
    model.start(x)
    seldom = model.fly([held] * 10, 0.2)[-1]
    assert abs(model.part(seldom - found, "x.body_quat")).max() > 0.01


def test_an_equilibrium_without_a_base_is_refused():
    model = Model(tied_kite())
    with pytest.raises(LibraryError, match="base point"):
        model.find_equilibrium(model.state(), model.parameters())
    with pytest.raises(LibraryError, match="no point named nowhere"):
        model.find_equilibrium(model.state(), model.parameters(), base_point="nowhere")
