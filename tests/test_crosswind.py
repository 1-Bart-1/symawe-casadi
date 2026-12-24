"""Kites found flying crosswind, against the balance of their own motion, flights and a pendulum."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from agreement import read_recording
from conftest import hanging_line
from symawe_casadi import LibraryError, Model, VortexSettings
from test_aerodynamics import v3_with
from test_equilibrium import tied_kite

G = 9.81
GROUND = "39"
CIRCLE = dict(elevation=33.0, azimuth=0.0, heading=90.0, azimuth_vel=-4.0)


@pytest.fixture(scope="module")
def v3():
    model = v3_with("continuous", VortexSettings())
    return model, model.parameters(wind_ground=[[8.0, 0, 0]])


def placed(model, stretch=1.0, **changed):
    """The V3 flying nose first across the wind, `stretch`ed away from the ground."""
    x = model.reposition(model.state(), {**CIRCLE, **changed}, update_vel=True)
    model.part(x, "x.pos")[:] *= stretch
    return x


@pytest.fixture(scope="module", params=[0.0, 0.144])
def found_flying(v3, request):
    model, p = v3[0].copy(), v3[1]
    # to a hundredth of the load that steering a great circle takes
    x, found = model.find_equilibrium(placed(model), p, flying=True, turn_rate=request.param,
                                      rtol=1e-6)
    assert found.converged
    return model, p, x, found, request.param


@pytest.fixture
def flying(found_flying):
    """A kite found flying, the model with the circulation of that state."""
    return found_flying[0].copy(), *found_flying[1:]


def spin_of(model, x):
    """The angular velocity about the ground that all points of `x` have."""
    pos, vel = model.part(x, "x.pos"), model.part(x, "x.vel")
    by_spin = np.vstack([np.cross(np.eye(3), r).T for r in pos])
    spin = np.linalg.lstsq(by_spin, vel.ravel(), rcond=None)[0]
    np.testing.assert_allclose(np.cross(spin, pos), vel, atol=1e-9 * np.abs(vel).max())
    return spin


def shape(model, x):
    return pdist(model.part(x, "x.pos"))


def test_the_steered_state_accelerates_as_its_steady_turn_does(flying):
    model, p, x, found, turn_rate = flying
    spin = spin_of(model, x)
    pos = model.part(x, "x.pos")
    turning = np.cross(spin, np.cross(spin, pos))
    steered = model.steer(x, p, found.steering_moment)
    out = model.evaluate(x, steered, "d.vel", "mass", "p.apparent_mass", "aero_force_b")
    weight = (out["mass"] + out["p.apparent_mass"])[model.free_points]
    left = np.linalg.norm(weight * (out["d.vel"] - turning), axis=1).max()
    assert left < 2e-4 * (np.linalg.norm(out["aero_force_b"]) + G * 12.5)
    unsteered = weight * (model.evaluate(x, p, "d.vel")["d.vel"] - turning)
    assert np.linalg.norm(unsteered, axis=1).max() > 10 * left
    on_tether = [name.startswith("1_point") or name == "1" for name in model.names("x.pos")]
    kite = ~np.array(on_tether)
    centre = (weight[kite] * pos[kite]).sum(0) / weight[kite].sum()
    # the pulleys move a little of the bridle's mass
    assert spin @ centre / np.linalg.norm(centre) == pytest.approx(turn_rate, abs=1e-7)
    np.testing.assert_allclose(found.velocity, np.cross(spin, centre), rtol=1e-5)
    assert np.linalg.norm(found.velocity) > 30 and abs(found.sideslip) < np.pi / 2


def test_a_flying_state_does_not_depend_on_where_the_search_starts(v3):
    model, p = v3
    starts = [placed(model), placed(model, azimuth_vel=-7.0), placed(model, stretch=1.01),
              placed(model, elevation_vel=1.0)]
    states = [model.find_equilibrium(x, p, flying=True, rtol=1e-6) for x in starts]
    assert all(found.converged for _, found in states)
    speed = [np.linalg.norm(found.velocity) for _, found in states]
    np.testing.assert_allclose(speed, speed[0], rtol=2e-3)
    np.testing.assert_allclose([shape(model, x) for x, _ in states],
                               np.tile(shape(model, states[0][0]), (4, 1)), atol=2e-2)


def flown(model, p, x, moment, duration, dt=0.01):
    """The change of shape [m] and the speeds [m/s] over a flight from `x`."""
    start = shape(model, x)
    model.evaluate(x, p)
    model.start(x, warm=True)
    speeds = []
    for _ in range(round(duration / dt)):
        x = model.step(model.steer(x, p, moment), dt)
        speeds.append(np.linalg.norm(model.part(x, "x.vel")[0]))
    return np.abs(shape(model, x) - start).max(), np.array(speeds), x


def test_a_simulation_flies_on_from_the_state_found(flying):
    model, p, x, found, _ = flying
    speed = np.linalg.norm(model.part(x, "x.vel")[0])
    change, speeds, _ = flown(model, p, x, found.steering_moment, 0.5)
    assert change < 0.02
    np.testing.assert_allclose(speeds, speed, rtol=0.02)
    early = flown(model, p, x, found.steering_moment, 0.05)[0]
    for factor in (0.8, 1.2):
        other = x.copy()
        model.part(other, "x.vel")[:] *= factor
        assert flown(model, p, other, found.steering_moment, 0.05)[0] > 5 * early


def test_a_flight_stays_near_the_state_found_where_it_gets_to(flying):
    model, p, x, found, turn_rate = flying
    _, speeds, later = flown(model, p, x, found.steering_moment, 2.0)
    there = model.find_equilibrium(later, p, flying=True, turn_rate=turn_rate)[1]
    assert there.converged
    assert np.linalg.norm(there.velocity) < 0.95 * np.linalg.norm(found.velocity)
    assert speeds[-1] == pytest.approx(np.linalg.norm(there.velocity), rel=0.06)


def test_damping_against_the_ground_does_not_slow_the_kite_found(v3):
    model, p = v3
    damped = p.copy()
    model.part(damped, "p.damping_w")[:] = 5.0
    given = damped.copy()
    # each from the circulation the model has: a search follows on from it
    states = [model.copy().find_equilibrium(placed(model), q, flying=True)[0]
              for q in (p, damped)]
    np.testing.assert_allclose(*states, rtol=1e-9)
    np.testing.assert_array_equal(damped, given)


def test_a_pendulum_circles_as_a_conical_one():
    model = Model(hanging_line(1, stretch=1.0))
    p = model.parameters()
    angle, turn_rate = 0.6, -2.5
    x = model.state(pos=[[np.sin(angle), 0, -np.cos(angle)]], vel=[[0, 1.0, 0]])
    x, found = model.find_equilibrium(x, p, base_point="0", flying=True, rtol=1e-10,
                                      turn_rate=turn_rate)
    assert found.converged
    pos, vel = model.part(x, "x.pos")[0], model.part(x, "x.vel")[0]
    assert np.arctan2(pos[0], -pos[2]) == pytest.approx(angle)
    # the pull across the line that its weight has turns the velocity at the rate about the line
    assert vel[1] == pytest.approx(-G * np.sin(angle) / turn_rate, rel=1e-7)
    assert np.abs(vel[[0, 2]]).max() < 1e-4  # the drag of the line


# elevation [deg], wind [m/s], branch and the tether force [N] that the finder of pull request
# 510 of SymbolicAWEModels.jl converges to on this kite, flown on this repository's vsm
PREDECESSOR = [(30.0, 10.0, "stalled", 1261.5), (40.0, 15.51, "stalled", 3087.8),
               (50.0, 15.51, "stalled", 2631.4), (50.0, 15.51, "attached", 2631.1),
               (55.0, 15.51, "attached", 2548.1), (60.0, 15.4, "attached", 2462.3),
               (65.0, 15.51, "attached", 2492.2), (70.0, 12.0, "attached", 1520.7),
               (70.0, 20.0, "attached", 4814.1), (75.0, 15.51, "stalled", 1877.3)]


def at_rest(model, elevation):
    return model.reposition(model.state(), dict(elevation=elevation, azimuth=0.0, heading=0.0))


@pytest.mark.parametrize("elevation, wind, branch, tether_force", PREDECESSOR)
def test_a_kite_at_rest_pulls_as_its_predecessor_found(v3, elevation, wind, branch, tether_force):
    model = v3[0].copy()
    p = model.parameters(wind_ground=[[wind, 0, 0]])
    x, found = model.find_equilibrium(at_rest(model, elevation), p, branch=branch)
    assert found.converged
    assert model.evaluate(x, p, "tension")["tension"].max() == pytest.approx(tether_force, rel=0.03)


def test_past_stall_the_load_the_predecessor_found_is_one_of_those_the_wing_has(v3):
    """At 70 deg in 15.51 m/s the predecessor's stalled search ends where the air's load on one
    shape depends on the circulation it is solved from, so no state of it is a reference."""
    found = read_recording("v3_past_stall")
    model = v3[0].copy()
    x = model.state()
    model.part(x, "x.pos")[:] = np.array(found["pos"])[
        [found["points"].index(name) for name in model.names("x.pos")]]
    model.part(x, "x.pulley_len")[:, 0] = found["pulley_len"]

    def load(pitches):
        """The load [N] with the wind turned through `pitches` [deg], each solved from the last."""
        flown = model.copy()
        for pitch in np.radians(pitches):
            wind = found["wind"] * np.array([np.cos(pitch), 0, -np.sin(pitch)])
            force = flown.evaluate(x, flown.parameters(wind_ground=[wind]), "aero_force_b")
        return np.linalg.norm(force["aero_force_b"])

    from_below, from_above = load(np.linspace(-20, 0, 41)), load(np.linspace(20, 0, 41))
    assert from_below < 0.9 * found["aero_force"] and found["aero_force"] < from_above
    assert from_above < 1.05 * found["aero_force"]


def test_the_branch_chooses_between_the_circulations_of_one_pose(v3):
    model = v3[0].copy()
    p = model.parameters(wind_ground=[[20.0, 0, 0]])
    x = at_rest(model, 70.0)
    lift = {}
    for branch in ("stalled", "attached"):
        y, found = model.find_equilibrium(x, p, branch=branch)
        assert found.converged
        lift[branch] = np.linalg.norm(model.evaluate(y, p, "aero_force_b")["aero_force_b"])
    assert lift["attached"] > 1.04 * lift["stalled"]


def test_a_branch_makes_the_state_at_rest_independent_of_where_the_search_starts(v3):
    """In 15.51 m/s at 40 deg the circulation that follows on from the start's ends 8 mm apart."""
    model = v3[0].copy()
    p = model.parameters(wind_ground=[[15.51, 0, 0]])
    x = at_rest(model, 40.0)
    stretched = x.copy()
    model.part(stretched, "x.pos")[:] *= 1.01
    shapes = [shape(model, model.find_equilibrium(start, p, branch="stalled")[0])
              for start in (x, stretched)]
    np.testing.assert_allclose(*shapes, atol=2e-4)


def test_what_cannot_fly_as_asked_is_refused(v3):
    model, p = v3
    x = placed(model)
    loose, tied, still = p.copy(), p.copy(), model.parameters(wind_ground=[[0.0, 0, 0]])
    model.part(loose, "p.winch_brake")[:] = 0
    model.part(tied, "p.fix_sphere")[5] = 1
    for q, options, message in ((loose, dict(flying=True), "free to reel"),
                                (loose, {}, "free to reel"),
                                (tied, dict(flying=True), "sphere"),
                                (p, dict(turn_rate=0.1), "turn rate"),
                                (still, {}, "no airflow"),
                                (p, dict(flying=True, hold_pose=False), "pose held"),
                                (p, dict(branch="stall"), "attached or stalled")):
        with pytest.raises(LibraryError, match=message):
            model.find_equilibrium(x, q, **options)
    held = Model(tied_kite())
    with pytest.raises(LibraryError, match="has no branches"):
        held.find_equilibrium(held.state(), held.parameters(), base_point="0", branch="stalled")
