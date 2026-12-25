import numpy as np
import pytest

from conftest import hanging_line, rates
from symawe_casadi import LibraryError, Model

RADIUS, INERTIA = 0.1, 0.05
DRUM = dict(drum_radius=RADIUS, gear_ratio=1.0, inertia_total=INERTIA)
LENGTH_CONTROL = dict(model="CascadedLengthWinch", v_max=0.5, position_gain=2.0,
                      velocity_gain=10.0)


def reeled_line(*winches):
    """A line of four segments, the lower two a tether and the upper two another, that the
    `winches` reel."""
    halves = [("lower", "2", "4", ["2", "3"]), ("upper", "0", "2", ["0", "1"])]
    tethers = [dict(name=name, start_point=start, end_point=end, segments=segments)
               for name, start, end, segments in halves]
    return hanging_line(4, tethers=tethers,
                        winches=[dict(name=str(k), **winch) for k, winch in enumerate(winches)])


def test_a_winch_reels_the_tether_its_document_names():
    system = reeled_line(dict(tethers=["upper"], winch_point="0"),
                         dict(tethers=["lower"], winch_point="4"))
    out = rates(system, "d.tether_len", state=dict(winch_vel=np.array([1.0, 2.0])))
    assert out["d.tether_len"][:, 0].tolist() == [2.0, 1.0]


def test_a_winch_brakes_with_the_friction_its_dynamics_give():
    friction, epsilon, speed = 100.0, 3.0, 4.0  # speeds in rad/s of the motor

    def acceleration(coulomb_friction):
        winch = dict(tethers=["upper"], winch_point="0", coulomb_friction=coulomb_friction,
                     dynamics=dict(model="TorqueWinch", friction_epsilon=epsilon), **DRUM)
        out = rates(reeled_line(winch), "d.winch_vel", state=dict(winch_vel=speed * RADIUS))
        return out["d.winch_vel"][0, 0]

    braking = RADIUS**2 * friction / INERTIA * speed / np.hypot(speed, epsilon)
    assert acceleration(0.0) - acceleration(friction) == pytest.approx(braking)


def test_a_winch_reels_all_its_tethers_and_feels_the_sum_of_their_pulls():
    winch = dict(tethers=["upper", "lower"], winch_point="2", **DRUM)
    out = rates(reeled_line(winch), "d.tether_len", "winch_force", "spring", "d.winch_vel",
                state=dict(winch_vel=1.5))
    assert np.all(out["d.tether_len"] == 1.5)
    pull = np.linalg.norm(out["spring"][2] - out["spring"][1])
    assert out["winch_force"][0, 0] == pytest.approx(pull)
    assert out["d.winch_vel"][0, 0] == pytest.approx(RADIUS**2 * pull / INERTIA)


@pytest.mark.parametrize("held, speed", [("winch_brake", 0.0), ("winch_speed_controlled", 1.5)])
def test_a_winch_that_is_held_keeps_its_speed_whatever_pulls(held, speed):
    system = reeled_line(dict(tethers=["upper"], winch_point="0", **DRUM))
    out = rates(system, "d.winch_vel", "d.tether_len", state=dict(winch_vel=1.5), **{held: 1.0})
    assert out["d.winch_vel"][0, 0] == 0.0
    assert out["d.tether_len"][1, 0] == speed


def test_the_holding_torque_keeps_a_winch_at_rest():
    model = Model(reeled_line(dict(tethers=["upper"], winch_point="0", **DRUM)))
    x, p = model.state(), model.parameters()
    torque = model.evaluate(x, p, "holding_torque")["holding_torque"]
    out = model.evaluate(x, model.parameters(torque=torque), "d.winch_vel", "winch_force")
    assert out["winch_force"][0, 0] > 1.0
    assert torque[0, 0] == pytest.approx(-RADIUS * out["winch_force"][0, 0])
    assert out["d.winch_vel"][0, 0] == pytest.approx(0.0, abs=1e-9)


def test_a_length_controlled_winch_reels_to_its_set_length_at_its_speed_limit():
    winch = dict(tethers=["upper"], winch_point="0", dynamics=LENGTH_CONTROL, **DRUM)
    model = Model(reeled_line(winch))
    p = model.parameters(winch_set_length=4.0)
    model.start(model.state())
    states = model.fly([p] * 100, 0.1)
    speeds = model.part(states, "x.winch_vel")[:, 0, 0]
    lengths = model.row(states, "x.tether_len", "upper")[:, 0]
    assert speeds.max() == pytest.approx(LENGTH_CONTROL["v_max"], rel=1e-6)
    assert lengths[-1] == pytest.approx(4.0, abs=1e-5)


def test_a_winch_starts_at_the_speed_its_document_gives():
    model = Model(reeled_line(dict(tethers=["upper"], winch_point="0", init_vel=0.7)))
    assert model.part(model.state(), "x.winch_vel")[0, 0] == 0.7


@pytest.mark.parametrize("winches, message", [
    ([dict(tethers=["upper"], dynamics=dict(model="MagicWinch"))], "MagicWinch, none of"),
    ([dict(tethers=["upper"], dynamics=dict(model="CascadedLengthWinch"))], "v_max is missing"),
    ([dict(tethers=[])], "must name a tether"),
    ([dict(tethers=["upper"]), dict(tethers=["upper"])], "another winch reels")])
def test_a_winch_that_cannot_be_is_refused(winches, message):
    with pytest.raises(LibraryError, match=message):
        reeled_line(*(dict(winch_point="0", **winch) for winch in winches))
