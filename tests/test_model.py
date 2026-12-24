from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from conftest import SETTINGS, hanging_line
from symawe_casadi import LibraryError, Model, VortexSettings

G = SETTINGS["system"]["g_earth"]


def trimmed(system, *fields):
    model = Model(system)
    p = model.parameters()
    return model.evaluate(model.find_trim(model.state(), p), p, *fields)


def test_hanging_line_carries_the_weight_below_each_segment(line):
    out = trimmed(line, "mass", "tension")
    weight_below = G * np.cumsum(out["mass"][::-1])[::-1][1:]
    assert np.allclose(out["tension"][:, 0], weight_below, rtol=1e-9)


def test_flight_settles_where_the_trim_says(line):
    model = Model(line)
    p = model.parameters()
    model.start(model.state())
    states = model.fly([p] * 20, 0.5)
    assert np.abs(states[-1] - model.find_trim(model.state(), p)).max() < 1e-6


def test_crosswind_drag_blows_the_line_downwind():
    pos = trimmed(hanging_line(10, wind=(10.0, 0.0, 0.0)), "pos")["pos"]
    assert np.all(np.diff(pos[:, 0]) > 0)
    assert np.allclose(pos[:, 1], 0)


def test_split_line_keeps_its_mass_and_stiffness():
    whole, split = hanging_line(10), hanging_line(10)
    split.split_lines(4)
    assert len(split.names("segments")) == 4 * len(whole.names("segments"))
    outputs = [trimmed(system, "mass", "pos") for system in (whole, split)]
    masses = [out["mass"].sum() for out in outputs]
    tips = [out["pos"][system.names("points").index("10"), 2]
            for out, system in zip(outputs, (whole, split))]
    assert np.isclose(*masses)
    assert np.allclose(tips, -10.0099, atol=1e-4)


def test_linearization_predicts_the_rate_beside_it(line):
    model = Model(line)
    x, p = model.state(), model.parameters()
    by_state, by_parameters = model.linearize(x, p)
    noise = np.random.default_rng(0)
    dx, dp = (1e-7 * noise.standard_normal(vector.shape) for vector in (x, p))
    change = (model.rate(x + dx, p + dp) - model.rate(x - dx, p - dp)) / 2
    np.testing.assert_allclose(by_state @ dx + by_parameters @ dp, change, rtol=0,
                               atol=1e-6 * np.abs(change).max())


def test_a_flight_goes_on_as_if_never_interrupted(line):
    model, interrupted = Model(line), Model(line)
    p = model.parameters()
    for each in (model, interrupted):
        each.start(each.state())
    flown = model.fly([p] * 4, 0.1)
    first = interrupted.fly([p] * 2, 0.1)
    interrupted.linearize(interrupted.state(), p)
    np.testing.assert_array_equal(np.vstack([first, interrupted.fly([p] * 2, 0.1)]), flown)


def test_copies_of_a_model_fly_apart_in_threads(line):
    model = Model(line)
    p = model.parameters()

    def fly(copy, height):
        x = copy.state()
        copy.part(x, "x.pos")[-1, 2] += height
        copy.start(x)
        return copy.fly([p] * 10, 0.05)

    heights = np.linspace(-0.1, 0.1, 8)
    in_turn = [fly(model, height) for height in heights]
    with ThreadPoolExecutor(4) as pool:
        at_once = list(pool.map(fly, [model.copy() for _ in heights], heights))
    np.testing.assert_array_equal(at_once, in_turn)


def test_each_segment_joins_its_two_points_and_knows_its_winch():
    tethers = [dict(name="held", segments=["0"]), dict(name="reeled", segments=["1", "2"])]
    winches = [dict(name="winch", tethers=["reeled"], winch_point="3")]
    model = Model(hanging_line(3, tethers=tethers, winches=winches))
    assert model.segment_points.tolist() == [[0, 1], [1, 2], [2, 3]]
    assert model.segment_winches.tolist() == [-1, 0, 0]
    assert model.tube_bodies.shape == (0, 2)


def test_state_and_parameters_take_their_parts_by_name(line):
    model = Model(line)
    x = model.state(vel=np.arange(30.0).reshape(10, 3))
    assert model.part(x, "x.vel")[1].tolist() == [3, 4, 5]
    assert model.part(np.stack([x, x]), "x.vel").shape == (2, 10, 3)
    with pytest.raises(KeyError):
        model.part(x, "tension")
    with pytest.raises(ValueError):
        model.state(vel=np.zeros((3, 10)))
    assert np.all(model.part(model.state(vel=2.0), "x.vel") == 2.0)


def test_what_the_library_refuses_is_said(line):
    model = Model(line)
    with pytest.raises(LibraryError, match="no field nothing"):
        model.evaluate(model.state(), model.parameters(), "nothing")
    with pytest.raises(LibraryError, match="no circulation"):
        Model(line, VortexSettings())
    with pytest.raises(ValueError, match="60 states"):
        model.rate(np.zeros(3), model.parameters())
