"""How the settings' `lines` model tethers and bridle lines: their drag, sag and segments."""

import json

import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from conftest import SETTINGS, at_rest, rates, ribbed_kite, ribbed_mesh, system_of
from symawe_casadi import LibraryError, Model, System

DIAMETER, DENSITY, STIFFNESS, DRAG, FRICTION = 0.0025, 724.0, 2.7e5, 1.1, 0.01
LENGTH = 8.0
RHO = 1.225
MATERIAL = dict(name="line", law="linear", parameters=dict(
    density=DENSITY, youngs_modulus=STIFFNESS / (np.pi / 4 * DIAMETER**2)))


def with_lines(**lines):
    return {**SETTINGS, "lines": lines}


def stretched(end, wind=(0, 0, 0), held=True, line=(), blocks=None, **lines):
    """A line of 8 m from the origin to `end`, of the columns `line` besides its own, among
    other `blocks`."""
    return system_of(
        wind, settings=with_lines(**lines), materials=[MATERIAL],
        points=[dict(name="base", pos_ENU=[0, 0, 0], fixed=True),
                dict(name="end", pos_ENU=list(end), fixed=held, extra_mass=5.0)],
        segments=[dict(name="line", points=["base", "end"], rest_length=LENGTH,
                       diameter=DIAMETER, material="line", drag_coeff=DRAG,
                       friction_coeff=FRICTION, unit_damping=100.0) | dict(line)],
        **(blocks or {}))


def block_and_tackle(lower=(), pulley=(), **lines):
    """A weight under a rope over a pulley, whose sides are held at the left and the right, and
    under nothing else; a winch's tether of two segments hangs beside it, the `lower` of them
    and the `pulley` with columns of their own."""
    line = dict(diameter=DIAMETER, material="line", drag_coeff=DRAG, unit_damping=100.0)
    return system_of(
        (5.0, 0, 0), settings=with_lines(**lines), materials=[MATERIAL],
        points=[dict(name="left", pos_ENU=[-1, 0, 10], fixed=True),
                dict(name="right", pos_ENU=[1, 0, 10], fixed=True),
                dict(name="weight", pos_ENU=[0, 0, 6], extra_mass=10.0),
                dict(name="middle", pos_ENU=[-1, 0, 8], extra_mass=0.0),
                dict(name="low", pos_ENU=[-1, 0, 6], extra_mass=5.0)],
        segments=[dict(name="a", points=["left", "weight"], rest_length=4.1, **line),
                  dict(name="b", points=["weight", "right"], rest_length=4.1, **line),
                  dict(name="upper", points=["left", "middle"], rest_length=2.0, **line),
                  dict(name="lower", points=["middle", "low"], rest_length=2.0, **line)
                  | dict(lower)],
        pulleys=[dict(name="block", segments=["a", "b"], efficiency=1.0, damping=50.0)
                 | dict(pulley)],
        tethers=[dict(name="tether", segments=["upper", "lower"])],
        winches=[dict(name="drum", tethers=["tether"], winch_point="left", brake=True)])


def hang_as_parabola(model, x, span, n_parts):
    """Puts the points between the parts of a line of the `span` along x where the wind along y
    hangs it, and returns their shares of the way along it."""
    share = np.arange(1, n_parts) / n_parts
    depth = np.sqrt(3 / 8 * span * max(LENGTH - span, 1e-3))
    for k, along in enumerate(share, 1):
        model.row(x, "x.pos", f"line_point_{k}")[1] = 4 * depth * along * (1 - along)
    return share


def force_at_base(span, wind, n_parts):
    """What a sagging line of `n_parts` segments pulls its base by at rest [N], its end at `span`
    along x, sought from the parabola that the wind along y hangs it in."""
    model = Model(stretched([span, 0, 0], (0, wind, 0), sag=True, bridle_segments=n_parts))
    x, p = model.state(), model.parameters()
    if n_parts > 1:
        hang_as_parabola(model, x, span, n_parts)
        x, found = model.find_equilibrium(x, p, hold_pose=False, rtol=1e-6)
        assert found.converged
    return model.evaluate(x, p, "force")["force"][0]


def test_one_segment_bears_the_drag_of_a_line_swept_about_its_end():
    """The crossflow grows from nothing at the base to the speed of the end, so the end bears a
    quarter of the drag in that speed and the base a twelfth."""
    speed = 30.0
    full = 0.5 * RHO * DRAG * DIAMETER * LENGTH * speed**2
    for sag, at_end, at_base in ((True, 1 / 4, 1 / 12), (False, 1 / 8, 1 / 8)):
        out = rates(stretched([0, 0, LENGTH], held=False, sag=sag), "drag_src", "drag_dst",
                    state=dict(vel=[[speed, 0, 0]]))
        np.testing.assert_allclose(out["drag_dst"][0], [-at_end * full, 0, 0], rtol=1e-3)
        np.testing.assert_allclose(out["drag_src"][0], [-at_base * full, 0, 0], rtol=1e-3)


@pytest.mark.parametrize("degrees", [0, 20, 45, 90])
def test_the_wind_across_a_sagging_line_drags_it_and_the_wind_along_it_rubs(degrees):
    speed, angle = 20.0, np.radians(degrees)
    along = np.array([np.cos(angle), 0, np.sin(angle)])
    across = np.array([np.sin(angle), 0, -np.cos(angle)])
    out = rates(stretched(LENGTH * along, (speed, 0, 0), sag=True), "drag_src", "drag_dst")
    expected = (DRAG * np.sin(angle)**2 * across
                + np.pi * FRICTION * np.cos(angle)**2 * along) * speed**2
    np.testing.assert_allclose((out["drag_src"] + out["drag_dst"])[0],
                               0.5 * RHO * DIAMETER * LENGTH * expected, rtol=1e-3, atol=1e-9)


@pytest.mark.parametrize("shortened, apart", [(-5e-4, 1e-3), (0.0, 1e-3), (1e-3, 2e-3),
                                              (0.01, 0.01), (0.05, 0.04)])
def test_one_sagging_segment_pulls_as_a_line_of_many(shortened, apart):
    """Ends 8 m apart and nearer, in a wind of 20 m/s across: pulls of 150 to 5 N."""
    one, many = (force_at_base((1 - shortened) * LENGTH, 20.0, n) for n in (1, 40))
    assert np.linalg.norm(one - many) < apart * np.linalg.norm(many)


def peak_as_it_snaps_taut(n_parts):
    """The largest pull on its base [N] of a slack line whose end is thrown outwards at 5 m/s."""
    span, speed = 0.95 * LENGTH, 5.0
    model = Model(stretched([span, 0, 0], (0, 20.0, 0), held=False, sag=True,
                            bridle_segments=n_parts))
    x, p = model.state(), model.parameters()
    for k, share in enumerate(hang_as_parabola(model, x, span, n_parts), 1):
        model.row(x, "x.vel", f"line_point_{k}")[0] = share * speed
    model.row(x, "x.vel", "end")[0] = speed
    model.start(x, 1e-7, 1e-7)
    return max(np.linalg.norm(model.evaluate(x, p, "force")["force"][0])
               for x in model.fly([p] * 200, 1e-3))


def test_a_few_sagging_segments_snap_taut_as_a_line_of_many():
    many = peak_as_it_snaps_taut(12)
    assert np.isclose(peak_as_it_snaps_taut(3), many, rtol=0.02)
    assert np.isclose(peak_as_it_snaps_taut(1), many, rtol=0.05)


def test_a_sagging_line_goes_slack_smoothly_and_never_pushes():
    def tension(length, **lines):
        return rates(stretched([length, 0, 0], (0, 20.0, 0), **lines), "tension")["tension"][0, 0]

    lengths = np.linspace(0.5 * LENGTH, 1.001 * LENGTH, 400)
    pulls = np.array([tension(length, sag=True) for length in lengths])
    assert np.all(np.diff(pulls) > 0) and pulls[0] > 0
    assert np.isclose(pulls[-1], 1e-3 * STIFFNESS, rtol=0.02)
    assert tension(0.9 * LENGTH) < -1000


def test_the_damping_of_a_sagging_line_does_not_push_when_its_ends_close_in():
    system = stretched([1.0001 * LENGTH, 0, 0], held=False, sag=True)
    found = rates(system, "tension", "spring", state=dict(vel=[[-20.0, 0, 0]]))
    assert found["tension"][0, 0] == 0
    np.testing.assert_array_equal(found["spring"][0], np.zeros(3))


def test_a_rod_stays_straight_among_sagging_lines():
    ends, rod = [0.99 * LENGTH, 0, 0], dict(compression_frac=1.0)
    out = [rates(stretched(ends, (0, 20.0, 0), line=rod, sag=sag), "tension", "drag_src")
           for sag in (True, False)]
    for field in out[0]:
        np.testing.assert_array_equal(out[0][field], out[1][field])
    assert np.isclose(out[0]["tension"][0, 0], -0.01 * STIFFNESS)


@pytest.mark.parametrize("length", [0.9 * LENGTH, LENGTH, 1.001 * LENGTH])
def test_the_derivatives_of_a_sagging_line_are_its_slopes(length):
    model = Model(stretched([length, 0.1, 0.2], (3.0, 20.0, 1.0), held=False, sag=True))
    x, p = model.state(vel=[[1.0, -2.0, 0.5]]), model.parameters()
    by_state, by_parameters = model.linearize(x, p)
    noise = np.random.default_rng(0)
    dx, dp = 1e-6 * noise.standard_normal(x.shape), 1e-6 * p * noise.standard_normal(p.shape)
    change = (model.rate(x + dx, p + dp) - model.rate(x - dx, p - dp)) / 2
    np.testing.assert_allclose(by_state @ dx + by_parameters @ dp, change, rtol=0,
                               atol=1e-5 * np.abs(change).max())


def test_tethers_and_bridle_lines_have_the_segments_the_settings_ask_for():
    system = block_and_tackle(tether_segments=6, bridle_segments=3)
    names = system.names("segments")
    assert [sum(name.startswith(line) for name in names)
            for line in ("a_", "b_", "upper_", "lower_")] == [3] * 4
    assert len(block_and_tackle(bridle_segments=3).names("segments")) == 2 + 6
    rods = stretched([LENGTH, 0, 0], line=dict(compression_frac=1.0), bridle_segments=3)
    assert rods.names("segments") == ["line"]
    with pytest.raises(LibraryError, match="tether_segments must be a multiple"):
        block_and_tackle(tether_segments=3)


def test_the_rods_of_a_tether_stay_whole_and_keep_their_length():
    rod = dict(compression_frac=1.0)
    blocks = dict(tethers=[dict(name="tether", segments=["line"])],
                  winches=[dict(name="drum", tethers=["tether"], winch_point="base", brake=True)])
    system = stretched([LENGTH, 0, 0], line=rod, tether_segments=3, blocks=blocks)
    assert system.names("segments") == ["line"]
    with pytest.raises(LibraryError, match="tether cannot be split"):
        block_and_tackle(lower=rod, tether_segments=4)
    with pytest.raises(LibraryError, match="tether cannot be split"):
        block_and_tackle(lower=rod).split_lines(2)


def test_the_points_that_a_tether_is_split_at_have_its_damping():
    kite = ribbed_kite(Rotation.identity())
    kite["tethers"][0]["body_frame_damping"] = [1.0, 2.0, 3.0]
    kite["segments"].append(dict(name="bridle", points=["tied", "rib1_0"], diameter=0.001,
                                 material="line"))
    conditions = {"mesh": ribbed_mesh()}

    def dampings(system):
        return [system.points[f"line_point_{k}"].damping_b.tolist() for k in (1, 2)]

    def again(system, **lines):
        return System(system.document("kite"), json.dumps(with_lines(**lines)),
                      json.dumps(conditions))

    whole, split = (system_of(conditions=conditions, settings=with_lines(**lines), **kite)
                    for lines in ({}, dict(tether_segments=3)))
    for system in (split, again(split), again(whole, tether_segments=3)):
        assert dampings(system) == [[1.0, 2.0, 3.0]] * 2
        assert not system.points["tied"].damping_b.any()
    split.points["line_point_1"].damping_b = np.zeros(3)
    assert dampings(again(split)) == [[0.0] * 3, [1.0, 2.0, 3.0]]


@pytest.mark.parametrize("sides, problem", [([[], ["b"]], "sides"),
                                            ([["a", "upper"], ["b"]], "of one rest length")])
def test_sides_of_a_pulley_that_are_empty_or_uneven_are_refused(sides, problem):
    with pytest.raises(LibraryError, match=problem):
        block_and_tackle(pulley=dict(sides=sides))


@pytest.mark.parametrize("sag", [False, True])
def test_a_rope_split_on_both_sides_of_its_pulley_runs_over_it_as_before(sag):
    def settled(system):
        model = Model(system)
        x, p = at_rest(model, model.parameters()), model.parameters()
        out = model.evaluate(x, p, "pos", "mass", "rest_length")
        weight = model.system.names("points").index("weight")
        return out["pos"][weight], out["mass"].sum(), model.part(x, "x.pulley_len")[0, 0]

    whole, split = (block_and_tackle(bridle_segments=n, sag=sag) for n in (1, 4))
    (place, mass, run), (split_place, split_mass, split_run) = settled(whole), settled(split)
    assert np.isclose(split_mass, mass, rtol=1e-12)
    np.testing.assert_allclose(split_place, place, atol=5e-3)
    assert np.isclose(split_run, run, atol=5e-3)


def test_the_parts_of_a_split_rope_follow_the_pulley():
    model = Model(block_and_tackle(bridle_segments=2))
    x = model.state(pulley_len=[[3.0]], pulley_vel=[[0.4]])
    out = model.evaluate(x, model.parameters(), "rest_length", "rest_rate")
    names = model.names("rest_length")
    for line, length, rate in (("a", 3.0, 0.4), ("b", 5.2, -0.4)):
        for part in (1, 2):
            row = names.index(f"{line}_{part}")
            assert np.isclose(out["rest_length"][row, 0], length / 2)
            assert np.isclose(out["rest_rate"][row, 0], rate / 2)


def test_a_kite_whose_pulley_lines_are_split_is_written_and_read_again():
    system = block_and_tackle(bridle_segments=3)
    again = System(system.document("split"), json.dumps(
        {**SETTINGS, "environment": {**SETTINGS["environment"], "wind_vec": [5.0, 0, 0]}}))
    fields = "tension", "force", "rest_length", "d.pulley_vel"
    before, after = rates(system, *fields), rates(again, *fields)
    for field in fields:
        np.testing.assert_allclose(after[field], before[field], rtol=1e-9, atol=1e-9)


def test_split_lines_takes_the_ropes_of_pulleys_along():
    system = block_and_tackle()
    system.split_lines(2)
    assert len(system.names("segments")) == 8
