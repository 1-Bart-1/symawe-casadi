"""Runs: checked before they start, simulated under winch control, saved and named by a project."""

import json

import numpy as np
import pytest

from conftest import SETTINGS, hanging_line
from symawe_casadi import LibraryError, Model, project_file, read_project

HOLDING = dict(tethers=["line"], winch_point="0", drum_radius=0.1, gear_ratio=1.0,
               inertia_total=0.05)
LINE = dict(name="line", start_point="0", end_point="4", segments=["0", "1", "2", "3"])


def reeled_line():
    """A line of four segments that a winch at its top reels."""
    return hanging_line(4, tethers=[LINE], winches=[dict(name="winch", **HOLDING)])


def test_all_that_would_break_a_run_is_in_one_message():
    model = Model(hanging_line(4))
    x, p = model.state(), model.parameters()
    assert model.check_run(x, p) == []
    model.row(p, "p.extra_mass", "2")[:] = -5.0
    model.row(p, "p.rest_length", "3")[:] = 0.0
    with pytest.raises(LibraryError) as refused:
        model.check_run(x, p)
    for problem in ("mass of 2 must be positive", "rest_length of 3 must be positive"):
        assert problem in str(refused.value)


def test_numbers_that_are_none_are_named():
    model = Model(hanging_line(4))
    x, p = model.state(), model.parameters()
    model.row(x, "x.pos", "3")[1] = np.nan
    model.row(p, "p.diameter", "1")[:] = np.inf
    with pytest.raises(LibraryError, match="x.pos of 3 is not finite\np.diameter of 1 is not"):
        model.check_run(x, p)


def test_a_suspicious_number_is_told_of_but_not_refused():
    model = Model(reeled_line())
    p = model.parameters(winch_inertia=1e-9, diameter=4.0)
    told = model.check_run(model.state(), p)
    assert "p.winch_inertia of winch is very small" in told
    assert "p.diameter of 2 is not between 0 and 1 m" in told
    with pytest.raises(LibraryError, match="p.winch_gear_ratio of winch must be positive"):
        model.check_run(model.state(), model.parameters(winch_gear_ratio=0.0))


def test_a_winch_under_its_holding_torque_keeps_the_line_at_rest():
    model = Model(reeled_line())
    p = model.parameters()
    x = model.find_trim(model.state(), p)
    length = model.part(x, "x.tether_len")
    held = model.simulate(x, p, np.zeros((40, 1)), 0.05)
    assert model.part(held, "x.tether_len") == pytest.approx(np.tile(length, (40, 1, 1)),
                                                             abs=1e-5)
    loose = model.simulate(x, p, np.full((40, 1), 1.0), 0.05)
    assert abs(model.part(loose[-1], "x.tether_len") - length)[0, 0] > 1e-2


def test_a_kite_is_put_back_after_every_interval():
    model = Model(hanging_line(4))
    x, p = model.state(vel=[[2.0, 0, 0]] * 4), model.parameters()
    sideways = dict(base_point="0", rot_point="4", elevation=10.0, azimuth=0.0, heading=0.0)
    every, dt = 5, 0.05
    states = model.simulate(x, p, np.zeros((2 * every, 0)), dt, reposition_every=every,
                            transforms=[sideways])
    model.start(x)
    alone = model.fly([p] * every, dt)
    assert states[:every] == pytest.approx(alone, abs=1e-12)
    model.start(model.reposition(alone[-1], sideways))
    assert states[every:] == pytest.approx(model.fly([p] * every, dt), abs=1e-12)


def test_a_state_is_saved_and_read_back_to_the_last_bit(tmp_path, rng=np.random.default_rng(3)):
    model = Model(reeled_line())
    x = model.state() + rng.normal(size=model.n_states)
    p = model.parameters() * rng.normal(size=model.n_parameters)
    model.save_state(tmp_path / "state.json", x, p)
    x_back, p_back = Model(reeled_line()).load_state(tmp_path / "state.json")
    assert np.array_equal(x_back, x) and np.array_equal(p_back, p)
    with pytest.raises(LibraryError, match="is of other components"):
        Model(hanging_line(5)).load_state(tmp_path / "state.json")


def test_a_project_names_the_files_of_its_system(tmp_path):
    system = hanging_line(4)
    (tmp_path / "files").mkdir()
    system.write(tmp_path / "files" / "line.yaml", "line")
    (tmp_path / "settings.yaml").write_text(json.dumps(SETTINGS))
    project = tmp_path / "system.yaml"
    project.write_text('system:\n    sim_settings: "settings.yaml"\n'
                       '    structural_geometry: "files/line.yaml"\n')
    assert np.array_equal(Model(read_project(project)).state(), Model(system).state())
    with pytest.raises(LibraryError, match="system.yaml: .*vsm_settings is missing"):
        project_file(project, "vsm_settings")
