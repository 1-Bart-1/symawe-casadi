"""The examples of `examples/` in Python: each runs, and finds what its system must give."""

import re
import runpy
from pathlib import Path

import numpy as np
import pytest

from agreement import read_recording

EXAMPLES = Path(__file__).parents[1] / "examples"


def ran(name, capsys):
    """What the example `name` defined, and what it printed."""
    found = runpy.run_path(str(EXAMPLES / f"{name}.py"))
    return found, capsys.readouterr().out


def test_the_hanging_mass_rests_where_its_weight_stretches_the_spring(capsys):
    found, printed = ran("hanging_mass", capsys)
    weight = (1 + 724 * np.pi / 4 * 0.005**2 * 4 / 2) * 9.81
    assert found["height"] == pytest.approx(5 - 4 * (1 + weight / 500), abs=5e-3)
    assert found["tension"][-1] == pytest.approx(weight, rel=1e-2)
    assert "the mass hangs at" in printed


def test_the_rope_sags_as_a_hanging_chain_of_its_length(capsys):
    found, _ = ran("catenary_line", capsys)
    # a chain of 10 m over 8 m: sinh(u) / u = 10 / 8 and a sag of 4 (cosh(u) - 1) / u
    assert found["sag"] == pytest.approx(2.659, rel=0.04)


def test_the_rope_pulls_alike_on_both_sides_of_the_pulley(capsys):
    found, _ = ran("pulley", capsys)
    assert found["tension"]["seg1"] > 0.5
    assert found["tension"]["seg1"] == pytest.approx(found["tension"]["seg2"], rel=0.1)


def test_the_kite_of_two_plates_turns_when_steered(capsys):
    found, _ = ran("coupled_2plate_kite", capsys)
    assert np.isfinite(found["states"]).all()
    assert abs(found["heading"][0]) < 0.1 < 1 < abs(found["heading"][-1])


def test_the_matrices_of_the_rigid_kite_are_the_derivatives_of_its_rate(capsys):
    found, _ = ran("coupled_linearize", capsys)
    model, x, p = found["model"], found["x"], found["p"]
    assert found["A"].shape == (61, 61) and found["B"].shape == (61, 1)
    assert found["C"].shape == (3, 61) and found["D"].shape == (3, 1)
    direction = np.sin(np.arange(1, 62))
    direction /= np.linalg.norm(direction)
    # a step that the circulation, solved to 1e-5, changes more by and no line falls slack in
    slope = (model.rate(x + 5e-5 * direction, p) - model.rate(x - 5e-5 * direction, p)) / 1e-4
    assert found["A"] @ direction == pytest.approx(slope, rel=1e-5, abs=1e-5 * abs(slope).max())
    # SymbolicAWEModels.jl after `find_steady_state!` of its examples/coupled_linearize.jl
    settled = read_recording("rigid_steady")["log"][1]
    flown = model.evaluate(x, p, "pos", "winch_force")
    assert np.abs(flown["pos"] - settled["pos"]).max() < 7e-3
    assert flown["winch_force"].item() == pytest.approx(settled["outputs"]["winch_force"][0],
                                                        rel=0.02)


def test_the_winch_goes_to_the_length_set_without_overshoot(capsys):
    found, _ = ran("custom_tape_winch", capsys)
    length, times = found["length"], found["times"]
    assert length[times < 15][-1] == pytest.approx(45, abs=1e-2)
    assert length[-1] == pytest.approx(55, abs=1e-2)
    assert 45 - 1e-3 < length.min() and length.max() < 55 + 1e-3
    assert abs(found["speed"]).max() == pytest.approx(1.0, rel=1e-2)


def test_the_tutorial_builds_from_a_tether_to_a_wing(capsys):
    found, _ = ran("sam_tutorial", capsys)
    assert 1 < found["reeled_in"] < 20
    assert found["wing"].n_states > found["pulley"].n_states


def test_every_example_in_python_is_run_here_and_has_its_julia_script():
    scripts = {path.stem for path in EXAMPLES.glob("*.py")}
    assert scripts == set(re.findall(r'ran\("(\w+)", capsys', Path(__file__).read_text()))
    assert all((EXAMPLES / f"{name}.jl").exists() for name in scripts)
