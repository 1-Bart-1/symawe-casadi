"""This library against numbers of SymbolicAWEModels.jl, recorded by `reference/julia/agreement`
on this repository's VortexStepMethod."""

import numpy as np
import pytest

from agreement import (entries, flight_gap, flown, gap, read_recording, recorded_model,
                       recorded_parameters, recorded_rates, recorded_state)

RAMP = (60, 100)  # steps of 0.05 s: the steering ramp from 3 s to 5 s
SECTIONS = ("strut_left", "strut_weight", "le_offset_b", "te_offset_b")


@pytest.fixture(scope="module")
def v3():
    return read_recording("v3")


def test_v3_kite_responds_to_the_logged_wake_as_symbolicawemodels_does(v3):
    model = recorded_model(v3, vortex=False)
    for step, entry in entries(v3).items():
        if "rates" not in entry:
            continue
        expected = recorded_rates(model, v3, entry)
        expected["tension"] = np.reshape(entry["tension"], (-1, 1))
        expected.update({name: np.array(entry["outputs"][name])
                         for name in ("aero_force_b", "aero_moment_b")})
        found = gap(model, recorded_state(model, v3, entry),
                    recorded_parameters(model, v3, step, wake=step), expected)
        assert found["tension"] < 1e-10
        assert found["d.vel"] < 1e-8
        assert found["d.pulley_vel"] < 1e-6
        assert max(found["aero_force_b"], found["aero_moment_b"]) < 1e-11


def test_v3_kite_flies_through_the_steering_ramp_on_the_logged_wake(v3):
    flight = flown(recorded_model(v3, vortex=False), v3, *RAMP, wake=True)
    _, position_gap, tension_gap = flight_gap(v3, flight, RAMP[0])
    assert len(position_gap) == RAMP[1] - RAMP[0] + 1
    assert position_gap.max() < 1e-4
    assert tension_gap.max() < 0.1


def test_the_circulation_is_that_of_symbolicawemodels_on_the_sections_it_solves_on(v3):
    start = entries(v3)[0]
    logged = np.array(start["induced_vel"])

    def wake_gap(recording):
        model = recorded_model(recording)
        found = model.evaluate(recorded_state(model, recording, start),
                               recorded_parameters(model, recording, 0),
                               "p.induced_vel", "p.chord_weight")
        return (np.abs(found["p.induced_vel"] - logged).max() / np.abs(logged).max(),
                np.abs(found["p.chord_weight"][:, 0] - start["chord_weight"]).max())

    mesh = {**v3["conditions"]["mesh"], **v3["wake_sections"]}
    on_its_sections = {**v3, "conditions": {**v3["conditions"], "mesh": mesh}}
    assert max(wake_gap(on_its_sections)) < 1e-9
    # its forces act on sections frozen when the kite was built, which this library solves on too
    assert wake_gap(v3)[0] > 0.05
    moved = [np.abs(np.array(v3["wake_sections"][key]) - v3["conditions"]["mesh"][key]).max()
             for key in ("le_offset_b", "te_offset_b")]
    assert 0.05 < max(moved) < 0.1


def test_v3_kite_flies_the_ramp_on_its_own_circulation_near_symbolicawemodels(v3):
    flight = flown(recorded_model(v3), v3, *RAMP)
    _, position_gap, tension_gap = flight_gap(v3, flight, RAMP[0])
    assert position_gap.max() < 0.1
    assert tension_gap.max() < 25
