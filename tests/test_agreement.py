"""This library against numbers of SymbolicAWEModels.jl, recorded by `reference/julia/agreement`
on this repository's VortexStepMethod."""

import numpy as np
import pytest

from agreement import (entries, flight_gap, flown, gap, read_recording, recorded_model,
                       recorded_parameters, recorded_rates, recorded_state)

RAMP = (60, 100)  # steps of 0.05 s: the steering ramp from 3 s to 5 s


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


def test_v3_kite_lays_its_sections_and_solves_its_circulation_as_symbolicawemodels_does(v3):
    model = recorded_model(v3)
    for step, entry in entries(v3).items():
        if "rates" not in entry:
            continue
        found = model.evaluate(recorded_state(model, v3, entry), recorded_parameters(model, v3, step),
                               "p.induced_vel", "p.chord_weight", "p.le_offset", "p.te_offset")
        logged = np.array(entry["induced_vel"])
        assert np.abs(found["p.induced_vel"] - logged).max() < 1e-9 * np.abs(logged).max()
        assert np.abs(found["p.chord_weight"][:, 0] - entry["chord_weight"]).max() < 1e-12
        if step == 0:
            for edge in ("le", "te"):
                laid = np.array(v3["wake_sections"][f"{edge}_offset_b"])
                assert np.abs(found[f"p.{edge}_offset"] - laid).max() < 1e-12
                # SymbolicAWEModels.jl puts its forces on the sections as they were built
                built = np.array(v3["conditions"]["mesh"][f"{edge}_offset_b"])
                assert np.abs(laid - built).max() > (0.07 if edge == "te" else 0.002)


def test_v3_kite_on_its_own_circulation_differs_by_the_sections_its_forces_act_on(v3):
    """SymbolicAWEModels.jl solves the circulation on the sections laid over the struts as they
    are and puts the forces on those of the kite as built, up to 8 cm from them. Measured: the
    wing's force differs by 0.9 % and its moment by that force on 5.5 cm; over the ramp the
    flight by 0.042 m and 12.4 N."""
    model = recorded_model(v3)
    for step, entry in entries(v3).items():
        if "rates" not in entry:
            continue
        found = model.evaluate(recorded_state(model, v3, entry),
                               recorded_parameters(model, v3, step), "aero_force_b", "aero_moment_b")
        force, moment = (np.ravel(entry["outputs"][name])
                         for name in ("aero_force_b", "aero_moment_b"))
        pull = np.linalg.norm(force)
        assert np.linalg.norm(found["aero_force_b"].ravel() - force) < 0.012 * pull
        assert np.linalg.norm(found["aero_moment_b"].ravel() - moment) < 0.07 * pull
    _, position_gap, tension_gap = flight_gap(v3, flown(model, v3, *RAMP), RAMP[0])
    assert position_gap.max() < 0.05
    assert tension_gap.max() < 15


def test_a_linearization_follows_the_sections_as_they_are_laid(v3):
    recording = {**v3, "vortex": {**v3["vortex"], "rtol": 1e-12}}
    model, entry = recorded_model(recording), entries(v3)[200]
    x, p = recorded_state(model, v3, entry), recorded_parameters(model, v3, 200)
    moving = np.zeros(model.n_states)
    places = model.part(moving, "x.pos")
    places[:] = np.random.default_rng(0).standard_normal(places.shape)
    loads = ("aero_force_b", "aero_moment_b")

    def change(model):
        ends = [np.concatenate([load.ravel() for load in model.evaluate(x + step, p, *loads).values()])
                for step in (1e-5 * moving, -1e-5 * moving)]
        return (ends[0] - ends[1]) / 2e-5

    by_state, by_parameters = model.linearize(x, p, *loads)
    error = np.abs(by_state @ moving - change(model)).max()
    assert error < 1e-7 * np.abs(change(model)).max()
    mesh = {key: value for key, value in v3["conditions"]["mesh"].items()
            if key not in ("spanwise_panel_distribution", "billowing_percentage")}
    as_built = recorded_model({**recording, "conditions": {**v3["conditions"], "mesh": mesh}})
    assert np.abs(change(as_built) - change(model)).max() > 1e5 * error
    found = np.concatenate([model.part(np.arange(model.n_parameters), f"p.{name}").ravel()
                            for name in ("le_offset", "te_offset", "induced_vel", "chord_weight")])
    assert by_parameters[:, found].nnz == 0
