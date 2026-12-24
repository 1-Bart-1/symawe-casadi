"""This library against numbers of SymbolicAWEModels.jl, recorded by `reference/julia/agreement`
on this repository's VortexStepMethod."""

import numpy as np
import pytest

from agreement import (entries, flight_gap, flown, flown_states, gap, given_parameters,
                       read_recording, recorded_model, recorded_parameters, recorded_rates,
                       recorded_state, rows_of)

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
        found = model.evaluate(recorded_state(model, v3, entry),
                               recorded_parameters(model, v3, step), "p.induced_vel",
                               "p.chord_weight", "p.le_offset", "p.te_offset")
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
    model, loads = recorded_model(v3), ("aero_force_b", "aero_moment_b")
    for step, entry in entries(v3).items():
        if "rates" not in entry:
            continue
        found = model.evaluate(recorded_state(model, v3, entry),
                               recorded_parameters(model, v3, step), *loads)
        force, moment = (np.ravel(entry["outputs"][name]) for name in loads)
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
        ends = [np.concatenate([load.ravel() for load in found.values()])
                for found in (model.evaluate(x + step, p, *loads)
                              for step in (1e-5 * moving, -1e-5 * moving))]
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


def ends(recording):
    """The first and the last entry of a recording's log, which hold the response."""
    return recording["log"][0], recording["log"][-1]


@pytest.mark.parametrize("case, bound", [("none", 1e-9), ("torque_winch", 1e-9),
                                         ("cascaded_winch", 1e-9), ("continuous", 1e-8),
                                         ("flow_curvature", 1e-8)])
def test_a_system_responds_as_symbolicawemodels_does(case, bound):
    """Kites on the wake logged with the state; pulleys by the difference of two tensions."""
    recording = read_recording(case)
    model = recorded_model(recording, vortex=False)
    for entry in ends(recording):
        expected = recorded_rates(model, recording, entry)
        expected["tension"] = np.reshape(entry["outputs"]["tension"], (-1, 1))
        if "induced_vel" in entry:
            expected.update({name: np.array(entry["outputs"][name])
                             for name in ("aero_force_b", "aero_moment_b")})
        found = gap(model, recorded_state(model, recording, entry),
                    given_parameters(model, recording, entry), expected)
        assert found.pop("d.pulley_vel", 0) < 1e-6
        assert max(found.values()) < bound


@pytest.mark.parametrize("case", ["none", "torque_winch", "cascaded_winch"])
def test_a_system_without_a_wake_moves_as_symbolicawemodels_does(case):
    """20 steps of 0.05 s at a tolerance of 1e-10, in which the points move 0.2 to 10 m."""
    recording = read_recording(case)
    model = recorded_model(recording)
    for state, entry in zip(flown_states(model, recording), recording["log"][1:]):
        for field in ("x.pos", "x.tether_len"):
            logged = rows_of(model, recording, field, entry[field[2:]])
            assert np.abs(model.part(state, field) - logged.reshape(-1, logged.shape[-1]
                          if logged.ndim > 1 else 1)).max() < 1e-8


@pytest.mark.parametrize("case", ["tube_timoshenko", "tube_timoshenko_energy", "tube_elastic",
                                  "tube_elastic_energy"])
def test_a_body_on_a_tube_moves_as_symbolicawemodels_has_it(case):
    recording = read_recording(case)
    model = recorded_model(recording)
    tip = model.names("x.body_pos").index("tip")
    for entry in ends(recording):
        x, p = recorded_state(model, recording, entry), given_parameters(model, recording)
        expected = recorded_rates(model, recording, entry)
        found = model.evaluate(x, p, "d.body_vel", "d.body_omega", "p.body_angular_damping")
        # SymbolicAWEModels.jl gives the angular acceleration before its damping
        undamped = found["d.body_omega"] + found["p.body_angular_damping"] * entry["body_omega"]
        for ours, theirs in ((found["d.body_vel"], expected["d.body_vel"]),
                             (undamped, expected["d.body_omega"])):
            assert np.abs(ours[tip] - theirs[tip]).max() < 1e-9 * np.abs(theirs[tip]).max()
    for state, entry in zip(flown_states(model, recording), recording["log"][1:]):
        assert np.abs(model.part(state, "x.body_pos") - entry["body_pos"]).max() < 1e-9


@pytest.mark.parametrize("case", ["continuous", "flow_curvature", "apparent_mass"])
def test_a_kite_of_two_plates_solves_the_circulation_of_symbolicawemodels(case):
    """Its forces act on the sections the circulation was solved on, those of
    SymbolicAWEModels.jl on the sections as built, 1.1 to 1.4 cm from them: 4 to 5 % of the
    wing's force and 2 to 3 cm after 20 steps, in which the kite moves 0.7 to 1.1 m."""
    recording = read_recording(case)
    model = recorded_model(recording)
    for entry in ends(recording):
        x, p = recorded_state(model, recording, entry), given_parameters(model, recording)
        found = model.evaluate(x, p, "p.induced_vel", "p.chord_weight", "aero_force_b")
        logged = np.array(entry["induced_vel"])
        assert np.abs(found["p.induced_vel"] - logged).max() < 1e-10 * np.abs(logged).max()
        assert np.abs(found["p.chord_weight"][:, 0] - entry["chord_weight"]).max() < 1e-12
        force = np.ravel(entry["outputs"]["aero_force_b"])
        assert np.linalg.norm(found["aero_force_b"].ravel() - force) < 0.06 * np.linalg.norm(force)
    last = flown_states(model, recording)[-1]
    logged = rows_of(model, recording, "x.pos", recording["log"][-1]["pos"])
    assert np.abs(model.part(last, "x.pos") - logged).max() < 0.04
