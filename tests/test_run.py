"""Runs: checked before they start, simulated under winch control, saved and named by a project."""

import json
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import SETTINGS, at_rest, hanging_line, ribbed_mesh, ribbed_wing
from symawe_casadi import (FlightFailed, FlightWarning, LibraryError, Model, VortexSettings,
                           load_log, project_file, read_project)
from symawe_casadi.library import RunSettings

TURNED = Rotation.from_euler("xyz", [0.2, -0.1, 0.6])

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


def test_a_simulation_checks_its_run_itself():
    model = Model(reeled_line())
    x = at_rest(model, model.parameters())
    torques = np.zeros((2, 1))
    with pytest.raises(LibraryError, match="p.winch_gear_ratio of winch must be positive"):
        model.simulate(x, model.parameters(winch_gear_ratio=0.0), torques, 0.05)
    p = model.parameters(winch_inertia=1e-9, diameter=0.004)
    told = model.check_run(x, p)
    assert told == ["p.winch_inertia of winch is very small"]
    with pytest.warns(FlightWarning) as warned:
        model.simulate(x, p, torques, 0.05)
    assert [str(warning.message) for warning in warned] == told
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.simulate(x, model.parameters(), torques, 0.05)


def test_a_rigid_wing_without_stations_is_suspicious():
    kite = dict(name="kite", pos_ENU=[0.3, 0, 49.8], Q_KA2ENU=[1.0, 0, 0, 0], extra_mass=5.0,
                extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist())
    ribs = [dict(name=f"rib{k}", wing="wing", type="STATIC",
                 points=[f"rib{k}_0", f"rib{k}_1", f"rib{k}_te"]) for k in range(3)]

    def told(stations):
        model = Model(ribbed_wing(TURNED, ribbed_mesh(), stations=stations, bodies=[kite],
                                  body="kite", dynamics_type="RIGID_DYNAMICS"), VortexSettings())
        return model.check_run(model.state(), model.parameters())

    assert told(()) == ["the wing wing is a rigid body without stations"]
    assert told(ribs) == []


def test_a_winch_under_its_holding_torque_keeps_the_line_at_rest():
    model = Model(reeled_line())
    p = model.parameters()
    x = at_rest(model, p)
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


def test_a_log_keeps_the_time_the_state_and_the_fields_named_after_every_step(tmp_path):
    model = Model(reeled_line())
    p = model.parameters(torque=0.3)
    log = model.keep_log("tension", "p.torque")
    model.start(at_rest(model, p))
    states = model.fly([p] * 6, 0.05)
    assert len(log) == 6 and log.fields[-2:] == ["tension", "p.torque"]
    assert log.time == pytest.approx(0.05 * np.arange(1, 7), abs=1e-15)
    assert model.flight_time == log.time[-1]
    assert np.array_equal(log.states, states)
    assert log.names("tension") == model.names("tension")
    assert np.all(log["p.torque"] == 0.3)
    for step in range(6):
        assert np.array_equal(log["tension"][step],
                              model.evaluate(states[step], p, "tension")["tension"])
    log.save(tmp_path / "log.json")
    read = load_log(tmp_path / "log.json")
    assert read.fields == log.fields and np.array_equal(read.time, log.time)
    assert all(np.array_equal(read[field], log[field]) and read.names(field) == log.names(field)
               for field in log.fields)
    model.start()
    assert len(model.log) == 0


def test_a_log_of_no_fields_named_keeps_what_the_model_works_out():
    model = Model(reeled_line())
    log = model.keep_log()
    states = model.fly(2, 0.05)
    for field in ("tension", "force", "winch_force"):
        assert np.array_equal(log[field][1],
                              model.evaluate(states[1], model.parameters(), field)[field])


def test_a_flight_changes_its_solver_with_the_next_step():
    model = Model(hanging_line(4, stretch=1.05))
    start = model.state()
    assert model.run.solver == "BDF"

    def fly():
        before = model.statistics
        state = model.step(0.1)
        after = model.statistics
        return state, {name: after[name] - before[name] for name in ("steps", "jacobians")}

    model.start()
    model.run.solver = "Rodas5P"
    _, counts = fly()
    assert counts["jacobians"] == counts["steps"]  # as Rosenbrock methods need
    model.run.solver = "BDF"
    _, counts = fly()
    assert 3 * counts["jacobians"] < counts["steps"]
    model.run.solver = "Rodas5P"
    switched, counts = fly()
    assert counts["jacobians"] == counts["steps"]
    model.start(start)
    np.testing.assert_allclose(switched, model.fly(3, 0.1)[-1], rtol=0, atol=1e-4)


@pytest.mark.parametrize("before, after", [("BDF", "Euler"), ("Euler", "BDF")])
def test_a_change_of_solver_begins_anew_from_the_state_it_is_at(tmp_path, before, after):
    model, anew, resumed = (Model(hanging_line(4, stretch=1.05)) for _ in range(3))
    anew.run.solver = after
    for run in (model.run, anew.run):
        run.abs_tol = run.rel_tol = 1e-2  # BDF is at order one to three in this flight
    model.start()
    for _ in range(10):
        model.run.solver = before
        state = model.step(0.001)
        model.run.solver = after
        model.save_flight(tmp_path / "flight.json")
        resumed.load_flight(tmp_path / "flight.json")
        anew.start(state)
        expected = anew.step(0.001)
        assert np.array_equal(model.step(0.001), expected)
        assert np.array_equal(resumed.step(0.001), expected)


def test_a_solver_that_there_is_not_is_refused():
    model = Model(hanging_line(4))
    with pytest.raises(ValueError, match="solver is one of"):
        model.run.solver = "FBDF"
    model.run.solver_number = 3
    with pytest.raises(LibraryError, match="2, Euler"):
        model.step(0.1)


def test_euler_steps_are_of_the_size_given():
    model = Model(hanging_line(4))
    model.run.solver, model.run.fixed_step = "Euler", 0.004
    model.fly(5, 0.02)
    assert model.statistics["steps"] == 25
    model.run.fixed_step = 0.0
    with pytest.raises(LibraryError, match="fixed_step is not above 0"):
        model.step(0.02)
    model.run.solver = "BDF"
    model.step(0.02)


def test_an_euler_step_halved_again_and_again_keeps_its_jacobian():
    model = Model(hanging_line(4, stretch=0.9))
    model.run.solver, model.run.fixed_step = "Euler", 0.1
    model.fly(20, 0.1)  # falls taut
    counts = model.statistics
    assert counts["rejected"] > 10
    assert counts["jacobians"] - 20 < 0.8 * counts["rejected"]  # beside one for each call


def test_euler_steps_hardly_damp_a_slow_swing():
    def swung(solver):
        model = Model(hanging_line(1))
        model.run.solver = solver
        model.start(model.state(vel=[[1.0, 0.0, 0.0]]))
        states = model.fly(500, 0.02)
        return np.array([model.row(x, "x.pos", "1")[0] for x in states])

    swing, exact = swung("Euler"), swung("BDF")
    late = slice(-150, None)  # one and a half periods of 2 s
    assert np.ptp(swing[late]) == pytest.approx(np.ptp(exact[late]), rel=5e-3)
    np.testing.assert_allclose(swing, exact, atol=0.03 * np.ptp(exact))


def test_euler_steps_let_a_fast_ringing_die_out():
    model = Model(hanging_line(1, end_mass=0.1, stretch=1.05))
    model.run.solver = "Euler"
    parameters = model.parameters(unit_damping=0.0)
    model.start()
    states = model.fly([parameters] * 50, 0.02)  # rings at 160 Hz
    assert abs(model.row(states[-1], "x.vel", "1")[2]) < 1e-3


def test_euler_steps_pass_a_line_that_falls_slack_and_taut():
    def fallen(solver):
        model = Model(hanging_line(4, stretch=0.9))
        model.run.solver = solver
        return model.fly(50, 0.02)

    np.testing.assert_allclose(fallen("Euler")[:, :12], fallen("BDF")[:, :12], atol=0.03)


@pytest.mark.parametrize("solver", RunSettings.SOLVERS)
@pytest.mark.parametrize("aero_solve", Model.AERO_SOLVES)
def test_a_flight_resumed_from_a_file_equals_the_uninterrupted_one_to_the_last_bit(
        tmp_path, aero_solve, solver):
    def kite(solver=solver):
        model = Model(ribbed_wing(TURNED, ribbed_mesh()), VortexSettings(), aero_solve=aero_solve)
        model.run.solver = solver
        model.keep_log("p.induced_vel")
        return model

    whole, first = kite(), kite()
    whole.run.fixed_step = first.run.fixed_step = 0.004
    states = whole.fly(8, 0.01)
    first.fly(5, 0.01)
    first.save_flight(tmp_path / "flight.json")
    resumed = kite("BDF")
    resumed.load_flight(tmp_path / "flight.json")
    assert (resumed.run.solver, resumed.run.fixed_step) == (solver, 0.004)
    assert resumed.aero_solve == aero_solve and resumed.flight_time == first.flight_time
    assert np.array_equal(resumed.fly(3, 0.01), states[5:])
    assert np.array_equal(resumed.log["p.induced_vel"], whole.log["p.induced_vel"][5:])
    assert np.array_equal(resumed.log.time, whole.log.time[5:])
    x, p = resumed.load_state(tmp_path / "flight.json")
    assert np.array_equal(x, states[4])
    cold = kite()
    cold.start(x)
    assert not np.array_equal(cold.step(p, 0.01), states[5])
    with pytest.raises(LibraryError, match="is of other components"):
        Model(hanging_line(5)).load_flight(tmp_path / "flight.json")


def test_a_flight_whose_file_has_no_history_to_go_on_from_is_refused(tmp_path):
    model, path = Model(hanging_line(4)), tmp_path / "flight.json"
    model.fly(2, 0.01)
    model.save_flight(path)
    saved = json.loads(path.read_text())
    history = saved["flight"].pop("history")
    path.write_text(json.dumps(saved))
    with pytest.raises(LibraryError, match="history"):
        model.load_flight(path)
    for broken in ({"order": 6}, {"step": 0.0}, {"past_steps": [0.0] * 6}, {"array": [0.0]}):
        saved["flight"]["history"] = history | broken
        path.write_text(json.dumps(saved))
        with pytest.raises(LibraryError, match="history"):
            model.load_flight(path)


@pytest.mark.parametrize("aero_solve", Model.AERO_SOLVES)
def test_a_simulation_gone_on_with_from_a_file_equals_the_uninterrupted_one_to_the_last_bit(
        tmp_path, aero_solve):
    def kite():
        model = Model(ribbed_wing(TURNED, ribbed_mesh()), VortexSettings(), aero_solve=aero_solve)
        model.keep_log("p.torque", "p.induced_vel")
        return model

    aside = dict(base_point="ground", rot_point="rib1_0", elevation=60.0, azimuth=5.0, heading=0.0)
    torque = np.linspace(0.0, 0.2, 9)[:, None]
    options = dict(dt=0.01, torque_damp=0.5, reposition_every=3, transforms=[aside])
    whole, first, resumed, restarted = kite(), kite(), kite(), kite()
    p = whole.parameters()
    whole.part(p, "p.winch_brake")[:] = 0
    states = whole.simulate(None, p, torque, **options)
    first.simulate(None, p, torque[:5], **options)
    first.save_flight(tmp_path / "flight.json")
    resumed.load_flight(tmp_path / "flight.json")
    assert np.array_equal(resumed.simulate(None, p, torque[5:], go_on=True, **options),
                          states[5:])
    for field in ("p.torque", "p.induced_vel"):
        assert np.array_equal(resumed.log[field], whole.log[field][5:])
    assert resumed.flight_time == whole.flight_time
    assert np.ptp(whole.part(states, "x.tether_len")) > 1e-6
    restarted.load_flight(tmp_path / "flight.json")
    assert not np.array_equal(restarted.simulate(None, p, torque[5:], **options), states[5:])
    with pytest.raises(LibraryError, match="is not that of a simulation"):
        kite().simulate(None, p, torque[5:], go_on=True, **options)


@pytest.mark.parametrize("simulated", [False, True])
def test_the_steps_flown_before_one_fails_are_kept_and_the_failure_raised(simulated):
    model = Model(reeled_line())
    p = model.parameters()
    x = at_rest(model, p)

    def flown(torque):
        if simulated:
            return model.simulate(x, p, torque, 0.05)
        model.start(x)
        return model.fly([model.parameters(torque=moment) for moment in torque], 0.05)

    torque = np.zeros((6, 1))
    whole = flown(torque)
    model.keep_log("tension")
    torque[4] = np.nan
    with pytest.raises(FlightFailed, match="no step size meets the tolerance") as failed:
        flown(torque)
    assert np.array_equal(failed.value.states, whole[:4])
    assert np.array_equal(model.log.states, whole[:4])
    assert np.array_equal(model.present_state(), whole[3])
    assert model.flight_time == pytest.approx(0.2)


def test_a_step_whose_rate_jumps_wherever_it_goes_fails_and_keeps_the_states_before_it():
    """A drum that dry friction stops and holds: with the friction all but unsmoothed its rate
    jumps at standstill between slowing down and speeding up, and no step stays there."""
    model = Model(reeled_line())
    smooth = model.parameters(winch_coulomb_friction=500.0)
    jumping = model.parameters(winch_coulomb_friction=500.0, winch_friction_epsilon=1e-12)
    x = at_rest(model, smooth)
    model.part(x, "x.winch_vel")[:] = 0.5
    model.start(x)
    with pytest.raises(FlightFailed, match="the step did not end in 100000 tries") as failed:
        model.fly([smooth, smooth, jumping, jumping], 0.05)
    kept = failed.value.states
    assert len(kept) == 2 and 0 < model.part(kept[-1], "x.winch_vel").item() < 0.5
    assert np.array_equal(model.present_state(), kept[-1])
    assert model.flight_time == pytest.approx(0.1)
