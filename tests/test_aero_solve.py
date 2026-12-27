import gc
import json
import re
import threading
import warnings
from pathlib import Path

import numpy as np
import psutil
import pytest
from scipy.spatial.transform import Rotation

from conftest import SETTINGS, ribbed_mesh, ribbed_wing, system_of
from symawe_casadi import FlightWarning, LibraryError, Model, VortexSettings, read_project
from v3_run import V3_VSM, logged_parameters, logged_state, read_flight, read_run

RUN = Path(__file__).parent / "data" / "v3"
TURNED = Rotation.from_euler("xyz", [0.2, -0.1, 0.6])
EXACT_SETTINGS = dict(relaxation=0.1, rtol=1e-12, max_iterations=20000)
EXACT = VortexSettings(**EXACT_SETTINGS)
"A circulation that does not depend on the one it is solved from"
DT = 0.01
WAKE = ("p.induced_vel", "p.chord_weight", "p.induced_gap", "p.leg_force")


def wing(vortex=EXACT, **options):
    return Model(ribbed_wing(TURNED, ribbed_mesh()), vortex, **options)


def n_threads():
    """The threads of this process, once the models that are no longer in use are freed."""
    gc.collect()
    return psutil.Process().num_threads()


@pytest.fixture(scope="module")
def v3():
    system, run = read_run(RUN)
    return Model(system, V3_VSM), run, read_flight(RUN)


def flown(model, run, flight, steps, aero_solve, between=None):
    """The states of a copy of the V3 `model` over the `steps` of the logged flight."""
    model = model.copy()
    model.aero_solve = aero_solve
    model.start(logged_state(model, flight, steps[0]), run["tolerance"], run["tolerance"])
    states = []
    for step in steps:
        if between:
            between(model, step)
        states.append(model.step(logged_parameters(model, flight, step + 1), run["dt"]))
    return np.array(states)


def test_a_lagged_step_flies_in_the_wake_of_the_state_before_it():
    solved, lagged, held = wing(), wing(aero_solve="lagged"), wing(None)
    x = solved.state()
    states = [x, x]  # the first step has none before it
    for step in range(5):
        if step == 3:  # a number changed between steps: of the step at once, of its wake a step on
            lagged.system.environment.wind_ground[0] += 2.0
            solved.system.environment.wind_ground[0] += 2.0
        wake = solved.evaluate(states[-2], solved.parameters(), *WAKE)
        if step == 3:
            before = solved.parameters()
            solved.part(before, "p.wind_ground")[0, 0] -= 2.0
            wake = solved.evaluate(states[-2], before, *WAKE)
        p = held.parameters(wind_ground=solved.system.environment.wind_ground,
                            **{name[2:]: value for name, value in wake.items()})
        states.append(held.step(p, DT))
        np.testing.assert_allclose(lagged.step(DT), states[-1], rtol=1e-7, atol=1e-9)
    now = wing()
    assert abs(now.fly(5, DT)[-1] - states[-1]).max() > 1e-6


@pytest.mark.parametrize("which", ["lagged", "threaded"])
def test_a_step_with_none_before_it_solves_at_its_own_state(which):
    now, late = wing(), wing(aero_solve=which)
    for model in (now, late):
        model.start(model.state())
    np.testing.assert_array_equal(late.step(DT), now.step(DT))
    assert (late.step(DT) != now.step(DT)).any()
    late.fly(2, DT)

    def anew(change):
        """The next steps of a copy that is changed, and of one that solves at every step."""
        models = late.copy(), late.copy()
        models[1].aero_solve = "now"
        for model in models:
            change(model)
        return [model.fly(2, DT) for model in models]

    def switch(model):
        if model.aero_solve != "now":
            model.aero_solve = "lagged" if which == "threaded" else "threaded"

    for change in (switch, lambda model: model.right_hand_side().refresh(model.present_state()),
                   lambda model: model.start(model.present_state())):
        again, expected = anew(change)
        np.testing.assert_array_equal(again[0], expected[0])
        assert (again[1] != expected[1]).any()


def in_the_wake(held, solved, state, **parameters):
    """The parameters of the wing `held`, whose wake is given, with the wake that the wing
    `solved` finds at a `state`."""
    wake = solved.evaluate(state, solved.parameters(**parameters), *WAKE)
    return held.parameters(**parameters, **{name[2:]: value for name, value in wake.items()})


@pytest.mark.parametrize("aero_solve", ["now", "lagged"])
@pytest.mark.parametrize("interval", [3, 0])
def test_a_wing_solved_at_intervals_flies_in_the_wake_of_its_last_solve(aero_solve, interval):
    spaced, solved, held = wing(aero_solve=aero_solve), wing(), wing(None)
    spaced.run.aero_interval = interval
    assert spaced.copy().run.aero_interval == interval
    states = [spaced.state()]
    for step in range(8):
        if step == 0:
            p = in_the_wake(held, solved, states[0])
        elif interval and step % interval == 0:  # a lagged solve begins a step early
            p = in_the_wake(held, solved, states[-2 if aero_solve == "lagged" else -1])
        states.append(held.step(p, DT))
        np.testing.assert_allclose(spaced.step(DT), states[-1], rtol=1e-7, atol=1e-9)
    assert abs(wing().fly(8, DT)[-1] - states[-1]).max() > 1e-6


@pytest.mark.parametrize("aero_solve", ["now", "lagged"])
def test_a_wing_keeps_its_last_solve_when_one_fails_and_warns_of_it_once(aero_solve):
    few = VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=120)
    kept, solved, held = wing(few, aero_solve=aero_solve), wing(), wing(None)
    kept.run.aero_keep_last = True
    kept.run.min_wind = 0  # so that the wing has a wake to solve in the lull as well
    for model in (kept, solved, held):
        model.run.abs_tol = model.run.rel_tol = 1e-10
        model.start()
    states = [kept.state(), *kept.fly(3, DT)]
    wind = kept.system.environment.wind_ground
    lull = 0.02 * np.array(wind)  # that so few iterations miss
    wind[:] = lull
    p = in_the_wake(held, solved, states[2])  # of the last solve before the lull
    held.part(p, "p.wind_ground")[:] = lull
    held.start(states[3])
    with pytest.warns(FlightWarning, match="goes by the last that did not: .*did not converge"):
        flown = kept.fly(2, DT)
    np.testing.assert_allclose(flown, held.fly([p, p], DT), rtol=1e-7, atol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(kept.step(DT), held.step(p, DT), rtol=1e-7, atol=1e-9)
    strict = wing(few, aero_solve=aero_solve)
    strict.run.min_wind = 0
    strict.fly(3, DT)
    strict.system.environment.wind_ground[:] = lull
    with pytest.raises(LibraryError, match="did not converge"):
        strict.fly(2, DT)


def test_a_wing_that_holds_its_forces_has_none_below_the_least_wind():
    model = Model(ribbed_wing(TURNED, ribbed_mesh(), conditions=dict(aero_mode="direct")), EXACT)
    log = model.keep_log("p.held_force_le", "p.induced_vel")
    model.step(DT)
    assert abs(log["p.held_force_le"]).max() > 1 and abs(log["p.induced_vel"]).max() > 1e-3
    model.run.min_wind = 30.0  # half of it above the wind of 12 m/s
    model.step(DT)
    assert not log["p.held_force_le"][1].any() and not log["p.induced_vel"][1].any()


def test_the_settings_say_how_often_a_wing_is_solved_and_what_a_failed_solve_does():
    settings = SETTINGS | dict(solver=dict(aero_interval=4, aero_keep_last=True, min_wind=0.2))
    run = Model(system_of(settings=settings)).run
    assert (run.aero_interval, run.aero_keep_last, run.min_wind) == (4, 1, 0.2)
    run = wing().run
    assert (run.aero_interval, run.aero_keep_last, run.min_wind) == (1, 0, 0.5)


def test_a_kite_solves_its_circulation_as_its_vsm_settings_say(tmp_path):
    for name in ("system.yaml", "v3_settings.yml", "v3_structure.yml", "cfd_aero_geometry.yaml"):
        (tmp_path / name).write_bytes((RUN / name).read_bytes())
    (tmp_path / "2D_polars_drag_adjusted").symlink_to(RUN / "2D_polars_drag_adjusted")
    settings = (RUN / "vsm_settings.yaml").read_text()

    def given_by(solver):
        (tmp_path / "vsm_settings.yaml").write_text(
            settings + "solver_settings: " + json.dumps(solver) + "\n")
        return VortexSettings(of=read_project(tmp_path / "system.yaml"))

    solver = dict(aerodynamic_model_type="LLT", solver_type="ANDERSON", max_iterations=77,
                  rtol=1e-7, relaxation_factor=0.2, core_radius_fraction=0.1,
                  is_with_artificial_viscosity=True, artificial_viscosity_factor=0.05,
                  type_initial_gamma_distribution="ELLIPTIC", correct_aoa=True,
                  tol_reference_error=0.002, stagnation_patience=9, stagnation_rtol=0.1,
                  anderson_depth=3, anderson_beta=0.5, anderson_fallback_to_base=True,
                  newton_max_iterations=40, newton_pseudo_time_step=0.2,
                  newton_fallback_to_base=False, use_gamma_prev=False, density=1.2, mu=1.8e-5,
                  calc_only_f_and_gamma=False, flow_curvature=False,
                  is_with_viscous_drag_correction=True, is_with_attached_trailed_force=True)
    read = dict(lifting_line=1, loop=1, max_iterations=77, rtol=1e-7, relaxation=0.2,
                core_fraction=0.1, viscosity=0.05, elliptic_start=1, correct_aoa=1,
                smallest_circulation=0.002, patience=9, improvement=0.1, anderson_depth=3,
                anderson_mixing=0.5, anderson_falls_back=1, newton_iterations=40,
                pseudo_time_step=0.2, newton_falls_back=0, atol=1e-5, from_last=0, leg_force=1,
                span_friction=1.8e-5)
    given = given_by(solver)
    assert {name: getattr(given, name) for name, _ in given._fields_} == read
    assert given_by(dict(relaxation_factor=None)).relaxation == 0
    plain = VortexSettings(of=read_project(RUN / "system.yaml"))
    default = VortexSettings()
    project = read_project(tmp_path / "system.yaml")  # of one wing, the block as last written
    of_wings = [VortexSettings(of=project, wing=wing).relaxation for wing in (0, 1)]
    assert of_wings == [0, default.relaxation] and default.relaxation > 0
    assert all(getattr(plain, name) == getattr(default, name) for name, _ in default._fields_)
    assert VortexSettings(of=read_project(tmp_path / "system.yaml"), viscosity=0).viscosity == 0
    for block, refusal in (
            (dict(solver_type="FAST"), "solver_type is FAST, none of LOOP, ANDERSON, NONLIN"),
            (dict(gain=2), "solver_settings gain is no setting of the solver"),
            (dict(k2=0.1), "k2 is of the artificial damping"),
            (dict(calc_only_f_and_gamma=True), "calc_only_f_and_gamma is true, but a model"),
            (dict(n_panels=7), "n_panels is not the 72 panels of the wings"),
            (dict(rtol=[1e-5]), "rtol must be a single value")):
        with pytest.raises(LibraryError, match=refusal):
            given_by(block)


def test_a_wing_that_does_not_start_from_its_last_solve_has_no_memory_of_it():
    loose = dict(rtol=1e-3, relaxation=0.1)

    def wake_after_a_gust(**settings):
        model = wing(VortexSettings(**loose, **settings))
        x, calm = model.state(), model.parameters()
        gust = calm.copy()
        model.part(gust, "p.wind_ground")[:] *= 1.5
        return [model.evaluate(x, p, "p.induced_vel")["p.induced_vel"] for p in (gust, calm)][1]

    fresh = wing(VortexSettings(**loose))
    alone = fresh.evaluate(fresh.state(), fresh.parameters(), "p.induced_vel")["p.induced_vel"]
    assert np.array_equal(wake_after_a_gust(from_last=0), alone)
    assert not np.array_equal(wake_after_a_gust(), alone)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def panel_frames(out):
    """Of each panel the unit vectors along its span and its normal, its chord and its width."""
    le_1, le_2, te_1, te_2 = (out[edge][side] for edge in ("le_b", "te_b")
                              for side in (slice(None, -1), slice(1, None)))
    span = (0.75 * le_1 + 0.25 * te_1) - (0.75 * le_2 + 0.25 * te_2)
    chord = (0.5 * (te_1 + te_2) - 0.5 * (le_1 + le_2)
             + (out["p.chord_weight"] - 0.5) * ((te_1 - te_2) - (le_1 - le_2)))
    y = unit(span)
    across = [np.linalg.norm(edge - np.sum(edge * y, axis=1, keepdims=True) * y, axis=1)
              for edge in (te_1 - le_1, te_2 - le_2)]
    return y, unit(np.cross(chord, span)), 0.5 * sum(across), np.linalg.norm(span, axis=1)


def force_directions(out, flow):
    """The unit vectors of each panel's lift and drag where the `flow` turns them."""
    y, z = panel_frames(out)[:2]
    forward = np.cross(y, z)
    along = np.sum(flow * forward, axis=1, keepdims=True)
    across = np.sum(flow * z, axis=1, keepdims=True)
    drag = unit(along * forward + across * z)
    return unit(np.cross(drag, y)), drag


def test_with_correct_aoa_the_forces_turn_by_the_angle_at_the_aerodynamic_centres():
    plain, corrected = wing(), wing(VortexSettings(correct_aoa=1, **EXACT_SETTINGS))
    fields = ("le_b", "te_b", "inflow_b", "panel_force_le", "panel_force_te", *WAKE)
    x, p = plain.state(), plain.parameters()
    at_control, at_centre = (model.evaluate(x, p, *fields) for model in (plain, corrected))
    gap = at_centre["p.induced_gap"]
    assert not at_control["p.induced_gap"].any() and np.abs(gap).min(axis=0).max() > 0.01
    np.testing.assert_allclose(at_centre["p.induced_vel"], at_control["p.induced_vel"], atol=1e-9)

    flow = at_control["inflow_b"] + at_control["p.induced_vel"]
    force = at_control["panel_force_le"] + at_control["panel_force_te"]
    expected = np.zeros_like(force)
    for panel, (lift, drag) in enumerate(zip(*force_directions(at_control, flow))):
        parts = np.linalg.lstsq(np.array([lift, drag]).T, force[panel])[0]
        turned = [directions[panel] for directions in force_directions(at_control, flow + gap)]
        expected[panel] = parts @ turned
    found = at_centre["panel_force_le"] + at_centre["panel_force_te"]
    assert np.abs(expected - force).max() > 1e-3 * np.abs(force).max()
    np.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-9 * np.abs(force).max())

    assert follows_its_linearization(corrected, x, p)


def follows_its_linearization(model, x, p):
    """Whether the rate of `model` changes with its points' velocity as `linearize` says."""
    dx = np.zeros_like(x)
    model.part(dx, "x.vel")[:] = np.random.default_rng(1).standard_normal((1, 3))
    ahead, behind = (model.rate(x + sign * dx, p) for sign in (1e-6, -1e-6))
    slope = (ahead - behind) / 2e-6
    return np.abs(model.linearize(x, p)[0] @ dx - slope).max() < 1e-5 * np.abs(slope).max()


def test_the_flow_along_the_span_adds_its_friction_to_the_panels():
    viscosity = 1.81e-5
    plain, viscous = wing(), wing(VortexSettings(span_friction=viscosity, **EXACT_SETTINGS))
    fields = ("le_b", "te_b", "inflow_b", "panel_rho", "panel_force_le", "panel_force_te", *WAKE)
    x, p = plain.state(), plain.parameters()
    smooth, rough = (model.evaluate(x, p, *fields) for model in (plain, viscous))
    np.testing.assert_array_equal(rough["p.induced_vel"], smooth["p.induced_vel"])

    # Gaunaa et al. 2024, doi 10.1088/1742-6596/2767/2/022068
    flow = smooth["inflow_b"] + smooth["p.induced_vel"]
    y, _, chord, width = panel_frames(smooth)
    along = np.sum(flow * y, axis=1)
    speed = np.linalg.norm(flow - along[:, None] * y, axis=1)
    rho = smooth["panel_rho"].ravel()
    plate = 0.062 * (rho * speed * chord / viscosity) ** (-1 / 7)
    skew = (np.hypot(speed, along) / speed) ** (5 / 7)
    load = (0.5 * rho * speed**2 * chord * width)[:, None]
    drag = force_directions(smooth, flow)[1]
    expected = load * ((plate * (skew - 1))[:, None] * drag
                       + (plate * along / speed * skew)[:, None] * y)
    more = {edge: rough[edge] - smooth[edge] for edge in ("panel_force_le", "panel_force_te")}
    largest = np.abs(expected).max()
    assert largest > 1e-4 * np.abs(smooth["panel_force_le"]).max()
    np.testing.assert_allclose(more["panel_force_le"], 0.75 * expected, atol=1e-9 * largest)
    np.testing.assert_allclose(more["panel_force_te"], 0.25 * expected, atol=1e-9 * largest)
    assert follows_its_linearization(viscous, x, p)


@pytest.mark.parametrize("lifting_line", [0, 1])
def test_the_legs_of_a_wings_vortices_load_its_sections_where_they_carry_their_force(
        lifting_line):
    settings = EXACT_SETTINGS | dict(lifting_line=lifting_line)
    plain, loaded = (wing(VortexSettings(leg_force=on, **settings)) for on in (0, 1))
    fields = ("le_b", "te_b", "strut_le", "strut_te", "strut_force_le", "strut_force_te",
              "section_rho", *WAKE)
    x, p = plain.state(), plain.parameters()
    without, with_legs = (model.evaluate(x, p, *fields) for model in (plain, loaded))
    on_legs = with_legs["p.leg_force"]
    assert not without["p.leg_force"].any()
    np.testing.assert_allclose(with_legs["p.induced_vel"], without["p.induced_vel"], atol=1e-9)

    force = with_legs["section_rho"].reshape(-1, 1) * on_legs
    largest = np.abs(force).max()
    assert largest > 1e-3 * np.abs(without["strut_force_le"]).max()
    chords = with_legs["te_b"] - with_legs["le_b"]
    # Kutta and Joukowski: square to the leg, which lies along the section's chord
    assert np.abs(np.sum(force * unit(chords), axis=1)).max() < 1e-9 * largest
    share = 0.25 if lifting_line else 0.75
    more = {edge: with_legs["strut_force_" + edge] - without["strut_force_" + edge]
            for edge in ("le", "te")}
    np.testing.assert_allclose(more["le"].sum(axis=0) + more["te"].sum(axis=0),
                               force.sum(axis=0), atol=1e-9 * largest)
    moment = sum(np.cross(with_legs["strut_" + edge], more[edge]).sum(axis=0)
                 for edge in ("le", "te"))
    expected = np.cross(with_legs["le_b"] + share * chords, force).sum(axis=0)
    np.testing.assert_allclose(moment, expected, atol=1e-9 * np.abs(expected).max())
    assert follows_its_linearization(loaded, x, p)


@pytest.mark.parametrize("which", ["lagged", "threaded"])
def test_an_error_of_a_solve_is_that_of_the_step_that_would_go_by_it(which):
    few = VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=120)
    now, late = wing(few), wing(few, aero_solve=which)
    for model in (now, late):
        model.fly(3, DT)
        model.system.environment.wind_ground[:] *= 0.06  # a lull that so few iterations miss
    with pytest.raises(LibraryError, match="did not converge") as error:
        now.step(DT)
    late.step(DT)  # in the wake from before the lull
    with pytest.raises(LibraryError, match=re.escape(str(error.value))):
        late.step(DT)
    late.system.environment.wind_ground[:] /= 0.06
    late.fly(2, DT)


def test_the_thread_leaves_the_v3_flight_as_it_is_to_the_last_bit(v3):
    steps = range(55, 85)  # the steering ramp begins at step 60

    def gust(model, step):
        if step == 70:
            model.system.environment.wind_ground[1] += 1.0

    lagged = flown(*v3, steps, "lagged", gust)
    np.testing.assert_array_equal(flown(*v3, steps, "threaded", gust), lagged)
    assert (flown(*v3, steps, "now", gust) != lagged).any()


def test_a_worker_of_the_caller_flies_as_the_thread_of_the_model(v3):
    model, run, flight = v3
    steps = range(55, 70)
    own = model.copy()
    own.start(logged_state(own, flight, steps[0]), run["tolerance"], run["tolerance"])
    own.snapshot_aero()
    found, states = [own.solve_aero()], []
    for k, step in enumerate(steps):
        own.use_aero(found[-1])
        if k:
            own.snapshot_aero()
            worker = threading.Thread(target=lambda: found.append(own.solve_aero()))
            worker.start()
        states.append(own.step(run["dt"]))
        if k:
            worker.join()
    expected = model.copy()
    expected.aero_solve = "threaded"
    expected.start(logged_state(own, flight, steps[0]), run["tolerance"], run["tolerance"])
    np.testing.assert_array_equal(states, expected.fly(len(steps), run["dt"]))


def test_a_model_has_a_thread_only_while_it_solves_on_one():
    before = n_threads()
    model = wing(aero_solve="threaded")
    assert n_threads() == before
    model.fly(2, DT)
    assert n_threads() == before + 1
    copy = model.copy()
    assert n_threads() == before + 1
    copy.step(DT)
    assert n_threads() == before + 2
    model.aero_solve = "lagged"
    model.fly(2, DT)
    assert n_threads() == before + 1
    del copy
    gc.collect()
    assert n_threads() == before


def test_a_model_is_copied_and_freed_while_its_thread_solves(v3):
    model, run, flight = v3
    slow = VortexSettings(relaxation=0.002, rtol=1e-10, max_iterations=100000)
    system, _ = read_run(RUN)
    model = Model(system, slow, aero_solve="threaded")
    model.start(logged_state(model, flight, 55), run["tolerance"], run["tolerance"])
    model.fly(2, run["dt"])
    copy = model.copy()  # the solve for the next step runs
    expected = copy.fly(2, run["dt"])
    np.testing.assert_array_equal(model.fly(2, run["dt"]), expected)
    before = n_threads()
    del model, copy
    gc.collect()
    assert n_threads() == before - 2
