import gc
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import ribbed_mesh, ribbed_wing
from symawe_casadi import LibraryError, Model, VortexSettings
from v3_run import V3_VSM, logged_parameters, logged_state, read_flight, read_run

RUN = Path(__file__).parent / "data" / "v3"
TURNED = Rotation.from_euler("xyz", [0.2, -0.1, 0.6])
EXACT = VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=20000)
"A circulation that does not depend on the one it is solved from"
DT = 0.01
WAKE = ("p.induced_vel", "p.chord_weight")


def wing(vortex=EXACT, **options):
    return Model(ribbed_wing(TURNED, ribbed_mesh()), vortex, **options)


def n_threads():
    """The threads of this process, once the models that are no longer in use are freed."""
    gc.collect()
    return int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("Threads:")))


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


@pytest.mark.parametrize("which", ["lagged", "threaded"])
def test_an_error_of_a_solve_is_that_of_the_step_that_would_go_by_it(which):
    few = VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=120)
    now, late = wing(few), wing(few, aero_solve=which)
    for model in (now, late):
        model.fly(3, DT)
        model.system.environment.wind_ground[:] *= 0.02  # a lull that so few iterations miss
    with pytest.raises(LibraryError, match="did not converge") as error:
        now.step(DT)
    late.step(DT)  # in the wake from before the lull
    with pytest.raises(LibraryError, match=re.escape(str(error.value))):
        late.step(DT)
    late.system.environment.wind_ground[:] /= 0.02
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
