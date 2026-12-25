from pathlib import Path

import numpy as np
import pytest

from symawe_casadi import Model, VortexSettings
from v3_run import logged_parameters, logged_state, read_flight, read_run, replay

RUN = Path(__file__).parent / "data" / "v3"
RAMP = (60, 100)  # steps of 0.05 s: the steering ramp from 3 s to 5 s


@pytest.fixture(scope="module")
def v3():
    return *read_run(RUN), read_flight(RUN)


def test_v3_kite_flies_through_the_steering_ramp_as_symbolicawemodels_does(v3):
    system, run, julia = v3
    first, last = RAMP
    flown = replay(Model(system), run, julia, first, last, wake=True)
    position_gap = np.linalg.norm(flown["pos"] - julia["pos"][first:last + 1], axis=2)
    tension_gap = np.abs(flown["tension"] - julia["tension"][first:last + 1])
    assert position_gap.max() < 1e-4
    assert tension_gap.max() < 0.1


def test_linearization_carries_the_response_of_the_circulation(v3):
    system, _, flight = v3
    model = Model(system, VortexSettings(relaxation=0.01, rtol=1e-12, max_iterations=20000))
    held = Model(system)
    x, p = logged_state(model, flight, 250), logged_parameters(model, flight, 250)
    turning = np.zeros(model.n_states)
    model.part(turning, "x.vel")[:] = np.random.default_rng(0).standard_normal((1, 3))
    step = 1e-6 * turning
    change = (model.rate(x + step, p) - model.rate(x - step, p)) / 2e-6
    by_state, by_parameters = model.linearize(x, p)
    wake = np.r_[tuple(model.part(np.arange(model.n_parameters), f"p.{name}").ravel()
                       for name in ("induced_vel", "chord_weight"))]
    error = np.abs(by_state @ turning - change).max()
    assert error < 1e-5 * np.abs(change).max()
    assert np.abs(held.linearize(x, p)[0] @ turning - change).max() > 100 * error
    assert by_parameters[:, wake].nnz == 0


def test_the_circulation_of_a_model_does_not_depend_on_the_wake_it_is_given(v3):
    system, _, flight = v3
    model = Model(system, VortexSettings(relaxation=0.01, rtol=1e-10, max_iterations=20000))
    x = logged_state(model, flight, 250)
    rates = [model.rate(x, logged_parameters(model, flight, 250, wake)) for wake in (False, True)]
    np.testing.assert_allclose(*rates, rtol=0, atol=1e-7 * np.abs(rates[0]).max())
