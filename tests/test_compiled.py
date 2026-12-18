from pathlib import Path

import numpy as np
import pytest

from conftest import hanging_line
from symawe_casadi import Model, io, vsm
from symawe_casadi.compiled import compile_model, linearize, refresh, solve_circulation
from symawe_casadi.model import parameters_of, state_of
from symawe_casadi.replay import STATE, V3_VSM, read_flight
from test_tubes import cantilever

RUN = Path(__file__).parent / "data" / "v3"


def v3_in_flight():
    flight, step = read_flight(RUN), 250
    model = Model(io.read_run(RUN)[0])
    return (model, state_of(model, *(flight[key][step] for key in STATE)),
            parameters_of(model, flight["rest_length"][step],
                          induced_vel=flight["induced_vel"][step],
                          chord_weight=flight["chord_weight"][step]))


def shaken(system):
    model = Model(system)
    noise = np.random.default_rng(0).standard_normal(model.n_states)
    return model, model.initial_state() + 1e-3 * noise, model.initial_parameters()


@pytest.mark.parametrize("case", [v3_in_flight, lambda: shaken(hanging_line(13)),
                                  lambda: shaken(cantilever(3))], ids=["v3", "line", "tube"])
def test_compiled_rate_and_jacobian_match_the_casadi_equations(case):
    model, x, p = case()
    rate, jacobian = linearize(compile_model(model, 1e-6, 1e-6), x, p)
    expected = model.rhs(x, p).full().ravel()
    np.testing.assert_allclose(rate, expected, rtol=0, atol=1e-8 * np.abs(expected).max())
    directions = np.random.default_rng(1).standard_normal((len(x), 4))
    derivative = model.rhs.forward(4)(x, p, expected, directions,
                                      np.zeros((len(p), 4))).full()
    np.testing.assert_allclose(jacobian @ directions, derivative, rtol=0,
                               atol=1e-12 * np.abs(derivative).max())


def test_refreshed_parameters_carry_the_circulation_of_the_model_s_own_section_edges():
    model, x, p = v3_in_flight()
    out, slices = model.outputs(x=x, p=p), model.layout.p_slices()
    wing = vsm.Refresh(model, V3_VSM).compiled
    *_, induced, weights = solve_circulation(wing, out["le_b"], out["te_b"], out["inflow_b"],
                                             np.zeros(wing.n_panels))
    refreshed = refresh(compile_model(model, 1e-6, 1e-6), wing, x, p)
    np.testing.assert_allclose(refreshed[slices["induced_vel"]], induced, rtol=0, atol=1e-9)
    np.testing.assert_allclose(refreshed[slices["chord_weight"]], weights, rtol=0, atol=1e-12)
    rest = np.ones(len(p), bool)
    rest[slices["induced_vel"]] = rest[slices["chord_weight"]] = False
    np.testing.assert_array_equal(refreshed[rest], p[rest])
