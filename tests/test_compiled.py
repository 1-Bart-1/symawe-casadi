from pathlib import Path
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest
import scipy.sparse as sp

from conftest import hanging_line
from symawe_casadi import Model, io, vsm
from symawe_casadi.compiled import compile_model, linearize, refresh, solve_circulation
from symawe_casadi.kernels import kernel
from symawe_casadi.model import parameters_of, state_of
from symawe_casadi.network import Network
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


@kernel(dict(pos_a=3, pos_b=3))
def elastic_link(pos_a, pos_b):
    delta = pos_b - pos_a
    return dict(pull=(ca.norm_2(delta) - 1) * delta)


def links_of_its_own(n=5, fields=("x.pos", "x.vel", "d.pos", "d.vel")):
    """`n` points in a row from an anchor, tied by a kernel registered outside the package,
    its `fields` added in that order: its network and CasADi rate, and a state."""
    net, before, after = Network(), np.arange(n), np.arange(1, n + 1)
    for name in fields:
        net.add_field(name, 3, n, rows=False)
    net.add_field("pos", 3, n + 1)
    net.add_field("force", 3, n + 1)
    net.copy("pos", after, "x.pos")
    net.copy("d.pos", before, "x.vel")
    net.apply(elastic_link, n, dict(pos_a=("pos", before), pos_b=("pos", after)),
              outputs=dict(pull=[("force", before, 1.0), ("force", after, -1.0)]))
    net.combine("d.vel", "force", sp.eye(n + 1, n, -1))
    x = ca.SX.sym("x", 6 * n)
    values = net.evaluate({"x.pos": ca.reshape(x[:3 * n], 3, n),
                           "x.vel": ca.reshape(x[3 * n:], 3, n)}, None)
    rate = ca.densify(ca.vertcat(ca.vec(values["d.pos"]), ca.vec(values["d.vel"])))
    rhs = ca.Function("rhs", [x, ca.SX.sym("p", 0)], [rate])
    state = np.repeat(np.arange(1.0, n + 1), 3) + np.random.default_rng(0).random(3 * n)
    return SimpleNamespace(network=net, rhs=rhs), np.r_[state, np.zeros(3 * n)], np.zeros(0)


@pytest.mark.parametrize("case", [v3_in_flight, lambda: shaken(hanging_line(13)),
                                  lambda: shaken(cantilever(3)), links_of_its_own],
                         ids=["v3", "line", "tube", "own kernel"])
def test_compiled_rate_and_jacobian_match_the_casadi_equations(case):
    model, x, p = case()
    rate, jacobian = linearize(compile_model(model.network, 1e-6, 1e-6), x, p)
    expected = model.rhs(x, p).full().ravel()
    np.testing.assert_allclose(rate, expected, rtol=0, atol=1e-8 * np.abs(expected).max())
    directions = np.random.default_rng(1).standard_normal((len(x), 4))
    derivative = model.rhs.forward(4)(x, p, expected, directions,
                                      np.zeros((len(p), 4))).full()
    np.testing.assert_allclose(jacobian @ directions, derivative, rtol=0,
                               atol=1e-12 * np.abs(derivative).max())


def test_a_kernel_name_is_registered_once():
    with pytest.raises(ValueError, match="elastic_link"):
        kernel(dict(pos_a=3, pos_b=3))(elastic_link.equations)


def test_a_network_the_driver_would_misread_is_refused():
    model, _, _ = links_of_its_own(fields=("x.pos", "x.vel", "d.vel", "d.pos"))
    with pytest.raises(ValueError, match="in the order of x"):
        compile_model(model.network, 1e-6, 1e-6)


def test_refreshed_parameters_carry_the_circulation_of_the_model_s_own_section_edges():
    model, x, p = v3_in_flight()
    out, slices = model.outputs(x=x, p=p), model.layout.p_slices()
    wing = vsm.Refresh(model, V3_VSM).compiled
    *_, induced, weights = solve_circulation(wing, out["le_b"], out["te_b"], out["inflow_b"],
                                             np.zeros(wing.n_panels))
    refreshed = refresh(compile_model(model.network, 1e-6, 1e-6), wing, x, p)
    np.testing.assert_allclose(refreshed[slices["induced_vel"]], induced, rtol=0, atol=1e-9)
    np.testing.assert_allclose(refreshed[slices["chord_weight"]], weights, rtol=0, atol=1e-12)
    rest = np.ones(len(p), bool)
    rest[slices["induced_vel"]] = rest[slices["chord_weight"]] = False
    np.testing.assert_array_equal(refreshed[rest], p[rest])
