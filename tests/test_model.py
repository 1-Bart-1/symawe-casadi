import numpy as np

from conftest import hanging_line
from symawe_casadi import Model
from symawe_casadi.elimination import WIDTH, eliminate
from symawe_casadi.refine import split_lines
from symawe_casadi.simulate import Simulator
from symawe_casadi.trim import find_trim

G = 9.81


def test_hanging_line_carries_the_weight_below_each_segment(line):
    model = Model(line)
    x = find_trim(model, model.initial_state(), model.initial_parameters())
    out = model.outputs(x=x, p=model.initial_parameters())
    mass = out["mass"].full().ravel()
    weight_below = G * np.cumsum(mass[::-1])[::-1][1:]
    assert np.allclose(out["tension"].full().ravel(), weight_below, rtol=1e-9)


def test_simulation_settles_where_the_trim_says(line):
    model = Model(line)
    p = model.initial_parameters()
    trim = find_trim(model, model.initial_state(), p)
    states = Simulator(model.network, dt=0.5).fly(model.initial_state(), [p] * 20)
    assert np.abs(states[-1] - trim).max() < 1e-6


def test_crosswind_drag_blows_the_line_downwind():
    model = Model(hanging_line(10, wind=(10.0, 0.0, 0.0)))
    x = find_trim(model, model.initial_state(), model.initial_parameters())
    pos = model.outputs(x=x, p=model.initial_parameters())["pos"].full()
    assert np.all(np.diff(pos[0]) > 0)
    assert np.allclose(pos[1], 0)


def test_split_line_keeps_its_mass_and_stiffness(line):
    split = split_lines(line, 4)
    assert len(split.segments) == 4 * len(line.segments)
    for system in (line, split):
        model = Model(system)
        x = find_trim(model, model.initial_state(), model.initial_parameters())
        out = model.outputs(x=x, p=model.initial_parameters())
        tip = out["pos"].full()[2, system.points.names.index("10")]
        assert np.isclose(out["mass"].full().sum(), Model(line).outputs(
            x=Model(line).initial_state(), p=Model(line).initial_parameters())["mass"].full().sum())
        assert np.isclose(tip, -10.0099, atol=1e-4)


def test_compiled_model_grows_linearly_with_the_number_of_segments():
    small, large = (Model(hanging_line(n)) for n in (100, 1000))
    per_segment = lambda model, n: model.rhs.n_instructions() / n
    assert per_segment(large, 1000) < 1.05 * per_segment(small, 100)
    programs = [eliminate(model.network) for model in (small, large)]
    n_products = lambda program: (program.phases @ [WIDTH, WIDTH, 1]).sum()
    for size in (lambda program: len(program.entries), n_products):
        assert size(programs[1]) / 1000 < 1.05 * size(programs[0]) / 100
