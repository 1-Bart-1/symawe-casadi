import numpy as np
import pytest

from conftest import SETTINGS, at_rest, hanging_line, rates, system_of
from symawe_casadi import Model
from symawe_casadi.library import RunSettings

G = SETTINGS["system"]["g_earth"]


def loose_point(pos=(3.0, 0.0, 4.0), wind=(0, 0, 0), conditions=None, **row):
    """A point of 2 kg on its own."""
    return system_of(wind, conditions, points=[
        {"name": "anchor", "fixed": True, "pos_ENU": [0, 0, 0], "extra_mass": 0.0,
         **dict.fromkeys(row)},
        {"name": "mass", "fixed": False, "pos_ENU": list(pos), "extra_mass": 2.0, **row}])


def test_apparent_mass_slows_the_fall_without_weighing():
    out = rates(loose_point(apparent_mass=3.0), "d.vel")
    assert out["d.vel"][0].tolist() == pytest.approx([0, 0, -G * 2 / 5])


def test_an_external_force_adds_to_the_weight_a_line_carries(line):
    model = Model(line)
    p = model.parameters()
    model.row(p, "p.external_force", "10")[:] = [0, 0, -100.0]
    tension = [model.evaluate(at_rest(model, q), q, "tension")["tension"]
               for q in (model.parameters(), p)]
    assert np.allclose(tension[1] - tension[0], 100.0, atol=1e-6)


def test_world_damping_slows_each_axis_at_its_rate():
    damped, free = (rates(loose_point(**row), "d.vel", state=dict(vel=2.0))["d.vel"][0]
                    for row in (dict(world_frame_damping=[1.0, 2.0, 3.0]), {}))
    assert (damped - free).tolist() == pytest.approx([-2.0, -4.0, -6.0])


def test_a_point_on_its_sphere_moves_only_along_its_radial():
    model = Model(loose_point())
    p = model.parameters(fix_sphere=1.0)
    model.start(model.state(vel=np.array([0.0, 5.0, 1.0])))
    pos = model.part(model.fly([p] * 10, 0.05), "x.pos")[:, 0]
    radius = np.linalg.norm(pos, axis=1)
    np.testing.assert_allclose(pos / radius[:, None], np.tile([0.6, 0, 0.8], (10, 1)), atol=1e-9)
    assert abs(radius[-1] - 5) > 0.1


@pytest.mark.parametrize("solver", RunSettings.SOLVERS)
def test_a_swinging_line_ends_closer_to_its_course_the_tighter_the_tolerances(line, solver):
    model = Model(line)
    p = model.parameters()
    x = model.state(vel=np.tile([1.0, 0.0, 0.0], (10, 1)))

    def end(tolerance, calls=10):
        model.start(x, tolerance, tolerance)
        return model.part(model.fly([p] * calls, 1 / calls)[-1], "x.pos")

    course = end(1e-11)
    model.run.solver = solver
    for tolerance in (1e-4, 1e-6, 1e-8):
        for calls in (1, 10, 200):
            assert abs(end(tolerance, calls) - course).max() < 100 * tolerance


def test_a_static_point_stays_while_its_line_swings(line):
    model = Model(line)
    p = model.parameters()
    model.row(p, "p.fix_static", "5")[:] = 1
    x = model.state(vel=np.tile([1.0, 0.0, 0.0], (10, 1)))
    model.start(x)
    end = model.fly([p] * 5, 0.1)[-1]
    moved = [np.linalg.norm(model.row(end, "x.pos", name) - model.row(x, "x.pos", name))
             for name in ("4", "5", "6")]
    assert moved[1] == 0
    assert min(moved[0], moved[2]) > 1e-3


def test_every_point_flies_in_a_wind_of_its_own():
    system = loose_point(area=1.0, drag_coeff=1.0, wind=(5.0, 0, 0),
                         conditions=dict(wind_field="per_point"))
    model = Model(system)
    p = model.parameters()
    assert model.row(p, "p.wind", "mass").tolist() == [5.0, 0, 0]
    model.row(p, "p.wind", "mass")[:] = [0, 7.0, 0]
    out = model.evaluate(model.state(), p, "wind", "d.vel")
    assert out["wind"].tolist() == [[5.0, 0, 0], [0, 7.0, 0]]
    assert out["d.vel"][0, 1] > 0 and out["d.vel"][0, 0] == 0


def test_a_line_flies_in_the_mean_wind_of_its_ends_where_they_have_their_own():
    system = hanging_line(1, conditions=dict(wind_field="per_point"))
    wind = np.array([[4.0, 0, 0], [0, 2.0, 0]])
    assert rates(system, "segment_wind", wind=wind)["segment_wind"][0].tolist() == [2.0, 1.0, 0]


def test_a_line_flies_in_the_wind_at_its_middle_of_a_height_profile():
    point = dict(extra_mass=1.0)
    line = dict(name="line", law="linear", parameters=dict(density=1.0, youngs_modulus=1e9))
    system = system_of(
        wind=(10.0, 0, 0), conditions=dict(profile_law=1), materials=[line],
        points=[dict(name=str(z), pos_ENU=[0, 0, z], **point) for z in (2.0, 18.0)],
        segments=[dict(name="line", points=["2.0", "18.0"], rest_length=16.0, diameter=0.01,
                       material="line")])
    expected = 10 * (10 / 6.0) ** SETTINGS["environment"]["alpha"]
    assert rates(system, "segment_wind")["segment_wind"][0, 0] == pytest.approx(expected)
