import numpy as np
import pytest

from conftest import at_rest, hanging_line, rates, system_of
from symawe_casadi import Model

LINE = dict(density=724.0, youngs_modulus=1e9)
G = 9.81


def rigged(point=None, segment=None, pulley=None, winch=None, body=None, wind=(0, 0, 0),
           material=None):
    """A mass on two lines over a pulley and a third on a winch, beside a loose body; each
    argument changes the row of that kind."""
    line = dict(diameter=0.01, material="line", unit_damping=50.0, compression_frac=0.1,
                compression_damping_frac=1.0)
    material = dict(name="line", law="linear", parameters={**LINE, **(material or {})})
    points = [dict(name="left", fixed=True, pos_ENU=[-1, 0, 0]),
              dict(name="right", fixed=True, pos_ENU=[1, 0, 0]),
              dict(name="mass", fixed=False, pos_ENU=[0, 0, -1])]
    extra = dict(extra_mass=2.0, apparent_mass=0.0, area=0.0, drag_coeff=0.0,
                 world_frame_damping=0.0, fix_static=False, fix_sphere=False)
    return system_of(
        wind, materials=[material],
        points=[{**row, **extra, **(point if row["name"] == "mass" and point else {})}
                for row in points],
        segments=[dict(name=name, points=[name, "mass"], rest_length=1.4,
                       **{**line, **(segment or {})}) for name in ("left", "right")]
        + [dict(name="tether", points=["left", "mass"], rest_length=1.43,
                **{**line, **(segment or {})})],
        pulleys=[dict(name="block", segments=["left", "right"], **{
            "efficiency": 0.9, "damping": 1.0, "brake": False, "friction_epsilon": 0.1,
            **(pulley or {})})],
        tethers=[dict(name="tether", segments=["tether"])],
        winches=[dict(name="drum", tethers=["tether"], winch_point="left", **{
            "drum_radius": 0.1, "gear_ratio": 1.0, "inertia_total": 0.05,
            "coulomb_friction": 5.0, "viscous_coefficient": 2.0, "friction_epsilon": 6.0,
            "speed_controlled": False, "brake": False, **(winch or {})})],
        bodies=[dict(name="body", pos_ENU=[3, 0, 0], Q_KA2ENU=[1, 0, 0, 0], **{
            "extra_mass": 2.0, "extra_inertia_KA": np.diag([1.0, 2.0, 3.0]).tolist(),
            "angular_damping": 0.0, "world_frame_damping": 0.0, "body_frame_damping": 0.0,
            "apparent_mass": 0.0, "ext_force_w": [0, 0, 0], "ext_force_b": [0, 0, 0],
            "ext_moment_b": [0, 0, 0], "fix_static": False, "fix_sphere": False,
            **(body or {})})])


MOTION = dict(vel=np.array([0.3, 0.2, 0.1]), pulley_vel=0.2, winch_vel=0.4,
              body_vel=np.array([1.0, 2.0, 3.0]), body_omega=np.array([0.5, -0.4, 0.3]))


@pytest.mark.parametrize("name, value, block, column", [
    ("extra_mass", 3.0, "point", "extra_mass"), ("apparent_mass", 1.0, "point", "apparent_mass"),
    ("damping_w", 4.0, "point", "world_frame_damping"),
    ("fix_static", True, "point", "fix_static"), ("fix_sphere", True, "point", "fix_sphere"),
    ("unit_damping", 80.0, "segment", "unit_damping"),
    ("compression_frac", 0.5, "segment", "compression_frac"),
    ("compression_damping_frac", 0.5, "segment", "compression_damping_frac"),
    ("density", 900.0, "material", "density"),
    ("pulley_efficiency", 0.5, "pulley", "efficiency"),
    ("pulley_damping", 3.0, "pulley", "damping"), ("pulley_brake", True, "pulley", "brake"),
    ("pulley_friction_epsilon", 0.4, "pulley", "friction_epsilon"),
    ("winch_drum_radius", 0.2, "winch", "drum_radius"),
    ("winch_gear_ratio", 2.0, "winch", "gear_ratio"),
    ("winch_inertia", 0.1, "winch", "inertia_total"),
    ("winch_coulomb_friction", 9.0, "winch", "coulomb_friction"),
    ("winch_viscous_friction", 7.0, "winch", "viscous_coefficient"),
    ("winch_friction_epsilon", 1.0, "winch", "friction_epsilon"),
    ("winch_speed_controlled", True, "winch", "speed_controlled"),
    ("winch_brake", True, "winch", "brake"),
    ("body_apparent_mass", 1.0, "body", "apparent_mass"),
    ("body_angular_damping", [1.0, 2.0, 3.0], "body", "angular_damping"),
    ("body_damping_w", [1.0, 2.0, 3.0], "body", "world_frame_damping"),
    ("body_damping_b", [1.0, 2.0, 3.0], "body", "body_frame_damping"),
    ("body_external_force", [1.0, 2.0, 3.0], "body", "ext_force_w"),
    ("body_external_force_b", [1.0, 2.0, 3.0], "body", "ext_force_b"),
    ("body_external_moment_b", [1.0, 2.0, 3.0], "body", "ext_moment_b"),
    ("body_fix_static", True, "body", "fix_static"),
    ("body_fix_sphere", True, "body", "fix_sphere")])
def test_a_parameter_set_in_flight_acts_as_the_document_that_gives_it(name, value, block,
                                                                      column):
    built, whole = Model(rigged(**{block: {column: value}})), Model(rigged())
    x, p = whole.state(**MOTION), whole.parameters()
    row = {"point": "mass", "winch": "drum", "pulley": "block", "body": "body"}.get(block)
    if row:
        whole.row(p, f"p.{name}", row)[:] = value
    else:
        whole.part(p, f"p.{name}")[:] = value
    changed = whole.rate(x, p)
    assert np.abs(changed - whole.rate(x, whole.parameters())).max() > 1e-3
    np.testing.assert_allclose(changed, built.rate(x, built.parameters()), rtol=1e-12)


def test_wind_gravity_and_line_drag_are_set_in_flight():
    wind = (8.0, 1.0, 0.0)
    calm, windy = (rigged(point=dict(area=1.0, drag_coeff=1.0), wind=w)
                   for w in ((0, 0, 0), wind))
    set_in_flight = rates(calm, "d.vel", wind_ground=np.array(wind))["d.vel"]
    np.testing.assert_allclose(set_in_flight, rates(windy, "d.vel")["d.vel"], rtol=1e-12)
    light = rates(calm, "d.vel", "d.body_vel", g=1.0)
    assert light["d.body_vel"][0].tolist() == [0, 0, -1.0]
    drag = [rates(windy, "force", cd_tether=cd)["force"][2, 0] for cd in (0.0, 1.0, 2.0)]
    assert drag[2] - drag[1] == pytest.approx(drag[1] - drag[0])
    assert drag[1] > drag[0]


def test_stiffness_is_set_line_by_line():
    model = Model(hanging_line(2))
    p = model.parameters()
    model.row(p, "p.unit_stiffness", "1")[:] *= 2
    stretch = model.evaluate(at_rest(model, p), p, "tension", "pos")
    lengths = -np.diff(stretch["pos"][:, 2])
    strains = lengths - 1
    assert strains[0] / strains[1] == pytest.approx(2 * stretch["tension"][0, 0]
                                                    / stretch["tension"][1, 0])


def test_columns_are_known_by_the_components_they_belong_to():
    model = Model(rigged())
    assert model.names("x.pos") == ["mass"]
    assert model.names("p.unit_stiffness") == ["left", "right", "tether"]
    assert model.names("winch_force") == ["drum"]
    with pytest.raises(RuntimeError, match="no named component"):
        model.names("axes")


def test_the_stretch_of_the_segments_in_tension_counts_a_pulley_as_one_line():
    model = Model(rigged())
    p = model.parameters()
    over_pulley = 2 * np.sqrt(2) / 2.8 - 1  # the tether, 1.43 m, is slack
    assert model.segment_stretch_stats(model.state(), p) == pytest.approx(
        (over_pulley, over_pulley, "left"))
    lower = model.state(pos=np.array([[0, 0, -1.1]]))
    stretches = [2 * np.sqrt(2.21) / 2.8 - 1, np.sqrt(2.21) / 1.43 - 1]
    largest, mean, name = model.segment_stretch_stats(lower, p)
    assert (largest, mean) == pytest.approx((stretches[0], np.mean(stretches)))
    assert name == "left"
    slack = model.state(pos=np.array([[0, 0, -0.5]]))
    assert model.segment_stretch_stats(slack, p) == (0.0, 0.0, None)
