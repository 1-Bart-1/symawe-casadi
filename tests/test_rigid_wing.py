import json

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from conftest import SETTINGS, system_of
from symawe_casadi import LibraryError, Model, System, create_plate_interpolations

CHORD, MOMENT_FRAC = 1.5, 0.25
ALPHA = np.array([-180.0, -90.0, -20.0, 0.0, 10.0, 20.0, 90.0, 180.0])
CL = np.array([0.0, 0.0, -0.8, 0.2, 1.0, 1.1, 0.0, 0.0])
CD = np.array([0.5, 1.8, 0.2, 0.05, 0.08, 0.2, 1.8, 0.5])
TURNED = Rotation.from_euler("xyz", [0.2, 0.4, -0.7])
HIGH = np.array([3.0, 4.0, 100.0])


def wing_of(turned=TURNED, station=(), wind=(0, 0, 0), body=(), points=(), segments=(), **wing):
    """A rigid wing with one station of a leading and a trailing edge point, 1 kg each, and the
    `points` and `segments` that hang from it."""
    places = {"le": [-0.4, 0.3, 0.1], "te": [CHORD - 0.4, 0.3, 0.1]}
    return system_of(
        wind,
        points=[dict(name="ground", pos_ENU=[0, 0, 0], fixed=True, extra_mass=0.0),
                dict(name="tied", pos_ENU=[0, 0, 1.0], fixed=False, extra_mass=1.0),
                *(dict(name=name, fixed=False, extra_mass=1.0,
                       pos_ENU=(HIGH + turned.apply(place)).tolist())
                  for name, place in places.items()), *points],
        materials=[dict(name="line", law="linear",
                        parameters=dict(density=0.0, youngs_modulus=1e9))],
        segments=[dict(name="line", points=["ground", "tied"], rest_length=1.0,
                       diameter=0.001, material="line"), *segments],
        tethers=[dict(name="line", segments=["line"])],
        winches=[dict(name="winch", tethers=["line"], winch_point="ground", brake=True)],
        bodies=[{**dict(name="kite", pos_ENU=HIGH.tolist(),
                        Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist(), extra_mass=5.0,
                        extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist()), **dict(body)}],
        wings=[dict(name="wing", body="kite", dynamics_type="RIGID_DYNAMICS",
                    **{"aero_mode": "AeroNone", **wing})],
        spanwise_stations=[{**dict(name="rib", wing="wing", points=["le", "te"], type="DYNAMIC",
                                   moment_frac=MOMENT_FRAC), **dict(station)}])


def test_a_twisted_section_turns_its_points_about_its_leading_edge_nose_up():
    twist = 0.3
    model = Model(wing_of(station=dict(type="STATIC", twist=twist)))
    pos = model.evaluate(model.state(), model.parameters(), "pos")["pos"]
    le, te = (pos[model.names("pos").index(name)] for name in ("le", "te"))
    np.testing.assert_allclose(le, HIGH + TURNED.apply([-0.4, 0.3, 0.1]))
    chord = CHORD * np.array([np.cos(twist), 0, -np.sin(twist)])
    np.testing.assert_allclose(te - le, TURNED.apply(chord), atol=1e-12)
    p = model.parameters(station_twist=0.0)
    flat = model.evaluate(model.state(), p, "pos")["pos"][model.names("pos").index("te")]
    np.testing.assert_allclose(flat - le, TURNED.apply([CHORD, 0, 0]), atol=1e-12)


def test_the_points_of_a_turning_section_move_as_they_are_placed():
    model = Model(wing_of())
    noise = np.random.default_rng(4)
    x = model.state(station_twist=0.4, station_twist_vel=-1.5,
                    body_vel=noise.standard_normal((1, 3)),
                    body_omega=noise.standard_normal((1, 3)))
    p = model.parameters(external_force=noise.standard_normal((4, 3)))
    rate, dt = model.rate(x, p), 1e-5
    now = model.evaluate(x, p, "vel", "acc")
    ahead, behind = (model.evaluate(x + sign * dt * rate, p, "pos", "vel") for sign in (1, -1))
    np.testing.assert_allclose((ahead["pos"] - behind["pos"]) / (2 * dt), now["vel"], atol=1e-6)
    np.testing.assert_allclose((ahead["vel"] - behind["vel"]) / (2 * dt), now["acc"], atol=1e-5)


def test_a_section_turns_by_the_couple_of_its_points_and_against_damping_and_stiffness():
    damping, stiffness, twist, rate, extra_mass = 7.0, 3.0, 0.4, 0.6, 0.5
    model = Model(wing_of(station=dict(damping=damping, stiffness=stiffness)))
    p = model.parameters(station_mass=extra_mass)
    loads = {"le": np.array([5.0, -3.0, 9.0]), "te": np.array([-2.0, 4.0, 30.0])}
    for name, load in loads.items():
        model.row(p, "p.external_force", name)[:] = load
    x = model.state(station_twist=twist, station_twist_vel=rate)
    normal = TURNED.apply([np.sin(twist), 0, np.cos(twist)])
    moment = CHORD * (MOMENT_FRAC * loads["le"] - (1 - MOMENT_FRAC) * loads["te"]) @ normal
    inertia = (2 + extra_mass) * CHORD**2 / 3
    expected = (moment - stiffness * twist) / inertia - damping * rate
    assert model.part(model.rate(x, p), "x.station_twist_vel").item() == pytest.approx(expected)
    assert model.part(model.rate(x, p), "x.station_twist").item() == pytest.approx(rate)


def test_a_section_whose_span_is_not_square_to_its_chord_turns_about_that_span():
    """The moment about the span is that of the load at the place the point is turned to, so a
    load along the span turns nothing. SymbolicAWEModels.jl takes the section's normal as
    sin(twist) chord + cos(twist) chord x span, which a load along such a span turns it by."""
    twist, span = 0.4, np.array([-0.2, 0.9, -0.4])
    span /= np.linalg.norm(span)
    model = Model(wing_of(station=dict(y_airf=span.tolist())))
    x = model.state(station_twist=twist)
    loads = {"le": np.array([5.0, -3.0, 9.0]), "te": np.array([-2.0, 4.0, 30.0])}
    turned_chord = Rotation.from_rotvec(twist * span).apply([1.0, 0, 0])
    inertia = 2 * CHORD**2 / 3

    def acceleration(scale, along=0.0):
        p = model.parameters()
        moment = 0.0
        for name, arm in (("le", -MOMENT_FRAC * CHORD), ("te", (1 - MOMENT_FRAC) * CHORD)):
            load = scale * loads[name] + along * span
            model.row(p, "p.external_force", name)[:] = TURNED.apply(load)
            moment += span @ np.cross(arm * turned_chord, load)
        return model.part(model.rate(x, p), "x.station_twist_vel").item(), moment / inertia

    found, expected = acceleration(1.0)
    assert found == pytest.approx(expected) and abs(expected) > 1
    assert acceleration(0.0, along=20.0)[0] == pytest.approx(0, abs=1e-12)


def test_a_freely_falling_wing_does_not_twist():
    model = Model(wing_of())
    rate = model.rate(model.state(), model.parameters())
    assert model.part(rate, "x.station_twist_vel").item() == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(model.part(rate, "x.body_vel")[0], [0, 0, -9.81], atol=1e-12)


def test_the_moment_of_a_station_reaches_the_wing_unless_it_is_grouped():
    out = []
    for grouped in (True, False):
        model = Model(wing_of(group_points_moment=grouped))
        p = model.parameters(g=0.0)
        model.row(p, "p.external_force", "te")[:] = [0, 0, 10.0]
        out.append(model.evaluate(model.state(), p, "body_force", "body_moment"))
    np.testing.assert_allclose(out[0]["body_force"], out[1]["body_force"])
    arm = TURNED.apply([CHORD - 0.4, 0.3, 0.1])
    np.testing.assert_allclose(out[0]["body_moment"][0], np.cross(arm, [0, 0, 10.0]))
    np.testing.assert_allclose(out[1]["body_moment"][0], 0, atol=1e-12)


def test_a_rigid_wing_gives_the_outputs_of_its_body():
    model = Model(wing_of(station=dict(type="STATIC", twist=0.1), wind=(8.0, 0, 0)))
    vel, spin = np.array([1.0, 2.0, -3.0]), np.array([0.3, -0.2, 0.5])
    x = model.state(body_vel=vel, body_omega=spin)
    out = model.evaluate(x, model.parameters(), "wing_pos", "omega_b", "apparent_wind_b",
                         "angle_of_attack", "wing_acc", "d.body_vel")
    np.testing.assert_allclose(out["wing_pos"][0], HIGH)
    np.testing.assert_allclose(out["omega_b"][0], spin)
    wind_b = TURNED.inv().apply(np.array([8.0, 0, 0]) - vel)
    np.testing.assert_allclose(out["apparent_wind_b"][0], wind_b)
    np.testing.assert_allclose(out["wing_acc"], out["d.body_vel"])
    assert out["angle_of_attack"].item() == pytest.approx(
        np.arctan2(wind_b[2], wind_b[0]) + 0.1)


def plate_wing(twist, wind, drag_corr):
    polar = dict(alpha_cl=ALPHA.tolist(), cl=CL.tolist(), alpha_cd=ALPHA.tolist(),
                 cd=CD.tolist())
    system = wing_of(wind=wind, turned=Rotation.identity(), plate_polar=polar,
                     station=dict(points=["le"], type="STATIC", twist=twist, chord=[2.0, 0, 0],
                                  y_airf=[0, 1.0, 0], area=3.0),
                     drag_corr=drag_corr, aero_mode="AeroPlate")
    return Model(system)


@pytest.mark.parametrize("knot", [3, 4, 5])
def test_a_plate_is_loaded_by_the_polar_of_its_wing_at_its_twisted_angle(knot):
    twist, speed, side, drag_corr = np.radians(ALPHA[knot] - 4.0), 12.0, 3.0, 0.9
    climb = np.radians(4.0)
    wind = np.array([speed * np.cos(climb), side, speed * np.sin(climb)])
    model = plate_wing(twist, wind, drag_corr)
    p = model.parameters(g=0.0)
    out = model.evaluate(model.state(), p, "plate_alpha", "force", "rho")
    assert np.degrees(out["plate_alpha"].item()) == pytest.approx(ALPHA[knot])
    lift_dir = np.array([-np.sin(climb), 0, np.cos(climb)])
    drag_dir = np.array([np.cos(climb), 0, np.sin(climb)])
    row = model.names("rho").index("le")
    dynamic = 0.5 * out["rho"][row].item() * 3.0
    expected = dynamic * (speed**2 * CL[knot] * lift_dir
                          + (speed**2 + side**2) * drag_corr * CD[knot] * drag_dir)
    np.testing.assert_allclose(out["force"][row], expected, atol=2e-3 * np.abs(expected).max())


def test_the_polar_of_a_plate_is_a_function_of_the_natural_splines_of_its_lists():
    alpha_cd = np.linspace(ALPHA[0] - 5, ALPHA[-1] + 5, 7)
    cd = 0.02 + 1e-3 * alpha_cd**2
    cl_of, cd_of = create_plate_interpolations(ALPHA, CL, cd, alpha_cd=alpha_cd)
    angles = np.linspace(ALPHA[0], ALPHA[-1], 57)  # between those of the wing's table of 1441
    np.testing.assert_allclose(cl_of(angles), CubicSpline(ALPHA, CL, bc_type="natural")(angles),
                               atol=5e-4 * np.abs(CL).max())
    np.testing.assert_allclose(cd_of(angles),
                               CubicSpline(alpha_cd, cd, bc_type="natural")(angles),
                               atol=5e-4 * cd.max())
    np.testing.assert_allclose(cl_of(ALPHA), CL, atol=1e-12)
    assert cl_of(ALPHA[-1] + 30.0) == cl_of(ALPHA[-1]) and cd_of(ALPHA[0] - 30.0) == cd_of(ALPHA[0])
    same_cl, same_cd = create_plate_interpolations(ALPHA, CL, CD)
    assert same_cd(ALPHA[2]) == pytest.approx(CD[2]) and same_cl(ALPHA[2]) == pytest.approx(CL[2])


@pytest.mark.parametrize("knot", [3, 4])
def test_a_plate_flies_by_the_function_of_its_polar(knot):
    twist, speed = np.radians(0.5 * (ALPHA[knot] + ALPHA[knot + 1]) - 4.0), 12.0
    climb = np.radians(4.0)
    model = plate_wing(twist, np.array([speed * np.cos(climb), 0, speed * np.sin(climb)]), 1.0)
    out = model.evaluate(model.state(), model.parameters(g=0.0), "plate_alpha", "force", "rho")
    cl_of, cd_of = create_plate_interpolations(ALPHA, CL, CD)
    angle = np.degrees(out["plate_alpha"].item())
    row = model.names("rho").index("le")
    dynamic = 0.5 * out["rho"][row].item() * 3.0 * speed**2
    expected = dynamic * (cl_of(angle) * np.array([-np.sin(climb), 0, np.cos(climb)])
                          + cd_of(angle) * np.array([np.cos(climb), 0, np.sin(climb)]))
    np.testing.assert_allclose(out["force"][row], expected, atol=1e-9 * np.abs(expected).max())


def hung_wing(wind=(0, 0, 0), bob=(), bridle=(), body=()):
    """A `wing_of` flying up from the ground with a mass on a line from each point of its
    station, and its model in motion."""
    lines = [dict(name=f"bridle_{end}", points=[end, "bob"], rest_length=1.9, diameter=0.004,
                  material="line", **dict(bridle)) for end in ("le", "te")]
    lines.append(dict(name="main", points=["tied", "bob"], rest_length=95.0, diameter=0.004,
                      material="line"))
    hung = dict(name="bob", fixed=False, extra_mass=2.0, pos_ENU=(HIGH - [0, 0, 2.0]).tolist(),
                **dict(bob))
    model = Model(wing_of(wind=wind, points=[hung], segments=lines, body=body))
    noise = np.random.default_rng(11)
    x = model.state(body_vel=noise.standard_normal((1, 3)),
                    body_omega=noise.standard_normal((1, 3)), station_twist=[0.2],
                    station_twist_vel=[-0.7])
    model.part(x, "x.vel")[:] = noise.standard_normal(model.shape("x.vel"))
    return model, x


def moving(model, x, p):
    """Where the points of a `hung_wing` are and how they move, by name, and the wing's frame."""
    found = model.evaluate(x, p, "pos", "vel", "axes", "omega_b")
    by_name = {name: (found["pos"][k], found["vel"][k])
               for k, name in enumerate(model.names("pos"))}
    axes = found["axes"].reshape(3, 3).T
    return by_name, axes, axes @ found["omega_b"][0]


def test_a_point_is_damped_against_the_frame_at_the_origin_of_its_rigid_wing():
    """The frame is at the wing's origin and moves with it, turns with the origin's way about the
    base and with the wing's heading, and stretches with the origin's distance; SymbolicAWEModels.jl
    puts the frame of a rigid wing at its centre of mass, and that of a wing of points at its
    origin."""
    damping = np.array([4.0, 2.0, 1.0])
    model, x = hung_wing(bob=dict(body_frame_damping=damping.tolist()))
    p = model.parameters()
    bob = model.names("pos").index("bob")
    def deceleration(of, p=p):
        return (of.evaluate(x, of.parameters(damping_b=0.0), "acc")["acc"][bob]
                - of.evaluate(x, p, "acc")["acc"][bob])
    by_name, axes, spin = moving(model, x, p)
    origin, velocity = model.part(x, "x.body_pos")[0], model.part(x, "x.body_vel")[0]
    np.testing.assert_allclose(origin, HIGH)
    radial = origin - by_name["ground"][0]
    stretch = radial @ velocity / (radial @ radial)
    up, span = radial / np.linalg.norm(radial), axes[:, 1]
    up_rate = (velocity - stretch * radial) / np.linalg.norm(radial)
    heading_rate = ((spin @ up - span @ up * (spin @ span - np.cross(span, up) @ up_rate))
                    / (1 - (span @ up)**2))
    turning = np.cross(radial, velocity) / (radial @ radial) + heading_rate * up
    arm = by_name["bob"][0] - origin
    relative = by_name["bob"][1] - (velocity + np.cross(turning, arm) + stretch * arm)
    np.testing.assert_allclose(deceleration(model), axes @ (damping * (axes.T @ relative)),
                               rtol=1e-12, atol=1e-12)
    heavy, _ = hung_wing(bob=dict(body_frame_damping=damping.tolist()), body=dict(extra_mass=0.5))
    assert np.abs(heavy.evaluate(x, heavy.parameters(), "com_offset")["com_offset"][0]
                  - model.evaluate(x, p, "com_offset")["com_offset"][0]).max() > 0.1
    np.testing.assert_allclose(deceleration(heavy, heavy.parameters()), deceleration(model),
                               rtol=1e-12, atol=1e-12)


def test_a_line_from_a_rigid_wing_is_damped_by_the_rate_its_ends_part_at():
    """The wing's end moves with the wing's body and its section's twisting; SymbolicAWEModels.jl
    gives it no velocity."""
    model, x = hung_wing(bridle=dict(unit_damping=30.0))
    p = model.parameters()
    by_name, _, _ = moving(model, x, p)
    tension = model.evaluate(x, p, "tension")["tension"][:, 0]
    still = model.evaluate(x, model.parameters(unit_damping=0.0), "tension")["tension"][:, 0]
    for end in ("le", "te"):
        line = model.names("tension").index(f"bridle_{end}")
        apart = by_name["bob"][0] - by_name[end][0]
        rate = (by_name["bob"][1] - by_name[end][1]) @ apart / np.linalg.norm(apart)
        assert abs(by_name[end][1] @ apart) > 0.1
        np.testing.assert_allclose(tension[line] - still[line], 30.0 / 1.9 * rate, rtol=1e-9)


def test_the_air_drags_a_line_from_a_rigid_wing_by_the_speed_of_both_its_ends():
    wind = np.array([9.0, 2.0, 1.0])
    model, x = hung_wing(wind=wind)
    p = model.parameters()
    by_name, _, _ = moving(model, x, p)
    found = model.evaluate(x, p, "drag_src", "drag_dst", "segment_wind")
    for end in ("le", "te"):
        line = model.names("drag_src").index(f"bridle_{end}")
        apart = by_name["bob"][0] - by_name[end][0]
        length, along = np.linalg.norm(apart), apart / np.linalg.norm(apart)
        flow = found["segment_wind"][line] - 0.5 * (by_name["bob"][1] + by_name[end][1])
        across = flow - flow @ along * along
        height = 0.5 * (by_name["bob"][0][2] + by_name[end][0][2])
        rho = model.evaluate(x, p, "rho")["rho"][model.names("pos").index("bob"), 0]
        expected = 0.5 * rho * 0.958 * np.linalg.norm(flow) * length * 0.004 * across
        assert np.linalg.norm(by_name[end][1]) > 0.5 and height > 90
        drag = found["drag_src"][line] + found["drag_dst"][line]
        np.testing.assert_allclose(drag, expected, rtol=2e-4)


@pytest.mark.parametrize("station, wing, message", [
    (dict(points=["le"]), {}, "needs a rigid wing and two points"),
    (dict(type="KINEMATIC"), {}, "none of"),
    (dict(points=["le"], type="STATIC"), {}, "must be given for a station of one point")])
def test_a_station_that_cannot_be_is_refused(station, wing, message):
    with pytest.raises(LibraryError, match=message):
        wing_of(station=station, **wing)


@pytest.mark.parametrize("of_body, of_wing, expected", [
    (None, None, [0.0, 150.0, 0.0]), (None, 7.0, [7.0, 7.0, 7.0]),
    (None, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), (0.0, [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]),
    ([4.0, 5.0, 6.0], None, [4.0, 5.0, 6.0])])
def test_a_rigid_wing_spins_against_the_damping_of_its_body_else_its_own_else_about_its_span(
        of_body, of_wing, expected):
    """As `body_angular_damping` of SymbolicAWEModels.jl: the body's column, else the wing's,
    else 150 1/s about y."""
    given = lambda damping: {} if damping is None else dict(angular_damping=damping)
    system = wing_of(body=given(of_body), **given(of_wing))
    again = System(system.document("wing"), json.dumps(SETTINGS))
    for read in (system, again):
        np.testing.assert_array_equal(read.bodies[0].angular_damping, expected)
    again.bodies[0].angular_damping = [0.0, 0.0, 0.0]
    undamped = System(again.document("wing"), json.dumps(SETTINGS))
    assert not undamped.bodies[0].angular_damping.any()
