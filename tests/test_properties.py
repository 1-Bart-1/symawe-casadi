import gc

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import HIGH, SETTINGS, ribbed_kite, ribbed_mesh, ribbed_wing, system_of
from symawe_casadi import LibraryError, Model
from symawe_casadi.components import property_names
from test_flaps import CIRCULATION, DELTAS, FLAPS
from test_live_polars import wing_of as pressure_wing
from test_rigid_wing import ALPHA, CD, CL, wing_of

KINDS = ("environment", "points", "segments", "faces", "pulleys", "tethers", "winches", "bodies",
         "tubes", "stations", "flaps", "wing")
TURNED = Rotation.from_euler("xyz", [0.2, -0.1, 0.6])
DRUM = dict(drum_radius=0.1, gear_ratio=1.5, inertia_total=0.05, coulomb_friction=5.0,
            viscous_coefficient=2.0)
CASCADED = dict(model="CascadedLengthWinch", v_max=0.5, position_gain=2.0, velocity_gain=10.0)
UNSTEADY = dict(wagner=True, flow_curvature=True)
"State fields that a property of a kind of component is a column of."
STATE = {("points", "pos"): "pos", ("points", "vel"): "vel",
         ("pulleys", "first_length"): "pulley_len", ("pulleys", "vel"): "pulley_vel",
         ("tethers", "length"): "tether_len", ("winches", "vel"): "winch_vel",
         ("bodies", "pos"): "body_pos", ("bodies", "vel"): "body_vel",
         ("bodies", "quat"): "body_quat", ("bodies", "omega_b"): "body_omega",
         ("stations", "twist"): "station_twist", ("stations", "twist_vel"): "station_twist_vel",
         ("wing", "wake_lag"): "wake_lag"}
"What a model works out, which no system lets one set."
WORKED_OUT = {
    "points": {"acc", "force", "aero_force", "drag_force", "mass", "rho"},
    "segments": {"wind", "length", "tension", "rest_rate"}, "faces": {"tension"},
    "pulleys": {"acc"}, "tethers": {"vel", "stretched_length", "force"},
    "winches": {"acc", "holding_torque", "length", "force", "friction"},
    "bodies": {"acc", "omega_rate_b", "force", "moment", "total_mass", "total_com_offset",
               "total_inertia"},
    "stations": {"angle", "acc", "moment", "aero_moment", "tether_moment", "total_mass"},
    "flaps": {"deflection"},
    "wing": {"panel_alpha", "pos", "vel", "acc", "axes", "omega_b", "omega_rate", "elevation",
             "azimuth", "distance", "elevation_vel", "azimuth_vel", "distance_vel",
             "elevation_acc", "azimuth_acc", "distance_acc", "heading", "course", "turn_rate",
             "turn_acc", "apparent_wind_b", "angle_of_attack", "side_slip", "aero_force_b",
             "aero_moment_b"}}


def lines(wind_field="profile", profile_law=3, lines_as=None, **winch):
    """A mass between a pulley's rope and a slack line that a winch reels, all with drag."""
    line = dict(diameter=0.01, material="line", unit_damping=50.0, compression_frac=0.1,
                compression_damping_frac=0.7)
    return system_of(
        (8.0, 2.0, 0.5), {"wind_field": wind_field, "profile_law": profile_law},
        {**SETTINGS, "lines": lines_as or {}},
        materials=[dict(name="line", law="linear",
                        parameters=dict(density=724.0, youngs_modulus=1e7))],
        points=[dict(name=name, fixed=name != "mass", pos_ENU=pos, extra_mass=2.0, area=0.3,
                     drag_coeff=1.1, body_frame_damping=0.2, world_frame_damping=0.1)
                for name, pos in (("left", [-1, 0, 20]), ("right", [1, 0, 20]),
                                  ("mass", [0.1, 0.2, 19]))],
        segments=[dict(name=name, points=[name, "mass"], rest_length=1.4, **line)
                  for name in ("left", "right")]
        + [dict(name="slack", points=["left", "mass"], rest_length=1.6, **line),
           dict(name="spare", points=["right", "mass"], rest_length=1.3, **line)],
        pulleys=[dict(name="block", segments=["left", "right"], efficiency=0.9, damping=1.0)],
        tethers=[dict(name="tether", segments=["slack"])],
        winches=[dict(name="drum", tethers=["tether"], winch_point="left", **DRUM, **winch)])


def tube(model="timoshenko"):
    """A tube along x on a body that does not turn, points riding it and its bodies."""
    rider = dict(extra_mass=1.0, area=0.2, drag_coeff=1.0, apparent_mass=0.1)
    springs = dict(stiffness_axial=3e4, stiffness_shear=2e4, stiffness_torsion=300.0,
                   stiffness_bending=800.0)
    rigidities = dict(EA=1e5, GA=2e4, GJ=300.0, EIy=800.0, EIz=500.0, shear_coeff=0.9)
    return system_of(
        (5.0, 1.0, 0.0),
        points=[dict(name="on_body", pos_ENU=[0.1, 0.2, 5.1], body="a", **rider),
                dict(name="on_tube", pos_ENU=[0.8, 0.1, 5.2], tube="tube", **rider)],
        bodies=[dict(name=name, pos_ENU=[x, 0, 5.0], Q_KA2ENU=[1.0, 0, 0, 0], extra_mass=2.0,
                     extra_inertia_KA=np.diag([0.1, 0.2, 0.3]).tolist())
                for name, x in (("a", 0.0), ("b", 2.0))],
        tubes=[dict(name="tube", bodies=["a", "b"], model=model, damping=0.01,
                    anchor_a=[0.1, 0, 0], anchor_b=[-0.2, 0, 0],
                    **(rigidities if model.startswith("timo") else springs))])


def fabric():
    """A wing of points without aerodynamics, a face of fabric cut too small between two of its
    ribs."""
    blocks = ribbed_kite(TURNED, canopy_material="fabric", canopy_model="membrane",
                         aero_mode="none")
    blocks["materials"].append(dict(name="fabric", law="membrane",
                                    parameters=dict(areal_density=0.2, membrane_stiffness=1e3)))
    blocks["canopy_faces"] = [dict(name="face", wing="wing", damping=5.0,
                                   points=["rib0_0", "rib0_te", "rib1_te"],
                                   rest_lengths=[1.1, 0.9, 1.5])]
    return system_of((8.0, 2.0, 0.5), **blocks)


def wing(mode="continuous", unsteady=None, mesh=None, stations=(), **more):
    conditions = {"aero_mode": mode, **({"unsteady": unsteady} if unsteady else {})}
    return ribbed_wing(TURNED, mesh or ribbed_mesh(), conditions=conditions, stations=stations,
                       **more)


def flapped_bodies():
    """A wing of points whose flap is the angle between two bodies."""
    kite = [dict(name=name, pos_ENU=(HIGH + TURNED.apply([x, 0, 0])).tolist(), extra_mass=5.0,
                 Q_KA2ENU=np.roll(TURNED.as_quat(), 1).tolist(),
                 extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist())
            for name, x in (("fore", 0.0), ("aft", 0.8))]
    flap = dict(name="flap", wing="wing", type="KINEMATIC", points=["rib0_0"],
                flap_bodies=["fore", "aft"], flap_axis=[0, 1, 0],
                flap_chord_refs=[[1, 0, 0], [1, 0, 0]])
    return wing(mesh=ribbed_mesh(delta=DELTAS), stations=[flap], bodies=kite)


def rigid(mode, **more):
    """A wing that is a body, its middle rib a station of a given twist and the others turning."""
    stations = [dict(name=f"rib{k}", wing="wing", type=type, moment_frac=0.3, stiffness=40.0,
                     points=[f"rib{k}_0", f"rib{k}_1", f"rib{k}_te"], twist=0.02)
                for k, type in enumerate(("DYNAMIC", "STATIC", "DYNAMIC"))]
    kite = dict(name="kite", pos_ENU=(HIGH + TURNED.apply([0.3, 0, -0.2])).tolist(),
                Q_KA2ENU=np.roll(TURNED.as_quat(), 1).tolist(), extra_mass=5.0,
                extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist())
    return wing(mode, stations=stations, bodies=[kite], body="kite",
                dynamics_type="RIGID_DYNAMICS", **more)


def twisted():
    """A wing whose first rib is twisted against the others."""
    system = wing()
    system.points["rib0_te"].pos += TURNED.apply([0.1, 0, 0.2])
    return system


def controlled(set_length):
    """Lines whose winch reels to a length it is not at."""
    system = lines(dynamics=CASCADED)
    system.winches[0].set_length = set_length
    return system


def plates():
    polar = dict(alpha_cl=ALPHA.tolist(), cl=CL.tolist(), alpha_cd=ALPHA.tolist(),
                 cd=CD.tolist())
    return wing_of(plate_polar=polar, wind=(11.0, 2.0, 1.0),
                   station=dict(points=["le"], type="STATIC", twist=0.1, chord=[2.0, 0, 0],
                                y_airf=[0, 1.0, 0], area=3.0),
                   drag_corr=0.9, aero_mode="AeroPlate")


SYSTEMS = {
    "lines": lines,
    "lines in a wind per point": lambda: lines("per_point"),
    "sagging lines": lambda: lines(lines_as={"sag": True}),
    "sagging lines in a wind per point": lambda: lines("per_point", lines_as={"sag": True}),
    "lines in parts": lambda: lines(lines_as={"sag": True, "bridle_segments": 2,
                                              "tether_segments": 3}),
    "lines of a length controller": lambda: controlled(1.7),
    "lines of a length controller at its speed": lambda: controlled(2.2),
    "tube": tube, "springs": lambda: tube("elastic"), "fabric": fabric,
    "wing": wing, "twisted wing": twisted, "wing of held forces": lambda: wing("direct"),
    "wing in a wind per point": lambda: ribbed_wing(
        TURNED, ribbed_mesh(), conditions={"wind_field": "per_point"}),
    "wing in unsteady flow": lambda: wing(unsteady=UNSTEADY),
    "wing with flaps": lambda: wing(mesh=ribbed_mesh(delta=DELTAS), stations=FLAPS),
    "wing with a flap of bodies": flapped_bodies,
    "rigid wing": lambda: rigid("continuous"), "linearized wing": lambda: rigid("linearized"),
    "plates": plates}


def components(system):
    """Every component of a system with its kind and index."""
    for kind in KINDS:
        found = getattr(system, kind)
        if kind in ("environment", "wing"):
            found = [found] if found else []
        yield from ((kind, index, one) for index, one in enumerate(found))


def one_of(system, kind, index):
    found = getattr(system, kind)
    return found if kind in ("environment", "wing") else found[index]


def is_settable(component, name):
    try:
        value = getattr(component, name)
        setattr(component, name, value)
    except AttributeError:
        return False
    return True


def moved(model):
    """The state of the system as given, everything in some motion."""
    noise = np.random.default_rng(3)
    x = model.state()
    for field in ("vel", "pulley_vel", "winch_vel", "station_twist_vel", "body_vel",
                  "body_omega"):
        part = model.part(x, f"x.{field}")
        part[:] = 0.2 * noise.standard_normal(part.shape)
    return x


def another(value, name):
    """Numbers near `value`, of the same meaning."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return (value + 1) % 4
    noise = np.random.default_rng(5).uniform(0.05, 0.15, np.shape(value))
    if name in ("anchor_a", "anchor_b"):  # along the tube, which leaves its axes
        noise[1:] = 0
    if name == "tube_offset":  # across the tube, along it being the tube_frac
        noise[0] = 0
    new = 1.1 * value + noise if name != "alpha" else value + 0.1
    return new / np.linalg.norm(new) if name in ("quat", "spanwise", "axis") else new


"The coefficients a linearized wing holds, by the area and chord of the wing as it was built."
SCALED = ("solved_coefficients", "aero_coefficients")


def everything(model, x=None, p=None):
    """All that the model works out but what is `SCALED`, by default at its own state and
    parameters."""
    return model.evaluate(x, p, *(field for field in model.fields
                                  if field[:2] not in ("x.", "p.", "c.") and field not in SCALED))


def settable(model):
    """Every number of the model's system that can be changed: its kind, index and name."""
    return [(kind, index, name) for kind, index, component in components(model.system)
            for name in property_names(kind)
            if hasattr(component, name) and is_settable(component, name)]


def with_another(model, kind, index, name):
    """A copy of the model with the number changed in place, and what it was changed to."""
    changed = model.copy()
    here = one_of(changed.system, kind, index)
    value = another(getattr(here, name), name)
    setattr(here, name, value)
    np.testing.assert_array_equal(getattr(here, name), value)
    return changed, value


def on_tube(system, tube_frac, tube_offset):
    """Where a point rides the tube of a system whose bodies are not turned."""
    tube = system.tubes[0]
    ends = [system.bodies[k].pos + anchor
            for k, anchor in enumerate((tube.anchor_a, tube.anchor_b))]
    length = tube.rest_length
    if not np.isfinite(length):
        length = np.linalg.norm(ends[1] - ends[0])
    return ends[0] + tube_offset + [tube_frac * length, 0, 0]


def rebuilt(make, model, kind, index, name, value):
    """A model of the system with the property set to `value` before it was built, at the state
    of the `model`; or where a system gives it otherwise, the `model` itself with it given."""
    x, p = model.present_state(), model.parameters()
    if (kind, name) in STATE and f"x.{STATE[kind, name]}" in model.fields:
        field = f"x.{STATE[kind, name]}"
        owner = one_of(model.system, kind, index).name
        if owner in model.names(field):
            model.row(x, field, owner)[:] = value
            return model, x, p
    if name in ("induced_vel", "induced_gap", "le_offset", "te_offset"):
        model.part(p, f"p.{name}")[:] = value
        return model, x, p
    system = make()
    here = one_of(system, kind, index)
    if name == "anchor":
        body = system.bodies[0]
        here.pos = body.pos + Rotation.from_quat(np.roll(body.quat, -1)).apply(value)
    elif name not in ("tube_frac", "tube_offset"):
        if name in ("anchor_a", "anchor_b") and is_settable(here, "rest_length"):
            here.rest_length = one_of(model.system, kind, index).rest_length
        setattr(here, name, value)
    for flap, flown in zip(system.flaps, model.system.flaps):
        if not (kind, name) == ("flaps", "rest_angle"):
            flap.rest_angle = flown.rest_angle
    for k, rider in enumerate(model.system.points):
        if is_settable(rider, "tube_frac"):
            given = {"tube_frac": rider.tube_frac, "tube_offset": rider.tube_offset}
            if (kind, index) == ("points", k) and name in given:
                given[name] = value
            system.points[k].pos = on_tube(system, **given)
    built = Model(system)
    return built, x, built.parameters()


def in_motion(make):
    model = Model(make())
    model.start(moved(model))
    return model


@pytest.mark.parametrize("which", SYSTEMS)
def test_a_number_changed_in_place_acts_as_the_system_that_gives_it(which):
    make = SYSTEMS[which]
    model = in_motion(make)
    for kind, index, name in settable(model):
        changed, value = with_another(model, kind, index, name)
        reference, x, p = rebuilt(make, model.copy(), kind, index, name, value)
        after, expected = everything(changed), everything(reference, x, p)
        for field in after:
            np.testing.assert_allclose(after[field], expected[field], rtol=1e-9, atol=1e-7,
                                       err_msg=f"{field} after {kind} {index} {name}")
        reference.start(x)
        np.testing.assert_allclose(changed.step(0.01), reference.step(p, 0.01), rtol=1e-6,
                                   atol=1e-8, err_msg=f"a step after {kind} {index} {name}")


def test_every_property_but_what_a_model_works_out_can_be_changed_with_an_effect():
    effective = set()
    for make in SYSTEMS.values():
        model = in_motion(make)
        before = everything(model.copy())
        for kind, index, name in settable(model):
            if (kind, name) in effective:
                continue
            after = everything(with_another(model, kind, index, name)[0])
            if any(not np.allclose(after[field], before[field], rtol=1e-9, atol=1e-9)
                   for field in before):
                effective.add((kind, name))
    assert effective == {(kind, name) for kind in KINDS for name in property_names(kind)
                         if name not in WORKED_OUT.get(kind, ())}


def test_a_view_is_the_number_the_model_reads():
    model = in_motion(lines)
    point = model.system.points["mass"]
    point.external_force = [0, 0, 9]
    point.external_force[1] = 5.0
    point.pos[2] += 0.1
    np.testing.assert_array_equal(
        model.row(model.parameters(), "p.external_force", "mass"), [0, 5, 9])
    assert model.present_state()[2] == point.pos[2] == model.system.points[2].pos[2]
    assert model.system.points[-1].name == "mass"


def test_models_copies_and_systems_have_numbers_of_their_own():
    system = lines()
    model = Model(system)
    copy = model.copy()
    before = model.system.segments[0].unit_stiffness
    copy.system.segments[0].unit_stiffness = 2 * before
    assert model.system.segments[0].unit_stiffness == before
    system.segments[0].unit_stiffness = 3 * before
    assert model.system.segments[0].unit_stiffness == before
    assert model.copy().system.segments[0].unit_stiffness == before
    assert copy.copy().system.segments[0].unit_stiffness == 2 * before
    assert Model(system).system.segments[0].unit_stiffness == 3 * before


def test_a_view_keeps_its_model_and_its_system():
    held = [holder.points[2].pos for holder in (lines(), Model(lines()).system)]
    expected = [array.copy() for array in held]
    gc.collect()
    crowd = [Model(lines()) for _ in range(5)]
    np.testing.assert_array_equal(held, expected)
    assert len(crowd) == 5


def test_what_cannot_change_is_refused_with_the_reason():
    model = in_motion(lines)
    slack, point = model.system.segments["slack"], model.system.points["mass"]
    for component, name, value, reason in (
            (slack, "rest_length", 1.0, "tether"), (slack, "tension", 1.0, "cannot be changed"),
            (point, "fixed", True, "is part of what a model is built as"),
            (point, "name", "other", "is part of what a model is built as"),
            (slack, "stiffness", 1.0, "have no stiffness")):
        with pytest.raises(AttributeError, match=reason):
            setattr(component, name, value)
    with pytest.raises(ValueError, match="read-only"):
        point.acc[0] = 1.0
    with pytest.raises(ValueError, match="shape"):
        point.external_force = 1.0
    with pytest.raises(KeyError, match="nowhere"):
        model.system.points["nowhere"]
    with pytest.raises(IndexError):
        model.system.points[3]
    model.system.environment.profile_law = 7
    with pytest.raises(LibraryError, match="profile law"):
        model.step(0.01)


def test_a_system_is_not_reshaped_under_arrays_in_use():
    system = lines()
    pos = system.points[0].pos
    with pytest.raises(BufferError):
        system.split_lines(2)
    del pos
    system.split_lines(2)
    assert len(system.segments) == 8


@pytest.mark.parametrize("make", [lines, SYSTEMS["wing in unsteady flow"],
                                  SYSTEMS["linearized wing"]])
def test_numbers_given_or_read_leave_the_flight_alone(make):
    model = Model(make(), CIRCULATION if make is not lines else None)
    model.start(moved(model))
    alone, given, read = model.copy(), model.copy(), model.copy()
    expected = [alone.step(0.01) for _ in range(3)]
    p = given.parameters()
    given.part(p, "p.external_force")[:] = 50.0
    given.evaluate(None, p, "acc")
    given.linearize(None, p)
    np.testing.assert_array_equal([given.step(0.01) for _ in range(3)], expected)
    for x in expected:
        read.system.points[0].acc
        np.testing.assert_array_equal(read.step(0.01), x)
    other = model.copy()
    pushed = other.step(p, 0.01)
    assert not np.allclose(pushed, expected[0], rtol=1e-9)
    np.testing.assert_array_equal(other.parameters(), model.parameters())


def test_an_array_of_parameters_flies_as_the_numbers_in_place():
    model = in_motion(lines)
    given, placed = model.copy(), model.copy()
    p = given.parameters()
    given.row(p, "p.unit_stiffness", "slack")[:] = 4e2
    placed.system.segments["slack"].unit_stiffness = 4e2
    np.testing.assert_array_equal(given.fly([p, p], 0.01), placed.fly(2, 0.01))


def in_wind(model, wind, *fields, pulled=()):
    """The `fields` at the state the model starts in, the ground wind being `wind` [m/s] and the
    points `pulled` by a force of their own."""
    p = model.parameters()
    model.part(p, "p.wind_ground")[:] = wind
    for k, point in enumerate(pulled):
        model.row(p, "p.external_force", point)[:] = TURNED.apply([0.5, 0, 3.0 + k])
    return model.evaluate(model.state(), p, *fields)


def test_the_drag_of_a_point_is_apart_from_its_other_loads():
    model = Model(lines())
    fields = ("force", "drag_force", "aero_force")
    calm, windy = (in_wind(model, wind, *fields) for wind in ([0, 0, 0], [8.0, 2.0, 0.5]))
    assert not calm["drag_force"].any() and not windy["aero_force"].any()
    assert np.linalg.norm(windy["drag_force"], axis=1).min() > 0.01
    np.testing.assert_allclose(windy["force"] - windy["drag_force"], calm["force"], atol=1e-9)

    for name in model.names("p.diameter"):  # so that only the point itself drags
        model.system.segments[name].diameter = 0.0
    alone = in_wind(model, [8.0, 2.0, 0.5], "drag_force", "rho", "wind")
    mass = model.names("drag_force").index("mass")
    wind = alone["wind"][mass]
    expected = 0.5 * alone["rho"][mass, 0] * 1.1 * 0.3 * np.linalg.norm(wind) * wind
    assert np.linalg.norm(expected) > 1
    np.testing.assert_allclose(alone["drag_force"][mass], expected, rtol=1e-6)


@pytest.mark.parametrize("mode", ["continuous", "direct", "pressure"])
def test_the_aerodynamic_forces_of_the_points_of_a_wing_add_up_to_the_wings(mode):
    model = Model(pressure_wing(ribbed_mesh()) if mode == "pressure" else wing(mode))
    fields = ("force", "aero_force", "drag_force", "aero_force_b", "aero_moment_b", "axes",
              "pos", "wing_pos")
    calm, windy = (in_wind(model, wind, *fields)
                   for wind in ([0, 0, 0], TURNED.apply([12.0, 1.0, 2.0])))
    axes = windy["axes"].reshape(3, 3).T
    np.testing.assert_allclose(windy["aero_force"].sum(0), axes @ windy["aero_force_b"][0],
                               rtol=1e-9)
    arms = windy["pos"] - windy["wing_pos"]
    np.testing.assert_allclose(np.cross(arms, windy["aero_force"]).sum(0),
                               axes @ windy["aero_moment_b"][0], rtol=1e-6, atol=1e-6)
    assert np.linalg.norm(windy["aero_force"].sum(0)) > 10 and not calm["aero_force"].any()
    np.testing.assert_allclose(windy["force"] - windy["aero_force"] - windy["drag_force"],
                               calm["force"], atol=1e-9)


@pytest.mark.parametrize("mode", ["continuous", "linearized"])
def test_the_moment_of_a_station_is_that_of_the_air_and_that_of_its_other_loads(mode):
    model = Model(rigid(mode), CIRCULATION)
    fields = ("station_moment", "station_aero_moment", "station_tether_moment")
    wind = TURNED.apply([12.0, 1.0, 2.0])
    pulled = ("rib0_te", "rib2_te")
    calm, windy = (in_wind(model, at, *fields, pulled=pulled) for at in (1e-9 * wind, wind))
    free = in_wind(model, wind, *fields)
    turning = [0, 2]
    assert abs(calm["station_moment"][turning]).min() > 0.5  # of the pulls
    np.testing.assert_allclose(calm["station_aero_moment"], 0, atol=1e-9)
    np.testing.assert_allclose(windy["station_tether_moment"], calm["station_moment"], atol=1e-9)
    np.testing.assert_allclose(free["station_tether_moment"], 0, atol=1e-9)
    np.testing.assert_allclose(windy["station_aero_moment"], free["station_moment"], atol=1e-9)
    assert abs(windy["station_aero_moment"][turning]).min() > 1e-2
    for station in turning:
        loads = model.system.stations[station]
        assert loads.aero_moment + loads.tether_moment == pytest.approx(loads.moment)
        assert loads.aero_moment == pytest.approx(free["station_aero_moment"][station, 0])
