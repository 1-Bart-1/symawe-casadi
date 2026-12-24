from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from conftest import SETTINGS, at_rest, rates, system_of
from symawe_casadi import (LibraryError, Model, System, breukels_collapse_deflection,
                           breukels_tip_force, tube_bending_law, tube_mass, tube_rigidities,
                           tube_torsion_law)

LENGTH = 2.0
EA, GA, GJ, EIY, EIZ, SHEAR_COEFF = 1e5, 2e4, 300.0, 800.0, 500.0, 8 / 9
TIMOSHENKO = dict(EA=EA, GA=GA, GJ=GJ, EIy=EIY, EIz=EIZ, shear_coeff=SHEAR_COEFF)
SPRINGS = dict(stiffness_axial=3e4, stiffness_shear=2e4, stiffness_torsion=300.0,
               stiffness_bending=800.0)
MODELS = {"timoshenko": TIMOSHENKO, "timoshenko_energy": TIMOSHENKO, "elastic": SPRINGS,
          "elastic_energy": SPRINGS}
RADIUS, PRESSURE = 0.1, 4e4
V3_BEAM = Path(__file__).parent / "data" / "v3" / "v3_beam_structure.yml"


def breukels():
    """The constants of Breukels' fits, as KiteGeometry writes them into a document."""
    materials = yaml.safe_load(V3_BEAM.read_text())["materials"]["data"]
    return next(parameters for name, _, parameters in materials if name == "breukels2011")


def two_bodies(clamped=True, turned=Rotation.identity(), materials=(), **tube):
    """Two bodies joined by a tube, along x but for the turn of the whole."""
    ends = [np.zeros(3), np.array([LENGTH, 0, 0])]
    blocks = dict(materials=materials) if materials else {}
    return system_of(
        points=[dict(name="ground", pos_ENU=[0, 0, -5], fixed=True, extra_mass=0.0)],
        bodies=[dict(name=name, pos_ENU=turned.apply(end).tolist(),
                     Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist(), extra_mass=1.0,
                     extra_inertia_KA=np.diag([0.1, 0.2, 0.3]).tolist(),
                     fixed=clamped and name == "root")
                for name, end in zip(("root", "tip"), ends)],
        tubes=[dict(name="tube", bodies=["root", "tip"], **tube)], **blocks)


def tip_at_rest(system, **loads):
    """Position and turn, as a rotation vector, of the loaded tip where it rests."""
    model = Model(system)
    p = model.parameters(g=0.0)
    for name, value in loads.items():
        model.row(p, f"p.{name}", "tip")[:] = value
    x = at_rest(model, p)
    turn = Rotation.from_quat(np.roll(model.row(x, "x.body_quat", "tip"), -1))
    return model.row(x, "x.body_pos", "tip"), turn.as_rotvec()


@pytest.mark.parametrize("model", ["timoshenko", "timoshenko_energy"])
@pytest.mark.parametrize("axis, rigidity", [(1, EIZ), (2, EIY)])
def test_a_tube_bends_about_each_axis_with_its_own_rigidity(model, axis, rigidity):
    force = np.zeros(3)
    force[axis] = 2.0
    pos, _ = tip_at_rest(two_bodies(model=model, **TIMOSHENKO), body_external_force=force)
    expected = 2.0 * (LENGTH**3 / (3 * rigidity) + LENGTH / (SHEAR_COEFF * GA))
    assert pos[axis] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("model", ["elastic", "elastic_energy"])
def test_each_spring_of_an_elastic_tube_gives_by_its_stiffness(model):
    system = two_bodies(model=model, **SPRINGS)
    pos, _ = tip_at_rest(system, body_external_force=np.array([3.0, 0, 0]))
    assert pos[0] - LENGTH == pytest.approx(3.0 / SPRINGS["stiffness_axial"])
    for axis, stiffness in enumerate((300.0, 800.0, 800.0)):
        moment = np.zeros(3)
        moment[axis] = 1.0
        _, turn = tip_at_rest(system, body_external_moment_b=moment)
        assert turn[axis] == pytest.approx(1 / stiffness, rel=1e-5)


@pytest.mark.parametrize("model", MODELS)
def test_a_tube_moving_as_one_piece_puts_no_load_on_its_bodies(model):
    spin, drift = np.array([0.5, 1.0, -2.0]), np.array([1.0, 2.0, 3.0])
    turned = Rotation.from_euler("xyz", [0.3, 0.8, -1.2])
    anchors = dict(anchor_a=[0.1, 0.2, 0.0], anchor_b=[-0.3, 0.1, 0.2])
    system = two_bodies(False, turned, model=model, damping=0.5, **anchors, **MODELS[model])
    arms = turned.apply([[0, 0, 0], [LENGTH, 0, 0]])
    out = rates(system, "body_force", "body_moment",
                state=dict(body_vel=drift + np.cross(spin, arms),
                           body_omega=np.tile(turned.inv().apply(spin), (2, 1))))
    assert np.abs(out["body_force"]).max() < 1e-8
    assert np.abs(out["body_moment"]).max() < 1e-8


@pytest.mark.parametrize("model", MODELS)
def test_a_deformed_tube_pushes_its_bodies_apart_in_balance_and_damping_takes_their_energy(model):
    noise = np.random.default_rng(3)
    anchors = dict(anchor_a=[0.1, 0.2, 0.0], anchor_b=[-0.3, 0.1, 0.2])
    turns = Rotation.from_rotvec(0.2 * noise.standard_normal((2, 3)))
    motion = dict(body_pos=np.array([[0, 0, 0], [LENGTH, 0, 0]]) + 0.05 * noise.normal(size=(2, 3)),
                  body_quat=np.roll(turns.as_quat(), 1, axis=1),
                  body_vel=noise.standard_normal((2, 3)), body_omega=noise.standard_normal((2, 3)))

    def loads(damping):
        system = two_bodies(False, model=model, damping=damping, **anchors, **MODELS[model])
        out = rates(system, "body_force", "body_moment", state=motion)
        return out["body_force"], out["body_moment"]

    force, moment = loads(0.0)
    np.testing.assert_allclose(force.sum(0), 0, atol=1e-9 * np.abs(force).max())
    about_origin = moment + np.cross(motion["body_pos"], force)
    # the Timoshenko element takes its shear force's couple over the rest length
    ends = motion["body_pos"] + turns.apply(list(anchors.values()))
    chord = np.linalg.norm(ends[1] - ends[0])
    rest = np.linalg.norm([LENGTH, 0, 0] + np.subtract(anchors["anchor_b"], anchors["anchor_a"]))
    couple = np.cross((ends[1] - ends[0]) / chord, force[1]) * (chord - rest)
    expected = couple if model == "timoshenko" else 0 * couple
    np.testing.assert_allclose(about_origin.sum(0), expected,
                               atol=1e-9 * np.abs(about_origin).max())
    damped_force, damped_moment = loads(0.01)
    power = np.sum((damped_force - force) * motion["body_vel"]) + np.sum(
        (damped_moment - moment) * turns.apply(motion["body_omega"]))
    assert power < -1


def strain_energy(pos, turns):
    """Strain energy [J] of the Timoshenko tube of `two_bodies` at finite rotations."""
    chord = pos[1] - pos[0]
    e1 = chord / np.linalg.norm(chord)
    y = turns[0].as_matrix()[:, 1]
    e2 = (y - y @ e1 * e1) / np.linalg.norm(y - y @ e1 * e1)
    frame = np.column_stack([e1, e2, np.cross(e1, e2)])

    def small(turn):
        gap = frame.T @ turn.as_matrix()
        return 0.5 * np.array([gap[2, 1] - gap[1, 2], gap[0, 2] - gap[2, 0], gap[1, 0] - gap[0, 1]])

    a, b = small(turns[0]), small(turns[1])
    shear = [1 / (LENGTH**2 / (12 * bending) + 1 / (SHEAR_COEFF * GA)) for bending in (EIY, EIZ)]
    strains = [(np.linalg.norm(chord) - LENGTH) / LENGTH, *(b - a) / LENGTH, *(a + b)[1:] / 2]
    return LENGTH / 2 * np.dot([EA, GJ, EIY, EIZ, *shear], np.square(strains))


def test_an_undamped_tube_with_a_strain_energy_keeps_its_energy_at_large_rotations():
    model = Model(two_bodies(False, model="timoshenko_energy", **TIMOSHENKO))
    model.start(model.state(body_omega=np.array([[0, 3.0, 0], [0, -3.0, 4.0]])), 1e-10, 1e-10)
    states = model.fly([model.parameters(g=0.0)] * 40, 0.01)
    parts = [model.part(states, f"x.body_{name}") for name in ("pos", "quat", "vel", "omega")]
    strain, moving = np.transpose([
        (strain_energy(pos, Rotation.from_quat(np.roll(quat, -1, axis=1))),
         0.5 * np.sum(vel**2) + 0.5 * np.sum(omega**2 * [0.1, 0.2, 0.3]))
        for pos, quat, vel, omega in zip(*parts)])
    np.testing.assert_allclose(strain + moving, 0.5 * (0.2 * 18 + 0.3 * 16), rtol=1e-6)
    assert strain.max() > 1


def test_a_tube_reaches_from_anchor_to_anchor():
    whole = tip_at_rest(two_bodies(**TIMOSHENKO), body_external_force=np.array([0, 0, 2.0]))[0]
    short = tip_at_rest(two_bodies(anchor_a=[0.5, 0, 0], **TIMOSHENKO),
                        body_external_force=np.array([0, 0, 2.0]))[0]
    reach = LENGTH - 0.5
    expected = 2.0 * (reach**3 / (3 * EIY) + reach / (SHEAR_COEFF * GA))
    assert short[2] == pytest.approx(expected, rel=1e-3)
    assert whole[2] > 1.5 * short[2]


def inflated(**laws):
    """A clamped tube with the rigidities and laws of its size, pressure and material."""
    return two_bodies(materials=[dict(name="fabric", law="breukels2011", parameters=breukels())],
                      material="fabric", diameter=2 * RADIUS, pressure=PRESSURE, **laws)


def curvature_under(system, axis, moment):
    """Curvature or twist rate [1/m] of a tube under a `moment` [N m] about an `axis`, as the
    element takes it: by the sine of the turn of each end against the chord."""
    loads = np.zeros(3)
    loads[axis] = moment
    turn = tip_at_rest(system, body_external_moment_b=loads)[1][axis]
    return (2 * np.sin(turn / 2) if axis else np.sin(turn)) / LENGTH


def fits():
    """Breukels' fits, written out: limit and slope of the tip force, c1 and c2 of the torsion."""
    c = {int(name[1:]): value for name, value in breukels().items() if name[1:].isdigit()}
    r, p = RADIUS, PRESSURE / 1e5
    return ((c[1] * r + c[2]) * p**2 + c[3] * r**3 + c[4],
            (c[5] * r**5 + c[6]) * p + c[7] * r + c[8],
            (c[13] * r + c[14]) * p + c[15] * r + c[16],
            c[17] * r**4 * np.log(p) + c[18] * r**3 + c[19])


def test_an_inflated_tube_twists_by_the_arctangent_of_breukels():
    _, _, c1, c2 = fits()
    moment = 0.1 * c1
    twist = curvature_under(inflated(torsion_law="breukels"), 0, moment)
    assert c1 * np.arctan(c2 * twist) == pytest.approx(moment, rel=5e-3)
    assert twist > 0


def bending_stiffness():
    limit, slope, c1, c2 = fits()
    shear = c1 * c2 / (np.pi * RADIUS**4 / 2) * np.pi * RADIUS**2
    return slope / (3 * (1 - slope / (8 / 9 * shear))), shear, limit, slope


def test_a_saturating_tube_bends_by_the_exponential_of_billow():
    stiffness, _, limit, _ = bending_stiffness()
    curvature = curvature_under(inflated(bending_law="saturating"), 1, 0.3 * limit)
    assert limit * (1 - np.exp(-stiffness * curvature / limit)) == pytest.approx(0.3 * limit)


def test_a_breukels_tube_is_linear_to_half_its_collapse_and_then_nears_it_by_a_power():
    """The exponent is the least-squares one of his cantilever's curve between the two."""
    stiffness, shear, limit, slope = bending_stiffness()
    c = {int(name[1:]): value for name, value in breukels().items() if name[1:].isdigit()}
    collapse = (c[9] * RADIUS**4 + c[10]) * PRESSURE / 1e5 + c[11] * RADIUS**2 + c[12]
    deflections = np.linspace(0, collapse, 120)
    moments = limit * (1 - np.exp(-slope / limit * deflections))
    curvatures = 3 * (deflections - moments / (8 / 9 * shear))
    most = moments[-1]
    knee = most / 2 / stiffness
    beyond = (moments > most / 2) & (moments < 0.999 * most)
    x, y = np.log(knee / curvatures[beyond]), np.log((most - moments[beyond]) / (most / 2))
    exponent = x @ y / (x @ x)
    system = inflated(bending_law="breukels")
    for share, expected in ((0.45, 0.9 * knee), *((share, knee * (2 * (1 - share))**(-1 / exponent))
                                                  for share in (0.6, 0.75, 0.9))):
        assert curvature_under(system, 1, share * most) == pytest.approx(expected, rel=1e-4)


def test_a_wrinkled_tube_bends_by_the_section_of_comer_and_levy():
    membrane, slack = 5e4, np.linspace(1e-3, 2.5, 500)
    pressure_moment = np.pi * PRESSURE * RADIUS**3
    taut = np.sin(slack) + (np.pi - slack) * np.cos(slack)
    moments = pressure_moment / 4 * (2 * np.pi - 2 * slack + np.sin(2 * slack)) / taut
    curvatures = np.pi * PRESSURE / (2 * membrane * taut)
    system = inflated(bending_law="comer_levy", membrane_stiffness=membrane)
    below = curvature_under(system, 1, 0.3 * pressure_moment)
    assert below == pytest.approx(0.3 * PRESSURE / membrane, rel=1e-5)
    for share in (0.55, 0.65, 0.75):
        curvature = curvature_under(system, 1, share * pressure_moment)
        assert curvature > share * PRESSURE / membrane
        assert np.interp(curvature, curvatures, moments) == pytest.approx(
            share * pressure_moment, rel=0.03)


def test_tubes_of_every_model_and_law_read_back_as_written():
    anchors = dict(anchor_a=[0.1, 0.2, 0.0], anchor_b=[-0.3, 0.1, 0.2])
    systems = [two_bodies(model=model, damping=0.1, **anchors, **MODELS[model])
               for model in MODELS]
    systems.append(inflated(bending_law="comer_levy", torsion_law="breukels"))
    motion = dict(body_vel=np.array([[0, 0, 0], [1.0, 2.0, 3.0]]),
                  body_omega=np.array([[0, 0, 0], [4.0, 5.0, 6.0]]),
                  body_pos=np.array([[0, 0, 0], [1.9, 0.2, 0.3]]))
    for system in systems:
        read_back = System(system.document("tube"), yaml.safe_dump(SETTINGS))
        found, written = (rates(one, "body_moment", state=motion)["body_moment"]
                          for one in (read_back, system))
        np.testing.assert_allclose(found, written, rtol=1e-9)


@pytest.mark.parametrize("tube, message", [
    (dict(model="magic", **TIMOSHENKO), "is magic, none of"),
    (dict(bending_law="breukels", **TIMOSHENKO), "needs the material"),
    (dict(model="elastic", stiffness_axial=1.0), "stiffness_shear is missing"),
    (dict(EA=1.0), "rigidities unset")])
def test_a_tube_that_cannot_be_is_refused(tube, message):
    with pytest.raises(LibraryError, match=message):
        two_bodies(**tube)


def test_a_tube_outside_the_range_of_the_fits_is_refused():
    with pytest.raises(LibraryError, match="outside the range of Breukels"):
        two_bodies(materials=[dict(name="fabric", law="breukels2011", parameters=breukels())],
                   material="fabric", diameter=0.02, pressure=PRESSURE)


@pytest.mark.parametrize("model", ["elastic", "elastic_energy"])
def test_the_springs_of_a_tube_soften_with_their_angles_by_their_laws(model):
    system = two_bodies(model=model, **SPRINGS,
                        torsion_law=dict(softening="arctangent", limit=1.0),
                        bending_law=dict(softening="exponential", limit=2.0))
    _, twist = tip_at_rest(system, body_external_moment_b=np.array([0.5, 0, 0]))
    assert 1.0 * np.arctan(300.0 * twist[0] / 1.0) == pytest.approx(0.5, rel=1e-5)
    for axis in (1, 2):
        moment = np.zeros(3)
        moment[axis] = 0.75
        _, turn = tip_at_rest(system, body_external_moment_b=moment)
        assert 2.0 * (1 - np.exp(-800.0 * turn[axis] / 2.0)) == pytest.approx(0.75, rel=1e-5)
        assert turn[axis] > 1.2 * 0.75 / 800.0
    with pytest.raises(LibraryError, match="breukels, none of"):
        two_bodies(model=model, **SPRINGS, bending_law="breukels")


@pytest.mark.parametrize("n_parts", [2, 5])
def test_a_split_tube_of_springs_is_a_row_of_stiffer_ones(n_parts):
    whole, split = (two_bodies(model="elastic", **SPRINGS) for _ in range(2))
    split.split_tubes(n_parts)
    assert len(split.tubes) == n_parts
    pull = dict(body_external_force=np.array([3.0, 0, 0]))
    np.testing.assert_allclose(tip_at_rest(split, **pull)[0], tip_at_rest(whole, **pull)[0],
                               rtol=1e-9)
    # each joint, at the far end of its part, turns by the moment about it
    arms = LENGTH * np.arange(n_parts) / n_parts
    for axis in range(3):
        moment = dict(body_external_moment_b=np.eye(3)[axis])
        (pos, turn), (_, alone) = tip_at_rest(split, **moment), tip_at_rest(whole, **moment)
        np.testing.assert_allclose(turn, alone, rtol=1e-5, atol=1e-9)
        sag = np.cross(np.eye(3)[axis], [1.0, 0, 0]) * arms.sum()
        np.testing.assert_allclose(pos - [LENGTH, 0, 0],
                                   sag / (n_parts * SPRINGS["stiffness_bending"]), atol=1e-6)
    # under a force on the tip the shear springs add up as well
    pos, _ = tip_at_rest(split, body_external_force=np.array([0, 0, 1.0]))
    bent = np.sum(arms**2) / (n_parts * SPRINGS["stiffness_bending"])
    assert pos[2] == pytest.approx(bent + 1.0 / SPRINGS["stiffness_shear"], rel=1e-4)
    read_back = System(split.document("row"), yaml.safe_dump(SETTINGS))
    np.testing.assert_allclose(
        tip_at_rest(read_back, body_external_force=np.array([0, 0, 1.0]))[0], pos, rtol=1e-9)


def test_many_springs_in_a_row_bend_as_a_beam_of_their_rigidity():
    split = two_bodies(model="elastic", **SPRINGS)
    split.split_tubes(40)
    pos, _ = tip_at_rest(split, body_external_force=np.array([0, 0, 1.0]))
    beam = LENGTH**3 / (3 * SPRINGS["stiffness_bending"] * LENGTH)
    assert pos[2] == pytest.approx(beam + 1.0 / SPRINGS["stiffness_shear"], rel=0.05)


def test_the_fabric_of_a_tube_weighs_its_surface_times_its_areal_density():
    assert tube_mass(0.1, 2.0, 0.05) == pytest.approx(0.05 * 2 * np.pi * 0.1 * 2.0)
    with pytest.raises(LibraryError, match="not negative"):
        tube_mass(-0.1, 2.0, 0.05)


def test_the_rigidities_of_an_inflated_tube_are_those_of_breukels_fits_or_of_its_fabric():
    stiffness, shear, _, _ = bending_stiffness()
    _, _, c1, c2 = fits()
    found = tube_rigidities(RADIUS, PRESSURE, breukels())
    assert found == pytest.approx((4 * stiffness / RADIUS**2, shear, c1 * c2, stiffness))
    assert found.EI == found[3] and found.GJ == found[2]
    membrane, around = 5e4, 2 * np.pi * RADIUS
    assert tube_rigidities(RADIUS, PRESSURE, breukels(), membrane_stiffness=membrane) \
        == pytest.approx((membrane * around, membrane / 2.6 * around, c1 * c2,
                          membrane * np.pi * RADIUS**3))
    assert tube_rigidities(RADIUS, PRESSURE, list(breukels().values())) == found


def test_the_torsion_law_of_a_tube_is_the_arctangent_of_breukels():
    _, _, c1, c2 = fits()
    law, twists = tube_torsion_law(RADIUS, PRESSURE, breukels()), np.array([0.01, 0.5, 3.0])
    assert (law.softening, law.rigidity, law.limit) == ("arctangent", pytest.approx(c1 * c2),
                                                        pytest.approx(c1))
    np.testing.assert_allclose(law.moment(twists), c1 * np.arctan(c2 * twists), rtol=1e-9)
    np.testing.assert_allclose(law(twists), c1 * np.arctan(c2 * twists) / twists, rtol=1e-9)
    assert law(0.0) == law.rigidity and law.moment(-0.5) == pytest.approx(-law.moment(0.5))
    linear = tube_torsion_law(RADIUS, PRESSURE, breukels(), law="linear")
    assert linear.softening == "none" and linear.moment(2.0) == pytest.approx(2 * c1 * c2)


def test_the_bending_laws_of_a_tube_are_those_of_breukels_cantilever():
    """The saturating one is its curve, the other a power law from half its collapse moment
    with the least-squares exponent of that curve between the two."""
    stiffness, shear, limit, slope = bending_stiffness()
    curvatures = np.array([0.01, 0.2, 2.0])
    saturating = tube_bending_law(RADIUS, PRESSURE, breukels(), law="saturating")
    assert (saturating.softening, saturating.rigidity) == ("exponential",
                                                           pytest.approx(stiffness))
    np.testing.assert_allclose(saturating.moment(curvatures),
                               limit * (1 - np.exp(-stiffness * curvatures / limit)), rtol=1e-9)
    collapse = breukels_collapse_deflection(RADIUS, PRESSURE, breukels())
    deflections = np.linspace(0, collapse, 120)
    moments = limit * (1 - np.exp(-slope / limit * deflections))
    along = 3 * (deflections - moments / (8 / 9 * shear))
    most = moments[-1]
    knee = most / 2 / stiffness
    beyond = (moments > most / 2) & (moments < 0.999 * most)
    x, y = np.log(knee / along[beyond]), np.log((most - moments[beyond]) / (most / 2))
    exponent = x @ y / (x @ x)
    law = tube_bending_law(RADIUS, PRESSURE, breukels())
    assert law.as_map() == pytest.approx(dict(softening="power", limit=most, knee=most / 2,
                                              exponent=exponent, knee_slope=exponent))
    np.testing.assert_allclose(law.moment([0.5 * knee, 3 * knee]),
                               [most / 4, most * (1 - 0.5 * 3.0**-exponent)], rtol=1e-9)


def test_the_tip_force_of_breukels_cantilever_is_his_fit_up_to_its_collapse():
    limit, slope, _, _ = fits()
    c = {int(name[1:]): value for name, value in breukels().items() if name[1:].isdigit()}
    deflections = np.array([[0.0, 0.01], [0.05, 0.2]])
    np.testing.assert_allclose(breukels_tip_force(deflections, RADIUS, PRESSURE, breukels()),
                               limit * (1 - np.exp(-slope / limit * deflections)), rtol=1e-12)
    assert breukels_tip_force(0.05, RADIUS, PRESSURE, breukels()) == pytest.approx(
        limit * (1 - np.exp(-slope / limit * 0.05)))
    assert breukels_collapse_deflection(RADIUS, PRESSURE, breukels()) == pytest.approx(
        (c[9] * RADIUS**4 + c[10]) * PRESSURE / 1e5 + c[11] * RADIUS**2 + c[12])


def test_the_wrinkling_law_of_a_tube_is_the_section_of_comer_and_levy():
    membrane, slack = 5e4, np.linspace(1e-3, 2.5, 500)
    pressure_moment = np.pi * PRESSURE * RADIUS**3
    taut = np.sin(slack) + (np.pi - slack) * np.cos(slack)
    moments = pressure_moment / 4 * (2 * np.pi - 2 * slack + np.sin(2 * slack)) / taut
    curvatures = np.pi * PRESSURE / (2 * membrane * taut)
    law = tube_bending_law(RADIUS, PRESSURE, law="comer_levy", membrane_stiffness=membrane)
    assert (law.rigidity, law.knee, law.limit) == pytest.approx(
        (membrane * np.pi * RADIUS**3, pressure_moment / 2, pressure_moment))
    wrinkled = moments > 0.52 * pressure_moment
    np.testing.assert_allclose(law.moment(curvatures[wrinkled]), moments[wrinkled], rtol=0.03)
    assert law.moment(0.5 * law.knee / law.rigidity) == pytest.approx(law.knee / 2)
    of_fits = tube_bending_law(RADIUS, PRESSURE, breukels(), law="comer_levy")
    assert of_fits.rigidity == pytest.approx(bending_stiffness()[0])
    assert (of_fits.knee, of_fits.limit) == (law.knee, law.limit)


@pytest.mark.parametrize("name", ["breukels", "saturating", "comer_levy"])
def test_a_tube_bends_by_the_law_that_the_function_of_its_name_gives(name):
    """The law as a function is the one a document names, and its map is that law in one."""
    law = tube_bending_law(RADIUS, PRESSURE, breukels(), law=name)
    for moment in (0.3 * law.limit, 0.7 * law.limit):
        named = curvature_under(inflated(bending_law=name), 1, moment)
        assert law.moment(named) == pytest.approx(moment, rel=1e-6)
        assert curvature_under(inflated(bending_law=law.as_map()), 1, moment) \
            == pytest.approx(named, rel=1e-9)


@pytest.mark.parametrize("law_of, message", [
    (lambda: tube_bending_law(RADIUS, PRESSURE, breukels(), law="cubic"), "no law cubic"),
    (lambda: tube_torsion_law(RADIUS, PRESSURE, breukels(), law="saturating"), "no law"),
    (lambda: tube_bending_law(RADIUS, PRESSURE), "C1 to C19"),
    (lambda: tube_bending_law(0.01, PRESSURE, breukels()), "outside the range"),
    (lambda: breukels_tip_force(0.1, RADIUS, -1.0, breukels()), "positive")])
def test_a_law_that_a_tube_cannot_have_is_refused(law_of, message):
    with pytest.raises((LibraryError, ValueError), match=message):
        law_of()
