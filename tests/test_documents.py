import copy
import gzip
import importlib
import json
import os
import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from awesio import schemas, validator

from conftest import SETTINGS, hanging_line, structure_of, system_of
from symawe_casadi import LibraryError, Model, System
from symawe_casadi.convert_settings import convert
from symawe_casadi.documents import definition, load, rows, with_metadata

REPOSITORY = Path(__file__).parents[1]
LINE = dict(density=724.0, youngs_modulus=1e9)
BREUKELS = {f"C{k}": 1.0 for k in range(1, 20)}
LEVEL = [1.0, 0.0, 0.0, 0.0]


def kite():
    """A structure with a row in every block that awesIO defines."""
    place = dict(ground=[0, 0, 0], low=[0, 0, 5], high=[0, 0, 10], le=[-1, 0, 11], te=[1, 0, 11],
                 left=[0, 1, 11], right=[0, -1, 11], rider=[2, 0, 12])
    line = dict(diameter=0.004, material="line", unit_damping=10.0)
    pairs = dict(first=("ground", "low"), second=("low", "high"), rope_1=("high", "le"),
                 rope_2=("high", "te"), left=("high", "left"), right=("high", "right"))
    return structure_of(
        materials=[dict(name="line", law="linear", parameters=LINE),
                   dict(name="fabric", law="membrane",
                        parameters=dict(areal_density=0.05, membrane_stiffness=1e4)),
                   dict(name="tube", law="breukels2011", parameters=BREUKELS)],
        points=[dict(name=name, pos_ENU=[float(x) for x in pos], fixed=name == "ground",
                     tube="spar" if name == "rider" else None, extra_mass=1.0)
                for name, pos in place.items()],
        segments=[dict(name=name, points=list(pair), rest_length=1.0, **line)
                  for name, pair in pairs.items()],
        spanwise_stations=[dict(name="rib", wing="wing", points=["le", "te"])],
        pulleys=[dict(name="block", segments=["rope_1", "rope_2"])],
        tethers=[dict(name="tether", segments=["first", "second"])],
        winches=[dict(name="winch", tethers=["tether"], winch_point="ground")],
        wings=[dict(name="wing", canopy_material="fabric", canopy_model="membrane", body=None, aero_mode="none",
                    dynamics_type="PARTICLE_DYNAMICS", origin_idx="high",
                    z_ref_points=["high", [["le", 0.5], ["te", 0.5]]],
                    y_ref_points=["right", "left"])],
        canopy_faces=[dict(name="face", wing="wing", points=["le", "te", "left"])],
        bodies=[dict(name=name, pos_ENU=[x, 0.0, 12.0], Q_KA2ENU=LEVEL, extra_mass=1.0,
                     extra_inertia_KA=np.eye(3).tolist()) for name, x in (("a", 1.0), ("b", 3.0))],
        tubes=[dict(name="spar", bodies=["a", "b"], diameter=0.1, pressure=3e4, material="tube",
                    EA=1e6, GA=1e6, GJ=1e3, EIy=1e3, EIz=1e3)])


def read(document):
    return System(json.dumps(document), json.dumps(SETTINGS))


def cell(block, header, value, row=0):
    """A change of a document: `value` in a `row` of a `block` under a `header`."""
    def change(document):
        table = document[block]
        table["data"][row][table["headers"].index(header)] = value
    return change


def column(block, header, unit, value):
    """A change of a document: a further column."""
    def change(document):
        document[block]["headers"].append(header)
        document[block]["units"].append(unit)
        for row in document[block]["data"]:
            row.append(value)
    return change


def within(*path, value):
    """A change of a document: the `value` at a `path` of keys and indices."""
    def change(document):
        for key in path[:-1]:
            document = document[key]
        document[path[-1]] = value
    return change


def without(*path):
    """A change of a document: nothing at a `path` of keys and indices."""
    def change(document):
        for key in path[:-1]:
            document = document[key]
        del document[path[-1]]
    return change


VALID = {
    "as it is": lambda document: None,
    "no optional block": lambda document: [document.pop(block) for block in list(document)
                                           if block not in ("metadata", "points", "segments")]
    + [cell("points", "tube", None, 7)(document), document["segments"].update(data=[])]
    + [document.update(with_metadata(document))],
    "a body that is held": column("bodies", "fixed", "-", True),
    "a tether that says how it is placed": column("tethers", "init_tether_force", "N", 0.0),
    "an integer for a number": cell("segments", "rest_length", 1),
    "another block": lambda document: document.update(tool={"note": [1, 2]}),
}

BROKEN = {
    "headers in another order": (lambda document: document["points"]["headers"].reverse(),
                                 "points headers item 1 must be name"),
    "another header": (within("points", "headers", 3, value="pos_CAD"), "must be pos_ENU"),
    "no required column": (lambda document: [
        part.pop(1) for part in (document["pulleys"]["headers"], document["pulleys"]["units"],
                                 *document["pulleys"]["data"])], "pulleys headers lack segments"),
    "another unit": (within("points", "units", 3, value="mm"), "must be m, not mm"),
    "another unit of an optional column": (within("tubes", "units", 3, value="bar"),
                                           "tubes pressure must be in Pa, not bar"),
    "no unit": (lambda document: document["segments"]["units"].pop(), "units for"),
    "an empty unit": (within("segments", "units", 5, value=""), "must not be empty"),
    "no units": (without("segments", "units"), "segments has no units"),
    "a header twice": (column("segments", "name", "-", "one"), "has name twice"),
    "a header that is a number": (column("segments", 42, "-", None), "type string"),
    "a short row": (lambda document: document["points"]["data"][3].pop(), "values for"),
    "a long row": (lambda document: document["points"]["data"][3].append(1.0), "values for"),
    "a flag that is a word": (cell("points", "fixed", "STATIC"), r"row 1 \(ground\) fixed"),
    "a fixed point on a body": (cell("points", "body", "a"), "ground"),
    "a name that is a number": (cell("points", "tube", 0, 3), r"\(le\) tube"),
    "an empty name": (cell("segments", "name", ""), "must not be empty"),
    "two coordinates": (cell("points", "pos_ENU", [0.0, 0.0]), "3 items or more"),
    "a coordinate that is a word": (cell("points", "pos_ENU", [0.0, 0.0, "up"]), "item 3"),
    "a negative mass": (cell("points", "extra_mass", -1.0, 3), "at least 0"),
    "a negative length": (cell("segments", "rest_length", -1.0), "at least 0"),
    "a segment of three points": (cell("segments", "points", ["le", "te", "low"]), "or fewer"),
    "a segment of one point twice": (cell("segments", "points", ["le", "le"]), "le twice"),
    "an empty law": (cell("materials", "law", ""), "must not be empty"),
    "a law without a number of its own": (without("materials", "data", 0, 2, "density"),
                                          "has no density"),
    "a law with another's number": (within("materials", "data", 2, 2, "C20", value=1.0), "C20"),
    "the numbers of another law": (cell("materials", "parameters", LINE, 1), "membrane_stiffness"),
    "a list of numbers for a law": (cell("materials", "parameters", [1.0, 2.0]), "type object"),
    "a station of a bare point": (cell("spanwise_stations", "points", "le"), "type array"),
    "a station of no wing": (cell("spanwise_stations", "wing", None), "type string"),
    "a face of two corners": (cell("canopy_faces", "points", ["le", "te"]), "3 items or more"),
    "a face of five corners": (cell("canopy_faces", "points", ["le", "te", "left", "right", "low"]),
                               "4 items or fewer"),
    "a frame of three numbers": (cell("wings", "Q_KA2ENU", [1.0, 0.0, 0.0]), "4 items or more"),
    "principal moments": (cell("bodies", "extra_inertia_KA", [1.0, 1.0, 1.0]), "type array"),
    "a tube of one body": (cell("tubes", "bodies", ["a"]), "2 items or more"),
    "a negative pressure": (cell("tubes", "pressure", -1.0), "at least 0"),
    "a negative tension": (column("tethers", "init_tether_force", "N", -1.0), "at least 0"),
    "a word beside a table": (within("segments", "comment", value="bridle"), "comment"),
    "no segments": (without("segments"), "has no segments"),
    "no metadata": (without("metadata", "note"), "metadata has no note"),
    "a word in the metadata": (within("metadata", "tool", value="mine"), "metadata tool"),
    "a hash that is none": (within("metadata", "connectivity_sha", value="abc"), "abc"),
    "a version of two numbers": (within("metadata", "awesIO_version", value="0.1"), "0.1"),
}

STRICTER = {
    "a name twice": (cell("points", "name", "le", 4), r"points row 5 \(le\) has a name"),
    "a point that is not there": (cell("segments", "points", ["ground", "nowhere"]),
                                  r"segments row 1 \(first\) points names nowhere"),
    "a tube that is not there": (cell("points", "tube", "strut", 7), "names strut"),
    "a rider that is on a body": (cell("points", "body", "a", 7), "rides a tube"),
    "another number of points": (within("metadata", "n_points", value=9), "not the number"),
    "the hash of another structure": (within("metadata", "connectivity_sha", value="0" * 64),
                                      "of another structure"),
    "another major version": (within("metadata", "awesIO_version", value="1.0.0"),
                              "another major version"),
    "a column that is not known": (column("segments", "colour", "-", "red"),
                                   "segments has the column colour"),
    "a column of another block": (column("points", "drum_radius", "m", 0.1),
                                  "points has the column drum_radius, which belongs to winches"),
    "another unit of a further column": (column("points", "area", "mm^2", 1.0),
                                         r"points area must be in m\^2"),
    "a further column of another type": (column("pulleys", "efficiency", "-", 1.5),
                                         "efficiency is 1.5, which must be at most 1"),
    "a law of no known numbers": (cell("materials", "law", "force_over_strain"), "has no strain"),
}
"What this reader refuses and awesIO's validator, which knows no references, does not"


def changed(change):
    document = copy.deepcopy(kite())
    change(document)
    return document


def is_valid_to_awesio(document):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validator.validate(document)
    return not any("Validation failed" in str(one.message) for one in caught)


@pytest.mark.parametrize("case", VALID)
def test_a_document_that_awesio_accepts_is_read(case):
    document = changed(VALID[case])
    assert System(json.dumps(document), json.dumps(SETTINGS)).names("points")
    assert is_valid_to_awesio(document)


@pytest.mark.parametrize("case", BROKEN)
def test_a_document_that_awesio_refuses_is_refused_with_what_is_wrong(case):
    change, message = BROKEN[case]
    document = changed(change)
    with pytest.raises(LibraryError, match=message):
        read(document)
    assert not is_valid_to_awesio(document)


@pytest.mark.parametrize("case", STRICTER)
def test_a_document_that_contradicts_itself_or_the_library_is_refused(case):
    change, message = STRICTER[case]
    document = changed(change)
    with pytest.raises(LibraryError, match=message):
        read(document)
    assert is_valid_to_awesio(document)


def test_the_schema_is_awesios_own_of_the_version_it_is_said_to_be():
    ours = REPOSITORY / "schema" / "structure_schema.yml"
    assert ours.read_bytes() == (schemas.schemaPath / ours.name).read_bytes()


def test_a_quoted_number_is_a_word_and_a_number_without_a_point_is_one():
    text = json.dumps(kite())
    read(json.loads(text.replace("0.004", "4e-3")))
    for wrong in ('"0.004"', "yes"):
        with pytest.raises(LibraryError, match="diameter must be of the type number"):
            System(text.replace("0.004", wrong), json.dumps(SETTINGS))


def test_every_problem_of_a_document_is_told_at_once():
    document = changed(cell("points", "extra_mass", -1.0, 3))
    cell("tubes", "pressure", -2.0)(document)
    with pytest.raises(LibraryError, match=r"(?s)\(le\) extra_mass is -1.*pressure is -2"):
        read(document)


def test_what_others_put_in_a_document_is_kept():
    document = changed(column("segments", "colour", "-", "red"))
    document["viewer"] = {"camera": [1, 2.5], "name": "one"}
    document["metadata"]["note"] = "by hand"
    column("points", "wing_idx", "-", "wing")(document)
    system = System(json.dumps(document), json.dumps(SETTINGS), strict=False)
    system.split_lines(2)
    written = load(system.document("kite"))
    assert written["viewer"] == document["viewer"]
    assert written["metadata"]["note"] == "by hand"
    assert {row["colour"] for row in rows(written, "segments")} == {"red"}
    assert [row.get("wing_idx") for row in rows(written, "points")] == ["wing"] * 8 + [None] * 4
    for face, given in zip(rows(written, "canopy_faces"), rows(document, "canopy_faces")):
        assert {header: face[header] for header in given} == given
    assert is_valid_to_awesio(written)


def test_a_written_wing_says_what_its_canopy_is():
    for given, model, faces in (("membrane", "membrane", ["face"]), ("none", "none", []),
                                (None, "none", [])):
        system = read(changed(cell("wings", "canopy_model", given)))
        assert system.names("faces") == faces
        assert rows(load(system.document("kite")), "wings")[0]["canopy_model"] == model


def test_a_wing_is_written_where_it_was_placed():
    system = read(kite())
    system.place(dict(elevation=30.0, azimuth=20.0, heading=40.0, base_pos=[1.0, 2.0, 3.0]))
    written = load(system.document("kite"))
    place = {row["name"]: np.array(row["pos_ENU"]) for row in rows(written, "points")}
    wing = rows(written, "wings")[0]
    before = {row["name"]: np.array(row["pos_ENU"]) for row in rows(kite(), "points")}
    w, *v = wing["Q_KA2ENU"]
    for name in ("le", "left"):
        arm = before[name]
        turned = arm + 2 * np.cross(v, np.cross(v, arm) + w * arm)
        np.testing.assert_allclose(np.array(wing["pos_ENU"]) + turned, place[name], atol=1e-12)


def test_what_a_row_leaves_out_is_as_the_schema_says():
    defaults = definition("structure_columns")["columns"]
    explicit = kite()
    for block, header in (("segments", "compression_frac"), ("pulleys", "efficiency"),
                          ("pulleys", "friction_epsilon"), ("tubes", "shear_coeff")):
        rule = defaults[block][header]
        column(block, header, rule["unit"], rule["value"]["default"])(explicit)
    models = Model(read(kite())), Model(read(explicit))
    assert np.array_equal(models[0].parameters(), models[1].parameters())
    assert models[0].evaluate(models[0].state(), models[0].parameters(), "p.pulley_efficiency")[
        "p.pulley_efficiency"].item() == defaults["pulleys"]["efficiency"]["value"]["default"]


REELED = dict(tethers=[dict(name="line", segments=["0", "1"])],
              winches=[dict(name="winch", tethers=["line"], winch_point="0")])


def reeled(start=None, tether=None, **winch):
    """A line of two segments on a winch, a third below it, with `start` as initial
    settings."""
    blocks = dict(tethers=[REELED["tethers"][0] | (tether or {})],
                  winches=[REELED["winches"][0] | winch])
    points = [dict(name=str(k), fixed=k == 0, pos_ENU=[0.1 * k, 0, -k], extra_mass=1.0)
              for k in range(4)]
    segments = [dict(name=str(k), points=[str(k), str(k + 1)], rest_length=0.9, diameter=0.01,
                     material="line", depower_lengths=[0.5, 1.5] if k == 2 else None)
                for k in range(3)]
    return Model(system_of(settings=SETTINGS | {"initial": start or {}}, points=points,
                           materials=[dict(name="line", law="linear", parameters=LINE)],
                           segments=segments, **blocks))


def placed(model):
    """The points of a model, and the rest length of its tether."""
    x = model.state()
    pos = model.evaluate(x, model.parameters(), "pos")["pos"]
    return pos, model.part(x, "x.tether_len").item()


def test_a_tether_starts_at_the_length_and_tension_it_is_given():
    unit = np.array([0.1, 0, -1]) / np.hypot(0.1, 1)
    stiffness = LINE["youngs_modulus"] * np.pi / 4 * 0.01**2
    for tether, expected in (({}, 5.0), (dict(init_tether_force=500.0), 5 / (1 + 500 / stiffness)),
                             (dict(init_stretch_frac=0.98), 4.9)):
        pos, rest = placed(reeled(tether=dict(init_stretched_length=5.0, **tether)))
        np.testing.assert_allclose(pos[1:3], [2.5 * unit, 5 * unit], atol=1e-12)
        np.testing.assert_allclose(pos[3] - pos[2], [0.1, 0, -1], atol=1e-12)
        assert rest == pytest.approx(expected, rel=1e-12)
    assert placed(reeled())[1] == pytest.approx(1.8)


def test_the_settings_give_the_start():
    model = reeled(dict(l_tethers=[7.0], elevations=[-30.0], v_reel_outs=[0.4], depowers=[25.0]),
                   init_vel=0.1)
    pos, rest = placed(model)
    np.testing.assert_allclose(pos[2], 7 * np.array([np.cos(np.pi / 6), 0, -0.5]), atol=1e-12)
    assert np.linalg.norm(pos[3] - pos[2]) == pytest.approx(np.hypot(0.1, 1))
    assert rest == pytest.approx(7)
    assert model.part(model.state(), "x.winch_vel").item() == 0.4
    assert model.part(model.parameters(), "p.rest_length")[2].item() == pytest.approx(0.75)


@pytest.mark.parametrize("start, message", [
    (dict(l_tethers=[1.0, 2.0]), "one number per winch"),
    (dict(l_tethers=[0.0]), "above 0"),
    (dict(steerings=[10.0]), "steerings belongs to the controller"),
    (dict(depowers=[120.0]), "at most 100")])
def test_a_start_that_cannot_be_is_refused(start, message):
    with pytest.raises(LibraryError, match=message):
        reeled(start)


@pytest.mark.parametrize("change, message", [
    (dict(kite=dict(mass=11.0)), "kite mass belongs to the structure: the column extra_mass"),
    (dict(winch=dict(max_force=1.0)), "winch max_force belongs to the winch controller"),
    (dict(winch=dict(colour="red")), "winch colour is not known"),
    (dict(solver=dict(solver="FBDF")), "FBDF, none of BDF, Rodas5P, Euler"),
    (dict(viewer=dict(zoom=1)), "viewer is not known"),
    (dict(system=dict(abs_tol=1e-6)), "system abs_tol belongs to solver"),
    (dict(environment=dict(wind_vec=[0, 0, 0], v_wind=1.0)), "wind_vec gives speed"),
    (dict(environment=dict(rho_0=1.0)), "has no wind_vec"),
    (dict(solver=dict(abs_tol="1e-6")), "abs_tol must be of the type number"),
    (dict(system=dict(sample_freq=0)), "above 0")])
def test_settings_that_are_none_are_refused_with_where_they_belong(change, message):
    with pytest.raises(LibraryError, match=message):
        System(hanging_line(2).document("line"), json.dumps(SETTINGS | change))


def test_a_run_is_as_the_settings_say_until_it_is_changed():
    settings = SETTINGS | dict(system=dict(sample_freq=50, sim_time=0.2),
                               solver=dict(abs_tol=1e-4, rel_tol=1e-3, solver="Rodas5P",
                                           fixed_step=0.005))
    model = Model(System(hanging_line(3, stretch=1.05).document("line"), json.dumps(settings)))
    x, p = model.state(vel=[[1.0, 0, 0]] * 3), model.parameters()
    assert (model.run.abs_tol, model.run.rel_tol, model.run.solver) == (1e-4, 1e-3, "Rodas5P")
    assert model.run.fixed_step == 0.005
    states = model.simulate(x, p)
    assert len(states) == 10
    model.start(x, 1e-4, 1e-3)
    given = model.fly([p] * 10, 0.02)
    np.testing.assert_array_equal(states, given)
    model.run.sample_freq, model.run.abs_tol, model.run.rel_tol = 100, 1e-9, 1e-9
    copied = model.copy()
    assert (copied.run.sample_freq, copied.run.solver) == (100, "Rodas5P")
    assert len(copied.simulate(x, p)) == 20
    model.start(x)
    fine = model.fly([p] * 20)
    assert np.abs(fine[-1] - given[-1]).max() > 1e-9
    np.testing.assert_array_equal(fine[0], copied.simulate(x, p)[0])


def test_every_setting_changes_the_model():
    base = SETTINGS | dict(environment=SETTINGS["environment"] | dict(
        wind_vec=[9.0, 0, 0], profile_law=3, height_gnd=10.0))
    structure = system_of(
        points=[dict(name=str(k), fixed=k == 0, pos_ENU=[0, 0, 100.0 * k], extra_mass=1.0)
                for k in range(2)],
        materials=[dict(name="line", law="linear", parameters=LINE)],
        segments=[dict(name="0", points=["0", "1"], rest_length=100.0, diameter=0.01,
                       material="line")]).document("line")

    def rate(settings):
        model = Model(System(structure, json.dumps(settings)))
        return model.rate(model.state(), model.parameters())
    reference = rate(base)
    for key, value in dict(wind_vec=[8.0, 0, 0], profile_law=1, h_ref=10.0, alpha=0.2, z0=0.01,
                           rho_0=1.0, temp_ref=0.0, height_gnd=2000.0).items():
        other = rate(base | dict(environment=base["environment"] | {key: value}))
        assert np.abs(other - reference).max() > 1e-6, key
    assert np.abs(rate(base | dict(system=dict(g_earth=9.0))) - reference).max() > 1e-6


OLD_SETTINGS = """
system: {sim_time: 60.0, sample_freq: 20, zoom: 0.03}
initial: {l_tethers: [5.0, 0.0, 0.0], elevations: [70], depowers: [25.0], v_reel_outs: [1, 0, 0]}
solver: {abs_tol: 6e-4, rel_tol: 0.001, solver: DFBDF}
kite: {mass: 6.0, physical_model: KPS4}
tether: {cd_tether: 0.9, rel_damping: 0.01}
winch: {drum_radius: 0.2, gear_ratio: 6.2, inertia_total: 0.2, f_coulomb: 122.0, c_vf: 30.6}
environment: {v_wind: 8.0, upwind_dir: -90.0, use_wind_vec: false, wind_vec: [0, 0, 0]}
"""


def converted(settings, document, tape=("left", 0.2, 5.2)):
    """The settings and the structure that the library makes of those of KiteUtils.jl, as
    documents, and what it tells."""
    new_settings, new_structure, told = convert(settings, json.dumps(document), tape)
    return load(new_settings), load(new_structure), told


def test_settings_of_kiteutils_are_converted_without_a_loss_untold():
    document, old = kite(), load(OLD_SETTINGS)
    for block, header in (("segments", "drag_coeff"), ("winches", "drum_radius"),
                          ("points", "extra_mass")):
        for row in range(len(document[block]["data"])):
            cell(block, header, None, row)(document)
    settings, structure, told = converted(OLD_SETTINGS, document)
    # KiteUtils.jl flies in air of 0 degC unless the settings say otherwise
    assert settings["environment"].pop("temp_ref") == 0.0
    assert settings["environment"] == dict(wind_vec=[8.0, 0.0, 0.0])
    assert settings["solver"] == dict(abs_tol=6e-4, rel_tol=1e-3)
    assert settings["initial"] == dict(l_tethers=[5.0], elevations=[70.0], v_reel_outs=[1.0],
                                       depowers=[25.0])
    assert {row["drag_coeff"] for row in rows(structure, "segments")} == {0.9}
    assert rows(structure, "winches")[0]["drum_radius"] == 0.2
    assert rows(structure, "winches")[0]["gear_ratio"] == 1.0
    masses = {row["name"]: row["extra_mass"] for row in rows(structure, "points")}
    assert masses["le"] == masses["te"] == 3.0
    here = {(section, key) for section, values in settings.items() for key in values}
    assert {(s, k) for s, values in old.items() for k in values} == here | set(told)
    assert "dropped" in told["solver", "solver"]
    kept, _, told = converted(OLD_SETTINGS.replace("DFBDF", "Rodas5P"), document)
    assert kept["solver"]["solver"] == "Rodas5P" and ("solver", "solver") not in told
    System(json.dumps(structure), yaml.safe_dump(settings))
    # the bodies of the tube that a point of the wing rides are the wing's own mass
    cell("spanwise_stations", "points", ["le", "te", "rider"])(document)
    _, structure, told = converted(OLD_SETTINGS, document)
    assert "dropped" in told["kite", "mass"]
    assert {row["extra_mass"] for row in rows(structure, "points")} == {None}


def test_the_command_of_the_package_converts_files_as_the_function_does(tmp_path, monkeypatch,
                                                                        capsys):
    document = kite()
    cell("segments", "drag_coeff", None, 0)(document)
    (tmp_path / "old.yaml").write_text(OLD_SETTINGS)
    (tmp_path / "old.yml").write_text(json.dumps(document))
    paths = [str(tmp_path / name) for name in ("old.yaml", "old.yml", "new.yaml", "new.yml")]
    settings, structure, told = converted(OLD_SETTINGS, document, ("left", "0.2", "5.2"))
    entry = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())["project"]["scripts"]
    assert list(entry) == ["symawe-convert-settings"]
    module, function = entry["symawe-convert-settings"].split(":")
    monkeypatch.setattr(sys, "argv", ["symawe-convert-settings", *paths, "left", "0.2", "5.2"])
    getattr(importlib.import_module(module), function)()
    assert capsys.readouterr().out.splitlines() == [f"{section} {key}: {what}"
                                                    for (section, key), what in told.items()]
    assert load(Path(paths[2]).read_text()) == settings
    assert load(Path(paths[3]).read_text()) == structure
    System(Path(paths[3]).read_text(), Path(paths[2]).read_text())
    for name in ("new.yaml", "new.yml"):
        (tmp_path / name).rename(tmp_path / f"first_{name}")
    as_module = subprocess.run([sys.executable, "-m", module, *paths, "left", "0.2", "5.2"],
                               env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                               capture_output=True, text=True, check=True)
    assert len(as_module.stdout.splitlines()) == len(told)
    for name in ("new.yaml", "new.yml"):
        assert (tmp_path / name).read_text() == (tmp_path / f"first_{name}").read_text()
    without_yaml = "import sys; sys.modules['yaml'] = None; " \
        f"from {module} import {function}; {function}()"
    subprocess.run([sys.executable, "-c", without_yaml, *paths, "left", "0.2", "5.2"],
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, check=True,
                   capture_output=True)
    monkeypatch.setattr(sys, "argv", ["symawe-convert-settings", *paths[:3]])
    with pytest.raises(SystemExit, match="symawe-convert-settings <settings.yaml>"):
        getattr(importlib.import_module(module), function)()


CONVERTED = sorted((REPOSITORY / "tests" / "data" / "convert_settings").glob("*.json.gz"))


@pytest.mark.parametrize("path", CONVERTED, ids=[path.name.split(".")[0] for path in CONVERTED])
def test_settings_are_converted_as_the_python_converter_did(path):
    case = json.loads(gzip.decompress(path.read_bytes()))
    settings, structure, told = convert(case["settings"], case["structure"], case["tape"])
    assert (settings, structure) == (case["new_settings"], case["new_structure"])
    assert load(settings) == case["expected"]["settings"]
    assert load(structure) == case["expected"]["structure"]
    assert [[*key, what] for key, what in told.items()] == case["expected"]["told"]
    assert yaml.safe_load(settings) == case["expected"]["settings"]
    System(structure, settings)


def test_a_tape_that_the_structure_has_not_is_refused():
    with pytest.raises(LibraryError, match="no segment middle without depower_lengths"):
        convert(OLD_SETTINGS, json.dumps(kite()), ("middle", 0.2, 5.2))


@pytest.mark.parametrize("name", ["structure_schema", "structure_columns", "settings_schema"])
def test_the_library_gives_the_definitions_of_its_documents(name):
    assert definition(name) == load((REPOSITORY / "schema" / f"{name}.yml").read_text())
    with pytest.raises(LibraryError, match="no definition structure"):
        definition.__wrapped__("structure")


def test_a_cell_of_an_optional_column_may_be_empty_which_awesio_refuses():
    document = changed(column("tethers", "init_stretched_length", "m", None))
    assert Model(read(document)).n_states
    assert not is_valid_to_awesio(document)
