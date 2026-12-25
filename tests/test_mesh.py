"""The aerodynamic mesh and the mass of a wing from the files that describe them."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.polynomial import polyval
from scipy.spatial.transform import Rotation

from conftest import RIBS, ribbed_mesh, ribbed_wing, section_coefficients, system_of
from symawe_casadi import LibraryError, Model, read_project, read_system
from test_pressure import ALPHA, CHORDS, FRACTIONS, surface_of, thick_contour
from v3_run import logged_parameters, logged_state, read_flight, read_run, replay, run_file

V3 = Path(__file__).parent / "data" / "v3"
TURNED = Rotation.from_euler("xyz", [0.3, -0.2, 0.8])
ANGLES = np.arange(-30.0, 31.0, 2.0)  # [deg]
FLAPPED = np.array([-10.0, 0.0, 15.0])  # [deg]
STATIONS = [dict(name=f"rib{k}", wing="wing", points=[f"rib{k}_{j}" for j in (0, 1, "te")])
            for k in range(len(RIBS))]
CHORD = 1.2


def write_yaml(path, document):
    path.write_text(json.dumps(document))
    return path


def write_geometry(directory, airfoils, ys=RIBS, chord=CHORD, **more):
    """An aerodynamic geometry of rectangular sections at `ys`, with the (type, info) of an airfoil
    for each or one for all."""
    ids = range(1, len(airfoils) + 1)
    sections = [[k, 0, y, 0, chord, y, 0] for k, y in zip(np.resize(ids, len(ys)).tolist(), ys)]
    return write_yaml(directory / "aero_geometry.yaml", {
        "wing_sections": {"headers": ["airfoil_id", "LE_x", "LE_y", "LE_z", "TE_x", "TE_y",
                                      "TE_z"], "data": sections},
        "wing_airfoils": {**more, "headers": ["airfoil_id", "type", "info_dict"],
                          "data": [[k, *airfoil] for k, airfoil in zip(ids, airfoils)]}})


def write_settings(directory, **wing):
    return write_yaml(directory / "vsm_settings.yaml",
                      {"wings": [{"n_panels": 6, "spanwise_panel_distribution": "LINEAR",
                                  **wing}]})


def write_table(path, header, rows):
    path.write_text("\n".join([",".join(header), *(",".join(map(str, row)) for row in rows)]))
    return path.name


def flown(mesh=None, **more):
    return ribbed_wing(TURNED, mesh, **{"stations": STATIONS, **more})


def forces(system, *more, **state):
    """The wing's force and moment and those on all points, at rest in the wind."""
    model = Model(system)
    out = model.evaluate(model.state(**state), model.parameters(), "aero_force_b",
                         "aero_moment_b", "force", *more)
    return out if more else np.vstack(list(out.values()))


def assert_alike(found, given, share=1e-9):
    """`found` is `given` to a `share` of its largest number."""
    np.testing.assert_allclose(found, given, rtol=0, atol=share * np.abs(given).max())


def polar_file(kind, directory):
    """The info of an airfoil whose files of a `kind` hold `section_coefficients`."""
    alpha, delta = np.radians(ANGLES), np.radians(FLAPPED)
    if kind == "csv":
        cl, cd, cm = section_coefficients(alpha)
        rows = zip(cd, ANGLES, np.broadcast_to(cm, len(alpha)), cl)
        return dict(csv_file_path=write_table(directory / "polar.csv",
                                              ["Cd", "alpha", "Cm", "Cl"], rows))
    if kind == "arrow":
        (directory / "polar.arrow").write_bytes(
            (V3.parent / "section_polar.arrow").read_bytes())
        return dict(polar_file_path="polar.arrow")
    tables = section_coefficients(*np.meshgrid(alpha, delta, indexing="ij"))
    if kind == "csv over deflections":
        rows = [[angle, flap, *(table[i, j] for table in tables)]
                for j, flap in enumerate(FLAPPED) for i, angle in enumerate(ANGLES)]
        return dict(polar_file_path=write_table(directory / "polar.csv",
                                                ["alpha", "delta", "cl", "cd", "cm"], rows))
    return {f"{name}_file_path": write_table(
        directory / f"{name}.csv", ["", *(f"δ={flap}°" for flap in FLAPPED)],
        [[f"α={angle}°", *row] for angle, row in zip(ANGLES, table)])
        for name, table in zip(("cl", "cd", "cm"), tables)}


@pytest.mark.parametrize("kind", ["csv", "arrow", "csv over deflections", "matrices"])
def test_a_polar_file_gives_the_forces_of_the_mesh_that_holds_its_numbers(kind, tmp_path):
    geometry = write_geometry(tmp_path, [("polars", polar_file(kind, tmp_path))])
    system = flown()
    system.add_mesh(geometry, write_settings(tmp_path))
    over = {} if kind in ("csv", "arrow") else dict(delta=np.radians(FLAPPED))
    given = forces(flown(ribbed_mesh(alpha=np.radians(ANGLES), **over)))
    assert np.abs(given[0]).max() > 100
    np.testing.assert_allclose(forces(system), given, rtol=0, atol=1e-10 * np.abs(given).max())


def test_a_given_mesh_wins(tmp_path):
    geometry = write_geometry(tmp_path, [("inviscid", {})])
    system = flown(ribbed_mesh())
    system.add_mesh(geometry, write_settings(tmp_path))
    np.testing.assert_array_equal(forces(system), forces(flown(ribbed_mesh())))


def test_the_kinds_of_airfoil_have_the_coefficients_of_their_formulas(tmp_path):
    polynomials = dict(cl_coeffs=[0.2, 0.09], cd_coeffs=[0.02, 0, 3e-4], cm_coeffs=[-0.05, 1e-3])
    tube = [[0.129497416, 0.1936939, -0.0006343596, -0.0003351768],
            [0.04037327, 0.0, 0.00035732496],
            [0.067893516, 0.0, -0.006221264]]  # of VSM 2.3.0, over degrees
    def powers(coefficients):
        return lambda angle: [polyval(angle, column) for column in coefficients]

    kinds = {("inviscid", ()): lambda angle: (2 * np.pi * np.radians(angle), 0 * angle, 0 * angle),
             ("polynomials", tuple((name, tuple(column)) for name, column in polynomials.items())):
             powers(polynomials.values()),
             ("breukels_regression", (("t", 0.1), ("kappa", 0.08))): powers(tube)}
    angles = np.arange(-19.0, 19.1, 0.25)
    for (kind, info), formula in kinds.items():
        system = flown()
        system.add_mesh(write_geometry(tmp_path, [(kind, dict(info))]), write_settings(tmp_path))
        mesh = ribbed_mesh(alpha=np.radians(angles),
                           coefficients=lambda alpha: formula(np.degrees(alpha)))
        given = forces(flown(mesh))
        np.testing.assert_allclose(forces(system), given, rtol=0,
                                   atol=1e-10 * np.abs(given).max())


def naca(thickness=0.12, n=60):
    """Selig contour of a symmetric NACA airfoil with a closed trailing edge."""
    x = 0.5 * (1 + np.cos(np.linspace(0, np.pi, n)))
    y = 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3
                         - 0.1036 * x**4)
    return np.vstack([np.column_stack([x, y]), np.column_stack([x, -y])[-2::-1]])


def test_a_neuralfoil_airfoil_has_the_lift_of_its_contour(tmp_path):
    np.savetxt(tmp_path / "naca0012.dat", naca(), header="NACA 0012", comments="")
    geometry = write_geometry(tmp_path, [("neuralfoil", dict(dat_file_path="naca0012.dat"))],
                              alpha_range=[-20, 20, 1], reynolds=1e6)
    system = flown(wind=(20 * np.cos(np.radians(5)), 0, 20 * np.sin(np.radians(5))))
    system.add_mesh(geometry, write_settings(tmp_path))
    force = forces(system, "panel_rho")
    q_area = 0.5 * force["panel_rho"][0, 0] * 20**2 * 2 * CHORD
    lift = force["aero_force_b"][0] @ [-np.sin(np.radians(5)), 0, np.cos(np.radians(5))]
    assert lift / q_area == pytest.approx(0.55, abs=0.03)  # XFOIL at a Reynolds number of 1e6


def test_a_wing_flies_by_the_pressure_in_its_files(tmp_path):
    x, y = thick_contour()
    surface = surface_of(x, y)
    for k, mark in enumerate(("_dm17p25", "", "_d11p5")):
        np.savetxt(tmp_path / f"foil{mark}.dat", np.column_stack([x, y[:, k]]))
    delta = np.radians([-17.25, 0.0, 11.5])
    surface["delta"] = delta.tolist()
    cl, cd, cm = section_coefficients(*np.meshgrid(ALPHA, delta, indexing="ij"))
    names = ["alpha", "delta"]
    states = [(i, j) for j in range(3) for i in range(len(ALPHA))]
    angles = [[np.degrees(ALPHA[i]), np.degrees(delta[j])] for i, j in states]
    write_table(tmp_path / "polar.csv", [*names, "cl", "cd", "cm"],
                [[*at, cl[i, j], cd[i, j], cm[i, j]] for at, (i, j) in zip(angles, states)])
    airfoils = []
    for rib in range(len(RIBS)):
        info = dict(csv_file_path="polar.csv", dat_file="foil.dat")
        for name in ("cp", "cf"):
            table = np.array(surface[name][rib])
            info[f"{name}_file"] = write_table(
                tmp_path / f"{name}{rib}.csv", [*names, *(f"{name}_{k}" for k in range(len(x)))],
                [[*at, *table[:, i, j]] for at, (i, j) in zip(angles, states)])
        airfoils.append(("polars", info))
    wing = dict(fractions=FRACTIONS, heights=(0, 0, 0), stations=CHORDS)
    system = flown(aero_mode="pressure", **wing)
    system.add_mesh(write_geometry(tmp_path, airfoils), write_settings(tmp_path))
    mesh = {**ribbed_mesh(alpha=ALPHA, delta=delta), "surface": surface}
    given = forces(flown(mesh, aero_mode="pressure", **wing))
    np.testing.assert_allclose(forces(system), given, rtol=0, atol=1e-9 * np.abs(given).max())


# ---- the V3 kite ----

def followed(le, te, strut_le, strut_te):
    """The bay of struts that each section follows and its weight on the bay's first strut: where
    its quarter-chord point is nearest to the line through the struts', as VortexStepMethod.jl
    6.3.1 has them."""
    given, wanted = 0.75 * strut_le + 0.25 * strut_te, 0.75 * le + 0.25 * te
    bays = given[1:] - given[:-1]
    shares = np.clip(np.einsum("skj,kj->sk", wanted[:, None] - given[:-1], bays)
                     / np.einsum("kj,kj->k", bays, bays), 0, 1)
    gaps = wanted[:, None] - given[:-1] - shares[:, :, None] * bays
    left = np.linalg.norm(gaps, axis=2).argmin(axis=1)
    weight = 1 - shares[np.arange(len(left)), left]
    left[[0, -1]], weight[[0, -1]] = (0, len(bays) - 1), (1, 0)
    return left, weight


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    """The V3 kite on the recorded mesh, on that with its sections following the struts as
    `followed` has them, and on the mesh from its files; the run and its flight."""
    directory = tmp_path_factory.mktemp("v3")
    recorded, run = read_run(V3)
    model = Model(recorded)
    design = model.evaluate(model.state(), model.parameters(), "le_b", "te_b", "strut_le",
                            "strut_te")
    left, weight = followed(*design.values())
    mesh = dict(run["mesh"], strut_left=left.tolist(), strut_weight=weight.tolist())
    for edge in ("le", "te"):
        struts, share = design[f"strut_{edge}"], weight[:, None]
        mesh[f"{edge}_offset_b"] = (design[f"{edge}_b"] - share * struts[left]
                                    - (1 - share) * struts[left + 1]).tolist()
    refollowed = read_system(run_file(V3, "v3_structure.yml"), run_file(V3, "v3_settings.yml"),
                             write_yaml(directory / "refollowed.json", dict(run, mesh=mesh)))
    conditions = write_yaml(directory / "conditions.json",
                            {key: value for key, value in run.items() if key != "mesh"})
    from_files = read_project(V3 / "system.yaml", conditions)
    return dict(recorded=recorded, refollowed=refollowed, from_files=from_files), run, \
        read_flight(V3)


def test_the_mesh_of_the_v3_kite_from_its_files_is_that_of_symbolicawemodels(v3):
    systems, run, flight = v3
    models = {name: Model(system) for name, system in systems.items()}
    solved = dict(chord_weight=run["mesh"]["chord_weight"])
    quantities = ("le_b", "te_b", "alpha", "aero_force_b", "aero_moment_b")
    for step in (None, 0, 100):
        recorded, refollowed, read = (
            model.evaluate(*((model.state(), model.parameters(**solved)) if step is None else
                             (logged_state(model, flight, step),
                              logged_parameters(model, flight, step, wake=True))), *quantities)
            for model in models.values())
        for quantity in quantities:
            assert_alike(read[quantity], refollowed[quantity])
        # the recording's sections follow the struts as VortexStepMethod.jl had them before 6.3.1
        tolerance = 1e-12 if step is None else 0.02  # [m]
        for edge in ("le_b", "te_b"):
            np.testing.assert_allclose(read[edge], recorded[edge], rtol=0, atol=tolerance)
        assert_alike(read["aero_force_b"], recorded["aero_force_b"], 0.01)


def test_the_v3_kite_flies_the_same_on_the_mesh_from_its_files(v3):
    systems, run, flight = v3
    recorded, refollowed, read = (replay(Model(system), run, flight, 60, 100, wake=True)
                                  for system in systems.values())
    assert np.linalg.norm(refollowed["pos"] - read["pos"], axis=2).max() < 1e-5
    assert_alike(read["tension"], refollowed["tension"], 1e-5)
    assert np.linalg.norm(recorded["pos"] - read["pos"], axis=2).max() < 0.25
    assert_alike(read["tension"], recorded["tension"], 0.025)


# ---- rigid wings ----

NODES = [dict(name=f"rib{k}_{end}", at=[x, y, 0.0]) for k, y in enumerate(RIBS)
         for end, x in (("0", 0.0), ("te", CHORD))]
MASS = 5.0


def rigid(wing=(), body=(), nodes=NODES, masses=1.0, wind=(12.0, 1.0, 2.0), turned=TURNED,
          high=(3.0, 4.0, 100.0), **blocks):
    """A rigid wing with its points at `nodes` in the frame of its `body`, a station per rib."""
    high = np.array(high)
    stations = [dict(name=f"rib{k}", wing="wing", points=[f"rib{k}_0", f"rib{k}_te"],
                     type="STATIC") for k in range(len(RIBS))]
    return system_of(
        turned.apply(wind), **{**dict(
            points=[dict(name="ground", pos_ENU=[0, 0, 0], fixed=True, extra_mass=0.0),
                    dict(name="tied", pos_ENU=[0, 0, 1.0], fixed=False, extra_mass=1.0),
                    *(dict(name=node["name"], fixed=False, extra_mass=mass,
                           pos_ENU=(high + turned.apply(node["at"])).tolist())
                      for node, mass in zip(nodes, np.broadcast_to(masses, len(nodes))))],
            materials=[dict(name="line", law="linear",
                            parameters=dict(density=0.0, youngs_modulus=1e9))],
            segments=[dict(name="line", points=["ground", "tied"], rest_length=1.0,
                           diameter=0.001, material="line")],
            tethers=[dict(name="line", segments=["line"])],
            winches=[dict(name="winch", tethers=["line"], winch_point="ground", brake=True)],
            bodies=[dict(name="kite", pos_ENU=high.tolist(),
                         Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist(), extra_mass=MASS,
                         **dict(body))],
            wings=[{**dict(name="wing", body="kite", pos_ENU=high.tolist(),
                           Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist()), **dict(wing)}],
            spanwise_stations=stations), **blocks})


def masses_of(system):
    """The centre of mass and inertia of the wing's body, world axes."""
    model = Model(system)
    out = model.evaluate(model.state(), model.parameters(), "x.body_quat", "x.body_pos")
    axes = Rotation.from_quat(np.roll(out["x.body_quat"][0], -1))
    parameters = model.parameters()
    xx, yy, zz, xy, xz, yz = model.part(parameters, "p.body_inertia")[0]
    turned = axes.as_matrix()
    return (out["x.body_pos"][0] + axes.apply(model.part(parameters, "p.body_com_offset")[0]),
            turned @ [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]] @ turned.T)


def test_a_rigid_wing_has_the_loads_of_one_of_points_on_the_same_files(tmp_path):
    cl, cd, cm = section_coefficients(np.radians(ANGLES))
    name = write_table(tmp_path / "polar.csv", ["alpha", "cl", "cd", "cm"],
                       zip(ANGLES, cl, cd, np.broadcast_to(cm, len(ANGLES))))
    files = (write_geometry(tmp_path, [("polars", dict(csv_file_path=name))]),
             write_settings(tmp_path))
    of_points, of_body = flown(), rigid()
    for system in (of_points, of_body):
        system.add_mesh(*files)
    given, found = (forces(system, "alpha") for system in (of_points, of_body))
    for quantity in ("alpha", "aero_force_b", "aero_moment_b"):
        assert_alike(found[quantity], given[quantity])


def test_a_rigid_wing_of_one_station_has_its_panels_where_the_geometry_has_them(tmp_path):
    files = write_geometry(tmp_path, [("inviscid", {})]), write_settings(tmp_path)
    full, single = rigid(), rigid(spanwise_stations=[
        dict(name="rib1", wing="wing", points=["rib1_0", "rib1_te"], type="STATIC")])
    for system in (full, single):
        system.add_mesh(*files)
    given, found = (forces(system, "alpha") for system in (full, single))
    for quantity in ("alpha", "aero_force_b", "aero_moment_b"):
        assert_alike(found[quantity], given[quantity])


def test_the_aerodynamic_scale_and_offset_act_on_the_panels(tmp_path):
    files = write_geometry(tmp_path, [("inviscid", {})]), write_settings(tmp_path)
    plain, changed = rigid(), rigid(dict(aero_scale_chord=0.25, aero_z_offset=0.3))
    for system in (plain, changed):
        system.add_mesh(*files)
    given, found = (forces(system, "alpha") for system in (plain, changed))
    force, moment = 1.25 * given["aero_force_b"][0], 1.25 * given["aero_moment_b"][0]
    higher = 1e-4  # share of the loads that the wind 0.3 m further up changes
    assert_alike(found["aero_force_b"][0], force, higher)
    assert_alike(found["aero_moment_b"][0], moment + np.cross([0, 0, 0.3], force), higher)


def test_the_centre_and_inertia_in_the_wings_row_are_those_of_its_body():
    com, unit = [0.4, 0.1, -0.2], np.array([[2.0, 0.1, 0.3], [0.1, 1.0, -0.2], [0.3, -0.2, 2.5]])
    numbers = [2.0, 1.0, 2.5, 0.1, 0.3, -0.2]
    axes = TURNED.as_matrix()
    for given in (unit.tolist(), numbers):
        centre, inertia = masses_of(rigid(dict(com=com, unit_inertia=given)))
        np.testing.assert_allclose(centre, np.array([3.0, 4.0, 100.0]) + TURNED.apply(com))
        np.testing.assert_allclose(inertia, MASS * axes @ unit @ axes.T, atol=1e-12)


def test_a_rigid_wing_of_no_given_inertia_has_that_of_the_masses_of_its_points():
    masses = np.array([1.0, 2.0, 0.5, 3.0, 1.5, 1.0])
    centre, inertia = masses_of(rigid(masses=masses))
    np.testing.assert_allclose(centre, [3.0, 4.0, 100.0])
    arms = TURNED.apply([node["at"] for node in NODES])
    expected = sum(mass * (arm @ arm * np.eye(3) - np.outer(arm, arm))
                   for mass, arm in zip(masses, arms)) / masses.sum()
    np.testing.assert_allclose(inertia, MASS * expected, atol=1e-12)


def test_reference_points_give_a_rigid_wing_its_frame_and_leave_its_mass_where_it_is():
    given = dict(com=[0.4, 0.1, -0.2], unit_inertia=[2.0, 1.0, 2.5, 0.1, 0.3, -0.2])
    nodes = [*NODES, dict(name="mast", at=[0.5, 0.0, 2.0])]
    plain = rigid(given, nodes=nodes)
    framed = rigid({**given, "origin_idx": "rib1_te", "z_ref_points": ["rib1_0", "mast"],
                    "y_ref_points": ["rib2_0", "rib0_0"]}, nodes=nodes)
    model = Model(framed)
    x = model.state()
    rest = [other.evaluate(other.state(), other.parameters(), "pos")["pos"]
            for other in (Model(plain), model)]
    np.testing.assert_allclose(*rest, atol=1e-11)
    up = np.array([0.5, 0, 2.0]) / np.hypot(0.5, 2.0)
    axes = np.column_stack([np.cross([0, 1.0, 0], up), [0, 1.0, 0], up])
    np.testing.assert_allclose(model.part(x, "x.body_pos")[0],
                               np.array([3.0, 4.0, 100.0]) + TURNED.apply([CHORD, 0, 0]))
    found = Rotation.from_quat(np.roll(model.part(x, "x.body_quat")[0], -1)).as_matrix()
    np.testing.assert_allclose(found, TURNED.as_matrix() @ axes, atol=1e-12)
    for before, after in zip(masses_of(plain), masses_of(framed)):
        np.testing.assert_allclose(after, before, atol=1e-11)


def write_wing_obj(path, chord=CHORD, half_span=2.0, n=60):
    """A rectangular wing of NACA 0012 sections, open at its tips."""
    outline = naca(n=n)[:-1] * chord
    count = len(outline)
    vertices = [[x, y, z] for y in (-half_span, half_span) for x, z in outline]
    faces = [face for k in range(count) for after in [(k + 1) % count]
             for face in ([k, after, after + count], [k, after + count, k + count])]
    path.write_text("".join([*(f"v {x} {y} {z}\n" for x, y, z in vertices),
                             *("f {} {} {}\n".format(*(np.array(face) + 1)) for face in faces)]))
    return path


def test_an_obj_file_gives_a_rigid_wing_the_mass_of_its_surface(tmp_path):
    chord, half_span = 1e-6, 2.0  # a rod
    system = rigid(dict(aero_mode="none"))
    system.add_mesh(write_wing_obj(tmp_path / "rod.obj", chord, half_span))
    centre, inertia = masses_of(system)
    np.testing.assert_allclose(centre, [3.0, 4.0, 100.0], atol=1e-6)
    axes, rod = TURNED.as_matrix(), MASS * half_span**2 / 3
    np.testing.assert_allclose(inertia, axes @ np.diag([rod, 0, rod]) @ axes.T, atol=1e-9)


def test_an_obj_file_gives_the_panels_and_polars_of_its_slices(tmp_path):
    speed, alpha = 20.0, np.radians(5)
    wing = write_wing_obj(tmp_path / "wing.obj")
    system = rigid(wind=(speed * np.cos(alpha), 0, speed * np.sin(alpha)))
    system.add_mesh(wing, write_settings(tmp_path))
    out = forces(system, "panel_rho", "le_b", "te_b")
    np.testing.assert_allclose(out["le_b"][:, [0, 2]], 0, atol=1e-6)
    np.testing.assert_allclose(out["te_b"][:, 0], CHORD, atol=1e-6)
    np.testing.assert_allclose(np.diff(out["le_b"][:, 1]), -4.0 / 6, atol=0.08)
    span = out["le_b"][0, 1] - out["le_b"][-1, 1]
    q_area = 0.5 * out["panel_rho"][0, 0] * speed**2 * CHORD * span
    lift = out["aero_force_b"][0] @ [-np.sin(alpha), 0, np.cos(alpha)]
    assert lift / q_area == pytest.approx(0.55, abs=0.03)


# ---- what is refused, and defaults ----

def test_a_wing_is_rigid_unless_its_row_says_otherwise():
    names = Model(rigid()).fields
    assert "x.body_pos" in names
    with pytest.raises(LibraryError, match="body"):
        rigid(dict(body=None))


@pytest.mark.parametrize("wing, message", [
    (dict(dynamics_type="PARTICLE_DYNAMICS", origin_idx="rib1_0", z_ref_points=["rib1_0", "tied"],
          y_ref_points=["rib2_0", "rib0_0"], aero_z_offset=0.1), "aero_z_offset"),
    (dict(principal_frame_method="GUESS"), "principal_frame_method"),
    (dict(unit_inertia=[1.0, 2.0]), "unit_inertia")])
def test_what_a_wing_cannot_have_is_refused_by_name(wing, message):
    with pytest.raises(LibraryError, match=message):
        rigid(wing)


def test_a_body_and_a_station_name_what_is_there():
    with pytest.raises(LibraryError, match="other"):
        rigid(body=dict(wing="other"))
    with pytest.raises(LibraryError, match="other"):
        rigid(spanwise_stations=[dict(name="rib1", wing="wing", points=["rib1_0", "rib1_te"],
                                      type="STATIC", bodies=["other"])])


@pytest.mark.parametrize("airfoil, settings, message", [
    (("masure_regression", {}), {}, "masure_regression"),
    (("polars", dict(csv_file_path="missing.csv")), {}, "missing.csv"),
    (("inviscid", {}), dict(spanwise_panel_distribution="GUESS"), "GUESS"),
    (("inviscid", {}), dict(spanwise_direction=[1, 0, 0]), "spanwise_direction"),
    (("inviscid", {}), dict(remove_nan=False), "remove_nan")])
def test_files_that_cannot_be_flown_are_refused_by_name(airfoil, settings, message, tmp_path):
    with pytest.raises(LibraryError, match=message):
        flown().add_mesh(write_geometry(tmp_path, [airfoil]),
                         write_settings(tmp_path, **settings))


@pytest.mark.parametrize("law, message", [
    ({}, "spanwise_panel_distribution"), (dict(spanwise_panel_distribution="GUESS"), "GUESS")])
def test_a_mesh_in_the_conditions_must_name_how_its_sections_are_laid(law, message):
    mesh = {key: value for key, value in ribbed_mesh().items()
            if key != "spanwise_panel_distribution"}
    with pytest.raises(LibraryError, match=message):
        flown({**mesh, **law})


def test_a_geometry_of_other_sections_needs_the_settings_to_lay_its_airfoils(tmp_path):
    geometry = write_geometry(tmp_path, [("inviscid", {})], ys=[1.0, 0.5, 0.0, -0.5, -1.0])
    with pytest.raises(LibraryError, match="use_prior_polar"):
        flown().add_mesh(geometry, write_settings(tmp_path))
    system, alike = flown(), flown()
    system.add_mesh(geometry, write_settings(tmp_path, use_prior_polar=True))
    alike.add_mesh(write_geometry(tmp_path, [("inviscid", {})]), write_settings(tmp_path))
    np.testing.assert_allclose(forces(system), forces(alike), rtol=1e-12)
