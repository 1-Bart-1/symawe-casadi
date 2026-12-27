import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import RIBS, ribbed_mesh, ribbed_wing
from symawe_casadi import LibraryError, Model, VortexSettings
from test_flaps import CIRCULATION, FLAPS, with_flaps_at

TURNED = Rotation.from_euler("xyz", [0.3, -0.2, 0.8])
FRACTIONS = (0.0, 0.3, 0.6)
ALPHA = np.radians([-40.0, -10.0, 0.0, 8.0, 20.0, 40.0])
DELTA = np.array([-0.3, 0.0, 0.2])
CHORDS = [dict(name=f"rib{k}", wing="wing", type="STATIC",
               points=[f"rib{k}_{j}" for j in (0, 1, 2, "te")]) for k in range(len(RIBS))]
HINGES = [{**flap, "flap_points": [flap["flap_points"][0], f"rib{k}_2", f"rib{k}_te"]}
          for k, flap in enumerate(FLAPS)]


def thick_contour(n=24):
    """A cambered section from its trailing edge over the top to the nose and back, a row per
    deflection of a flap at 0.6 chords."""
    around = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.5 * (1 + np.cos(around))
    y = 0.09 * np.sin(around) * np.sqrt(x) + 0.06 * x * (1 - x)
    return x, y[:, None] - np.maximum(x - 0.6, 0)[:, None] * np.tan(DELTA)


def surface_of(x, y, deltas=DELTA):
    """A made-up pressure and friction, smooth in `alpha` and `delta`, on a contour, the same on
    every rib but for a factor."""
    alpha, delta = np.meshgrid(ALPHA, deltas, indexing="ij")
    place = x[:, None, None]
    upper = np.sign(y[:, len(deltas) // 2] - 0.06 * x * (1 - x))[:, None, None]
    cp = -upper * np.sin(alpha + 0.1) * 4 * np.sqrt((1.05 - place) / (place + 0.05)) + 2 * delta
    cf = 0.004 / np.sqrt(place + 0.02) + 0.01 * alpha**2
    of_ribs = [1.0, 1.2, 0.9]
    contour = dict(x=[np.repeat(x[:, None], len(deltas), 1).tolist()] * 3, y=[y.tolist()] * 3)
    return dict(alpha=ALPHA.tolist(), delta=list(deltas), **contour,
                cp=[(k * cp).tolist() for k in of_ribs], cf=[(k * cf).tolist() for k in of_ribs])


def flown_by_pressure(surface=None, vortex=None, mode="pressure", stations=(), delta=DELTA,
                      **more):
    mesh = {**ribbed_mesh(delta=delta), "surface": surface or surface_of(*thick_contour())}
    return Model(ribbed_wing(TURNED, mesh, fractions=FRACTIONS, heights=(0, 0, 0),
                             stations=[*CHORDS, *stations], conditions=dict(aero_mode=mode),
                             **more), vortex)


def expected_forces(out, mesh_surface, delta_column, mesh, chord=1.2):
    """Body-frame force on every point of the ribs, by the equations of SymbolicAWEModels.jl's
    pressure.jl node by node, at a deflection of the table; from the `out`puts of the model."""
    of_ribs = [np.array(mesh_surface[name])[..., delta_column] for name in ("cp", "cf")]
    x, y = (np.array(mesh_surface[name])[0, :, delta_column] for name in ("x", "y"))
    n = len(x)
    ahead, behind = np.roll(np.arange(n), -1), np.roll(np.arange(n), 1)

    def edges(y):
        return 0.5 * np.array([x[ahead] - x[behind], y[ahead] - y[behind]])

    rest = np.array(mesh_surface["y"])[0, :, 1]
    share = np.hypot(*edges(rest)) * np.sqrt((1 - x) / np.maximum(x, 1e-3))
    share /= share.sum()
    basis = np.sin(2 * np.arccos(1 - 2 * x))
    couple_shape = np.linalg.solve([[basis.sum(), n], [x @ basis, x.sum()]], [0, -1])
    couple_shape = couple_shape[0] * basis + couple_shape[1]
    rib_place = np.array(mesh["strut_left"]) + 1 - np.array(mesh["strut_weight"])
    places = np.append(FRACTIONS, 1.0)
    nearest = np.argmin(np.abs(places[:, None] - x), axis=0)
    wind = out["wing_inflow"][0]
    forces = np.zeros((len(RIBS), len(places), 3))
    for k, alpha in enumerate(out["alpha"].ravel()):
        le, te = out["le_b"][k:k + 2], out["te_b"][k:k + 2]
        chordwise = np.mean(te - le, axis=0)
        chordwise /= np.linalg.norm(chordwise)
        quarter = 0.75 * le + 0.25 * te
        width = np.linalg.norm(quarter[0] - quarter[1])
        spanwise = (quarter[0] - quarter[1]) / width
        normal = np.cross(chordwise, spanwise)
        q_area = 0.5 * out["panel_rho"][k, 0] * wind @ wind * width * chord
        centre = np.mean(rib_place[k:k + 2])
        near, far = int(centre), min(int(centre) + 1, len(RIBS) - 1)
        weights = np.zeros(3)
        for section in rib_place[k:k + 2]:
            weights += 0.5 * np.maximum(1 - np.abs(np.arange(3) - section), 0)
        cp, cf = (np.array([np.interp(alpha, ALPHA, row)
                            for row in np.tensordot(weights, table, 1)]) for table in of_ribs)
        (dx, dz) = edges(y)
        winding = np.sign(np.sum(x * y[ahead] - x[ahead] * y))
        in_plane = -cp * winding * np.array([dz, -dx]) + cf * np.where(dx >= 0, 1, -1) * [dx, dz]
        traction = q_area * (in_plane[0][:, None] * chordwise + in_plane[1][:, None] * normal)
        offset = chord * (x[:, None] * chordwise + y[:, None] * normal)
        force_le, force_te = out["panel_force_le"][k], out["panel_force_te"][k]
        residual = force_le + force_te - traction.sum(0)
        present = np.cross(offset, traction).sum(0) + np.cross(share @ offset, residual)
        target = np.cross(chord * chordwise, force_te)
        gain = chord * np.dot(np.cross(normal, chordwise), spanwise)
        couple = (target - present) @ spanwise / gain * normal
        nodes = traction + share[:, None] * residual + couple_shape[:, None] * couple
        for rib, part in ((near, 1 - centre + near), (far, centre - near)):
            np.add.at(forces[rib], nearest, part * nodes)
    return forces


FIELDS = ["alpha", "le_b", "te_b", "panel_rho", "wing_inflow", "panel_force_le",
          "panel_force_te", "point_force_b"]


@pytest.mark.parametrize("vortex", [None, CIRCULATION])
@pytest.mark.parametrize("delta_column", [1, 2])
def test_points_take_the_pressure_of_their_part_of_the_surface(vortex, delta_column):
    surface = surface_of(*thick_contour())
    model = flown_by_pressure(surface, vortex, stations=HINGES)
    x = with_flaps_at(model, 3 * [DELTA[delta_column]], hinge=2)
    out = model.evaluate(x, model.parameters(), *FIELDS)
    chord = np.linalg.norm(out["te_b"][0] - out["le_b"][0])
    expected = expected_forces(out, surface, delta_column, ribbed_mesh(), chord)
    names = model.names("point_force_b")
    for rib, forces in enumerate(expected):
        for j, force in zip((0, 1, 2, "te"), forces):
            found = out["point_force_b"][names.index(f"rib{rib}_{j}")]
            np.testing.assert_allclose(found, force, atol=1e-9 * np.abs(expected).max())


def test_the_pressure_adds_up_to_the_force_of_the_panels():
    out = []
    for mode in ("pressure", "continuous"):
        model = flown_by_pressure(mode=mode)
        out.append(model.evaluate(model.state(), model.parameters(g=0.0), "aero_force_b", "force"))
        on_ribs = [k for k, name in enumerate(model.names("force")) if name.startswith("rib")]
        np.testing.assert_allclose(out[-1]["force"][on_ribs].sum(0),
                                   TURNED.apply(out[-1]["aero_force_b"][0]), rtol=1e-9)
    np.testing.assert_allclose(*(one["aero_force_b"] for one in out), rtol=1e-12, atol=1e-10)


def test_a_flat_surface_whose_nodes_are_the_points_keeps_the_moment_of_the_panels():
    x = np.array([1.0, 0.6, 0.3, 0.0, 0.3, 0.6])
    side = np.array([0, 1, 1, 0, -1, -1])[:, None, None]
    alpha = np.meshgrid(ALPHA, DELTA, indexing="ij")[0]
    cp = -side * 2 * np.sin(alpha)
    flat = dict(alpha=ALPHA.tolist(), delta=DELTA.tolist(),
                x=[np.repeat(x[:, None], 3, 1).tolist()] * 3, y=[np.zeros((6, 3)).tolist()] * 3,
                cp=[cp.tolist()] * 3, cf=[(0 * cp + 0.01).tolist()] * 3)
    moments = [model.evaluate(model.state(), model.parameters(), "aero_moment_b")["aero_moment_b"]
               for model in (flown_by_pressure(flat, mode=mode)
                             for mode in ("pressure", "continuous"))]
    rounding = 1e-13 * np.abs(moments[1]).max()
    np.testing.assert_allclose(*moments, rtol=1e-10, atol=rounding)


def test_a_wing_flown_by_pressure_is_linearized_through_all_it_holds():
    model = flown_by_pressure(vortex=CIRCULATION, stations=HINGES)
    x, p = with_flaps_at(model, [0.1, -0.05, 0.12], hinge=2), model.parameters()
    dx = np.zeros_like(x)
    noise = np.random.default_rng(2)
    for part in ("x.pos", "x.vel"):
        model.part(dx, part)[1:] = noise.standard_normal((13, 3))
    dp = np.zeros_like(p)
    model.part(dp, "p.wind_ground")[:] = noise.standard_normal(3)
    by_state, by_parameters = model.linearize(x, p)
    for matrix, change in ((by_state, (dx, 0 * dp)), (by_parameters, (0 * dx, dp))):
        ahead, behind = (model.rate(x + step * change[0], p + step * change[1])
                         for step in (1e-6, -1e-6))
        expected = (ahead - behind) / 2e-6
        found = matrix @ change[matrix is by_parameters]
        assert np.abs(found - expected).max() < 1e-5 * np.abs(expected).max()


def test_a_calm_leaves_no_pattern():
    model = flown_by_pressure(vortex=VortexSettings(), wind=(0.1, 0, 0))
    out = model.evaluate(model.state(), model.parameters(), "p.held_traction", "p.induced_vel")
    assert not out["p.held_traction"].any() and not out["p.induced_vel"].any()


def test_a_wing_flown_by_pressure_needs_its_surface_near_its_points():
    with pytest.raises(LibraryError, match="the surface of its struts' sections"):
        ribbed_wing(TURNED, ribbed_mesh(), conditions=dict(aero_mode="pressure"))
    x, y = thick_contour()
    with pytest.raises(LibraryError, match="the mesh does not lie on the structure"):
        flown_by_pressure(surface_of(x, y + 3))
