import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import HIGH, ribbed_mesh, ribbed_wing, section_coefficients
from symawe_casadi import LibraryError, Model, VortexSettings

TURNED = Rotation.from_euler("xyz", [0.3, -0.2, 0.8])
DELTAS = np.array([-0.4, -0.1, 0.0, 0.3])
CIRCULATION = VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=20000)
FLAPS = [dict(name=f"flap{k}", wing="wing", type="KINEMATIC", points=[f"rib{k}_0"],
              flap_points=[f"rib{k}_{j}" for j in (0, 1, "te")]) for k in range(3)]


def hinged(vortex=None, mesh=None, **more):
    mesh = mesh or ribbed_mesh(delta=DELTAS)
    return Model(ribbed_wing(TURNED, mesh, stations=FLAPS, **more), vortex)


def with_flaps_at(model, angles, hinge=1):
    """The initial state with the trailing edge of each rib turned down about its point `hinge`."""
    x = model.state()
    span = TURNED.apply([0, 1, 0])
    for k, angle in enumerate(angles):
        pivot = model.row(x, "x.pos", f"rib{k}_{hinge}").copy()
        behind = model.row(x, "x.pos", f"rib{k}_te")
        behind[:] = pivot + Rotation.from_rotvec(angle * span).apply(behind - pivot)
    return x


def test_a_flap_of_points_deflects_by_the_angle_its_trailing_edge_turns_down():
    model = hinged(heights=(0.0, 0.05))
    angles = [0.2, -0.35, 0.1]
    out = model.evaluate(with_flaps_at(model, angles), model.parameters(), "flap_deflection")
    np.testing.assert_allclose(out["flap_deflection"].ravel(), angles, atol=1e-12)


def test_a_flap_of_bodies_deflects_by_the_angle_between_them():
    at_rest, turned = 0.15, 0.25
    main, axis = Rotation.from_euler("xyz", [0.4, 0.1, -1.0]), np.array([0.6, 0.8, 0.0])
    bodies = [dict(name=name, pos_ENU=(HIGH + [0, 0, 5]).tolist(), extra_mass=1.0,
                   Q_KA2ENU=np.roll(turn.as_quat(), 1).tolist(),
                   extra_inertia_KA=np.eye(3).tolist())
              for name, turn in (("main", main),
                                 ("flap", main * Rotation.from_rotvec(at_rest * axis)))]
    model = Model(ribbed_wing(TURNED, ribbed_mesh(delta=DELTAS), bodies=bodies, stations=[
        dict(name="flap", wing="wing", type="KINEMATIC", points=["rib0_0"],
             flap_bodies=["main", "flap"], flap_axis=axis.tolist(),
             flap_chord_refs=[[0.8, -0.6, 0.1], [0.8, -0.6, 0.1]])]))
    x, p = model.state(), model.parameters()
    out = model.evaluate(x, p, "flap_deflection")
    np.testing.assert_allclose(out["flap_deflection"], 0, atol=1e-12)
    further = main * Rotation.from_rotvec((at_rest + turned) * axis)
    model.row(x, "x.body_quat", "flap")[:] = np.roll(further.as_quat(), 1)
    out = model.evaluate(x, p, "flap_deflection", "panel_deflection")
    np.testing.assert_allclose(out["flap_deflection"], turned)
    np.testing.assert_allclose(out["panel_deflection"], turned)


def test_every_panel_takes_the_deflection_of_the_nearest_flap():
    model = hinged(mesh=ribbed_mesh(4, delta=DELTAS))
    angles = [0.2, -0.35, 0.1]
    out = model.evaluate(with_flaps_at(model, angles), model.parameters(), "panel_deflection")
    np.testing.assert_allclose(out["panel_deflection"].ravel(),
                               np.take(angles, [0, 1, 1, 2]), atol=1e-12)


@pytest.mark.parametrize("vortex", [None, CIRCULATION])
@pytest.mark.parametrize("delta", [0.12, -0.55])
def test_a_deflected_wing_flies_by_the_polars_at_that_deflection(vortex, delta):
    """Linear between the deflections of the table, and beyond them."""
    cell = 2 if delta > 0 else 0
    ends = DELTAS[cell:cell + 2]
    share = (delta - ends[0]) / (ends[1] - ends[0])

    def at_delta(alpha):
        tables = [np.array(np.broadcast_arrays(*section_coefficients(alpha, end)))
                  for end in ends]
        return (1 - share) * tables[0] + share * tables[1]

    model, plain = hinged(vortex), hinged(vortex, ribbed_mesh(coefficients=at_delta))
    x = with_flaps_at(model, 3 * [delta])
    fields = ["strut_force_le", "strut_force_te", "p.induced_vel"]
    found, expected = (one.evaluate(x, one.parameters(), *fields) for one in (model, plain))
    assert np.abs(expected["strut_force_le"]).max() > 10
    for field in fields:
        np.testing.assert_allclose(found[field], expected[field], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("vortex", [None, CIRCULATION])
def test_a_wing_whose_polars_do_not_change_with_deflection_flies_as_without(vortex):
    plain = ribbed_mesh()
    same = {**plain, "delta": [-0.1, 0.1],
            **{name: np.repeat(np.array(plain[name])[..., None], 2, axis=2).tolist()
               for name in ("cl", "cd", "cm")}}
    models = [hinged(vortex, mesh) for mesh in (plain, same)]
    x = with_flaps_at(models[0], [0.2, -0.3, 0.1])
    rates = [model.rate(x, model.parameters()) for model in models]
    np.testing.assert_allclose(*rates, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("aero_mode", ["continuous", "direct"])
def test_a_flapped_wing_is_linearized_through_deflection_and_circulation(aero_mode):
    model = hinged(CIRCULATION, conditions=dict(aero_mode=aero_mode))
    x, p = with_flaps_at(model, [0.1, -0.05, 0.12]), model.parameters()
    dx = np.zeros_like(x)
    model.part(dx, "x.pos")[1:] = np.random.default_rng(2).standard_normal((10, 3))
    found = model.linearize(x, p)[0] @ dx
    expected = (model.rate(x + 1e-6 * dx, p) - model.rate(x - 1e-6 * dx, p)) / 2e-6
    assert np.abs(found - expected).max() < 1e-5 * np.abs(expected).max()


def test_a_flapped_wing_past_stall_is_smoothed_along_its_span_and_linearized_through_that():
    stall = np.radians(12.0)

    def stalling(alpha, delta):
        lift, drag, moment = section_coefficients(alpha, delta)
        return lift - 13.75 * np.sin(alpha) * np.maximum(np.abs(alpha) - stall, 0), drag, moment

    steep = (12.0 * np.cos(np.radians(28.0)), 1.0, 12.0 * np.sin(np.radians(28.0)))
    settings = dict(relaxation=0.1, rtol=1e-12, max_iterations=20000, loop=2)
    rough, smooth = (hinged(VortexSettings(viscosity=factor, **settings), wind=steep,
                            mesh=ribbed_mesh(delta=DELTAS, coefficients=stalling))
                     for factor in (0.0, 0.035))
    x, p = with_flaps_at(smooth, [0.1, -0.05, 0.12]), smooth.parameters()
    wakes = [model.evaluate(x, p, "alpha", "p.induced_vel") for model in (rough, smooth)]
    # which sections of the rough wing stall turns on the last bits: its solution is one of many
    assert (wakes[0]["alpha"] > stall).any() and (wakes[1]["alpha"] > stall).sum() >= 3
    induced = [wake["p.induced_vel"] for wake in wakes]
    assert np.abs(induced[1] - induced[0]).max() > 1e-3 * np.abs(induced[0]).max()
    # the viscosity evens the circulation out along the span, and with it what it induces
    assert np.ptp(induced[1][:, 2]) < np.ptp(induced[0][:, 2])
    dx = np.zeros_like(x)
    smooth.part(dx, "x.pos")[1:] = np.random.default_rng(2).standard_normal((10, 3))
    found = smooth.linearize(x, p)[0] @ dx
    expected = (smooth.rate(x + 1e-6 * dx, p) - smooth.rate(x - 1e-6 * dx, p)) / 2e-6
    assert np.abs(found - expected).max() < 1e-5 * np.abs(expected).max()


def test_a_flap_needs_three_points_or_two_bodies():
    station = {**FLAPS[0], "flap_points": ["rib0_0", "rib0_te"]}
    with pytest.raises(LibraryError, match="flap_points must have 3 items"):
        ribbed_wing(TURNED, ribbed_mesh(), stations=[station])


def test_polars_over_deflection_need_all_of_them():
    mesh = {**ribbed_mesh(delta=DELTAS), "cd": ribbed_mesh(delta=DELTAS[1:])["cd"]}
    with pytest.raises(LibraryError, match="must have 4 numbers"):
        ribbed_wing(TURNED, mesh)
