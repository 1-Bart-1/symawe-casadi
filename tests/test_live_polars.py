import numpy as np
import pytest

from conftest import RIBS, ribbed_mesh, ribbed_wing
from symawe_casadi import LibraryError, Model
from test_flaps import CIRCULATION
from test_pressure import CHORDS, FRACTIONS, TURNED, surface_of

SAMPLED = np.radians(np.arange(-12.0, 13.0, 3.0))
CHORD = 1.2
BENT = (0.0, 0.03, 0.02, 0.0)
"How far [chords] the points of each rib are moved off its chord"


def symmetric_contour(n=120):
    """The NACA 0012 with a closed trailing edge."""
    around = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.5 * (1 + np.cos(around))
    half = 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3
                  - 0.1036 * x**4)
    return x, (np.sign(np.sin(around)) * half)[:, None]


def wing_of(mesh, mode="pressure", **more):
    mesh = {**mesh, "surface": surface_of(*symmetric_contour(), deltas=[0.0])}
    return ribbed_wing(TURNED, mesh, fractions=FRACTIONS, heights=(0, 0, 0), stations=CHORDS,
                       conditions=dict(aero_mode=mode), chord=CHORD, **more)


def live_model(**more):
    system = wing_of(ribbed_mesh(), **more)
    system.use_live_polars("large")
    return Model(system, CIRCULATION)


def bent_state(model, bent=BENT):
    x = model.state()
    for k in range(len(RIBS)):
        for j, height in zip((0, 1, 2, "te"), bent):
            model.part(x, "x.pos")[model.names("x.pos").index(f"rib{k}_{j}")] += \
                TURNED.apply([0, 0, height * CHORD])
    return x


def polars_of(model, x):
    """The angles of attack each panel's polar was sampled at, and its lift, drag and moment."""
    out = model.evaluate(x, model.parameters(), "p.live_alpha", "p.live_polars")
    return out["p.live_alpha"] + SAMPLED, out["p.live_polars"].reshape(-1, 3, len(SAMPLED))


def test_bending_the_ribs_turns_the_zero_lift_line_as_thin_airfoil_theory_has_it():
    model = live_model()
    flat, bent = (polars_of(model, bent_state(model, by)) for by in (np.zeros(4), BENT))
    places = np.array([*FRACTIONS, 1.0])
    slopes = np.diff(BENT) / np.diff(places)
    # every kink is a flap, and the chord turns with the first part
    around = np.arccos(1 - 2 * places[1:-1])
    turn = (np.pi - around + np.sin(around)) @ -np.diff(slopes) / np.pi - slopes[0]
    attached = np.radians(np.linspace(-5, 5, 41))
    for panel in range(len(flat[0])):
        lifts = [np.interp(attached, angles[panel], polars[panel, 0])
                 for angles, polars in (flat, bent)]
        slope = np.polyfit(attached, lifts[0], 1)[0]
        assert np.mean(lifts[1] - lifts[0]) / slope == pytest.approx(turn, rel=0.15)


def test_the_pressure_on_the_bent_sections_carries_their_lift():
    model = live_model()
    x = bent_state(model)
    alpha, polars = polars_of(model, x)
    out = model.evaluate(x, model.parameters(), "alpha", "p.live_traction", "aero_force_b",
                         "point_force_b")
    lift = [np.interp(*at) for at in zip(out["alpha"].ravel(), alpha, polars[:, 0])]
    # the panels share the points of the two ribs at their sides
    normal = out["p.live_traction"][:, 4].sum()
    assert normal == pytest.approx(np.sum(lift), rel=0.1)
    np.testing.assert_allclose(out["point_force_b"].sum(0), out["aero_force_b"][0], rtol=1e-9)


def test_live_polars_fly_as_tables_of_their_samples_do():
    model = live_model()
    x, p = bent_state(model), model.parameters()
    angles, polars = polars_of(model, x)
    grid = np.unique(angles)
    tables = {name: [np.interp(grid, *of_panel).tolist()
                     for of_panel in zip(angles, polars[:, k])]
              for k, name in enumerate(("cl", "cd", "cm"))}
    tabulated = Model(wing_of({**ribbed_mesh(), "alpha": grid.tolist(), **tables}), CIRCULATION)
    forces = ("panel_force_le", "panel_force_te")
    for force in forces:
        found, expected = (of.evaluate(x, of.parameters(), force)[force]
                           for of in (model, tabulated))
        np.testing.assert_allclose(found, expected, atol=1e-6 * np.abs(expected).max())
        found, expected = (of.linearize(x, of.parameters(), force)[0].toarray()
                           for of in (model, tabulated))
        np.testing.assert_allclose(found, expected, atol=1e-5 * np.abs(expected).max())


def test_evaluating_a_live_wing_does_not_depend_on_what_was_evaluated_before():
    model = live_model()
    x, p = bent_state(model), model.parameters()
    first = model.rate(x, p)
    model.rate(model.state(), p)
    np.testing.assert_array_equal(model.rate(x, p), first)


def test_a_copy_flies_a_live_wing_alike():
    model = live_model()
    copy = model.copy()
    ends = []
    for one in (model, copy):
        one.start(bent_state(one))
        for _ in range(5):
            x = one.step(one.parameters(), 0.01)
        ends.append(np.array(x))
    np.testing.assert_array_equal(*ends)
    assert np.isfinite(ends[0]).all()


def test_live_polars_need_a_wing_flown_by_pressure_and_its_circulation():
    system = wing_of(ribbed_mesh(), mode="continuous")
    with pytest.raises(LibraryError, match="flies by the pressure on its surface"):
        system.use_live_polars()
    system = wing_of(ribbed_mesh())
    with pytest.raises(LibraryError, match="nn-huge.npz"):
        system.use_live_polars("huge")
    system.use_live_polars("xxsmall")
    with pytest.raises(LibraryError, match="circulation to be solved"):
        Model(system)
