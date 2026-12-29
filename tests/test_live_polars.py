import numpy as np
import pytest

from conftest import RIBS, ribbed_mesh, ribbed_wing
from symawe_casadi import Model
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


def test_a_live_polar_is_compared_at_the_nearest_angle_another_solver_reached():
    model = live_model()
    model.start(bent_state(model))
    asked = []

    def reference(section, angles):
        asked.append((section, angles))
        polar = np.column_stack([6 * angles, 0.01 + angles**2, np.full(len(angles), -0.1)])
        polar[angles > np.radians(2.5)] = np.nan
        return polar

    check = model.check_live_polar(reference)
    assert check.requested > np.radians(2.5) and check.alpha == pytest.approx(np.radians(2))
    section, ramp = asked[0]
    np.testing.assert_allclose(ramp[:-1], np.radians(np.arange(len(ramp) - 1)), atol=1e-12)
    assert ramp[-1] == check.requested and ramp[-2] < ramp[-1] <= ramp[-2] + np.radians(1)
    angles, polars = polars_of(model, model.present_state())
    live = [np.interp(check.alpha, angles[check.panel], polars[check.panel, k]) for k in range(3)]
    np.testing.assert_allclose([check.cl[0], check.cd[0], check.cm[0]], live, atol=1e-6)
    assert (check.cl[1], check.cd[1], check.cm[1]) == pytest.approx(
        (6 * check.alpha, 0.01 + check.alpha**2, -0.1))
    assert check.reynolds == section.reynolds and len(section.x) == len(section.y)
    assert (section.n_crit, section.xtr_upper, section.xtr_lower) == (9, 1, 1)

    panel = (check.panel + 1) % len(angles)
    unsolved = model.check_live_polar(lambda section, angles: np.full((len(angles), 3), np.nan),
                                      panel=panel)
    assert unsolved.panel == panel
    assert unsolved.alpha == unsolved.requested and np.isnan(unsolved.cl[1])
