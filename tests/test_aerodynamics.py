import json
from pathlib import Path

import numpy as np
import pytest

from symawe_casadi import LibraryError, Model, System, VortexSettings
from symawe_casadi.system import read_text
from v3_run import logged_state, read_flight, run_file

RUN = Path(__file__).parent / "data" / "v3"
CIRCULATION = VortexSettings(relaxation=0.01, rtol=1e-12, max_iterations=20000)


def v3_with(aero_mode, vortex=CIRCULATION, **more):
    """The model of the V3 kite, its aerodynamics in the mode `aero_mode`, with `more`
    conditions."""
    texts = [read_text(run_file(RUN, f"v3_{name}"))
             for name in ("structure.yml", "settings.yml", "conditions.json")]
    conditions = {**json.loads(texts[2]), "aero_mode": aero_mode, **more}
    return Model(System(*texts[:2], json.dumps(conditions)), vortex)


@pytest.fixture(scope="module")
def flight():
    return read_flight(RUN)


def at_step(model, flight, step=250):
    return (logged_state(model, flight, step),
            model.parameters(rest_length=flight["rest_length"][step]))


def test_held_forces_are_those_of_the_panels_at_the_start_of_a_step(flight):
    models = [v3_with(mode) for mode in ("AeroDirect", "ContinuousAero")]
    starts = [at_step(model, flight) for model in models]
    np.testing.assert_allclose(*[model.rate(*start) for model, start in zip(models, starts)],
                               rtol=1e-9)
    vel = []
    for model, (x, p) in zip(models, starts):
        model.start(x, 1e-9, 1e-9)
        vel.append(model.part(model.step(p, 0.05), "x.vel"))
    assert 1e-4 < np.abs(vel[0] - vel[1]).max() < 1


def test_a_held_force_keeps_its_value_in_the_turning_frame_of_the_wing(flight):
    model = v3_with("direct", None)
    x, p = at_step(model, flight)
    model.part(p, "p.wind_ground")[:] *= 2
    out = model.evaluate(x, p, "p.held_force_le", "strut_force_le")
    np.testing.assert_allclose(out["p.held_force_le"], out["strut_force_le"])


@pytest.mark.parametrize("aero_mode", ["continuous", "direct"])
def test_a_linearized_model_answers_to_the_wind_through_its_circulation(flight, aero_mode):
    model = v3_with(aero_mode)
    x, p = at_step(model, flight)
    dx, dp = np.zeros_like(x), np.zeros_like(p)
    noise = np.random.default_rng(1)
    model.part(dx, "x.vel")[:] = noise.standard_normal((1, 3))
    model.part(dp, "p.wind_ground")[:] = noise.standard_normal(3)
    by_state, by_parameters = model.linearize(x, p)
    for change, matrix in (((dx, 0 * dp), by_state), ((0 * dx, dp), by_parameters)):
        ahead, behind = (model.rate(x + sign * change[0], p + sign * change[1])
                         for sign in (1e-6, -1e-6))
        expected = (ahead - behind) / 2e-6
        found = matrix @ change[matrix is by_parameters]
        assert np.abs(found - expected).max() < 1e-5 * np.abs(expected).max()


def test_named_outputs_are_linearized_with_the_circulation_following(flight):
    model = v3_with("continuous")
    fields = ["acc", "turn_acc", "tension", "aero_force_b"]
    x, p = at_step(model, flight)
    dx = np.zeros_like(x)
    model.part(dx, "x.vel")[:] = np.random.default_rng(1).standard_normal((1, 3))
    ahead, behind = (model.evaluate(x + sign * dx, p, *fields) for sign in (1e-3, -1e-3))
    found = model.linearize(x, p, *fields)[0] @ dx
    assert len(found) == sum(value.size for value in ahead.values())
    for field in fields:
        slope, found = found[:ahead[field].size], found[ahead[field].size:]
        expected = (ahead[field] - behind[field]).ravel() / 2e-3
        assert np.abs(slope - expected).max() < 1e-5 * np.abs(expected).max(), field


def test_a_wing_without_aerodynamics_has_no_load(flight):
    model = v3_with("none", None)
    assert "alpha" not in model.fields
    x, p = at_step(model, flight)
    assert not model.evaluate(x, p, "aero_force_b")["aero_force_b"].any()


def test_a_wing_that_holds_its_forces_has_none_in_a_calm(flight):
    model = v3_with("direct")
    x, p = at_step(model, flight)
    model.part(x, "x.vel")[:] = 0
    model.part(p, "p.wind_ground")[:] = 0
    assert not model.evaluate(x, p, "p.held_force_te")["p.held_force_te"].any()


def test_an_aero_mode_the_library_does_not_have_is_refused():
    with pytest.raises(LibraryError, match="is AeroMagic, none of"):
        v3_with("AeroMagic")


def test_the_lift_lags_a_step_in_angle_of_attack_by_the_function_of_wagner(flight):
    """Half the change in angle at once, and the rest as 1 - sum A_i exp(-b_i s) builds up over
    s half chords of travel."""
    model = v3_with("continuous", None, unsteady=dict(wagner=True))
    gains, rates = np.array([0.165, 0.335]), np.array([0.0455, 0.3])
    x, p = at_step(model, flight)
    fields = ["steady_lag", "wake_deficiency", "alpha", "effective_alpha", "mean_inflow"]
    before = model.evaluate(x, p, *fields)
    model.part(x, "x.wake_lag")[:] = before["steady_lag"]
    steady = model.evaluate(x, p, *fields)
    np.testing.assert_allclose(steady["wake_deficiency"], 0, atol=1e-12)
    np.testing.assert_allclose(steady["effective_alpha"], steady["alpha"])

    model.part(p, "p.wind_ground")[0, 2] += 1.0
    after = model.evaluate(x, p, *fields)
    step = (after["steady_lag"] - before["steady_lag"]).ravel() * rates
    assert abs(step[0]) > 0.01
    np.testing.assert_allclose(after["wake_deficiency"].item(), 0.5 * step[0], rtol=1e-9)

    # with the wing's motion held, the two lags relax at the rates of the indicial function
    half_chords = 2 * np.linalg.norm(after["mean_inflow"]) / model.part(p, "p.mean_chord").item()
    lag_rate = model.part(model.rate(x, p), "x.wake_lag").ravel()
    np.testing.assert_allclose(lag_rate, half_chords * step, rtol=1e-9)
    alpha = after["steady_lag"].ravel() * rates
    travelled = 7.0
    model.part(x, "x.wake_lag")[:] = (alpha - step * np.exp(-rates * travelled)) / rates
    lacking = model.evaluate(x, p, "wake_deficiency")["wake_deficiency"].item()
    assert lacking == pytest.approx(step[0] * gains @ np.exp(-rates * travelled))


def test_a_wing_carries_along_the_air_of_a_flat_plate(flight):
    """rho pi c^2/4 per metre of span, c across the span, three quarters of it at the leading
    edges."""
    plain, model = v3_with("continuous", None), v3_with(
        "continuous", None, unsteady=dict(apparent_mass=0.5))
    out = model.evaluate(model.state(), model.parameters(), "le_b", "te_b", "panel_rho")
    quarter = 0.75 * out["le_b"] + 0.25 * out["te_b"]
    widths = np.linalg.norm(np.diff(quarter, axis=0), axis=1)
    along = np.diff(quarter, axis=0) / widths[:, None]
    chords = sum(np.linalg.norm(chord - np.sum(chord * along, axis=1)[:, None] * along, axis=1)
                 for chord in ((out["te_b"] - out["le_b"])[side]
                               for side in (np.s_[1:], np.s_[:-1])))
    air = np.sum(out["panel_rho"].ravel() * np.pi * (chords / 4)**2 * widths)
    added = (model.part(model.parameters(), "p.apparent_mass")
             - plain.part(plain.parameters(), "p.apparent_mass")).ravel()
    assert added.sum() == pytest.approx(0.5 * air, rel=1e-3)
    mesh = json.loads(read_text(run_file(RUN, "v3_conditions.json")))["mesh"]
    names = plain.names("p.apparent_mass")
    leading = [names.index(k) if isinstance(k, str) else k for k in mesh["strut_le"]]
    assert added[leading].sum() == pytest.approx(0.75 * 0.5 * air, rel=1e-3)


def test_the_curved_flow_of_a_pitching_wing_resists_its_pitching(flight):
    """Thin airfoil theory: a quarter-chord moment coefficient of -pi/4 q c/(2 V)."""
    models = [v3_with("continuous", None, unsteady=unsteady)
              for unsteady in ({}, dict(flow_curvature=True))]
    x, p = at_step(models[0], flight)
    pitch = 0.4
    span = models[0].evaluate(x, p, "axes")["axes"].reshape(3, 3)[1]
    pos = models[0].evaluate(x, p, "wing_pos")["wing_pos"]
    turning = np.cross(span, models[0].part(x, "x.pos") - pos)
    models[0].part(x, "x.vel")[:] += pitch * turning
    moments = [model.evaluate(x, p, "aero_moment_b")["aero_moment_b"][0, 1] for model in models]
    assert (moments[1] - moments[0]) * pitch < 0
