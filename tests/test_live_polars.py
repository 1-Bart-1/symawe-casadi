import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import RIBS, ribbed_mesh, ribbed_wing
from symawe_casadi import FlightWarning, LibraryError, Model
from test_flaps import CIRCULATION
from test_mesh import flown, naca, write_geometry, write_settings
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


def from_files(directory, **airfoil):
    """A live model of a wing whose VortexStepMethod settings hold the block `airfoil`."""
    np.savetxt(directory / "naca0012.dat", naca(), header="NACA 0012", comments="")
    geometry = write_geometry(directory, [("neuralfoil", dict(dat_file_path="naca0012.dat"))])
    system = flown(aero_mode="pressure", fractions=FRACTIONS, heights=(0, 0, 0),
                   stations=CHORDS)
    system.add_mesh(geometry, write_settings(directory, airfoil=airfoil))
    system.use_live_polars("large")
    return Model(system, CIRCULATION)


def sampled(model, offsets=np.degrees(SAMPLED), n_kept=9):
    """The angles each panel's polar is sampled at, and all the samples the model keeps of it:
    (panels, 3, `n_kept`)."""
    out = model.evaluate(model.state(), model.parameters(), "p.live_alpha", "p.live_polars")
    return (out["p.live_alpha"] + np.radians(offsets),
            out["p.live_polars"].reshape(-1, 3, n_kept))


def flies_as_tabulated(model, angles, polars):
    """Whether the panels of a live `model` have the forces of polars tabulated from samples
    `polars`, (panels, 3, samples), at the `angles` of each panel."""
    grid = np.unique(angles)
    tables = {name: [np.interp(grid, *of_panel).tolist()
                     for of_panel in zip(angles, polars[:, k])]
              for k, name in enumerate(("cl", "cd", "cm"))}
    tabulated = Model(wing_of({**ribbed_mesh(), "alpha": grid.tolist(), **tables}), CIRCULATION)
    x = model.state()
    gaps = []
    for force in ("panel_force_le", "panel_force_te"):
        found, expected = (of.evaluate(x, of.parameters(), force)[force]
                           for of in (model, tabulated))
        gaps.append(np.abs(found - expected).max() / np.abs(expected).max())
    return max(gaps) < 1e-6


def test_live_polars_are_sampled_as_the_airfoil_block_of_the_vsm_settings_says(tmp_path):
    offsets = [-10.0, -4.0, 0.0, 2.0, 9.0]
    model, default = from_files(tmp_path, live_offsets=offsets), from_files(tmp_path)
    angles, polars = sampled(model, offsets)
    np.testing.assert_array_equal(polars[:, :, 5:], polars[:, :, [4] * 4])
    at_defaults, of_defaults = sampled(default)
    for panel in range(len(angles)):  # the network's lift at these angles, between its samples
        expected = np.interp(angles[panel, 1:4], at_defaults[panel], of_defaults[panel, 0])
        np.testing.assert_allclose(polars[panel, 0, 1:4], expected, atol=0.02)
    assert flies_as_tabulated(model, angles, polars[:, :, :5])

    drag = of_defaults[:, 1, 4]
    # a boundary layer that is turbulent from the nose, or sooner, drags more
    assert (sampled(from_files(tmp_path, xtr_upper=0.02, xtr_lower=0.02))[1][:, 1, 4]
            > 1.2 * drag).all()
    assert (sampled(from_files(tmp_path, n_crit=3.0))[1][:, 1, 4] > 1.02 * drag).all()
    for wrong in ([0.0, 5.0], [-5.0, 5.0, 3.0], list(range(-33, 33))):
        with pytest.raises(LibraryError, match="live_offsets must be 2 to 65 angles that ascend"):
            from_files(tmp_path, live_offsets=wrong)


@pytest.mark.parametrize("step, n_kept", [(2.0, 17), (1.0, 65)])
def test_a_live_polar_of_more_than_nine_angles_flies_by_all_its_samples(tmp_path, step, n_kept):
    offsets = np.arange(-30.0 if n_kept == 65 else -20.0, 5.0, step)
    # the angle a panel flies at lies past the ninth sample
    assert 9 < len(offsets) <= n_kept and np.searchsorted(offsets, 0.0) > 9
    model, default = from_files(tmp_path, live_offsets=offsets.tolist()), from_files(tmp_path)
    angles, polars = sampled(model, offsets, n_kept)
    last = len(offsets) - 1
    np.testing.assert_array_equal(polars[:, :, last:], polars[:, :, [last] * (n_kept - last)])
    at_defaults, of_defaults = sampled(default)
    near = np.abs(offsets) < 5  # the network's lift at these angles, between its samples
    for panel in range(len(angles)):
        expected = np.interp(angles[panel, near], at_defaults[panel], of_defaults[panel, 0])
        np.testing.assert_allclose(polars[panel, 0, :len(offsets)][near], expected, atol=0.02)
    assert flies_as_tabulated(model, angles, polars[:, :, :len(offsets)])


def test_a_live_wing_warns_once_of_polars_its_network_does_not_trust():
    model = live_model()
    log = model.keep_log("p.live_confidence")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.step(0.01)
    assert log["p.live_confidence"].min() > 0.5
    model.start(bent_state(model, 6 * np.array(BENT)))
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        model.fly(2, 0.01)
    assert all(one.category is FlightWarning for one in told)
    told = [str(one.message) for one in told if "trained on" in str(one.message)]
    lowest = log["p.live_confidence"].reshape(2, -1).min(axis=1)
    assert lowest[0] < 0.5
    assert told == [f'the live polars of the wing "wing" are of a section far from those their '
                    f"network was trained on: it trusts them by {lowest[0]:.2f} of 1"]


def test_a_live_wing_warns_once_of_flying_outside_the_angles_of_its_polars(tmp_path):
    reach = 6.0
    model = from_files(tmp_path, live_offsets=[-reach, 0.0, 9.0])
    log = model.keep_log("alpha", "p.live_alpha", "p.live_drift")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.step(0.01)
    wind = model.system.environment.wind_ground
    wind[:] = Rotation.from_rotvec(np.radians(-12) * TURNED.apply([0, 1, 0])).apply(wind)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        model.fly(2, 0.01)
    told = [str(one.message) for one in told if "outside the angles" in str(one.message)]
    drift = abs(log["alpha"] - log["p.live_alpha"]).reshape(3, -1).max(axis=1) / np.radians(reach)
    found = log["p.live_drift"].ravel()
    # the angles of the solve are those of its own panels, a few tenths of a degree off
    np.testing.assert_allclose(found, drift, rtol=0.1)
    assert found[0] < 1 < found[1]
    assert told == [f'the wing "wing" is solved outside the angles its live polars were sampled '
                    f"at, by {found[1]:.2f} of their reach, where it flies their last value"]


def test_a_panel_of_a_live_wing_is_checked_against_another_solver():
    model = live_model()
    model.start(bent_state(model))
    asked = []

    def reference(section, angles):
        asked.append((section, angles))
        polar = np.column_stack([6 * angles, 0.01 + angles**2, np.full(len(angles), -0.1)])
        polar[angles > np.radians(2.5)] = np.nan
        return polar

    check = model.check_live_polar(reference)
    x, p = model.present_state(), model.parameters()
    out = model.evaluate(x, p, "alpha", "p.live_confidence", "panel_rho")
    angles, polars = polars_of(model, x)
    panel = check.panel
    assert panel == out["p.live_confidence"].argmin()
    assert check.confidence == pytest.approx(out["p.live_confidence"].min(), abs=1e-6)
    assert check.requested == pytest.approx(out["alpha"][panel, 0], abs=1e-4)
    assert check.requested > np.radians(2.5) and check.alpha == pytest.approx(np.radians(2))
    section, ramp = asked[0]
    np.testing.assert_allclose(ramp[:-1], np.radians(np.arange(len(ramp) - 1)), atol=1e-12)
    assert ramp[-1] == check.requested and ramp[-2] < ramp[-1] <= ramp[-2] + np.radians(1)
    live = [np.interp(check.alpha, angles[panel], polars[panel, k]) for k in range(3)]
    np.testing.assert_allclose([check.cl[0], check.cd[0], check.cm[0]], live, atol=1e-6)
    assert (check.cl[1], check.cd[1], check.cm[1]) == pytest.approx(
        (6 * check.alpha, 0.01 + check.alpha**2, -0.1))
    speed = np.linalg.norm(model.system.environment.wind_ground)
    assert section.reynolds == pytest.approx(
        out["panel_rho"][panel, 0] * speed * CHORD / 1.81e-5, rel=0.05)
    assert check.reynolds == section.reynolds
    assert (section.n_crit, section.xtr_upper, section.xtr_lower) == (9, 1, 1)

    model.start(model.state())
    flat = []
    model.check_live_polar(lambda section, angles: flat.append(section) or np.full(
        (len(angles), 3), np.nan), panel=panel)
    upper = slice(0, len(section.x) // 2)
    lifted = np.interp(FRACTIONS[1], section.x[upper][::-1],
                       (section.y - flat[0].y)[upper][::-1])
    assert lifted == pytest.approx(BENT[1], rel=0.3)
    unsolved = model.check_live_polar(lambda section, angles: np.full((len(angles), 3), np.nan))
    assert unsolved.alpha == unsolved.requested and np.isnan(unsolved.cl[1])
    with pytest.raises(LibraryError, match="does not fly by live polars"):
        Model(wing_of(ribbed_mesh()), CIRCULATION).check_live_polar(reference)

    unchecked = live_model()  # a check in the middle of a flight leaves the flight alone
    for one in (model, unchecked):
        one.start(bent_state(one))
        one.step(0.01)
    later = model.check_live_polar(reference)
    alpha = model.evaluate(model.present_state(), model.parameters(), "alpha")["alpha"]
    assert later.requested == pytest.approx(alpha[later.panel, 0], abs=2e-3)
    np.testing.assert_array_equal(model.step(0.01), unchecked.step(0.01))
