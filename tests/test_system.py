from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import SETTINGS, hanging_line, system_of
from symawe_casadi import LibraryError, Model, System, read_system
from test_tubes import LENGTH, cantilever

V3 = Path(__file__).parent / "data" / "v3"
# KiteGeometry.connectivity_sha of the two-segment hanging line, as Julia computed it on load.
LINE_2_SHA = "3dd31d4852b2aab2743405f54a061528f005890a5e1143acaa7fafe632e659f8"


def test_written_document_carries_the_metadata_kitegeometry_requires(tmp_path):
    path = tmp_path / "line.yml"
    hanging_line(2).write(path, "line")
    metadata = yaml.safe_load(path.read_text())["metadata"]
    assert set(metadata) == {"name", "description", "note", "awesIO_version", "schema",
                             "n_points", "connectivity_sha"}
    assert metadata["connectivity_sha"] == LINE_2_SHA


def assert_reads_back_as_written(system, tmp_path, settings=yaml.dump(SETTINGS)):
    written, again = tmp_path / "written.yml", tmp_path / "again.yml"
    system.write(written, "system")
    read = System(written.read_bytes(), settings)
    read.write(again, "system")
    assert again.read_text() == written.read_text()
    models = Model(system), Model(read)
    np.testing.assert_allclose(models[1].state(), models[0].state(), rtol=1e-15)
    nudge = 1e-3 * np.random.default_rng(0).standard_normal(models[0].n_states)
    rates = [model.rate(model.state() + nudge, model.parameters()) for model in models]
    np.testing.assert_allclose(rates[1], rates[0], rtol=0, atol=1e-10 * np.abs(rates[0]).max())


def test_bodies_tubes_and_riding_points_read_back_as_written(tmp_path):
    riders = [dict(name="on_body", pos_ENU=[LENGTH, 0, 0], body="node_2", tube=None,
                   extra_mass=1.0),
              dict(name="on_tube", pos_ENU=[0.5, 0, 0], body=None, tube="tube_0",
                   extra_mass=0.5)]
    assert_reads_back_as_written(cantilever(2, riders=riders), tmp_path)


def test_placed_v3_beam_kite_reads_back_as_written(tmp_path):
    settings = V3 / "v3_settings.yml"
    system = read_system(V3 / "v3_beam_structure.yml", settings)
    system.remove_wing()
    assert_reads_back_as_written(system, tmp_path, settings.read_bytes())


def test_segment_without_line_drag_is_refused_by_a_document_without_a_wing(tmp_path):
    system = hanging_line(2, spanwise_stations=[dict(name="strut", points=["0", "1"])])
    with pytest.raises(LibraryError, match="line drag"):
        system.write(tmp_path / "line.yml", "line")


@pytest.mark.parametrize("row, message", [
    (dict(points=["0", "nowhere"]), "nowhere"), (dict(material="rubber"), "rubber"),
    (dict(diameter=None), "diameter")])
def test_a_document_that_cannot_be_read_says_where(row, message):
    line = dict(name="line", law="linear", parameters=dict(density=1.0, youngs_modulus=1e9))
    segment = dict(name="0", points=["0", "1"], rest_length=1.0, diameter=0.01,
                   material="line")
    with pytest.raises(LibraryError, match=message):
        system_of(materials=[line], segments=[{**segment, **row}],
                  points=[dict(name=str(k), pos_ENU=[k, 0, 0]) for k in range(2)])


def reeled_line(*winches):
    """A line of four segments, the lower two a tether and the upper two another, that the
    `winches` reel."""
    halves = [("lower", "2", "4", ["2", "3"]), ("upper", "0", "2", ["0", "1"])]
    tethers = [dict(name=name, start_point=start, end_point=end, segments=segments)
               for name, start, end, segments in halves]
    return hanging_line(4, tethers=tethers,
                        winches=[dict(name=str(k), **winch) for k, winch in enumerate(winches)])


def test_a_winch_reels_the_tether_its_document_names():
    model = Model(reeled_line(dict(tethers=["upper"], winch_point="0"),
                              dict(tethers=["lower"], winch_point="4")))
    x = model.state(winch_vel=np.array([1.0, 2.0]))
    out = model.evaluate(x, model.parameters(), "d.tether_len")
    assert out["d.tether_len"][:, 0].tolist() == [2.0, 1.0]


def test_a_winch_brakes_with_the_friction_its_dynamics_give():
    radius, friction, inertia, epsilon = 0.1, 100.0, 0.05, 3.0
    speed = 4.0  # [rad/s] of the motor

    def acceleration(coulomb_friction):
        winch = dict(tethers=["upper"], winch_point="0", drum_radius=radius, gear_ratio=1.0,
                     inertia_total=inertia, coulomb_friction=coulomb_friction,
                     dynamics=dict(model="TorqueWinch", friction_epsilon=epsilon))
        model = Model(reeled_line(winch))
        x = model.state(winch_vel=speed * radius)
        return model.evaluate(x, model.parameters(), "d.winch_vel")["d.winch_vel"][0, 0]

    braking = radius**2 * friction / inertia * speed / np.hypot(speed, epsilon)
    assert acceleration(0.0) - acceleration(friction) == pytest.approx(braking)


@pytest.mark.parametrize("winch, message", [
    (dict(tethers=["upper"], dynamics=dict(model="CascadedLengthWinch")), "CascadedLengthWinch"),
    (dict(tethers=["upper", "lower"]), "must name one tether"),
    (dict(tethers=[]), "must name one tether")])
def test_a_winch_the_library_does_not_have_is_refused(winch, message):
    with pytest.raises(LibraryError, match=message):
        reeled_line(dict(winch_point="0", **winch))
