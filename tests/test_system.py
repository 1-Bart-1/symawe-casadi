from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from conftest import SETTINGS, hanging_line, system_of
from symawe_casadi import LibraryError, Model, System, read_system
from test_model import resting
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
    for keep_wing in (True, False):
        system = read_system(V3 / "v3_beam_structure.yml", settings)
        if not keep_wing:
            system.remove_wing()
        assert_reads_back_as_written(system, tmp_path, settings.read_bytes())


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


AUTHORING = """
variables: {dyneema: {n_segments: 6, density: 970}}
points:
  headers: [name, pos_cad, type, wing_idx, transform_idx]
  data:
    - [kcu, [0, 0, 0], DYNAMIC, 1, 1]
transforms:
  headers: [idx, elevation]
  data: [[1, 70]]
"""
"A file as V3Kite.jl keeps them, which KiteGeometry.jl places a kite from"


def test_a_document_that_kitegeometry_wrote_is_read_and_a_file_it_places_from_is_not():
    for name, n_points in (("v3_structure.yml", 44), ("v3_beam_structure.yml", 220)):
        system = read_system(V3 / name, V3 / "v3_settings.yml")
        assert len(system.points) == n_points
        assert Model(system).n_states
    with pytest.raises(LibraryError, match="not a placed document: KiteGeometry.jl places"):
        System(AUTHORING, yaml.safe_dump(SETTINGS))


def test_segments_and_tubes_name_what_they_join():
    line = hanging_line(3)
    model = Model(line)
    found = model.evaluate(model.state(), model.parameters(), "pos", "length")
    pos, length = found["pos"], found["length"]
    first, second = line.ends("segments").T
    assert np.allclose(np.linalg.norm(pos[first] - pos[second], axis=1), length[:, 0])
    assert (model.system.ends("segments") == line.ends("segments")).all()
    assert (cantilever(2).ends("tubes") == [[0, 1], [1, 2]]).all()
    with pytest.raises(LibraryError, match="only segments and tubes have ends"):
        line.ends("points")


def test_a_bent_tubes_line_leaves_each_body_along_its_axis():
    system = cantilever(2)
    found = resting(system, "x.body_pos", "x.body_quat")
    pos, quat = found["x.body_pos"], found["x.body_quat"]
    lines = system.tube_lines(pos, quat, parts=1000)
    assert lines.shape == (2, 1001, 3)
    assert np.allclose(lines[:, [0, -1]], pos[system.ends("tubes")], atol=1e-12)
    along = Rotation.from_quat(np.roll(quat, -1, axis=1)).apply([1.0, 0, 0])
    for tube, (first, second) in enumerate(system.ends("tubes")):
        leaves, arrives = lines[tube, 1] - lines[tube, 0], lines[tube, -1] - lines[tube, -2]
        assert np.linalg.norm(np.cross(leaves, arrives)) > 5e-3 * np.linalg.norm(leaves) ** 2
        assert np.allclose(leaves / np.linalg.norm(leaves), along[first], atol=1e-3)
        assert np.allclose(arrives / np.linalg.norm(arrives), along[second], atol=1e-3)
    with pytest.raises(LibraryError, match="at least one part"):
        system.tube_lines(pos, quat, parts=0)
