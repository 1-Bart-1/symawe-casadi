from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import hanging_line
from symawe_casadi.io import read_settings, read_structure, without_wing, write_structure
from test_tubes import cantilever

# KiteGeometry.connectivity_sha of the two-segment hanging line, as Julia computed it on load.
LINE_2_SHA = "3dd31d4852b2aab2743405f54a061528f005890a5e1143acaa7fafe632e659f8"
SETTINGS = {
    "system": {"g_earth": 9.81}, "tether": {"cd_tether": 0.958},
    "environment": {"wind_vec": [0, 0, 0], "profile_law": 0, "h_ref": 6.0, "alpha": 0.08,
                    "z0": 0.0002, "rho_0": 1.225, "temp_ref": 15.0, "height_gnd": 0.0},
    "winch": {key: 0.0 for key in ("drum_radius", "gear_ratio", "inertia_total", "f_coulomb",
                                   "c_vf")},
}


def test_written_document_carries_the_metadata_kitegeometry_requires(tmp_path):
    path = tmp_path / "line.yml"
    write_structure(hanging_line(2), path, "line")
    with open(path) as file:
        metadata = yaml.safe_load(file)["metadata"]
    assert set(metadata) == {"name", "description", "note", "awesIO_version", "schema",
                             "n_points", "connectivity_sha"}
    assert metadata["connectivity_sha"] == LINE_2_SHA


def test_bodies_tubes_and_riding_points_read_back_as_written(tmp_path):
    system = cantilever(2)
    two_riders = replace(system.points, names=["on_body", "on_tube"],
                         pos=np.array([[2.0, 0, 0], [0.5, 0, 0]]), fixed=np.zeros(2, bool),
                         extra_mass=np.array([1.0, 0.5]), area=np.zeros(2),
                         drag_coeff=np.zeros(2), damping_b=np.zeros((2, 3)),
                         body=np.array([2, -1]), tube=np.array([-1, 0]))
    system = replace(system, points=two_riders)
    path = tmp_path / "beam.yml"
    write_structure(system, path, "beam")
    read = read_structure(path, SETTINGS)
    for name in ("body", "tube", "extra_mass", "pos"):
        assert np.array_equal(getattr(read.points, name), getattr(system.points, name))
    for name, value in vars(system.bodies).items():
        assert np.array_equal(getattr(read.bodies, name), value)
    for name, value in vars(system.tubes).items():
        assert np.array_equal(getattr(read.tubes, name), value)


def test_placed_v3_beam_kite_reads_back_as_written(tmp_path):
    data = Path(__file__).parent / "data" / "v3"
    settings = read_settings(data / "v3_settings.yml")
    system = without_wing(read_structure(data / "v3_beam_structure.yml", settings))
    assert (system.points.body >= 0).any() and (system.points.tube >= 0).any()
    path = tmp_path / "beam.yml"
    write_structure(system, path, "v3_beam")
    read = read_structure(path, settings)
    for part in ("points", "segments", "bodies", "tubes"):
        for name, value in vars(getattr(system, part)).items():
            read_value = getattr(getattr(read, part), name)
            if np.asarray(value).dtype.kind == "f":
                assert np.allclose(read_value, value, rtol=1e-15, atol=0), f"{part}.{name}"
            else:
                assert np.array_equal(read_value, value), f"{part}.{name}"


def test_segment_without_line_drag_is_refused_by_a_document_without_a_wing(tmp_path):
    system = hanging_line(2)
    system = replace(system, segments=replace(system.segments, has_drag=np.array([True, False])))
    with pytest.raises(ValueError, match="line drag"):
        write_structure(system, tmp_path / "line.yml", "line")
