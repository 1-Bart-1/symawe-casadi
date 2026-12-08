import yaml

from conftest import hanging_line
from symawe_casadi.io import write_structure

# KiteGeometry.connectivity_sha of the two-segment hanging line, as Julia computed it on load.
LINE_2_SHA = "3dd31d4852b2aab2743405f54a061528f005890a5e1143acaa7fafe632e659f8"


def test_written_document_carries_the_metadata_kitegeometry_requires(tmp_path):
    path = tmp_path / "line.yml"
    write_structure(hanging_line(2), path, "line")
    with open(path) as file:
        metadata = yaml.safe_load(file)["metadata"]
    assert set(metadata) == {"name", "description", "note", "awesIO_version", "schema",
                             "n_points", "connectivity_sha"}
    assert metadata["connectivity_sha"] == LINE_2_SHA
