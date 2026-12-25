"""The table of names in `docs/features.md` has every export of SymbolicAWEModels.jl.

`tests/data/sam_exports.txt` is written from its source by `reference/exports.py`.
"""

import re
from pathlib import Path

import symawe_casadi

REPOSITORY = Path(__file__).parents[1]
EXPORTS = (REPOSITORY / "tests/data/sam_exports.txt").read_text().split()
FEATURES = (REPOSITORY / "docs/features.md").read_text()
JULIA = (REPOSITORY / "src/SymAWECasADi.jl").read_text()
NAME = r"`([A-Za-z_][A-Za-z_0-9]*!?)`"


def rows_of_names():
    """The rows of the table of names: the names of SymbolicAWEModels.jl and what is here."""
    section = FEATURES.split("## Kite: names of SymbolicAWEModels.jl")[1].split("\n## ")[0]
    return [[cell.strip() for cell in row.strip("|").split(" | ")]
            for row in section.splitlines() if row.startswith("| `")]


def test_every_export_of_symbolicawemodels_has_its_row():
    listed = [name for theirs, _ in rows_of_names() for name in re.findall(NAME, theirs)]
    assert len(EXPORTS) > 120
    assert sorted(listed) == EXPORTS


def test_a_function_that_a_row_names_alone_is_one_of_both_packages():
    exported = set(re.findall(r"[A-Za-z_][A-Za-z_0-9!]*", " ".join(
        re.findall(r"(?m)^export ((?:.*,\n)*.*)$", JULIA))))
    alone = [here.strip("`") for _, here in rows_of_names() if re.fullmatch(NAME, here)]
    assert {"tube_mass", "tube_torsion_law", "TubeLaw", "project_file"} <= set(alone)
    assert not [name for name in alone if name not in exported]
    assert not [name for name in alone if not hasattr(symawe_casadi, name.rstrip("!"))
                and name not in ("segment_stretch_stats", "check_live_polar", "simulate!")]


def test_what_has_no_counterpart_is_in_the_list_of_what_is_missing():
    missing = FEATURES.split("## Missing or weaker")[1]
    none = [name for theirs, here in rows_of_names() if here.startswith("none")
            for name in re.findall(NAME, theirs)]
    assert len(none) > 20
    assert not [name for name in none if f"`{name}`" not in missing]
