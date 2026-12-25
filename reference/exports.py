"""The exports of SymbolicAWEModels.jl.

    python reference/exports.py <src of SymbolicAWEModels.jl> <its ext>

Writes tests/data/sam_exports.txt, a name to a line, which `tests/test_names.py` holds the
table of names in `docs/features.md` to.
"""

import re
import sys
from pathlib import Path

if __name__ == "__main__":
    source = "\n".join(file.read_text() for folder in sys.argv[1:]
                       for file in sorted(Path(folder).rglob("*.jl")))
    lists = re.findall(r"(?m)^export\s+((?:[^\n,]+,\s*)*[^\n,]+)", re.sub(r"#.*", "", source))
    names = {name for found in lists for name in re.findall(r"@?[A-Za-z_][A-Za-z_0-9!]*", found)}
    target = Path(__file__).parents[1] / "tests/data/sam_exports.txt"
    target.write_text("\n".join(sorted(names)) + "\n")
