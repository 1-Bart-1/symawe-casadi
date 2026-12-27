"""The public names of the Python Vortex-Step-Method 2.3.0.

    python vsm/reference/public_names.py <src of Vortex-Step-Method>

Writes tests/data/names_2_3_0.json, which `tests/test_public_names.py` holds the package to.
`screeninfo`, which 2.3.0 imports for its plots, need not be installed.
"""

import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).parents[1]
sys.path[:0] = [sys.argv[1], str(HERE)]
sys.modules.setdefault("screeninfo", types.SimpleNamespace(get_monitors=list))

from tests.public_names import names_of  # noqa: E402

if __name__ == "__main__":
    (HERE / "tests/data").mkdir(exist_ok=True)
    (HERE / "tests/data/names_2_3_0.json").write_text(
        json.dumps(names_of(), indent=1, sort_keys=True) + "\n")
