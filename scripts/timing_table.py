"""Print the CPU seconds of V3 flights side by side, as a markdown table.

    python scripts/timing_table.py <label>=<timing.json>[,<split.json>] ...

A timing file is what scripts/fly_v3.py or reference/julia/fly_v3.jl writes, a split file what
scripts/profile_v3.py or reference/julia/profile_v3.jl writes for the same side; a side without
one leaves its parts blank.
"""

import json
import sys
from pathlib import Path

from plot_profile import PARTS

FLIGHT = (("packages loaded [s]", "load_packages"), ("model built [s]", "build"),
          ("first step [s]", "first_step"), ("the steps after it [s]", "other_steps"))


def column(files):
    """One side's cells, top to bottom."""
    timing, *split = (json.loads(Path(path).read_text()) for path in files.split(","))
    seconds = [timing[key]["cpu"] for _, key in FLIGHT]
    per_step = 1000 * seconds[-1] / timing["other_steps"]["count"]
    cells = [f"{value:.2f}" for value in seconds + [per_step]]
    return cells + [f"{split[0].get(part, 0.0):.2f}" if split else "" for part in PARTS]


def main(*runs):
    labels, files = zip(*(run.split("=", 1) for run in runs))
    rows = [name for name, _ in FLIGHT] + ["per step [ms]"] + [f"- {part} [ms]" for part in PARTS]
    print("| CPU time | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(labels))
    for cells in zip(rows, *map(column, files)):
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
