"""Split py-spy samples of scripts/profile_v3.py by what the flight was doing, and draw them.

    python scripts/plot_profile.py <out.png> <label>=<stacks.txt>=<ms per step> ...

Each stacks file is what `py-spy record --native --format raw` wrote for a flight, and `ms per
step` the CPU time per step that flight printed. A sample counts when its stack holds the
flight; it goes to the first of these its stack shows: Python (the innermost frame is
Python), the VSM, the linear solve, the Jacobian, the right-hand side, and else the
integrator's own work. Each part's share of
the samples times the CPU per step goes to <out.png> and, as JSON, beside it.
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PARTS = {
    "VSM": r"Refresh\.__call__",
    "linear solve": r"dmumps|Mumps|Linsol|superlu|dgstr|dgsTrsv|SUNLinSol|SUNMatScaleAdd",
    "Jacobian": r"calc_jacF|Derivatives\.jacobian",
    "right-hand side": r"rhsF|Derivatives\.rhs",
}
PYTHON_LEAF = r"\.py:\d+\)$|python3\.\d+|libpython|_multiarray_umath"
OTHER = "integrator, other"
ORDER = ["Python", *PARTS, OTHER]


def part_of(frames):
    """The part one sample's frames, outermost first, belong to."""
    if re.search(PYTHON_LEAF, frames[-1]):
        return "Python"
    stack = ";".join(frames)
    return next((part for part, pattern in PARTS.items() if re.search(pattern, stack)), OTHER)


def split(path):
    """Samples of the flight in a raw py-spy file, by part."""
    counts = dict.fromkeys(ORDER, 0)
    for line in Path(path).read_text().splitlines():
        stack, _, count = line.rpartition(" ")
        frames = stack.split(";")
        if any(frame.startswith("Simulator.fly ") for frame in frames):
            counts[part_of(frames)] += int(count)
    return counts


def main(out, *runs):
    milliseconds = {}
    for run in runs:
        label, path, cpu = run.split("=")
        counts = split(path)
        total = sum(counts.values())
        milliseconds[label] = {part: float(cpu) * count / total for part, count in counts.items()}
    Path(out).with_suffix(".json").write_text(json.dumps(milliseconds, indent=1))
    figure, axes = plt.subplots(figsize=(8, 1.2 + 0.7 * len(runs)))
    labels = list(milliseconds)[::-1]
    left = [0.0] * len(labels)
    for part in ORDER:
        widths = [milliseconds[label][part] for label in labels]
        axes.barh(labels, widths, left=left, label=part)
        left = [a + b for a, b in zip(left, widths)]
    for k, total in enumerate(left):
        axes.text(total, k, f" {total:.0f} ms", va="center")
    axes.set_xlim(0, 1.15 * max(left))
    axes.set_xlabel("CPU per 0.05 s step [ms], V3 kite with the VSM re-solved every step")
    axes.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45 if len(runs) < 3
                                                             else -0.3), frameon=False)
    figure.savefig(out, dpi=130, bbox_inches="tight")
    print(json.dumps(milliseconds, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
