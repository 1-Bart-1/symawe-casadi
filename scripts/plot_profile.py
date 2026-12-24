"""Draw the CPU time per V3 step by what it is spent on, one bar per run.

    python scripts/plot_profile.py <out.png> <label>=<split.json> ...

Each JSON file holds the CPU milliseconds per step of the parts, as scripts/profile_v3.py and
reference/julia/profile_v3.jl write them.
"""

import json
import sys
from pathlib import Path

PARTS = {"linear solve": "#2a78d6", "Jacobian": "#1baf7a", "right-hand side": "#eda100",
         "VSM": "#4a3aa7", "Python": "#e34948", "integrator, other": "#a5a49c"}


def main(out, *runs):
    import matplotlib.pyplot as plt

    splits = {label: json.loads(Path(path).read_text())
              for label, path in (run.split("=") for run in runs)}
    labels = list(splits)[::-1]
    figure, axes = plt.subplots(figsize=(9, 1.4 + 0.6 * len(runs)), layout="constrained")
    left = [0.0] * len(labels)
    for part, color in PARTS.items():
        widths = [splits[label].get(part, 0.0) for label in labels]
        axes.barh(labels, widths, left=left, label=part, color=color, height=0.6,
                  edgecolor="white", linewidth=1)
        left = [a + b for a, b in zip(left, widths)]
    for k, total in enumerate(left):
        axes.text(total, k, f" {total:.1f} ms", va="center")
    axes.set_xlim(0, 1.12 * max(left))
    axes.set_xlabel("CPU per 0.05 s step [ms], V3 kite with the VSM re-solved every step")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.legend(*axes.get_legend_handles_labels(), loc="outside lower center",
                  ncols=len(PARTS), frameon=False, fontsize=9)
    figure.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:])
