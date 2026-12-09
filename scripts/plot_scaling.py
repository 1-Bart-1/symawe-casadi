"""Plot build time and time per step against model size from the scaling runs.

    python scripts/plot_scaling.py <results_dir> <out.png>

Reads scaling_<side>_<how>.csv for side python|julia and how lines|kites|beam, whichever
exist, as scripts/scaling.py and reference/julia/scaling.jl write them.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIDES = {"python": ("Python + CasADi", "#257de0"), "julia": ("Julia kernel backend", "#f47230")}
GROWTH = {"lines": ("lines split", "-", "o"), "kites": ("kites side by side", "--", "s"),
          "beam": ("beam kite, tubes split", ":", "^")}
PANELS = (("build", "build time [s CPU]"), ("step", "time per 0.05 s step [s CPU]"))


def read(path):
    with open(path) as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def main(results, out):
    results = Path(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for side, (side_label, color) in SIDES.items():
        for how, (how_label, style, marker) in GROWTH.items():
            path = results / f"scaling_{side}_{how}.csv"
            if not path.exists():
                continue
            rows = read(path)
            states = [r["states"] for r in rows]
            for ax, (key, _) in zip(axes, PANELS):
                ax.plot(states, [r[key] for r in rows], style, marker=marker, color=color,
                        lw=2, ms=6, label=f"{side_label}, {how_label}")
    for ax, (_, label) in zip(axes, PANELS):
        ax.set(xscale="log", yscale="log", xlabel="states", ylabel=label)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main(*sys.argv[1:])
