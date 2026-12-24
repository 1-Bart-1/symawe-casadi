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
from matplotlib.ticker import NullFormatter  # noqa: E402

SIDES = {"python": ("this library", "#257de0", "o"),
         "julia": ("Julia kernel backend", "#f47230", "s")}
GROWTH = {"lines": "every line split", "kites": "kites side by side",
          "beam": "beam kite, tubes split"}
PANELS = {"build": "build [s CPU]", "step": "0.05 s step [s CPU]"}


def read(path):
    with open(path) as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def main(results, out):
    fig, axes = plt.subplots(len(PANELS), len(GROWTH), figsize=(10, 6), sharex=True,
                             sharey="row", layout="constrained")
    for side, (label, color, marker) in SIDES.items():
        for how, column in zip(GROWTH, axes.T):
            path = Path(results) / f"scaling_{side}_{how}.csv"
            if not path.exists():
                continue
            rows = read(path)
            for ax, key in zip(column, PANELS):
                ax.plot([row["states"] for row in rows], [row[key] for row in rows],
                        marker=marker, color=color, lw=2, ms=7, label=label)
    for ax in axes.flat:
        ax.set(xscale="log", yscale="log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax, title in zip(axes[0], GROWTH.values()):
        ax.set_title(title, fontsize=11)
    for ax, label in zip(axes[:, 0], PANELS.values()):
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("states")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False)
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main(*sys.argv[1:])
