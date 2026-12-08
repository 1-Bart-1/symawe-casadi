"""Tabulate and plot the V3 coefficients of run_python.py and run_julia.jl.

Usage: python compare.py <output directory> <python csv> <julia csv>...
Prints the coefficients at the single inflow of case.yaml and the largest difference to
Python per code and settings, and writes overlay.png and difference.png.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

CASE = yaml.safe_load((Path(__file__).parent / "case.yaml").read_text())
COEFFICIENTS = ("cl", "cd", "cs", "cmx", "cmy", "cmz")
LABELS = dict(cl="CL", cd="CD", cs="CS", cmx="CMx", cmy="CMy", cmz="CMz")
STYLE = {  # colour, marker per code; Python is the reference line
    "python": ("#257de0", None),
    "julia-main": ("#f47230", "o"),
    "julia-415": ("#00b894", "s"),
}
SETTINGS_LINE = {"matched": "-", "default": ":"}


def read_rows(paths):
    """Rows of every csv by (code, settings), each an array over the alpha sweep."""
    runs = {}
    for path in paths:
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                run = runs.setdefault((row["code"], row["settings"]), {"alpha": []})
                run["alpha"].append(float(row["alpha"]))
                for key in COEFFICIENTS:
                    run.setdefault(key, []).append(float(row[key]))
    return {
        key: {name: np.array(values) for name, values in run.items()}
        for key, run in runs.items()
    }


def print_tables(runs):
    """Coefficients at the single inflow, then each run's largest gap to Python."""
    alpha = CASE["inflow"]["alpha"]
    print(f"alpha {alpha} deg, beta {CASE['inflow']['beta']} deg")
    print("| code | settings | " + " | ".join(LABELS.values()) + " |")
    print("|---" * (len(COEFFICIENTS) + 2) + "|")
    for (code, settings), run in sorted(runs.items()):
        index = list(run["alpha"]).index(alpha)
        values = " | ".join(f"{run[key][index]:.7f}" for key in COEFFICIENTS)
        print(f"| {code} | {settings} | {values} |")
    print("\nlargest |julia - python| over the sweep, same settings")
    print("| code | settings | " + " | ".join(LABELS.values()) + " |")
    print("|---" * (len(COEFFICIENTS) + 2) + "|")
    for (code, settings), run in sorted(runs.items()):
        if code == "python":
            continue
        reference = runs[("python", settings)]
        values = " | ".join(
            f"{np.max(np.abs(run[key] - reference[key])):.1e}" for key in COEFFICIENTS
        )
        print(f"| {code} | {settings} | {values} |")


def plot_overlay(runs, path):
    """The six coefficients over alpha at the hand-matched settings, one panel each."""
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for axis, key in zip(axes.flat, COEFFICIENTS):
        for (code, settings), run in sorted(runs.items()):
            if settings != "matched":
                continue
            colour, marker = STYLE[code]
            axis.plot(
                run["alpha"],
                run[key],
                color=colour,
                marker=marker,
                markersize=6,
                linestyle="-" if marker is None else "none",
                linewidth=2,
                label=code,
            )
        axis.set_title(LABELS[key])
        axis.grid(color="#e0e0e0", linewidth=0.6)
    for axis in axes[1]:
        axis.set_xlabel("alpha [deg]")
    axes[0, 0].legend(frameon=False)
    figure.suptitle(
        f"V3 wing, beta {CASE['inflow']['beta']:g} deg, hand-matched settings"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def plot_difference(runs, path):
    """|Julia - Python| over alpha, one panel per coefficient, log scale."""
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for axis, key in zip(axes.flat, COEFFICIENTS):
        for (code, settings), run in sorted(runs.items()):
            if code == "python":
                continue
            colour, marker = STYLE[code]
            difference = np.abs(run[key] - runs[("python", settings)][key])
            axis.semilogy(
                run["alpha"],
                np.maximum(difference, 1e-16),
                color=colour,
                marker=marker,
                markersize=5,
                linewidth=1.5,
                linestyle=SETTINGS_LINE[settings],
                label=f"{code}, {settings}",
            )
        axis.set_title(f"|{LABELS[key]} julia - python|")
        axis.grid(color="#e0e0e0", linewidth=0.6)
    for axis in axes[1]:
        axis.set_xlabel("alpha [deg]")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def main(output, *paths):
    runs = read_rows(paths)
    print_tables(runs)
    plot_overlay(runs, Path(output) / "overlay.png")
    plot_difference(runs, Path(output) / "difference.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
