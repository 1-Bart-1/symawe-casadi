"""Plot the V3 flight of both sides from what scripts/fly_v3.py writes.

    python scripts/plot_v3_flight.py <v3_flight.npz> <out.png>

The kite is its control unit, the point the tether starts from; the tether force is that of
the tether's segment at the ground.
"""

import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIDES = {"julia": ("SymbolicAWEModels.jl", "#f47230", "-"),
         "python": ("Python + CasADi", "#257de0", "--")}
KITE, GROUND_SEGMENT = "1", "1_seg_6"


def main(flight, out):
    data = np.load(flight)
    time = data["time"]
    kite = list(data["point_names"]).index(KITE)
    ground = list(data["segment_names"]).index(GROUND_SEGMENT)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    (path, force), (steering, gap) = axes
    for side, (label, color, style) in SIDES.items():
        pos = data[f"{side}_pos"][:, kite]
        path.plot(pos[:, 1], pos[:, 2], style, color=color, lw=2, label=label)
        force.plot(time, data[f"{side}_tension"][:, ground], style, color=color, lw=2)
    steering.plot(time, data["steering"], color="#444444", lw=2)
    distance = np.linalg.norm(data["python_pos"] - data["julia_pos"], axis=2)
    gap.semilogy(time[1:], distance[1:, kite], color="#444444", lw=2, label="kite")
    gap.semilogy(time[1:], distance[1:].max(1), ":", color="#444444", lw=2,
                 label="farthest point")
    path.set(xlabel="crosswind y [m]", ylabel="height z [m]", title="kite path, from downwind")
    force.set(xlabel="time [s]", ylabel="tether force at the ground [N]")
    steering.set(xlabel="time [s]", ylabel="steering input [-]")
    gap.set(xlabel="time [s]", ylabel="position gap [m]", title="Python against Julia")
    path.legend(frameon=False)
    gap.legend(frameon=False)
    for ax in axes.flat:
        ax.grid(True, color="#e6e6e6", lw=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
