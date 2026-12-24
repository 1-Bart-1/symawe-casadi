"""Build time and time per step of the V3 structure, grown two ways.

    python scripts/scaling.py <structure.yml> <settings.yml> <out_dir> lines|kites|beam [n ...]

`lines` splits every line into `n` segments: one coupled system that grows stiffer. `kites`
flies `n` copies of the kite side by side: independent blocks, so the curve is the cost of
evaluating elements alone. Where the two curves part, the time goes into the solve. `beam`
splits every tube of a beam kite into `n` Timoshenko elements: a structure that is large
because it is detailed.

The wing is held, so the bridle, the control unit and the tether hang from it in the wind;
every line takes its placed length as rest length. A wing of points is held at all of them,
a beam wing at the two bodies its frame takes its height from, so its tubes bend under the
lines' loads. Each refinement is written as a
structure document for the Julia side of the comparison and timed here: building the model
and steps of 0.05 s with the time a step spends in the
right-hand side, the Jacobian, the factorizations and the triangular solves. Times are CPU
seconds of this process.
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from symawe_casadi import Model, System

DT = 0.05
LINE_DAMPING = 0.01
N_STEPS = 3


def rows(document, block):
    """The rows of a `block` of a structure document as dictionaries by header."""
    table = document.get(block) or {"headers": [], "data": []}
    return [dict(zip(table["headers"], row)) for row in table["data"]]


def set_rows(document, block, changed):
    """Put `rows` that were changed, or given new columns, back in the document."""
    document[block] = {"headers": list(changed[0]) if changed else [],
                       "data": [list(row.values()) for row in changed]}


def held_wing_structure(document):
    """The kite with its wing held and every line relaxed at its placed length."""
    points, segments, bodies = (rows(document, k) for k in ("points", "segments", "bodies"))
    if any(point.get("tube") for point in points):
        top = [name for name, _ in rows(document, "wings")[0]["z_ref_points"][1]]
        held = {point["body"] for point in points if point["name"] in top}
        for body in bodies:
            body["fixed"] = body.get("fixed", False) or body["name"] in held
        set_rows(document, "bodies", bodies)
    else:
        wing = {name for strut in rows(document, "spanwise_stations") for name in strut["points"]}
        for point in points:
            point["fixed"] = point.get("fixed", False) or point["name"] in wing
        set_rows(document, "points", points)
    place = {point["name"]: np.array(point["pos_ENU"]) for point in points}
    for segment in segments:
        start, end = (place[name] for name in segment["points"])
        segment.update(rest_length=float(np.linalg.norm(end - start)), unit_damping=None,
                       damping_per_stiffness=LINE_DAMPING)
    set_rows(document, "segments", segments)
    return document


def copies(document, n, spacing=50.0):
    """`n` copies of a system without bodies, side by side `spacing` [m] apart, none touching
    another."""
    if n == 1:
        return document
    if rows(document, "bodies"):
        raise ValueError("copies of a kite with rigid bodies are not supported")
    label = lambda names, k: [f"{name}_{k}" for name in names]
    grown = {**document}
    for block in ("points", "segments", "pulleys", "tethers"):
        copied = []
        for k in range(n):
            for row in rows(document, block):
                copy = dict(row, name=f"{row['name']}_{k}")
                for key in {"points", "segments"} & set(row):
                    copy[key] = label(row[key], k)
                for key in {"start_point", "end_point"} & set(row):
                    copy[key] = f"{row[key]}_{k}"
                if "pos_ENU" in row:
                    copy["pos_ENU"] = (np.array(row["pos_ENU"]) + [0, k * spacing, 0]).tolist()
                copied.append(copy)
        set_rows(grown, block, copied)
    return grown


def grown_structure(document, settings, how, n):
    """The structure document of the held kite grown `n` times in one way, without its wing and
    winches."""
    system = System(json.dumps(document), settings)
    {"lines": system.split_lines, "beam": system.split_tubes, "kites": lambda n: None}[how](n)
    system.remove_wing()
    grown = yaml.safe_load(system.document(f"v3_{how}_{n}"))
    grown["winches"]["data"] = []
    if how == "kites":
        grown = copies(grown, n)
    return System(json.dumps(grown), settings)


def cpu_time(call):
    start = time.process_time()
    result = call()
    return result, time.process_time() - start


def measure(system):
    model, build = cpu_time(lambda: Model(system))
    p = model.parameters()
    model.start(model.state())
    _, first_step = cpu_time(lambda: model.step(p, DT))
    steps = [cpu_time(lambda: model.step(p, DT))[1] for _ in range(N_STEPS)]
    model.time()
    model.step(p, DT)
    seconds = {name: value for name, value in model.statistics.items() if "seconds" in name}
    return dict(states=model.n_states, build=build, first_step=first_step,
                step=float(np.median(steps)), **seconds)


def main(structure, settings, out_dir, how, *sizes):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    held = held_wing_structure(yaml.safe_load(Path(structure).read_text()))
    settings = Path(settings).read_text()
    with open(out_dir / f"scaling_python_{how}.csv", "w", newline="") as file:
        writer = None
        for n in map(int, sizes or (1, 3, 10, 30, 100, 300)):
            system = grown_structure(held, settings, how, n)
            system.write(out_dir / f"v3_{how}_{n}.yml", f"v3_{how}_{n}")
            row = dict(n=n, segments=len(system.names("segments")), **measure(system))
            writer = writer or csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
