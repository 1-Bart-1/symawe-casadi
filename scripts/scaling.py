"""Build time and time per step of the V3 structure with its lines split ever finer.

    python scripts/scaling.py <structure.yml> <settings.yml> <out_dir> [parts ...]

The wing is held fixed, so the bridle, the control unit and the tether hang from it in the
wind; every line takes its placed length as rest length. Each refinement is written as a
structure document for the Julia side of the comparison and timed here: building the model,
building the integrator, one right-hand side and Jacobian evaluation, and steps of 0.05 s.
Times are CPU seconds of this process.
"""

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from symawe_casadi import Model, io
from symawe_casadi.refine import split_lines
from symawe_casadi.simulate import Simulator

DT = 0.05
TOLERANCE = 1e-6
LINE_DAMPING = 0.01
N_STEPS = 10


def held_wing_structure(structure, settings):
    """The kite with its wing points fixed and every line relaxed at its placed length."""
    system = io.read_structure(structure, settings)
    segs, points = system.segments, system.points
    wing = np.unique(np.r_[segs.src[~segs.has_drag], segs.dst[~segs.has_drag]])
    placed = np.linalg.norm(points.pos[segs.dst] - points.pos[segs.src], axis=1)
    return replace(
        system, wing=None,
        points=replace(points, fixed=points.fixed | np.isin(np.arange(len(points)), wing)),
        segments=replace(segs, rest_length=placed,
                         unit_damping=LINE_DAMPING * segs.unit_stiffness),
        tethers=replace(system.tethers,
                        length=np.array([placed[m].sum() for m in system.tethers.segments])))


def cpu_time(call):
    start = time.process_time()
    result = call()
    return result, time.process_time() - start


def evaluation_time(function, x, p, repeats):
    buffer, run = function.buffer()
    for k, value in enumerate((x, p)):
        buffer.set_arg(k, memoryview(np.ascontiguousarray(value)))
    out = np.zeros(function.nnz_out(0))
    buffer.set_res(0, memoryview(out))
    run()
    return cpu_time(lambda: [run() for _ in range(repeats)])[1] / repeats


def measure(system):
    model, t_model = cpu_time(lambda: Model(system))
    simulator, t_integrator = cpu_time(lambda: Simulator(model, DT, TOLERANCE, TOLERANCE))
    x, p = model.initial_state(), model.initial_parameters()
    repeats = max(3, 200_000 // model.x.numel())
    t_rhs = evaluation_time(model.rhs, x, p, repeats)
    t_jacobian = evaluation_time(model.jacobian, x, p, max(3, repeats // 10))
    x, t_first = cpu_time(lambda: simulator.step(x, p))
    steps = []
    for _ in range(N_STEPS):
        x, t_step = cpu_time(lambda: simulator.step(x, p))
        steps.append(t_step)
    return dict(states=model.x.numel(), build=t_model + t_integrator, rhs=t_rhs,
                jacobian=t_jacobian, first_step=t_first, step=float(np.median(steps)),
                solver_steps=simulator.integrator.stats()["nsteps"])


def main(structure, settings, out_dir, *parts):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = held_wing_structure(structure, io.read_settings(settings))
    with open(out_dir / "scaling_python.csv", "w", newline="") as file:
        writer = None
        for n_parts in map(int, parts or (1, 3, 10, 30, 100, 300)):
            system = split_lines(base, n_parts)
            io.write_structure(system, out_dir / f"v3_lines_{n_parts}.yml", f"v3_lines_{n_parts}")
            row = dict(parts=n_parts, segments=len(system.segments), **measure(system))
            writer = writer or csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
