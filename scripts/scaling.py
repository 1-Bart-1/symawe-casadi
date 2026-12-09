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
from symawe_casadi.refine import split_lines, split_tubes
from symawe_casadi.simulate import Simulator

DT = 0.05
TOLERANCE = 1e-6
LINE_DAMPING = 0.01
N_STEPS = 3


def held_wing_structure(structure, settings):
    """The kite with its wing held, no winch, and every line relaxed at its placed length."""
    system = io.read_structure(structure, settings)
    segs, points, bodies = system.segments, system.points, system.bodies
    if len(bodies):
        wing = []
        held = np.unique(points.body[system.wing.z_to > 0])
        bodies = replace(bodies, fixed=bodies.fixed | np.isin(np.arange(len(bodies)), held))
    else:
        wing = np.unique(np.r_[segs.src[~segs.has_drag], segs.dst[~segs.has_drag]])
    placed = np.linalg.norm(points.pos[segs.dst] - points.pos[segs.src], axis=1)
    no_winch = replace(system.winches, **{f: v[:0] for f, v in vars(system.winches).items()})
    return replace(
        system, wing=None, winches=no_winch, bodies=bodies,
        points=replace(points, fixed=points.fixed | np.isin(np.arange(len(points)), wing)),
        segments=replace(segs, rest_length=placed,
                         unit_damping=LINE_DAMPING * segs.unit_stiffness),
        tethers=replace(system.tethers,
                        length=np.array([placed[m].sum() for m in system.tethers.segments])))


def copies(system, n, spacing=50.0):
    """`n` copies of `system`, side by side `spacing` [m] apart, none touching another."""
    if n == 1:
        return system
    if len(system.bodies):
        raise ValueError("copies of a kite with rigid bodies are not supported")
    points, segs, pulleys = system.points, system.segments, system.pulleys
    n_points, n_segments = len(points), len(segs)
    shift = lambda k: points.pos + [0.0, k * spacing, 0.0]
    stack = lambda values: np.concatenate([values] * n)
    offset = lambda size, k: k * size
    names = lambda labels: [f"{label}_{k}" for k in range(n) for label in labels]
    return replace(
        system, wing=None,
        points=replace(points, names=names(points.names),
                       pos=np.vstack([shift(k) for k in range(n)]),
                       fixed=stack(points.fixed), extra_mass=stack(points.extra_mass),
                       area=stack(points.area), drag_coeff=stack(points.drag_coeff),
                       damping_b=stack(points.damping_b), body=stack(points.body),
                       tube=stack(points.tube)),
        segments=replace(segs, names=names(segs.names),
                         src=np.concatenate([segs.src + offset(n_points, k) for k in range(n)]),
                         dst=np.concatenate([segs.dst + offset(n_points, k) for k in range(n)]),
                         **{field: stack(getattr(segs, field)) for field in (
                             "rest_length", "diameter", "density", "unit_stiffness",
                             "unit_damping", "compression_frac", "compression_damping_frac",
                             "has_drag")}),
        pulleys=replace(pulleys, segments=np.vstack([pulleys.segments + offset(n_segments, k)
                                                     for k in range(n)]),
                        efficiency=stack(pulleys.efficiency), damping=stack(pulleys.damping),
                        friction_epsilon=stack(pulleys.friction_epsilon)),
        tethers=replace(system.tethers,
                        segments=[[s + offset(n_segments, k) for s in members]
                                  for k in range(n) for members in system.tethers.segments],
                        length=stack(system.tethers.length)),
    )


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


GROW = {"lines": split_lines, "kites": copies, "beam": split_tubes}


def main(structure, settings, out_dir, how, *sizes):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = held_wing_structure(structure, io.read_settings(settings))
    with open(out_dir / f"scaling_python_{how}.csv", "w", newline="") as file:
        writer = None
        for n in map(int, sizes or (1, 3, 10, 30, 100, 300)):
            system = io.without_wing(GROW[how](base, n))
            io.write_structure(system, out_dir / f"v3_{how}_{n}.yml", f"v3_{how}_{n}")
            row = dict(n=n, segments=len(system.segments), **measure(system))
            writer = writer or csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
