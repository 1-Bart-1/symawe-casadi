"""Fly the V3 kite here on the inputs of a SymbolicAWEModels.jl flight and compare the two.

    python scripts/fly_v3.py <run_dir> [out_dir]

`run_dir` holds what reference/julia/fly_v3.jl writes, as tests/data/v3 does. Both Python
flights start from the Julia run's settled state and take the segments' rest lengths of
every step from it, so the steering is the same. The first flies on the induced velocity
Julia's own VSM solved at every step; the second re-solves it with the VSM here. All
three flights go side by side to `out_dir`/v3_flight.npz, and the CPU and wall-clock time of
the second, built and flown, and of the first flight to `out_dir`/v3_timing_python.json.
"""

import time

PROCESS_START = (time.process_time(), time.perf_counter())

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from symawe_casadi import Model  # noqa: E402
from v3_run import (V3_VSM, logged_parameters, logged_state,  # noqa: E402
                    positions_and_tensions, read_flight, read_run, replay)


def clocks():
    return np.array([time.process_time(), time.perf_counter()])


def elapsed(start):
    cpu, wall = clocks() - start
    return {"cpu": cpu, "wall": wall}


def timed_flight(system, run, julia):
    """Build the model with its circulation and fly the manoeuvre, timing each part."""
    start = clocks()
    model = Model(system, V3_VSM)
    build = elapsed(start)
    states, steps = [logged_state(model, julia, 0)], []
    model.start(states[0], run["tolerance"], run["tolerance"])
    for step in range(1, len(julia["time"])):
        start = clocks()
        states.append(model.step(logged_parameters(model, julia, step), run["dt"]))
        steps.append(elapsed(start))
    other = {key: sum(step[key] for step in steps[1:]) for key in ("cpu", "wall")}
    other["count"] = len(steps) - 1
    counts = {name: count for name, count in model.statistics.items() if "seconds" not in name}
    timing = {"build": build, "first_step": steps[0], "other_steps": other,
              "states": model.n_states,
              "solver": {"method": f"{model.run.solver}, sparse block LU", **counts,
                         "abstol": run["tolerance"], "reltol": run["tolerance"]},
              "vsm": {"panels": model.shape("alpha")[0], "relaxation": V3_VSM.relaxation,
                      "rtol": V3_VSM.rtol}}
    return positions_and_tensions(Model(system), julia, states), timing


def main(run_dir, out_dir="results/v3"):
    loaded = elapsed(np.array(PROCESS_START))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system, run = read_run(run_dir)
    julia = read_flight(run_dir)
    own_vsm, timing = timed_flight(system, run, julia)
    model = Model(system)
    start = clocks()
    replayed = replay(model, run, julia, wake=True)
    timing["flight_given_induced_velocity"] = elapsed(start)
    timing["load_packages"] = loaded
    np.savez(out_dir / "v3_flight.npz", time=julia["time"], steering=julia["steering"],
             julia_pos=julia["pos"], python_pos=replayed["pos"], python_vsm_pos=own_vsm["pos"],
             julia_tension=julia["tension"], python_tension=replayed["tension"],
             python_vsm_tension=own_vsm["tension"],
             point_names=np.array(system.names("points")),
             segment_names=np.array(system.names("segments")))
    (out_dir / "v3_timing_python.json").write_text(json.dumps(timing, indent=1))
    for name, flight in (("Julia's induced velocity", replayed), ("the VSM here", own_vsm)):
        end_gap = np.linalg.norm(flight["pos"][-1] - julia["pos"][-1], axis=1)
        print(f"{name}: final position gap max {end_gap.max():.3f} m, "
              f"mean {end_gap.mean():.3f} m")
    print(json.dumps(timing))


if __name__ == "__main__":
    main(*sys.argv[1:])
