"""Fly the V3 kite here on the inputs of a SymbolicAWEModels.jl flight and compare the two.

    python scripts/fly_v3.py <run_dir> [out_dir]

`run_dir` holds what reference/julia/fly_v3.jl writes, as tests/data/v3 does. Both Python
flights start from the Julia run's settled state and take the segments' rest lengths of
every step from it, so the steering is the same. The first flies on the induced velocity
Julia's own VSM solved at every step; the second re-solves it with the CasADi VSM here. All
three flights go side by side to `out_dir`/v3_flight.npz, and the CPU and wall-clock time of
the second, built and flown, and of the first flight to `out_dir`/v3_timing_python.json.
"""

import time

PROCESS_START = (time.process_time(), time.perf_counter())

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from symawe_casadi import Model, io, vsm  # noqa: E402
from symawe_casadi.model import parameters_of, state_of  # noqa: E402
from symawe_casadi.replay import STATE, read_flight, replay  # noqa: E402
from symawe_casadi.simulate import Simulator  # noqa: E402

# VortexStepMethod settings of the V3 kite in V3Kite.jl: relaxation, tolerance, iterations
V3_VSM = vsm.Settings(relaxation=0.01, rtol=1e-6, max_iterations=5000)


def clocks():
    return np.array([time.process_time(), time.perf_counter()])


def elapsed(start):
    cpu, wall = clocks() - start
    return {"cpu": cpu, "wall": wall}


def timed_flight(system, run, julia):
    """Build the model and the VSM, and fly the manoeuvre with the VSM re-solved every
    step, timing each part."""
    start = clocks()
    model = Model(system)
    simulator = Simulator(model, run["dt"], run["tolerance"], run["tolerance"])
    refresh = vsm.Refresh(model, V3_VSM)
    build = elapsed(start)
    simulator.start(state_of(model, *(julia[key][0] for key in STATE)))
    states, steps = [simulator.x], []
    for rest_length in julia["rest_length"][1:]:
        start = clocks()
        p = refresh(states[-1], parameters_of(model, rest_length))
        states.append(simulator.step(p))
        steps.append(elapsed(start))
    other = {key: sum(step[key] for step in steps[1:]) for key in ("cpu", "wall")}
    timing = {"build": build, "first_step": steps[0], "other_steps": other,
              "states": int(model.x.numel()),
              "solver": {"method": "CVODE BDF, SuperLU_MT", **simulator.evaluations,
                         "abstol": run["tolerance"],
                         "reltol": run["tolerance"]},
              "vsm": {"panels": refresh.wing.n, "relaxation": V3_VSM.relaxation,
                      "rtol": V3_VSM.rtol}}
    outputs = [model.outputs(x=state, p=parameters_of(model, rest_length))
               for state, rest_length in zip(states, julia["rest_length"])]
    flight = {"pos": np.array([out["pos"].full().T for out in outputs]),
              "tension": np.array([out["tension"].full().ravel() for out in outputs])}
    return flight, timing


def main(run_dir, out_dir="results/v3"):
    loaded = elapsed(np.array(PROCESS_START))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system, run = io.read_run(run_dir)
    julia = read_flight(run_dir)
    own_vsm, timing = timed_flight(system, run, julia)
    model = Model(system)
    start = clocks()
    replayed = replay(model, run, julia)
    timing["flight_given_induced_velocity"] = elapsed(start)
    timing["load_packages"] = loaded
    np.savez(out_dir / "v3_flight.npz", time=julia["time"], steering=julia["steering"],
             julia_pos=julia["pos"], python_pos=replayed["pos"], python_vsm_pos=own_vsm["pos"],
             julia_tension=julia["tension"], python_tension=replayed["tension"],
             python_vsm_tension=own_vsm["tension"],
             point_names=np.array(system.points.names),
             segment_names=np.array(system.segments.names))
    (out_dir / "v3_timing_python.json").write_text(json.dumps(timing, indent=1))
    for name, flight in (("Julia's induced velocity", replayed), ("CasADi VSM", own_vsm)):
        end_gap = np.linalg.norm(flight["pos"][-1] - julia["pos"][-1], axis=1)
        print(f"{name}: final position gap max {end_gap.max():.3f} m, "
              f"mean {end_gap.mean():.3f} m")
    print(json.dumps(timing))


if __name__ == "__main__":
    main(*sys.argv[1:])
