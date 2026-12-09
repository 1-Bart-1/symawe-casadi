"""Fly the V3 kite here on the inputs of a SymbolicAWEModels.jl flight and compare the two.

    python scripts/fly_v3.py <data_dir> <settings.yml> [out_dir]

`data_dir` holds what reference/julia/fly_v3.jl writes: v3_structure.yml,
v3_conditions.json and v3_flight.json. This flight starts from the Julia run's settled
state and takes the segments' rest lengths of every step from it, so the steering is the
same; it writes both flights side by side to `out_dir`/v3_flight.npz.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from symawe_casadi import Model, io
from symawe_casadi.model import parameters_of, state_of
from symawe_casadi.simulate import Simulator


def read_flight(path):
    """The logged Julia flight as arrays, one row per step."""
    with open(path) as file:
        log = json.load(file)
    return {key: np.array([entry[key] for entry in log], float) for key in log[0]}


def fly(data_dir, settings):
    data_dir = Path(data_dir)
    system, run = io.read_run(data_dir / "v3_structure.yml", io.read_settings(settings),
                              data_dir / "v3_conditions.json")
    julia = read_flight(data_dir / "v3_flight.json")
    start = time.process_time()
    model = Model(system)
    simulator = Simulator(model, run["dt"], run["tolerance"], run["tolerance"])
    build = time.process_time() - start
    x = state_of(model, *(julia[key][0] for key in ("pos", "vel", "pulley_len",
                                                    "pulley_vel", "tether_len", "winch_vel")))
    parameters = [parameters_of(model, rest_length, induced_vel=run["induced_vel"])
                  for rest_length in julia["rest_length"][1:]]
    start = time.process_time()
    states = simulator.fly(x, parameters)
    flight = time.process_time() - start
    outputs = [model.outputs(x=s, p=p) for s, p in zip(states, [parameters[0]] + parameters)]
    python = {"pos": np.array([o["pos"].full().T for o in outputs]),
              "tension": np.array([o["tension"].full().ravel() for o in outputs])}
    return system, julia, python, dict(build=build, flight=flight)


def main(data_dir, settings, out_dir="results/v3"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system, julia, python, times = fly(data_dir, settings)
    np.savez(out_dir / "v3_flight.npz", time=julia["time"], steering=julia["steering"],
             julia_pos=julia["pos"], python_pos=python["pos"],
             julia_tension=julia["tension"], python_tension=python["tension"],
             point_names=np.array(system.points.names),
             segment_names=np.array(system.segments.names))
    end_gap = np.linalg.norm(python["pos"][-1] - julia["pos"][-1], axis=1)
    print(f"build {times['build']:.2f} s, flight {times['flight']:.2f} s CPU; "
          f"final position gap max {end_gap.max():.3f} m, mean {end_gap.mean():.3f} m")


if __name__ == "__main__":
    main(*sys.argv[1:])
