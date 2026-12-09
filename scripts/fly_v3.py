"""Fly the V3 kite here on the inputs of a SymbolicAWEModels.jl flight and compare the two.

    python scripts/fly_v3.py <run_dir> [out_dir]

`run_dir` holds what reference/julia/fly_v3.jl writes, as tests/data/v3 does. The flight
starts from the Julia run's settled state and takes the segments' rest lengths of every
step from it, so the steering is the same; both flights go side by side to
`out_dir`/v3_flight.npz.
"""

import sys
import time
from pathlib import Path

import numpy as np

from symawe_casadi import Model, io
from symawe_casadi.replay import read_flight, replay


def main(run_dir, out_dir="results/v3"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system, run = io.read_run(run_dir)
    julia = read_flight(run_dir)
    start = time.process_time()
    model = Model(system)
    build = time.process_time() - start
    start = time.process_time()
    python = replay(model, run, julia)
    flight = time.process_time() - start
    np.savez(out_dir / "v3_flight.npz", time=julia["time"], steering=julia["steering"],
             julia_pos=julia["pos"], python_pos=python["pos"],
             julia_tension=julia["tension"], python_tension=python["tension"],
             point_names=np.array(system.points.names),
             segment_names=np.array(system.segments.names))
    end_gap = np.linalg.norm(python["pos"][-1] - julia["pos"][-1], axis=1)
    print(f"build {build:.2f} s, flight {flight:.2f} s CPU; "
          f"final position gap max {end_gap.max():.3f} m, mean {end_gap.mean():.3f} m")


if __name__ == "__main__":
    main(*sys.argv[1:])
