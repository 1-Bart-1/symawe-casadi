"""Split the CPU time of the V3 kite's steps by what they do.

    python scripts/profile_v3.py <run_dir> <out.json> [n_steps]

`run_dir` holds what reference/julia/fly_v3.jl writes, as tests/data/v3 does. The flight
starts from the Julia run's settled state and takes the segments' rest lengths of every step
from it, as scripts/fly_v3.py does, with the VSM re-solved every step. `out.json` gets the CPU
milliseconds per step in every part; scripts/plot_profile.py draws them.
"""

import json
import sys
import time
from pathlib import Path

from symawe_casadi import Model, io, vsm
from symawe_casadi.model import parameters_of, state_of
from symawe_casadi.replay import STATE, V3_VSM, read_flight
from symawe_casadi.simulate import Simulator


def main(run_dir, out, n_steps=400):
    system, run = io.read_run(run_dir)
    julia = read_flight(run_dir)
    model = Model(system)
    simulator = Simulator(model.network, run["dt"], run["tolerance"], run["tolerance"])
    simulator.compiled.timed = 1
    refresh = vsm.Refresh(model, V3_VSM)
    parameters = [parameters_of(model, rest_length)
                  for rest_length in julia["rest_length"][1:int(n_steps) + 1]]
    simulator.start(state_of(model, *(julia[key][0] for key in STATE)))
    start = time.process_time()
    for p in parameters:
        simulator.step(p, refresh)
    total = time.process_time() - start
    seconds = simulator.cpu_seconds
    flight = seconds.pop("flight")
    solve = seconds.pop("factorization") + seconds.pop("triangular solves")
    split = {"Python": total - flight, "linear solve": solve, **seconds,
             "integrator, other": flight - solve - sum(seconds.values())}
    split = {part: 1000 * value / len(parameters) for part, value in split.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(split, indent=1))
    print(f"{sum(split.values()):.2f} ms", split, simulator.evaluations)


if __name__ == "__main__":
    main(*sys.argv[1:])
