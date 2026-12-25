"""Split the CPU time of the V3 kite's steps by what they do.

    python scripts/profile_v3.py <run_dir> <out.json> [n_steps]

`run_dir` holds what reference/julia/fly_v3.jl writes, as tests/data/v3 does. The flight
starts from the Julia run's settled state and takes the segments' rest lengths of every step
from it, as scripts/fly_v3.py does, with the circulation re-solved every step. `out.json` gets
the CPU milliseconds per step in every part; scripts/plot_profile.py draws them.
"""

import json
import sys
import time
from pathlib import Path

from symawe_casadi import Model
from v3_run import V3_VSM, logged_parameters, logged_state, read_flight, read_run


def main(run_dir, out, n_steps=400):
    system, run = read_run(run_dir)
    julia = read_flight(run_dir)
    model = Model(system, V3_VSM)
    parameters = [logged_parameters(model, julia, step)
                  for step in range(1, int(n_steps) + 1)]
    model.time()
    model.start(logged_state(model, julia, 0), run["tolerance"], run["tolerance"])
    start = time.process_time()
    for p in parameters:
        model.step(p, run["dt"])
    total = time.process_time() - start
    taken = model.statistics
    split = {"Python": total - taken["total_seconds"],
             "linear solve": taken["factorization_seconds"] + taken["solve_seconds"],
             "right-hand side": taken["right_hand_side_seconds"],
             "Jacobian": taken["jacobian_seconds"], "VSM": taken["circulation_seconds"]}
    split["integrator, other"] = total - sum(split.values())
    split = {part: 1000 * value / len(parameters) for part, value in split.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(split, indent=1))
    print(f"{sum(split.values()):.2f} ms", split, taken)


if __name__ == "__main__":
    main(*sys.argv[1:])
