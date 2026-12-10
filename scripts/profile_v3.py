"""Fly the V3 kite for some steps with the CasADi VSM re-solved every step, for a profiler.

    py-spy record --native --format raw -o <stacks.txt> -- \
        python scripts/profile_v3.py <run_dir> [n_steps]

`run_dir` holds what reference/julia/fly_v3.jl writes, as tests/data/v3 does. The flight
starts from the Julia run's settled state and takes the segments' rest lengths of every step
from it, as scripts/fly_v3.py does. Everything the flight runs is under the `fly` frame;
scripts/plot_profile.py splits those samples by what they were doing. It prints the flight's
CPU milliseconds per step.
"""

import sys
import time

from symawe_casadi import Model, io, vsm
from symawe_casadi.model import parameters_of, state_of
from symawe_casadi.replay import STATE, read_flight
from symawe_casadi.simulate import Simulator

V3_VSM = vsm.Settings(relaxation=0.01, rtol=1e-6, max_iterations=5000)


def main(run_dir, n_steps=100):
    system, run = io.read_run(run_dir)
    julia = read_flight(run_dir)
    model = Model(system)
    simulator = Simulator(model, run["dt"], run["tolerance"], run["tolerance"])
    refresh = vsm.Refresh(model, V3_VSM)
    parameters = [parameters_of(model, rest_length)
                  for rest_length in julia["rest_length"][1:int(n_steps) + 1]]
    start = time.process_time()
    simulator.fly(state_of(model, *(julia[key][0] for key in STATE)), parameters, refresh)
    print(f"{1000 * (time.process_time() - start) / len(parameters):.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
