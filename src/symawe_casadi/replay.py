"""Flying a model on the inputs of a logged SymbolicAWEModels.jl flight."""

import json

import numpy as np

from . import io, vsm
from .model import parameters_of, state_of
from .simulate import Simulator

STATE = ("pos", "vel", "pulley_len", "pulley_vel", "tether_len", "winch_vel")
V3_VSM = vsm.Settings(relaxation=0.01, rtol=1e-6, max_iterations=5000)
"VortexStepMethod settings of the V3 kite in V3Kite.jl"


def read_flight(run_dir):
    """The logged flight of a run directory as arrays, one row per step."""
    with io.open_text(io.run_file(run_dir, "v3_flight.json")) as file:
        log = json.load(file)
    return {key: np.array([entry[key] for entry in log], float) for key in log[0]}


def replay(model, run, flight, first=0, last=None, refresh=None):
    """Positions [m] and segment tensions [N] of `model` flown from the logged state at step
    `first` to step `last`, in the conditions `run`.

    Each step flies on the rest lengths logged at its end and on the wing's induced velocity
    and chord weights logged at its start, or on what `refresh` solves for at that state.
    """
    last = len(flight["time"]) - 1 if last is None else last
    simulator = Simulator(model.network, run["dt"], run["tolerance"], run["tolerance"])
    x = state_of(model, *(flight[key][first] for key in STATE))
    parameters = [parameters_of(model, flight["rest_length"][k + 1],
                                induced_vel=flight["induced_vel"][k],
                                chord_weight=flight["chord_weight"][k])
                  for k in range(first, last)]
    states = simulator.fly(x, parameters, refresh)
    outputs = [model.outputs(x=state, p=parameters_of(model, rest_length))
               for state, rest_length in zip(states, flight["rest_length"][first:last + 1])]
    return {"pos": np.array([out["pos"].full().T for out in outputs]),
            "tension": np.array([out["tension"].full().ravel() for out in outputs])}
