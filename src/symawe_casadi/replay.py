"""Flying a model on the inputs of a logged SymbolicAWEModels.jl flight."""

import json

import numpy as np

from . import io
from .model import parameters_of, state_of
from .simulate import Simulator

STATE = ("pos", "vel", "pulley_len", "pulley_vel", "tether_len", "winch_vel")


def read_flight(run_dir):
    """The logged flight of a run directory as arrays, one row per step."""
    with io.open_text(io.run_file(run_dir, "v3_flight.json")) as file:
        log = json.load(file)
    return {key: np.array([entry[key] for entry in log], float) for key in log[0]}


def replay(model, run, flight, first=0, last=None):
    """Positions [m] and segment tensions [N] of `model` flown from the logged state at step
    `first` to step `last`, each step on the logged rest lengths, in the conditions `run`.
    """
    last = len(flight["time"]) - 1 if last is None else last
    simulator = Simulator(model, run["dt"], run["tolerance"], run["tolerance"])
    x = state_of(model, *(flight[key][first] for key in STATE))
    parameters = [parameters_of(model, rest_length, induced_vel=run["induced_vel"])
                  for rest_length in flight["rest_length"][first:last + 1]]
    states = simulator.fly(x, parameters[1:])
    outputs = [model.outputs(x=state, p=p) for state, p in zip(states, parameters)]
    return {"pos": np.array([out["pos"].full().T for out in outputs]),
            "tension": np.array([out["tension"].full().ravel() for out in outputs])}
