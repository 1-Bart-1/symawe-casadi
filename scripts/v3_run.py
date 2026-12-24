"""The V3 kite as reference/julia/fly_v3.jl leaves it in a run directory: the structure
document, the settings, the conditions and the logged flight, of which a JSON file may be
gzipped."""

import json
from pathlib import Path

import numpy as np

from symawe_casadi import VortexSettings, read_system
from symawe_casadi.system import read_text

STATE = ("pos", "vel", "pulley_len", "pulley_vel", "tether_len", "winch_vel")
V3_VSM = VortexSettings(relaxation=0.01, rtol=1e-6, max_iterations=5000)
"VortexStepMethod settings of the V3 kite in V3Kite.jl"


def run_file(run_dir, name):
    """The file `name` of a run directory, or its gzipped copy where only that exists."""
    path = Path(run_dir) / name
    return path if path.exists() else path.with_name(name + ".gz")


def read_run(run_dir):
    """The kite system of a run, in its conditions, and those conditions."""
    conditions = run_file(run_dir, "v3_conditions.json")
    system = read_system(run_file(run_dir, "v3_structure.yml"),
                         run_file(run_dir, "v3_settings.yml"), conditions)
    return system, json.loads(read_text(conditions))


def read_flight(run_dir):
    """The logged flight of a run as arrays, one row per step."""
    log = json.loads(read_text(run_file(run_dir, "v3_flight.json")))
    return {key: np.array([entry[key] for entry in log], float) for key in log[0]}


def logged_state(model, flight, step):
    """The state of `model` that the `flight` logged at a `step`."""
    parts = {key: flight[key][step] for key in STATE}
    for key in ("pos", "vel"):
        parts[key] = parts[key][model.free_points]
    return model.state(**parts)


def logged_parameters(model, flight, step, wake=False):
    """The parameters of `model` with the rest lengths that the `flight` logged at a `step`
    and, with `wake`, its induced velocity and chord weights."""
    keys = ("rest_length", "induced_vel", "chord_weight") if wake else ("rest_length",)
    return model.parameters(**{key: flight[key][step] for key in keys})


def replay(model, run, flight, first=0, last=None, wake=False):
    """Positions [m] and segment tensions [N] of `model` flown from the logged state at step
    `first` to step `last`, in the conditions `run`.

    Each step flies on the rest lengths logged at its end and, with `wake`, on the induced
    velocity and chord weights logged at its start.
    """
    last = len(flight["time"]) - 1 if last is None else last
    x = logged_state(model, flight, first)
    parameters = [logged_parameters(model, flight, step, wake) for step in range(first, last)]
    for p, step in zip(parameters, range(first + 1, last + 1)):
        model.part(p, "p.rest_length")[:, 0] = flight["rest_length"][step]
    model.start(x, run["tolerance"], run["tolerance"])
    states = np.vstack([x, model.fly(parameters, run["dt"])])
    return positions_and_tensions(model, flight, states, first)


def positions_and_tensions(model, flight, states, first=0):
    """Positions [m] of all points and tensions [N] of all segments in the `states` after the
    steps of `flight` from `first` on."""
    outputs = [model.evaluate(x, logged_parameters(model, flight, step), "pos", "tension")
               for step, x in enumerate(states, first)]
    return {"pos": np.array([out["pos"] for out in outputs]),
            "tension": np.array([out["tension"][:, 0] for out in outputs])}
