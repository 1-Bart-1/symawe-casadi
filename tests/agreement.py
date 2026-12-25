"""What `reference/julia/agreement` recorded of SymbolicAWEModels.jl: the system of a recording,
and the state and response of its entries as this library names them."""

import gzip
import json
from pathlib import Path

import numpy as np

from symawe_casadi import Model, System, VortexSettings
from symawe_casadi.convert_settings import convert

RECORDINGS = Path(__file__).parent / "data" / "agreement"
NAMED = {"body_pos": "bodies", "body_vel": "bodies", "body_quat": "bodies",
         "body_omega": "bodies", "station_twist": "spanwise_stations",
         "station_twist_vel": "spanwise_stations"}
"The components whose names say which of them a part of the state holds"


def read_recording(name):
    return json.loads(gzip.decompress((RECORDINGS / f"{name}.json.gz").read_bytes()))


def recorded_system(recording, **conditions):
    """The system of a `recording`, in its conditions but for those given."""
    given = recording["settings"]
    # a wind that is the same at every height has no reference height or roughness
    environment = {key: value for key, value in given["environment"].items()
                   if value or key not in ("h_ref", "z0")}
    settings, structure, _ = convert({**given, "environment": environment},
                                     recording["structure"])
    return System(json.dumps(structure), json.dumps(settings),
                  json.dumps({**recording["conditions"], **conditions}))


def recorded_model(recording, vortex=True, **conditions):
    """The model of a `recording`'s system, which solves its circulation as recorded unless
    `vortex` is False."""
    settings = recording.get("vortex") if vortex else None
    return Model(recorded_system(recording, **conditions),
                 settings and VortexSettings(**settings))


def rows_of(model, recording, field, values):
    """The rows of the recorded `values`, one per component, that the model's `field` holds."""
    values, key = np.asarray(values, float), field.split(".")[1]
    if key in ("pos", "vel"):
        return values[model.free_points]
    if key in NAMED:
        names = recording["names"][NAMED[key]]
        return values[[names.index(name) for name in model.names(field)]]
    return values


def recorded_state(model, recording, entry):
    """The state of `model` that the `entry` of a recording's log holds."""
    parts = {field[2:]: rows_of(model, recording, field, entry[field[2:]])
             for field in model.fields if field.startswith("x.")}
    return model.state(**parts)


def recorded_rates(model, recording, entry):
    """The rates that SymbolicAWEModels.jl gave at an `entry`, as the fields `d.*` of `model`
    that have rows."""
    rates = {f"d.{key}": rows_of(model, recording, f"x.{key}", rate)
             for key, rate in entry["rates"].items()}
    return {field: rate for field, rate in rates.items() if rate.size}


def gap(model, x, p, expected):
    """The largest difference of each of the `expected` fields from the model's at `x`, `p`,
    over the largest of its numbers."""
    found = model.evaluate(x, p, *expected)
    return {field: np.abs(found[field].reshape(np.shape(value)) - value).max()
            / max(np.abs(value).max(), 1e-300) for field, value in expected.items()}


def entries(recording):
    """The entries of a recording's log by the step they were taken after."""
    return {entry["step"]: entry for entry in recording["log"]}


def recorded_parameters(model, recording, step, wake=None):
    """The parameters of `model` on the tape lengths after a `step` of a recorded flight and,
    with `wake`, on the induced velocity and chord weights logged after that step."""
    log, tapes = entries(recording), recording["tapes"]
    p = model.parameters(rest_length=log[0]["rest_length"])
    model.part(p, "p.rest_length")[tapes["segments"], 0] = tapes["rest_length"][step]
    if wake is not None:
        model.part(p, "p.induced_vel")[:] = log[wake]["induced_vel"]
        model.part(p, "p.chord_weight")[:, 0] = log[wake]["chord_weight"]
    return p


def flown(model, recording, first, last, wake=False):
    """Positions [m] of all points and tensions [N] of all segments of `model` after each step
    of the recorded flight from `first` to `last`, flown from the state recorded at `first`.

    Each step flies on the tape lengths at its end and, with `wake`, on the wake logged at its
    start."""
    x = recorded_state(model, recording, entries(recording)[first])
    parameters = [recorded_parameters(model, recording, step + 1, step if wake else None)
                  for step in range(first, last)]
    model.start(x, recording["tolerance"], recording["tolerance"])
    states = np.vstack([x, model.fly(parameters, recording["dt"])])
    found = [model.evaluate(x, recorded_parameters(model, recording, step), "pos", "tension")
             for step, x in enumerate(states, first)]
    return {"pos": np.array([out["pos"] for out in found]),
            "tension": np.array([out["tension"][:, 0] for out in found])}


def flight_gap(recording, flight, first):
    """The steps from `first` on that a recording kept, and at each the largest distance [m] of
    a point and the largest difference [N] of a tension between a `flight` and the recording."""
    log = entries(recording)
    steps = [step for step in range(first, first + len(flight["pos"])) if step in log]
    place = [np.linalg.norm(flight["pos"][step - first] - log[step]["pos"], axis=1).max()
             for step in steps]
    tension = [np.abs(flight["tension"][step - first] - log[step]["tension"]).max()
               for step in steps]
    return np.array(steps), np.array(place), np.array(tension)


def given_parameters(model, recording, entry=None, air=True):
    """The parameters of `model` with the winch control and the loads that a recording was made
    under and, with an `entry` of its log that holds them, the wake logged there and the `air`
    its points carried along."""
    p = model.parameters()
    if "control" in recording:
        cascaded = "cascaded" in recording["structure"]["metadata"]["name"]
        model.part(p, "p.winch_set_length" if cascaded else "p.torque")[:] = recording["control"]
    if "tip_force" in recording:
        model.row(p, "p.body_external_force", "tip")[:] = recording["tip_force"]
        model.row(p, "p.body_external_moment_b", "tip")[:] = recording["tip_moment"]
    if entry and "induced_vel" in entry:
        model.part(p, "p.induced_vel")[:] = entry["induced_vel"]
        model.part(p, "p.chord_weight")[:, 0] = entry["chord_weight"]
    if entry and air and "carried_air" in entry:
        model.part(p, "p.apparent_mass")[:, 0] = entry["carried_air"]
    return p


def flown_states(model, recording):
    """The states of `model` after each step of a recording's log, from its first entry."""
    log = recording["log"]
    model.start(recorded_state(model, recording, log[0]), recording["tolerance"],
                recording["tolerance"])
    p = given_parameters(model, recording)
    return model.fly([p] * (len(log) - 1), recording["dt"])
