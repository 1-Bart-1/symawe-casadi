"""What `reference/julia/agreement` recorded of SymbolicAWEModels.jl: the system of a recording,
and the state and response of its entries as this library names them."""

import gzip
import json
from pathlib import Path

import numpy as np

from convert_settings import convert
from symawe_casadi import Model, System, VortexSettings

RECORDINGS = Path(__file__).parent / "data" / "agreement"
NAMED = {"body_pos": "bodies", "body_vel": "bodies", "body_quat": "bodies",
         "body_omega": "bodies", "station_twist": "spanwise_stations",
         "station_twist_vel": "spanwise_stations"}
"The components whose names say which of them a part of the state holds"


def read_recording(name):
    return json.loads(gzip.decompress((RECORDINGS / f"{name}.json.gz").read_bytes()))


def recorded_system(recording, **conditions):
    """The system of a `recording`, in its conditions but for those given."""
    settings, structure, _ = convert(recording["settings"], recording["structure"])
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
    """The rates that SymbolicAWEModels.jl gave at an `entry`, as the fields `d.*` of `model`."""
    return {f"d.{key}": rows_of(model, recording, f"x.{key}", rate)
            for key, rate in entry["rates"].items() if len(rate)}


def gap(model, x, p, expected):
    """The largest difference of each of the `expected` fields from the model's at `x`, `p`,
    over the largest of its numbers."""
    found = model.evaluate(x, p, *expected)
    return {field: np.abs(found[field].reshape(np.shape(value)) - value).max()
            / max(np.abs(value).max(), 1e-300) for field, value in expected.items()}
