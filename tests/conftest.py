import json

import numpy as np
import pytest

from symawe_casadi import Model, System

SETTINGS = {
    "system": {"g_earth": 9.81}, "tether": {"cd_tether": 0.958},
    "environment": {"wind_vec": [0, 0, 0], "profile_law": 0, "h_ref": 6.0, "alpha": 0.08,
                    "z0": 0.0002, "rho_0": 1.225, "temp_ref": 15.0, "height_gnd": 0.0},
    "kite": {"mass": 1.0},
    "winch": {"drum_radius": 0.1, "gear_ratio": 1.0, "inertia_total": 0.05, "f_coulomb": 0.0,
              "c_vf": 0.0},
}


def system_of(wind=(0, 0, 0), conditions=None, settings=None, **blocks):
    """The system of a structure document whose `blocks` are lists of rows by header, in the
    run's `conditions`, with `SETTINGS` or others."""
    settings = settings or SETTINGS
    document = {}
    for block, rows in blocks.items():
        headers = list(dict.fromkeys(header for row in rows for header in row))
        document[block] = {"headers": headers,
                           "data": [[row.get(header) for header in headers] for row in rows]}
    environment = {**settings["environment"], "wind_vec": list(wind)}
    return System(json.dumps(document), json.dumps({**settings, "environment": environment}),
                  conditions and json.dumps(conditions))


def rates(system, *fields, state=None, **parameters):
    """The `fields` of a system's model at its initial state but for the parts in `state`."""
    model = Model(system)
    return model.evaluate(model.state(**(state or {})), model.parameters(**parameters), *fields)


def hanging_line(n_segments, end_mass=10.0, stretch=1.01, wind=(0.0, 0.0, 0.0), **blocks):
    """A line of `n_segments` 1 m segments hanging from a fixed top, a mass at its end."""
    diameter = 0.004
    line = {"density": 724.0, "youngs_modulus": 1e5 / (np.pi / 4 * diameter**2)}
    return system_of(
        wind, materials=[dict(name="line", law="linear", parameters=line)],
        points=[dict(name=str(k), fixed=k == 0, pos_ENU=[0, 0, -stretch * k],
                     extra_mass=end_mass * (k == n_segments)) for k in range(n_segments + 1)],
        segments=[dict(name=str(k), points=[str(k), str(k + 1)], rest_length=1.0,
                       diameter=diameter, material="line", unit_damping=1e3)
                  for k in range(n_segments)], **blocks)


@pytest.fixture
def line():
    return hanging_line(10)
