import json
from pathlib import Path

import pytest

from symawe_casadi import Model, System, VortexSettings
from symawe_casadi.system import read_text
from v3_run import logged_state, read_flight, run_file

RUN = Path(__file__).parent / "data" / "v3"
CIRCULATION = VortexSettings(relaxation=0.01, rtol=1e-12, max_iterations=20000)


def v3_with(aero_mode, vortex=CIRCULATION, **more):
    """The model of the V3 kite, its aerodynamics in the mode `aero_mode`, with `more`
    conditions."""
    texts = [read_text(run_file(RUN, f"v3_{name}"))
             for name in ("structure.yml", "settings.yml", "conditions.json")]
    conditions = {**json.loads(texts[2]), "aero_mode": aero_mode, **more}
    return Model(System(*texts[:2], json.dumps(conditions)), vortex)


@pytest.fixture(scope="module")
def flight():
    return read_flight(RUN)


def at_step(model, flight, step=250):
    return (logged_state(model, flight, step),
            model.parameters(rest_length=flight["rest_length"][step]))
