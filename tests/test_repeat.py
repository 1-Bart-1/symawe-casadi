"""Calls give the same bits in every process, on whichever kind of core of the machine."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from symawe_casadi import VortexSettings
from test_aerodynamics import v3_with
from test_crosswind import placed


def digest(*arrays):
    """A hash of the bytes of the `arrays`."""
    whole = hashlib.sha256()
    for array in arrays:
        whole.update(np.ascontiguousarray(array, float).tobytes())
    return whole.hexdigest()


def calls():
    """A `digest` of what each call gives for the V3 kite put crosswind, each from there."""
    model = v3_with("continuous", VortexSettings())
    p = model.parameters(wind_ground=[[8.0, 0, 0]])
    start = placed(model)
    slopes = model.linearize(start, p)
    x, found = model.find_equilibrium(start, p, flying=True, turn_rate=0.144, rtol=1e-6)
    torque = np.zeros((5, model.shape("p.torque")[0]))
    simulated = model.copy().simulate(start, p, torque=torque, dt=0.01)
    model.start(start)
    flown = model.fly([p] * 5, 0.01)
    return {"linearize": digest(*(matrix.toarray() for matrix in slopes)),
            "find_equilibrium": digest(x, found.velocity, found.moment, found.steering_moment),
            "simulate": digest(simulated),
            "fly": digest(flown)}


def cores():
    """A core of each kind that the process may run on, kinds told apart by their caches; None
    twice, for any core, where they are of one kind or the system does not say."""
    kinds = {}
    for core in sorted(getattr(os, "sched_getaffinity", lambda _: [])(0)):
        caches = Path(f"/sys/devices/system/cpu/cpu{core}/cache").glob("index*")
        kind = frozenset((index / "level").read_text() + (index / "type").read_text()
                         + (index / "size").read_text() for index in caches)
        kinds.setdefault(kind, core)
    return list(kinds.values()) if len(kinds) > 1 else [None, None]


def begun_on(core):
    """What a new process calls first to run on the `core` alone, or None for any core."""
    return None if core is None else lambda: os.sched_setaffinity(0, {core})


def test_calls_give_the_same_bits_in_every_process_on_every_kind_of_core():
    runs = [subprocess.Popen([sys.executable, __file__], stdout=subprocess.PIPE, text=True,
                             env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                             preexec_fn=begun_on(core)) for core in cores()]
    first, *others = [json.loads(run.communicate()[0]) for run in runs]
    for other in others:
        assert other == first


if __name__ == "__main__":
    print(json.dumps(calls()))
