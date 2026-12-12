from pathlib import Path

import numpy as np

from symawe_casadi import Model, io
from symawe_casadi.replay import read_flight, replay

RUN = Path(__file__).parent / "data" / "v3"
RAMP = (60, 100)  # steps of 0.05 s: the steering ramp from 3 s to 5 s
TOLERANCE = 1e-7  # below Julia's 1e-6, so the gap left is Julia's integration error


def test_v3_kite_flies_through_the_steering_ramp_as_symbolicawemodels_does():
    system, run = io.read_run(RUN)
    julia = read_flight(RUN)
    first, last = RAMP
    python = replay(Model(system), dict(run, tolerance=TOLERANCE), julia, first, last)
    position_gap = np.linalg.norm(python["pos"] - julia["pos"][first:last + 1], axis=2)
    tension_gap = np.abs(python["tension"] - julia["tension"][first:last + 1])
    assert position_gap.max() < 1e-4
    assert tension_gap.max() < 0.1
