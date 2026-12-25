"""A kite of two plates as a wing of points, its circulation solved at every step, steered
into a turn by shortening one steering line and lengthening the other."""

import time
from pathlib import Path

import numpy as np

from symawe_casadi import Model, VortexSettings, read_project

SIM_TIME = 10.0  # [s]
RAMP_TIME = 2.0  # [s]
STEERING_MAGNITUDE = 0.1  # [m]
DT = 0.05  # [s]

system = read_project(Path(__file__).parent / "data" / "2plate_kite" / "system.yaml")
system.environment.g = 0.0
system.winches["main_winch"].brake = True
model = Model(system, VortexSettings(of=system))
left = model.system.segments["kcu_steering_left"]
right = model.system.segments["kcu_steering_right"]
rest_left, rest_right = left.rest_length, right.rest_length

log = model.keep_log("elevation", "azimuth", "heading", "winch_force")
model.start(model.find_steady_state(model.state(), model.parameters(), dt=DT))
states = np.zeros((round(SIM_TIME / DT), model.n_states))
began = time.perf_counter()
for step in range(len(states)):
    steering = STEERING_MAGNITUDE * min((step + 1) * DT / RAMP_TIME, 1)
    left.rest_length = rest_left - steering
    right.rest_length = rest_right + steering
    states[step] = model.step(DT)
elapsed = time.perf_counter() - began
heading = log["heading"].ravel()
print(f"{SIM_TIME / elapsed:.1f} times as fast as real time, "
      f"{1e3 * elapsed / len(states):.2f} ms a step; the heading ends at {heading[-1]:.2f} rad")
