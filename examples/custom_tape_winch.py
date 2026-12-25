"""A winch that goes to a length set to it: the length's error asks for a speed, capped at
`v_max`, and the speed's error for a motor torque on top of the load's and the friction's, so
it has no integrator, does not wind up and does not overshoot. This law,
`CascadedLengthWinch`, is one of the library's; `examples/own_laws` shows how a law of one's
own is written, compiled and named in a document as this one is."""

from pathlib import Path

import numpy as np

from symawe_casadi import Model, read_system

DATA = Path(__file__).parent / "data"

model = Model(read_system(DATA / "custom_tape_winch.yml", DATA / "settings.yml"))
winch, tether = model.system.winches["winch"], model.system.tethers["main"]

DT = 0.02
times = DT * np.arange(1, 1501)
target = np.where(times < 2, 50.0, np.where(times < 15, 45.0, 55.0))
length, speed = np.zeros_like(times), np.zeros_like(times)
model.start()
for step, set_length in enumerate(target):
    winch.set_length = set_length
    model.step(DT)
    length[step], speed[step] = tether.length, winch.vel
print(f"the tether is {length[times < 15][-1]:.2f} m long after 15 s and {length[-1]:.2f} m "
      f"after 30 s, reeled at up to {abs(speed).max():.2f} m/s")
