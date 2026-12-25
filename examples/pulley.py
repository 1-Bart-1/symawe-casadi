"""A rope from one held point over a pulley to another, a mass hanging below the pulley, in a
wind of 10 m/s: the pulley runs along the rope to where both sides pull alike."""

from pathlib import Path

from symawe_casadi import Model, read_system

DATA = Path(__file__).parent / "data"

system = read_system(DATA / "pulley.yml", DATA / "settings.yml")
system.environment.wind_ground = [10.0, 0.0, 0.0]
model = Model(system)
model.run.abs_tol = model.run.rel_tol = 1e-3
log = model.keep_log("tension")
model.start()
states = model.fly(100)

tension = dict(zip(log.names("tension"), log["tension"][-1, :, 0]))
print(f"the rope pulls with {tension['seg1']:.3f} N on one side of the pulley "
      f"and {tension['seg2']:.3f} N on the other")
