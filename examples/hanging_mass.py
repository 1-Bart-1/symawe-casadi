"""A mass of 1 kg on a spring of 4 m below a point that is held: let go where the spring is
slack, it falls and comes to rest. The tension is logged, saved and read back."""

import tempfile
from pathlib import Path

from symawe_casadi import Model, load_log, read_system

DATA = Path(__file__).parent / "data"

model = Model(read_system(DATA / "hanging_mass.yml", DATA / "settings.yml"))
log = model.keep_log("tension")
model.start()
states = model.fly(30)

with tempfile.TemporaryDirectory() as folder:
    log.save(Path(folder) / "hanging_mass.json")
    tension = load_log(Path(folder) / "hanging_mass.json")["tension"].ravel()
height = model.system.points["mass"].pos[2]
print(f"the mass hangs at {height:.3f} m, the spring holds {tension[-1]:.2f} N")
