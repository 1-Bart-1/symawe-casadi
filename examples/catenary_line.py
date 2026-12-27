"""A rope of 10 m between two points 8 m apart, laid straight and let go: it falls into the
shape of a hanging chain."""

from pathlib import Path

from symawe_casadi import Model, read_system

DATA = Path(__file__).parent / "data"

model = Model(read_system(DATA / "catenary_line.yml", DATA / "settings.yml"))
model.start()
states = model.fly(200)

sag = 5 - model.evaluate(states[-1], model.parameters(), "pos")["pos"][:, 2].min()
print(f"the rope sags {sag:.3f} m")
