"""From a tether to a kite in four steps, each a structure document with more in it than the
one before: a tether with a mass at its end, a winch that reels it, a pulley beyond its end,
and a rigid wing whose circulation is solved."""

from pathlib import Path

from symawe_casadi import Model, VortexSettings, read_system

DATA = Path(__file__).parent / "data"


def of_step(name, **files):
    """The system of a step of the tutorial."""
    return read_system(DATA / f"tutorial_{name}.yml", DATA / "settings.yml", **files)


# 1. A tether of twenty segments swings down from 80 degrees below the horizon.
tether = Model(of_step("tether"))
tether.start()
tether.fly(80)

# 2. A winch reels it in with a torque of 20 N m.
winch = Model(of_step("winch"))
winch.system.winches["winch"].torque = -20.0
winch.start()
winch.fly(80)
reeled_in = of_step("winch").tethers["main"].length - winch.system.tethers["main"].length

# 3. A rope runs from the mass over a pulley at the tether's end to a point that is held.
pulley = Model(of_step("pulley"))
pulley.system.winches["winch"].torque = -10.0
pulley.start()
pulley.fly(80)

# 4. A rigid wing of three stations takes its panels and polars from the files of the kite
#    of two plates.
system = of_step("wing", aero_geometry=DATA / "2plate_kite" / "aero_geometry.yaml",
                 vsm_settings=DATA / "2plate_kite" / "vsm_settings.yaml")
wing = Model(system, VortexSettings(of=system))
print(f"the winch reeled in {reeled_in:.2f} m; the model of the wing has {wing.n_states} "
      "states")
