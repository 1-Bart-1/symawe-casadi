# From a tether to a kite in four steps, each a structure document with more in it than
# the one before: a tether with a mass at its end, a winch that reels it, a pulley beyond
# its end, and a rigid wing whose circulation is solved.

using SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
of_step(name) = read_system(data("tutorial_$name.yml"), data("settings.yml"))

# 1. A tether of twenty segments swings down from 80 degrees below the horizon.
tether = Model(of_step("tether"))
start!(tether)
fly!(tether, 80)

# 2. A winch reels it in with a torque of 20 N m.
winch = Model(of_step("winch"))
winch.system.winches["winch"].torque = -20.0
start!(winch)
fly!(winch, 80)
reeled_in = of_step("winch").tethers["main"].length - winch.system.tethers["main"].length

# 3. A rope runs from the mass over a pulley at the tether's end to a point that is held.
pulley = Model(of_step("pulley"))
pulley.system.winches["winch"].torque = -10.0
start!(pulley)
fly!(pulley, 80)

# 4. A rigid wing of three stations takes its panels and polars from the files of the
#    kite of two plates.
system = read_system(data("tutorial_wing.yml"), data("settings.yml");
                     aero_geometry=data("2plate_kite/aero_geometry.yaml"),
                     vsm_settings=data("2plate_kite/vsm_settings.yaml"))
wing = Model(system; vortex=VortexSettings(system))
println("the winch reeled in $(round(reeled_in; digits=2)) m; the model of the wing has ",
        "$(wing.n_states) states")
