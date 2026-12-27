# A winch that goes to a length set to it: the length's error asks for a speed, capped at
# `v_max`, and the speed's error for a motor torque on top of the load's and the friction's,
# so it has no integrator, does not wind up and does not overshoot. This law,
# `CascadedLengthWinch`, is one of the library's; `examples/own_laws` shows how a law of
# one's own is written, compiled and named in a document as this one is.

using CairoMakie, SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("custom_tape_winch.yml"), data("settings.yml"))
model = Model(system)
winch, tether = model.system.winches["winch"], model.system.tethers["main"]

dt = 0.02
times = dt .* (1:1500)
target = [time < 2 ? 50.0 : time < 15 ? 45.0 : 55.0 for time in times]
len, speed = zero(times), zero(times)
start!(model)
for (step, set_length) in enumerate(target)
    winch.set_length = set_length
    step!(model, dt)
    len[step], speed[step] = tether.length, winch.vel
end

figure = Figure(; size=(900, 600))
lengths = Axis(figure[1, 1]; ylabel="tether length [m]",
               title="winch that goes to a length at up to $(winch.v_max) m/s")
lines!(lengths, times, target; label="set", linestyle=:dash)
lines!(lengths, times, len; label="reached")
axislegend(lengths; position=:rb)
speeds = Axis(figure[2, 1]; xlabel="time [s]", ylabel="reel-out speed [m/s]")
hlines!(speeds, [winch.v_max, -winch.v_max]; color=:gray, linestyle=:dot)
lines!(speeds, times, speed)
figure
