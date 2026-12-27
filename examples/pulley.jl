# A rope from one held point over a pulley to another, a mass hanging below the pulley, in
# a wind of 10 m/s: the pulley runs along the rope to where both sides pull alike.

using CairoMakie, MakieControlPlots, SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("pulley.yml"), data("settings.yml"))
system.environment.wind_ground = [10.0, 0.0, 0.0]
model = Model(system)
model.run.abs_tol = model.run.rel_tol = 1e-3
log = keep_log!(model, "tension")
start!(model)
states = fly!(model, 100)

tension = Dict(zip(column_names(log, "tension"), log["tension"][1, :, end]))
println("the rope pulls with $(round(tension["seg1"]; digits=3)) N on one side of the ",
        "pulley and $(round(tension["seg2"]; digits=3)) N on the other")
figure = replay(model, states)
