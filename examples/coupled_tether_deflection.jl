# A line of 8.2 m between two held points 8 m above each other in a wind of 5 m/s, without
# gravity: the drag of the air alone bends it.

using CairoMakie, MakieControlPlots, SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("tether_deflection.yml"), data("settings.yml"))
system.environment.wind_ground = [5.0, 0.0, 0.0]
system.environment.g = 0.0
model = Model(system)
model.run.abs_tol = model.run.rel_tol = 1e-8
start!(model)
states = fly!(model, 800)

deflection = maximum(part(model, states[:, end], "x.pos")[1, :])
println("the wind bends the line $(round(deflection; digits=3)) m downwind")
figure = replay(model, states)
