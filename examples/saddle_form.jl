# A net of springs in a square frame whose corners lie alternately high and low: let go
# from a flat start without gravity, it draws itself into a saddle.

using CairoMakie, LinearAlgebra, MakieControlPlots, SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("saddle_form.yml"), data("settings.yml"))
system.environment.g = 0.0
model = Model(system)
start!(model)
states = fly!(model, 100)

moved = part(model, states[:, end], "x.pos") - part(model, state(model), "x.pos")
displacement = norm.(eachcol(moved))
println("the free nodes moved $(round(maximum(displacement); digits=4)) m at most, ",
        "$(round(sum(displacement) / length(displacement); digits=4)) m in the mean")
figure = replay(model, states)
