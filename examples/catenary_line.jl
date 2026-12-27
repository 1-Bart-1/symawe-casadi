# A rope of 10 m between two points 8 m apart, laid straight and let go: it falls into the
# shape of a hanging chain.

using CairoMakie, MakieControlPlots, SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("catenary_line.yml"), data("settings.yml"))
model = Model(system)
start!(model)
states = fly!(model, 200)

sag = 5 - minimum(evaluate(model, states[:, end], parameters(model), "pos")["pos"][3, :])
println("the rope sags $(round(sag; digits=3)) m")
figure = replay(model, states)
