# A mass of 1 kg on a spring of 4 m below a point that is held: let go where the spring is
# slack, it falls and comes to rest. The tension is logged, saved and read back.

using CairoMakie, MakieControlPlots, SymAWECasADi

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("hanging_mass.yml"), data("settings.yml"))
model = Model(system)
log = keep_log!(model, "tension")
start!(model)
states = fly!(model, 30)

log_file = joinpath(mktempdir(), "hanging_mass.json")
save_log(log_file, log)
tension = vec(load_log(log_file)["tension"])
height = model.system.points["mass"].pos[3]
println("the mass hangs at $(round(height; digits=3)) m, ",
        "the spring holds $(round(tension[end]; digits=2)) N")
figure = replay(model, states)
