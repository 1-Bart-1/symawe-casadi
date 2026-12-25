# What a start costs: the seconds to read the V3 kite, to build its model, to fly the
# first step and to fly one more. Run it in a new process, `julia examples/cold_start.jl`,
# for the cost of a cold start. The library is compiled ahead, so there is no inference
# to wait for as in SymbolicAWEModels.jl's `cold_start_inference.jl`: what is left is
# Julia compiling the calls of this script.

using SymAWECasADi

project = joinpath(@__DIR__, "..", "tests", "data", "v3", "system.yaml")
seconds = (; read=(@elapsed system = read_project(project)),
           build=(@elapsed model = Model(system; vortex=VortexSettings(system))),
           first_step=(@elapsed (start!(model); step!(model))),
           next_step=(@elapsed step!(model)))
println(join(("$name $(round(taken; digits=3)) s" for (name, taken) in pairs(seconds)),
             ", "))
