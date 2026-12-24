# How the library scales with the size of a model: the V3 kite with each of its lines in
# 1, 2 and 4 segments, the time to build the model, to evaluate its rate once and to fly
# a step of 0.05 s. The library has one backend, so there is one column where
# SymbolicAWEModels.jl compares two.

using SymAWECasADi

project = joinpath(@__DIR__, "..", "tests", "data", "v3", "system.yaml")

"""States, and seconds to build, to evaluate the rate and to step, lines in `n_parts`."""
function measured(n_parts)
    system = split_lines!(read_project(project), n_parts)
    build = @elapsed model = Model(system; vortex=VortexSettings(system))
    x, dx = state(model), zeros(model.n_states)
    start!(model)
    step!(model, 0.05)
    evaluations = 200
    rate = @elapsed(foreach(_ -> rate!(dx, model, x), 1:evaluations)) / evaluations
    step = minimum(@elapsed(step!(model, 0.05)) for _ in 1:3)
    return (; states=model.n_states, build, rate, step)
end

sizes = [1, 2, 4]
rows = map(measured, sizes)
println("| segments a line | states | build [s] | rate [µs] | step [ms] |")
println("| --- | --- | --- | --- | --- |")
for (n_parts, row) in zip(sizes, rows)
    println("| $n_parts | $(row.states) | $(round(row.build; digits=3)) | ",
            "$(round(1e6 * row.rate; digits=1)) | $(round(1e3 * row.step; digits=1)) |")
end
