# SPDX-License-Identifier: MPL-2.0
# Splits the CPU time of the V3 kite's steps on SymbolicAWEModels.jl by what they do, as
# scripts/profile_v3.py does for the Python side, from samples of the flight of fly_v3.jl.
#
#   julia --project=reference/julia reference/julia/profile_v3.jl <out.json> \
#       [monolith|kernel] [cold|cached] [every|frozen] [tolerance] [numerical|analytic]

include("fly_v3.jl")
using Profile

"""Parts of a step in the order a sample is tried against them: the part, and what the name
or file of one of its stack's frames holds."""
const PARTS = (
    "VSM" => r"VortexStepMethod|vsm_refine",
    "Jacobian" => r"calc_J|KernelJacobian|kernel_backend/jacobian|ForwardDiff",
    "linear solve" => r"[Kk][Ll][Uu]|LinearSolve|dolinsolve",
    "right-hand side" => r"KernelRHS|kernel_backend/runtime|run_layers!")

"""The part of a step the sampled `stack` was in, or `nothing` outside the flight's steps;
`frames_of` caches the frames each instruction pointer looks up to."""
function part_of(stack, frames_of)
    frames = [frame for ip in stack
              for frame in get!(() -> Profile.lookup(ip), frames_of, ip)]
    any(f -> f.func === Symbol("step!") && endswith(string(f.file), "fly_v3.jl"), frames) ||
        return nothing
    text = join(("$(f.func) $(f.file)" for f in frames), "\n")
    for (part, pattern) in PARTS
        occursin(pattern, text) && return part
    end
    return "integrator, other"
end

function profile(out)
    sam, kite_set = settled_model()
    step!(sam, kite_set, DT)
    Profile.init(n=10^8, delay=0.002)
    _, _, rest = Profile.@profile fly!(sam, kite_set)
    counts, frames_of = Dict{String, Int}(), Dict{UInt64, Vector{Base.StackFrame}}()
    for stack in eachsplit_zeros(Profile.fetch(include_meta=false))
        part = part_of(stack, frames_of)
        part === nothing || (counts[part] = get(counts, part, 0) + 1)
    end
    per_step = 1000 * rest.cpu / (round(Int, SIM_TIME / DT) - 1)
    split = Dict(part => per_step * n / sum(values(counts)) for (part, n) in counts)
    open(io -> JSON.print(io, split, 1), out, "w")
    println(per_step, " ms ", split)
end

"The stacks of raw profile `data`, which a zero ends."
function eachsplit_zeros(data)
    ends = findall(iszero, data)
    starts = [1; ends[1:end - 1] .+ 1]
    return (view(data, first:last - 1) for (first, last) in zip(starts, ends))
end

profile(ARGS[1])
