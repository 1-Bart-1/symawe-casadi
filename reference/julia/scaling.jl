# SPDX-License-Identifier: MPL-2.0
# Build time and time per step of SymbolicAWEModels.jl's kernel backend on the structure
# documents scripts/scaling.py writes, with the same step, tolerance and wind.
#
#   julia --project=reference/julia reference/julia/scaling.jl <dir> lines|kites|beam [n ...]

using SymbolicAWEModels, KiteGeometry, KiteUtils, V3Kite, LinearAlgebra
using SymbolicAWEModels: init!, next_step!

const DT = 0.05
const TOLERANCE = 1e-6
const N_STEPS = 3

"CPU seconds of this process."
cpu_time() = ccall(:clock, Clong, ()) / 1e6

function timed(f)
    start = cpu_time()
    result = f()
    return result, cpu_time() - start
end

function settings()
    set_data_path(V3Kite.v3_data_path())
    set = Settings(joinpath(V3Kite.v3_data_path(), "system_psm.yaml"))
    set.abs_tol = TOLERANCE
    set.rel_tol = TOLERANCE
    set.sample_freq = round(Int, 1 / DT)
    return set
end

function evaluation_time(sam, repeats)
    integrator = sam.integrator
    f, u, p = integrator.f, copy(integrator.u), integrator.p
    du = similar(u)
    f(du, u, p, 0.0)
    _, elapsed = timed(() -> for _ in 1:repeats; f(du, u, p, 0.0); end)
    return elapsed / repeats
end

function measure(path, set)
    sys = KiteGeometry.load_structure(path; strict=false)
    sam = SymbolicAWEModel(set, sys; backend=KernelBackend())
    _, build = timed(() -> init!(sam; remake=true, prn=false))
    rhs = evaluation_time(sam, max(3, 200_000 ÷ length(sam.integrator.u)))
    _, first_step = timed(() -> next_step!(sam; dt=DT))
    steps = [last(timed(() -> next_step!(sam; dt=DT))) for _ in 1:N_STEPS]
    return (states=length(sam.integrator.u), build, rhs, first_step,
            step=sort(steps)[cld(N_STEPS, 2)])
end

function main(dir, how, sizes)
    set = settings()
    open(joinpath(dir, "scaling_julia_$how.csv"), "w") do io
        println(io, "n,states,build,rhs,first_step,step")
        for n in sizes
            row = measure(joinpath(dir, "v3_$(how)_$n.yml"), set)
            println(io, join((n, row...), ","))
            flush(io)
            println(join((n, row...), ","))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2],
         length(ARGS) < 3 ? [1, 3, 10, 30, 100, 300] : parse.(Int, ARGS[3:end]))
end
