# Times of `solve!` to set against another version of the package, such as 6.3.1.
#
#     julia --project=<environment with one version> bench_solve.jl times.txt <label> [solves]
#     julia bench_solve.jl times.txt
#
# The first form appends the times of this environment's package under `label`; run it by turns
# for both versions, several rounds each, on a machine that does other work. The second prints,
# for each case, the least of the rounds' minima and the median of their medians [us] by label,
# and the first label's over the second's.
using Statistics

function rectangle(n)
    wing = Wing(n; spanwise_distribution=LINEAR)
    add_section!(wing, [0.0, 10.0, 0.0], [1.0, 10.0, 0.0], INVISCID)
    add_section!(wing, [0.0, -10.0, 0.0], [1.0, -10.0, 0.0], INVISCID)
    refine!(wing)
    return wing
end

function swept(n)
    alpha = deg2rad.(collect(-20.0:2:30))
    polar = (alpha, 2π .* sin.(alpha) .* cos.(alpha), 0.01 .+ 0.1 .* alpha .^ 2,
        -0.05 .+ 0.02 .* alpha)
    wing = Wing(n; spanwise_distribution=LINEAR)
    for y in (5.0, 0.0, -5.0)
        le = [0.3abs(y), y, -0.02y^2]
        add_section!(wing, le, le .+ [1.5 - 0.1abs(y), 0.0, 0.02abs(y)], POLAR_VECTORS, polar)
    end
    refine!(wing)
    return wing
end

"Least and median time [us] of `n` calls of `f`, and the bytes one allocates."
function timed(f, n)
    f()
    times = map(1:n) do _
        start = time_ns()
        f()
        (time_ns() - start) / 1e3
    end
    return minimum(times), median(times), @allocated f()
end

function measure(file, label, n)
    cases = (("rectangle 20 inviscid", rectangle(20), [20cosd(30), 0, 20sind(30)], (;)),
        ("swept 40 polar", swept(40), [15.0, 1.0, 2.0], (;)),
        ("swept 40 polar NONLIN", swept(40), [15.0, 1.0, 2.0], (; solver_type=NONLIN)),
        ("swept 100 polar", swept(100), [15.0, 1.0, 2.0], (;)))
    open(file, "a") do out
        for (name, wing, va, options) in cases, start in ("cold", "warm")
            body_aero = BodyAerodynamics([wing])
            set_va!(body_aero, va)
            solver = Solver(wing.n_panels, wing.n_unrefined_sections;
                use_gamma_prev=start == "warm", options...)
            least, middle, bytes = timed(() -> solve!(solver, body_aero), n)
            println(out, join((label, "$name, $start", least, middle, bytes, Sys.loadavg()[1]),
                " | "))
        end
    end
end

function summarize(file)
    rounds = Dict{Tuple{String, String}, Vector{NTuple{3, Float64}}}()
    labels, cases, loads = String[], String[], Float64[]
    for line in eachline(file)
        label, case, least, middle, bytes, load = strip.(split(line, "|"))
        label in labels || push!(labels, label)
        case in cases || push!(cases, case)
        push!(get!(rounds, (label, case), []), parse.(Float64, (least, middle, bytes)))
        push!(loads, parse(Float64, load))
    end
    for case in cases
        found = map(labels) do label
            times = rounds[(label, case)]
            minimum(first, times), median(getindex.(times, 2)), Int(times[end][3])
        end
        print(rpad(case, 30))
        for (label, (least, middle, bytes)) in zip(labels, found)
            print(" | $label min ", round(least; digits=1), " median ", round(middle; digits=1),
                " us, $bytes bytes")
        end
        length(found) == 2 && print(" | ratio min ", round(found[1][1] / found[2][1]; digits=2),
            " median ", round(found[1][2] / found[2][2]; digits=2))
        println()
    end
    println("load average while measuring: ", round(Int, minimum(loads)), " to ",
        round(Int, maximum(loads)))
end

if length(ARGS) == 1
    summarize(ARGS[1])
else
    using VortexStepMethod
    measure(ARGS[1], ARGS[2], length(ARGS) > 2 ? parse(Int, ARGS[3]) : 200)
end
