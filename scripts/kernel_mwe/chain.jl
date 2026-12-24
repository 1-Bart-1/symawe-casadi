# Kernel-backend MWE: a chain of point masses hanging from an anchor, released level.
#
# One kernel (a link) is written once as a plain function of a static vector; ForwardDiff
# gives its Jacobian. The wiring is two index ranges. Flown for 5 s with the Rodas5P of
# chain.cpp: the same tableau, step-size control, tolerances and first step, on a sparse
# pattern and a KLU factorization planned once. Same system and solver as chain.cpp, without
# ModelingToolkit:
#
#     julia --project=scripts/kernel_mwe -e 'using Pkg; Pkg.instantiate()'
#     julia --project=scripts/kernel_mwe scripts/kernel_mwe/chain.jl [masses]

using ForwardDiff, KLU, LinearAlgebra, SparseArrays, StaticArrays

"""The chain: `n` links of rest length [m], stiffness [N/m] and damping [Ns/m] between point
masses [kg]."""
Base.@kwdef struct Chain
    n::Int = 20
    rest::Float64 = 1.0
    stiffness::Float64 = 1e4
    damping::Float64 = 50.0
    mass::Float64 = 0.1
    gravity::SVector{3, Float64} = SA[0.0, 0.0, -9.81]
end

"""The kernel: the pull of one link on its first point, from pos_a, pos_b, vel_a, vel_b."""
function link(inputs, chain)
    pos_a, pos_b, vel_a, vel_b = (inputs[SVector(3k + 1, 3k + 2, 3k + 3)] for k in 0:3)
    delta = pos_b - pos_a
    len = norm(delta)
    unit = delta / len
    extension_rate = dot(vel_b - vel_a, unit)
    tension = chain.stiffness * (len - chain.rest) + chain.damping * extension_rate
    return tension * unit
end

# Link k joins point k - 1 to point k; point 0 is the anchor.
"""State indices of point `i`'s three components after `offset`, zeros for the anchor."""
index(i, offset) = i == 0 ? SVector(0, 0, 0) : SVector(1, 2, 3) .+ (offset + 3i - 3)
point(x, i, offset) = i == 0 ? zero(SVector{3, Float64}) : x[index(i, offset)]
inputs(x, k, n) = [point(x, k - 1, 0); point(x, k, 0); point(x, k - 1, 3n); point(x, k, 3n)]
columns(k, n) = [index(k - 1, 0); index(k, 0); index(k - 1, 3n); index(k, 3n)]
rows(k, n) = ((index(k - 1, 3n), 1), (index(k, 3n), -1))

function rate!(rate, x, chain)
    n = chain.n
    rate[1:3n] .= @view x[3n+1:6n]
    foreach(i -> rate[index(i, 3n)] = chain.gravity, 1:n)
    for k in 1:n
        pull = link(inputs(x, k, n), chain) / chain.mass
        @inbounds for (at, sign) in rows(k, n)
            at[1] > 0 && (rate[at] += sign * pull)
        end
    end
end

"""Rodas5P (Steinebach, BIT Numerical Mathematics 63, 2023) in the form whose stages need no
product with J, as in the compiled driver: γ and the rows of A and C."""
function rodas5p()
    last = [-7.502846399306121, 2.561846144803919, -11.627539656261098,
            -0.18268767659942256, 0.030198172008377946]
    a = [Float64[], [3.0], [2.849394379747939, 0.45842242204463923],
         [-6.954028509809101, 2.489845061869568, -10.358996098473584],
         [2.8029986275628964, 0.5072464736228206, -0.3988312541770524,
          -0.04721187230404641],
         last, [last; 1], [last; 1; 1]]
    c = [Float64[], [-14.155112264123755], [-17.97296035885952, -2.859693295451294],
         [147.12150275711716, -1.41221402718213, 71.68940251302358],
         [165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306],
         [24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125,
          -0.6610691825249471],
         [30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783,
          -19.097331116725623, -28.087943162872662],
         [37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047,
          -40.06618937091002, -54.66780262877968, -9.48861652309627]]
    return 0.21193756319429014, a, c
end

"""What every step reuses: the Jacobian's pattern and where each link's entries go in it,
the factorization planned on that pattern, the work vectors and the step-size state."""
mutable struct Solver
    chain::Chain
    abstol::Float64
    reltol::Float64
    tableau::Tuple{Float64, Vector{Vector{Float64}}, Vector{Vector{Float64}}}
    jacobian::SparseMatrixCSC{Float64, Int}
    system::SparseMatrixCSC{Float64, Int}
    "place in the pattern of entry (i, j) of side 1 or 2 of link k, 0 for the anchor's"
    slots::Array{Int, 4}
    "places of the diagonal in the pattern"
    diagonal::Vector{Int}
    "places of the identity block that makes positions move at the velocities"
    kinematic::Vector{Int}
    factors::KLU.KLUFactorization{Float64, Int}
    at_start::Vector{Float64}
    rate::Vector{Float64}
    next::Vector{Float64}
    stages::Vector{Vector{Float64}}
    step_size::Float64
    steps::Int
    rejected::Int
end

function Solver(chain, abstol, reltol)
    n = chain.n
    entries = [(k, side, i, j, row, col) for k in 1:n
               for (side, (at, _)) in enumerate(rows(k, n)) for (i, row) in enumerate(at)
               for (j, col) in enumerate(columns(k, n)) if row > 0 && col > 0]
    pattern = sparse([1:6n; 1:3n; getindex.(entries, 5)],
                     [1:6n; 3n+1:6n; getindex.(entries, 6)], 0.0)
    slot(row, col) = pattern.colptr[col] - 1 + searchsortedfirst(
        view(rowvals(pattern), nzrange(pattern, col)), row)
    slots = zeros(Int, 3, 12, 2, n)
    for (k, side, i, j, row, col) in entries
        slots[i, j, side, k] = slot(row, col)
    end
    system = copy(pattern)
    diagonal = slot.(1:6n, 1:6n)
    nonzeros(system)[diagonal] .= 1
    factors = KLU.KLUFactorization(system)
    factors.common.btf, factors.common.scale = 0, -1  # one irreducible block, unscaled
    KLU.klu_analyze!(factors)
    KLU.klu_factor!(factors)
    return Solver(chain, abstol, reltol, rodas5p(), pattern, system, slots, diagonal,
                  slot.(1:3n, 3n+1:6n), factors, zeros(6n), zeros(6n), zeros(6n),
                  [zeros(6n) for _ in 1:8], 0.0, 0, 0)
end

function jacobian!(solver, x)
    chain, values = solver.chain, nonzeros(solver.jacobian)
    fill!(values, 0)
    values[solver.kinematic] .= 1
    for k in 1:chain.n
        jacobian = ForwardDiff.jacobian(link_inputs -> link(link_inputs, chain),
                                        inputs(x, k, chain.n))
        for (side, block) in enumerate((jacobian, -jacobian) ./ chain.mass)
            @inbounds for j in 1:12, i in 1:3
                slot = solver.slots[i, j, side, k]
                slot > 0 && (values[slot] += block[i, j])
            end
        end
    end
end

"""out = base + scale * the stages weighted by `weights`."""
function add_stages!(out, base, scale, weights, stages)
    out .= base
    for (weight, stage) in zip(weights, stages)
        @inbounds out .+= (scale * weight) .* stage
    end
end

"""One step of size `h` from `x` to `solver.next`; its error over the tolerance, RMS over
the states."""
function try_step!(solver, h, x)
    gamma, a, c = solver.tableau
    nonzeros(solver.system) .= .-nonzeros(solver.jacobian)
    @views nonzeros(solver.system)[solver.diagonal] .+= 1 / (h * gamma)
    klu!(solver.factors, solver.system)
    for k in 1:8
        derivative = solver.at_start
        if k > 1
            add_stages!(solver.next, x, 1, a[k], solver.stages)
            rate!(solver.rate, solver.next, solver.chain)
            derivative = solver.rate
        end
        add_stages!(solver.stages[k], derivative, 1 / h, c[k], solver.stages)
        ldiv!(solver.factors, solver.stages[k])
    end
    sum = 0.0
    @inbounds for (i, last) in enumerate(solver.stages[8])
        solver.next[i] += last
        scale = solver.abstol + solver.reltol * max(abs(x[i]), abs(solver.next[i]))
        sum += (last / scale)^2
    end
    return sqrt(sum / length(x))
end

"""The state `start` flown for `duration` [s] from a first step of 1e-4 s."""
function fly(solver, start, duration)
    x, time, moved = copy(start), 0.0, true
    solver.step_size, solver.steps, solver.rejected = min(1e-4, duration), 0, 0
    while duration - time > 1e-12 * duration
        left = duration - time
        h = solver.step_size >= left ? left : min(solver.step_size, left / 2)
        if moved
            rate!(solver.at_start, x, solver.chain)
            jacobian!(solver, x)
        end
        estimate = try_step!(solver, h, x)
        moved = estimate <= 1
        growth = isfinite(estimate) ? 0.9 * max(estimate, 1e-12)^-0.2 : 0.2
        suggested = h * clamp(growth, 0.2, 6)
        if moved
            x .= solver.next
            time += h
            solver.steps += 1
            solver.step_size = h < solver.step_size ? max(solver.step_size, suggested) :
                               suggested
        else
            solver.rejected += 1
            solver.step_size = suggested
            suggested < 1e-14 * duration && error("no step size meets the tolerance")
        end
    end
    return x
end

chain = Chain(n = isempty(ARGS) ? 20 : parse(Int, ARGS[1]))
x = zeros(6chain.n)
x[1:3:3chain.n] = chain.rest * (1:chain.n)
solver = Solver(chain, 1e-6, 1e-6)
tip = fly(solver, x, 5.0)[3chain.n-2:3chain.n]
seconds = minimum(@elapsed(fly(solver, x, 5.0)) for _ in 1:20)
println("$(chain.n) masses: $(solver.steps) steps, $(solver.rejected) rejected")
println("tip at t = 5 s: ", round.(tip; digits = 9))
println(round(1e6seconds / solver.steps; digits = 1), " us per step")
