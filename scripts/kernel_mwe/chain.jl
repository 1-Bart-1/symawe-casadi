# Kernel-backend MWE: a chain of point masses hanging from an anchor, released level.
#
# One kernel (a segment) is written once as a plain function; ForwardDiff gives its
# Jacobian. The wiring is two index ranges. Linearly implicit Euler with a sparse solve.
# Same system and method as chain.py, without ModelingToolkit:
#
#     julia --project=scripts/kernel_mwe -e 'using Pkg; Pkg.instantiate()'
#     julia --project=scripts/kernel_mwe scripts/kernel_mwe/chain.jl

using ForwardDiff, LinearAlgebra, SparseArrays

"""The chain: `n` segments of rest length [m], stiffness [N/m], damping [Ns/m], point mass [kg]."""
Base.@kwdef struct Chain
    n::Int = 20
    rest::Float64 = 1.0
    stiffness::Float64 = 1e4
    damping::Float64 = 50.0
    mass::Float64 = 0.1
    gravity::Vector{Float64} = [0.0, 0.0, -9.81]
end

"""The kernel: the pull of one segment on its first point, from pos_a, pos_b, vel_a, vel_b."""
function segment(inputs, chain)
    pos_a, pos_b, vel_a, vel_b = inputs[1:3], inputs[4:6], inputs[7:9], inputs[10:12]
    delta = pos_b - pos_a
    len = norm(delta)
    unit = delta / len
    tension = chain.stiffness * (len - chain.rest) + chain.damping * dot(vel_b - vel_a, unit)
    return tension * unit
end

"""State indices of a point's three components, zeros for the anchor (point 1)."""
state_index(point, offset) = point == 1 ? zeros(Int, 3) : offset .+ 3(point - 2) .+ (1:3)

function rate_and_jacobian(x, chain)
    n = chain.n
    pos = [zeros(3) reshape(x[1:3n], 3, n)]
    vel = [zeros(3) reshape(x[3n+1:end], 3, n)]
    force = zeros(3, n + 1)
    rows, cols, values = collect(1:3n), collect(3n+1:6n), ones(3n)
    for (a, b) in zip(1:n, 2:n+1)  # the wiring: segment k joins point k to point k + 1
        inputs = [pos[:, a]; pos[:, b]; vel[:, a]; vel[:, b]]
        pull = segment(inputs, chain)
        jacobian = ForwardDiff.jacobian(Base.Fix2(segment, chain), inputs) / chain.mass
        force[:, a] += pull
        force[:, b] -= pull
        inputs_at = [state_index(a, 0); state_index(b, 0); state_index(a, 3n); state_index(b, 3n)]
        for (sign, point) in ((1, a), (-1, b)), (i, row) in enumerate(state_index(point, 3n)),
            (j, col) in enumerate(inputs_at)
            row > 0 && col > 0 || continue
            push!(rows, row); push!(cols, col); push!(values, sign * jacobian[i, j])
        end
    end
    rate = [x[3n+1:end]; vec(force[:, 2:end] / chain.mass .+ chain.gravity)]
    return rate, sparse(rows, cols, values, 6n, 6n)
end

function simulate(chain; dt = 0.01, steps = 500)
    n = chain.n
    x = zeros(6n)
    x[1:3:3n] = chain.rest * (1:n)
    for _ in 1:steps
        rate, jacobian = rate_and_jacobian(x, chain)
        x += (I - dt * jacobian) \ (dt * rate)
    end
    return x
end

chain = Chain()
simulate(chain; steps = 1)
seconds = @elapsed x = simulate(chain)
println("tip at t = 5 s: ", round.(x[3chain.n-2:3chain.n]; digits = 9))
println(round(Int, 1e6seconds / 500), " us per step")
