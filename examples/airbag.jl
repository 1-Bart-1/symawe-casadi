# A square membrane of springs, held at its rim, blown up by a pressure of 100 Pa from
# below: at every step the pressure on each triangle of the membrane as it then lies is
# shared among its corners as an external force (Thedens, dissertation, 2022, p. 45).

using CairoMakie, LinearAlgebra, MakieControlPlots, SymAWECasADi

n_cells = 4
pressure = 100.0  # [Pa]
dt = 0.001        # [s]

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("airbag.yml"), data("settings.yml"))
model = Model(system)
corner(i, j) = j * (n_cells + 1) + i + 1

"""The force [N] of the `pressure` on every point of the membrane at the positions `pos`."""
function pressure_forces(pos, pressure)
    forces = zero(pos)
    for j in 0:n_cells-1, i in 0:n_cells-1
        a, b, c, d = corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)
        for triangle in ((a, b, c), (a, c, d))
            first, second, third = (pos[:, k] for k in triangle)
            normal = cross(second - first, third - first)
            forces[:, collect(triangle)] .+= pressure / 6 .* normal
        end
    end
    return forces
end

start!(model)
p = parameters(model)
states = zeros(model.n_states, 50)
for step in axes(states, 2)
    pos = evaluate(model, present_state(model), p, "pos")["pos"]
    part(model, p, "p.external_force") .= pressure_forces(pos, pressure)
    states[:, step] = step!(model, p, dt)
end

height = maximum(part(model, states[:, end], "x.pos")[3, :])
println("the membrane has risen $(round(1e3 * height; digits=2)) mm in its middle")
figure = replay(model, states, p; dt)
