# The bending of an inflated tube without a bend test: the wrinkled section of Comer and
# Levy (AIAA Journal 1(7), 1963) gives the moment over the curvature from the fabric's
# membrane stiffness, the pressure and the radius alone, up to collapse. The library has
# it as the `bending_law: comer_levy` of a tube, so nothing is fitted: a cantilever of
# twenty such tubes is loaded at its tip up to 0.9 of its collapse, and its deflection is
# drawn beside the one that the closed form gives for a beam.

using CairoMakie, SymAWECasADi

radius = 0.065             # [m]
pressure = 0.3e5           # [Pa]
membrane_stiffness = 2e5   # [N/m]
len = 1.0                  # [m]
collapse_moment = π * pressure * radius^3
shares = 0.1:0.1:0.9

slack_fill(θ) = sin(θ) + (π - θ) * cos(θ)
moment_at(θ) = pressure * radius^3 / 4 * π * (2π - 2θ + sin(2θ)) / slack_fill(θ)

"""Curvature [1/m] of the section under a `moment` [N m], by bisection on the slack angle
where the section is wrinkled."""
function curvature(moment)
    moment <= collapse_moment / 2 && return moment / (membrane_stiffness * π * radius^3)
    low, high = 0.0, Float64(π)
    for _ in 1:60
        middle = (low + high) / 2
        moment_at(middle) < moment ? (low = middle) : (high = middle)
    end
    return π * pressure / (2 * membrane_stiffness * slack_fill(low))
end

"""Deflection [m] of a cantilever's tip under a `load` [N] there, from the curvatures."""
function beam_deflection(load; n=2000)
    arms = len .* ((1:n) .- 0.5) ./ n
    return sum(curvature(load * arm) * arm for arm in arms) * len / n
end

data(name) = joinpath(@__DIR__, "data", name)
system = read_system(data("cantilever_comer_levy.yml"), data("settings.yml"))
split_tubes!(system, 20)
system.environment.g = 0.0
model = Model(system)
loads = shares .* collapse_moment ./ len
x = state(model)
deflections = map(loads) do load
    global x
    model.system.bodies["tip"].external_force = [0.0, 0.0, -load]
    x, _ = find_equilibrium(model, x, parameters(model); hold_pose=false, rtol=1e-8)
    -part(model, x, "x.body_pos", "tip")[3]
end
expected = beam_deflection.(loads)

figure = Figure(; size=(640, 420))
axis = Axis(figure[1, 1]; xlabel="tip deflection [mm]", ylabel="tip load [N]",
            title="wrinkling cantilever of 1 m, 65 mm in radius, 0.3 bar")
lines!(axis, 1e3 .* expected, loads; color=:black, label="Comer and Levy's section")
scatter!(axis, 1e3 .* deflections, loads; label="twenty tubes")
axislegend(axis; position=:rb)
figure
