# An inflated tube of 1 m, 75 mm in radius at 0.3 bar, clamped at one end and loaded at
# the other, as twenty Timoshenko tubes in each formulation: `timoshenko`, whose forces
# are laws of the strains, and `timoshenko_energy`, whose forces are the gradient of a
# strain energy, both with the bending law fitted to Breukels' tubes, and the second with
# the saturating law of Billow too. The tip's deflection under each load is printed as a
# table and drawn.

using CairoMakie, SymAWECasADi

tip_loads = [5.0, 10.0, 20.0, 30.0, 35.0]  # [N]
cases = ["force laws, Breukels' fit" => "timoshenko",
         "strain energy, Breukels' fit" => "timoshenko_energy",
         "strain energy, saturating" => "saturating"]
data(name) = joinpath(@__DIR__, "data", name)

"""Deflection [m] of the tip of the cantilever of a `case` at rest under each load."""
function tip_deflections(case)
    system = read_system(data("cantilever_$case.yml"), data("settings.yml"))
    split_tubes!(system, 20)
    system.environment.g = 0.0
    model = Model(system)
    x = state(model)
    return map(tip_loads) do load
        model.system.bodies["tip"].external_force = [0.0, 0.0, -load]
        x, _ = find_equilibrium(model, x, parameters(model); hold_pose=false, rtol=1e-8)
        -part(model, x, "x.body_pos", "tip")[3]
    end
end

deflections = [tip_deflections(case) for (_, case) in cases]
millimetres(deflection) = string(round(1e3 * deflection; digits=2))
println("| tip load [N] | ", join(first.(cases), " [mm] | "), " [mm] |")
println("|", repeat(" --- |", length(cases) + 1))
for (k, load) in enumerate(tip_loads)
    row = join((millimetres(found[k]) for found in deflections), " | ")
    println("| $load | $row |")
end

figure = Figure(; size=(640, 420))
axis = Axis(figure[1, 1]; xlabel="tip deflection [mm]", ylabel="tip load [N]",
            title="inflated cantilever of 1 m, 75 mm in radius, 0.3 bar")
for ((label, _), found) in zip(cases, deflections)
    scatterlines!(axis, 1e3 .* found, tip_loads; label)
end
axislegend(axis; position=:rb)
figure
