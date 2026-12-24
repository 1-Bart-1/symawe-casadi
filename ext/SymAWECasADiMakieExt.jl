"""The plots of SymAWECasADi, drawn with the Makie of MakieControlPlots."""
module SymAWECasADiMakieExt

using MakieControlPlots.Makie
using SymAWECasADi
using SymAWECasADi: doubles

const SERIES = Makie.to_color.(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                "#008a17", "#6a4ce2", "#ec4647"])
const TENSIONS = Makie.cgrad(["#84b9f3", "#257de0", "#0e3d7e"])
const TUBE = Makie.to_color("#9c9c9c")
const CANOPY = Makie.to_color(("#f2a600", 0.25))
const WORLD = (xlabel="east [m]", ylabel="north [m]", zlabel="up [m]", aspect=:data,
               viewmode=:fit, xticks=LinearTicks(3), yticks=LinearTicks(3))
const TIME_AXIS = (xlabel="time [s]", xgridvisible=false)

"""The columns of `vectors` as Makie's points."""
as_points(vectors) = Point3f.(eachcol(vectors))

"""The points that `pairs`, (2, lines), join, as `linesegments` takes them."""
line_ends(positions, pairs) = as_points(positions[:, vec(pairs)])

"""The indices of the points but for those that only reeled lines hold; of all where that
leaves none."""
function kite_points(n_points, ends, reeled)
    held_by(segments) = Set(vec(ends[:, segments]))
    kite = setdiff(1:n_points, setdiff(held_by(reeled), held_by(.!reeled)))
    return isempty(kite) ? collect(1:n_points) : kite
end

"""The panels between the edges `le` and `te`, (3, sections), as a mesh of triangles."""
function canopy(le, te)
    n = size(le, 2)
    faces = [face for i in 1:n-1 for face in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i))]
    return as_points(hcat(le, te)), Makie.GLTriangleFace.(faces)
end

function SymAWECasADi.plot_kite(model::Model, x, p; whole=false)
    names = fields(model)
    has_panels = "le_b" in names
    panel_fields = has_panels ? ("wing_pos", "axes", "le_b", "te_b") : ()
    found = evaluate(model, x, p, "pos", "tension", panel_fields...)
    positions, tension = found["pos"], vec(found["tension"])
    ends, reeled = segment_points(model), segment_winches(model) .> 0
    shown = whole ? axes(positions, 2) : kite_points(size(positions, 2), ends, reeled)
    drawn = findall(pair -> all(in(shown), pair), eachcol(ends))

    figure = Figure(size=(800, 700))
    axis = Axis3(figure[1, 1]; WORLD...)
    if has_panels
        to_world = reshape(found["axes"], 3, 3)
        edges = (to_world * found[edge] .+ found["wing_pos"] for edge in ("le_b", "te_b"))
        mesh!(axis, canopy(edges...)...; color=CANOPY, transparency=true, shading=NoShading)
    end
    linesegments!(axis, line_ends(part(model, x, "x.body_pos"), tube_bodies(model));
                  color=TUBE, linewidth=6)
    if !isempty(drawn)
        limit = max(maximum(tension[drawn]), 1.0)
        lines = linesegments!(axis, line_ends(positions, ends[:, drawn]);
                              color=repeat(tension[drawn]; inner=2), colormap=TENSIONS,
                              colorrange=(0, limit), linewidth=2)
        Colorbar(figure[1, 2], lines; label="tension [N]", height=Relative(0.6))
    end
    scatter!(axis, as_points(positions[:, shown]); color=:black, markersize=4)
    return figure
end

"""What [`plot_flight`](@ref) draws, over the steps of a flight."""
function flown(model, parameters, states, point)
    names = fields(model)
    if isnothing(point) && !("wing_pos" in names)
        throw(ArgumentError("a system without a wing needs the `point` to follow"))
    end
    wanted = isnothing(point) ? ["wing_pos", "tension"] : ["pos", "tension"]
    "alpha" in names && push!(wanted, "alpha")
    steps = [evaluate(model, x, p, wanted...)
             for (x, p) in zip(eachcol(states), eachcol(parameters))]
    path = reduce(hcat, isnothing(point) ? step["wing_pos"] : step["pos"][:, point]
                  for step in steps)
    winches = segment_winches(model)
    force = [maximum(step["tension"][winches .== winch])
             for step in steps, winch in 1:maximum(winches; init=0)]
    alpha = "alpha" in names ? [rad2deg.(vec(step["alpha"])) for step in steps] : nothing
    return (; path, force, alpha)
end

function SymAWECasADi.plot_flight(model::Model, parameters, states, duration;
                                  point=nothing)
    n_steps = size(states, 2)
    size(parameters, 2) == n_steps ||
        throw(DimensionMismatch("$n_steps states, but parameters for " *
                                "$(size(parameters, 2)) steps"))
    path, force, alpha = flown(model, parameters, states, point)
    time = duration .* (1:n_steps)

    figure = Figure(size=(1200, 700))
    axis = Axis3(figure[1, 1]; WORLD...)
    lines!(axis, as_points(path); color=SERIES[1], linewidth=2)
    scatter!(axis, as_points(path[:, [1, end]]); color=SERIES[1], markersize=10)
    text!(axis, as_points(path[:, [1, end]]); text=["start", "end"], offset=(8, 6))

    series = GridLayout(figure[1, 2])
    height = Axis(series[1, 1]; ylabel="height [m]", TIME_AXIS...)
    lines!(height, time, path[3, :]; color=SERIES[1], linewidth=2)
    panels = [height]
    if !isempty(force)
        axis = Axis(series[length(panels)+1, 1]; ylabel="tether force [N]", TIME_AXIS...)
        push!(panels, axis)
        for (winch, of_winch) in enumerate(eachcol(force))
            lines!(axis, time, of_winch; color=SERIES[mod1(winch, 8)], linewidth=2,
                   label="winch $winch")
        end
        size(force, 2) > 1 && Legend(series[length(panels), 2], axis; framevisible=false)
    end
    if !isnothing(alpha)
        axis = Axis(series[length(panels)+1, 1]; ylabel="angle of attack [°]",
                    TIME_AXIS...)
        band!(axis, time, minimum.(alpha), maximum.(alpha); color=(SERIES[1], 0.2),
              label="all panels")
        lines!(axis, time, sum.(alpha) ./ length.(alpha); color=SERIES[1], linewidth=2,
               label="their mean")
        push!(panels, axis)
        Legend(series[length(panels), 2], axis; framevisible=false)
    end
    linkxaxes!(panels...)
    hidexdecorations!.(panels[1:end-1]; grid=false)
    return figure
end

function SymAWECasADi.plot_circulation(wing::Wing, le, te)
    n_panels = length(wing.circulation)
    le = doubles(le, (3, n_panels + 1), "edge coordinates")
    te = doubles(te, (3, n_panels + 1), "edge coordinates")
    widths = sqrt.(vec(sum(abs2, diff(0.75 .* le .+ 0.25 .* te; dims=2); dims=1)))
    span = cumsum(widths) .- widths ./ 2 .- sum(widths) / 2

    figure = Figure(size=(800, 600))
    circulation = Axis(figure[1, 1]; ylabel="circulation [m²/s]")
    scatterlines!(circulation, span, wing.circulation; color=SERIES[1], linewidth=2,
                  markersize=6)
    induced = Axis(figure[2, 1]; ylabel="induced velocity [m/s]",
                   xlabel="distance along the quarter chord from mid-span [m]")
    for (component, name) in enumerate(("x", "y", "z"))
        scatterlines!(induced, span, wing.induced_vel[component, :];
                      color=SERIES[component], linewidth=2, markersize=6, label=name)
    end
    Legend(figure[2, 2], induced; framevisible=false)
    linkxaxes!(circulation, induced)
    hidexdecorations!(circulation; grid=false)
    return figure
end

end
