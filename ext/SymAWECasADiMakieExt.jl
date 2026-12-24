"""Plots of a kite's flights, geometry and wing, on MakieControlPlots."""
module SymAWECasADiMakieExt

using MakieControlPlots.Makie, SymAWECasADi, LinearAlgebra
import SymAWECasADi: plot_geometry, plot_flight, plot_flight!, plot_wing,
    plot_sphere_trajectory, plot_body_frame, replay, record_flight

"""Colours and sizes of everything drawn."""
const STYLE = (
    series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
            "#ec4647"],
    ink="#191919", grid="#e7e7e7", axis="#c2c2c2", segment="#666666",
    panel=("#257de0", 0.35), force="#f47230", frame=("#ec4647", "#008a17", "#6a4ce2"),
    tension=["#84b9f3", "#0e3d7e"],
    line=2, hairline=1, tube=5, marker=7, point=5)

const THEME = Theme(
    palette=(color=STYLE.series,),
    Axis=(xgridcolor=STYLE.grid, ygridcolor=STYLE.grid),
    Axis3=(xgridcolor=STYLE.grid, ygridcolor=STYLE.grid, zgridcolor=STYLE.grid),
    Legend=(framevisible=false,))

const WORLD = (xlabel="east [m]", ylabel="north [m]", zlabel="up [m]",
               protrusions=(70, 30, 40, 30))

"""Fields that are angles [rad], shown in degrees."""
const ANGLES = ("elevation", "azimuth", "heading", "course", "angle_of_attack",
                "side_slip", "mid_twist", "station_angle", "flap_deflection")
const UNITS = Dict("tension" => "N", "winch_force" => "N", "tether_force" => "N",
                   "distance" => "m", "stretched_length" => "m", "winch_length" => "m",
                   "length" => "m", "reel_rate" => "m/s", "holding_torque" => "N m")

"""A `field` as the label of an axis, with its unit where it is known."""
function axis_label(field)
    name, unit = replace(field, "_" => " "), field in ANGLES ? "deg" : get(UNITS, field, "")
    return isempty(unit) ? name : "$name [$unit]"
end

shown(field, values) = field in ANGLES ? rad2deg.(values) : values

points_of(columns) = [Point3d(column) for column in eachcol(columns)]

"""The rotation of a unit quaternion, scalar first."""
function rotation(quat)
    w, x, y, z = quat
    return [1-2(y^2+z^2) 2(x*y-w*z) 2(x*z+w*y)
            2(x*y+w*z) 1-2(x^2+z^2) 2(y*z-w*x)
            2(x*z-w*y) 2(y*z+w*x) 1-2(x^2+y^2)]
end

# ---- geometry ----

const GEOMETRY_FIELDS = ["pos", "tension", "wing_pos", "axes", "le_b", "te_b",
                         "panel_force_le", "panel_force_te", "x.body_pos", "x.body_quat",
                         "c.tube_anchor_a", "c.tube_anchor_b"]

middles(edge) = (edge[:, 1:end-1] + edge[:, 2:end]) / 2

"""The `model`, refused where its system has more wings than the one that is drawn."""
function of_one_wing(model)
    n_wings = length(model.system.wings)
    n_wings > 1 && throw(ArgumentError("one wing is drawn, and the system has $n_wings"))
    return model
end

"""
What is drawn of a kite at a state, in the world's frame: its `points`; the two ends of
every segment and of every tube, one after the other; the `tension` of every segment; the
wing's edges at the sides of its panels; from the middle of every panel a line along the
force on it, the longest of the length `reach`; the x, y and z axes of the wing and of
every body, as long; and the `centre` of the panels, else the wing's origin, else that of
the points.
"""
function geometry(model::Model, x, p)
    found = evaluate(of_one_wing(model), x, p, intersect(GEOMETRY_FIELDS, fields(model))...)
    pos, system = found["pos"], model.system
    origins = [Vector(origin) for origin in eachcol(found["x.body_pos"])]
    turns = [rotation(quat) for quat in eachcol(found["x.body_quat"])]
    bodies = ends(system, "tubes")
    anchors = (found["c.tube_anchor_a"], found["c.tube_anchor_b"])
    tubes = [Point3d(origins[bodies[side, tube]] +
                     turns[bodies[side, tube]] * anchors[side][:, tube])
             for tube in axes(bodies, 2) for side in 1:2]
    wing = (; leading_edge=Point3d[], trailing_edge=Point3d[], forces=Point3d[], reach=1.0,
            centre=middle(pos))
    if !isnothing(system.wing)
        origin, turn = vec(found["wing_pos"]), reshape(found["axes"], 3, 3)
        pushfirst!(origins, origin)
        pushfirst!(turns, turn)
        wing = haskey(found, "le_b") ? panels(found, origin, turn) :
               (; wing..., centre=origin)
    end
    frame_axes = ntuple(3) do axis
        [Point3d(origin + far * wing.reach * turn[:, axis])
         for (origin, turn) in zip(origins, turns) for far in 0:1]
    end
    segments = points_of(pos[:, vec(ends(system, "segments"))])
    return (; points=points_of(pos), segments, tension=vec(found["tension"]), tubes,
            frame_axes, wing...)
end

middle(columns) = vec(sum(columns; dims=2)) / size(columns, 2)

"""What [`geometry`](@ref) has of a wing with panels, whose frame is at the `origin`."""
function panels(found, origin, turn)
    le, te = (origin .+ turn * found[edge] for edge in ("le_b", "te_b"))
    reach = sum(norm, eachcol(te - le)) / size(le, 2)
    force = turn * (found["panel_force_le"] + found["panel_force_te"])
    largest = maximum(norm, eachcol(force))
    from = middles((le + te) / 2)
    to = from + force * (largest > 0 ? reach / largest : 0.0)
    return (; leading_edge=points_of(le), trailing_edge=points_of(te),
            forces=points_of(reshape([from; to], 3, :)), reach, centre=middle([le te]))
end

"""The two triangles of every panel between `n_sections`, the edges one after the other."""
function panel_faces(n_sections)
    faces = [(k, n_sections + k, n_sections + k + 1, k + 1) for k in 1:n_sections-1]
    return reduce(vcat, [a b c; a c d] for (a, b, c, d) in faces; init=zeros(Int, 0, 3))
end

"""The limits of each axis around `points`, none much thinner than the widest."""
function limits_around(points)
    low, high = reduce((a, b) -> min.(a, b), points), reduce((a, b) -> max.(a, b), points)
    half = (high - low) / 2
    half = 1.05 * max.(half, 0.25 * maximum(half), 1e-3)
    return Tuple((low[i] + high[i]) / 2 .+ (-half[i], half[i]) for i in 1:3)
end

extent(drawn) = [drawn.points; drawn.tubes; drawn.leading_edge; drawn.trailing_edge]

"""
A figure of the `geometries` of a kite, the one of the number in the observable `frame` in
view, with the keywords of [`plot_geometry`](@ref).
"""
function geometry_figure(geometries, frame; tension=false, forces=true, frames=false,
                         radius=nothing, size=(900, 700))
    fig = Figure(; size)
    ax = Axis3(fig[1, 1]; aspect=:data, WORLD...)
    drawn = lift(k -> geometries[k], frame)
    of(name) = lift(now -> getproperty(now, name), drawn)
    if tension
        segments = linesegments!(
            ax, of(:segments); color=lift(now -> repeat(now.tension; inner=2), drawn),
            colormap=STYLE.tension, linewidth=STYLE.line, label="segments",
            colorrange=extrema(reduce(vcat, (now.tension for now in geometries))))
        Colorbar(fig[1, 3], segments; label="tension [N]")
    else
        linesegments!(ax, of(:segments); color=STYLE.segment, linewidth=STYLE.line,
                      label="segments")
    end
    isempty(geometries[1].tubes) ||
        linesegments!(ax, of(:tubes); color=STYLE.ink, linewidth=STYLE.tube, label="tubes")
    scatter!(ax, of(:points); color=STYLE.ink, markersize=STYLE.point, label="points")
    n_sections = length(geometries[1].leading_edge)
    if n_sections > 0
        mesh!(ax, lift(now -> [now.leading_edge; now.trailing_edge], drawn),
              panel_faces(n_sections); color=STYLE.panel, transparency=true, label="panels")
        chords = lift(drawn) do now
            collect(Iterators.flatten(zip(now.leading_edge, now.trailing_edge)))
        end
        linesegments!(ax, chords; color=STYLE.ink, linewidth=STYLE.hairline)
        for edge in (:leading_edge, :trailing_edge)
            lines!(ax, of(edge); color=STYLE.ink, linewidth=STYLE.hairline)
        end
        forces && linesegments!(ax, of(:forces); color=STYLE.force, linewidth=STYLE.line,
                                label="force of the air")
    end
    if frames
        for (axis, name) in enumerate("xyz")
            linesegments!(ax, lift(now -> now.frame_axes[axis], drawn);
                          color=STYLE.frame[axis], linewidth=STYLE.line, label="$name axis")
        end
    end
    whole = limits_around(reduce(vcat, extent.(geometries)))
    on(drawn; update=true) do now
        limits!(ax, (isnothing(radius) ? whole :
                     limits_around([now.centre .- radius, now.centre .+ radius]))...)
    end
    Legend(fig[1, 2], ax)
    return fig
end

function plot_geometry(model::Model, x=nothing, p=nothing; more...)
    with_theme(THEME) do
        geometry_figure([geometry(model, x, p)], Observable(1); more...)
    end
end

plot_geometry(system::System; more...) = plot_geometry(Model(system); more...)

# ---- flights ----

"""The parameters of step `k`: column `k` of a matrix, or `p` itself."""
held(p, k) = p isa AbstractMatrix ? p[:, k] : p

"""The fields of these `names` in each of the `states`, as arrays whose last index is it."""
function along(model, states, p, names)
    found = [evaluate(of_one_wing(model), states[:, k], held(p, k), names...)
             for k in axes(states, 2)]
    return Dict(name => stack(at[name] for at in found) for name in names)
end

geometries(model, states, p) =
    [geometry(model, states[:, k], held(p, k)) for k in axes(states, 2)]

field_of(output) = output isa Pair ? first(output) : output

"""Elevation, azimuth, heading and angle of attack of a wing, and the winches' forces."""
function default_outputs(model)
    of_wing = ["elevation", "azimuth", "heading", "angle_of_attack"]
    return [isnothing(model.system.wing) ? String[] : of_wing;
            isempty(model.system.winches) ? String[] : ["winch_force"]]
end

"""
The lines of an `output` whose `values` are those of a field at every state: a name for
each, empty for a field of one number, and its values over the states.
"""
function lines_of(model, output, values)
    field, (n_rows, n_columns) = field_of(output), size(values)
    alone = n_columns == 1 && !(output isa Pair)
    names = alone ? [""] : column_names(model, field)
    chosen = alone ? names : output isa Pair ? vcat(last(output)) : names
    lines = Pair{String,Vector{Float64}}[]
    for name in chosen, row in 1:n_rows
        column = findfirst(==(name), names)
        isnothing(column) && throw(KeyError(name))
        axis = n_rows == 1 ? "" : n_rows == 3 ? string("xyz"[row]) : string(row)
        push!(lines, strip("$name $axis") => shown(field, values[row, column, :]))
    end
    return lines
end

"""The field and the column of it that hold the path of the kite, or of a `point`."""
function path_source(model, point)
    isnothing(point) && !isnothing(model.system.wing) && return "wing_pos", 1
    names = component_names(model.system, "points")
    isnothing(point) && return "pos", length(names)
    index = findfirst(==(point), names)
    isnothing(index) && throw(KeyError(point))
    return "pos", index
end

path_axis(fig) = only(filter(block -> block isa Axis3, fig.content))
flat_axes(fig) = filter(block -> block isa Axis, fig.content)

"""Beside every axis over time with more than one line, a legend of them."""
function legends!(fig)
    foreach(delete!, filter(block -> block isa Legend, fig.content))
    for (row, ax) in enumerate(flat_axes(fig))
        length(Makie.get_labeled_plots(ax; merge=false, unique=false)[1]) > 1 &&
            Legend(fig[row, 3], ax)
    end
end

function plot_flight(model::Model, states, p=nothing; outputs=default_outputs(model),
                     size=(1200, 800), more...)
    with_theme(THEME) do
        fig = Figure(; size)
        Axis3(fig[1:max(1, length(outputs)), 1]; aspect=:data, WORLD...)
        for (row, output) in enumerate(outputs)
            Axis(fig[row, 2]; ylabel=axis_label(field_of(output)))
        end
        panels = flat_axes(fig)
        if !isempty(panels)
            linkxaxes!(panels...)
            hidexdecorations!.(panels[1:end-1]; grid=false)
            panels[end].xlabel = "time [s]"
        end
        plot_flight!(fig, model, states, p; outputs, more...)
    end
end

function plot_flight!(fig::Figure, model::Model, states, p=nothing;
                      outputs=default_outputs(model), dt=1 / model.run.sample_freq,
                      point=nothing, label=nothing)
    source, column = path_source(model, point)
    found = along(model, states, p, unique([source; field_of.(outputs)]))
    time = dt .* axes(states, 2)
    path = path_axis(fig)
    lines!(path, points_of(found[source][:, column, :]); linewidth=STYLE.line)
    flown = [place for plot in path.scene.plots for place in plot[1][]]
    limits!(path, limits_around(flown)...)
    for (ax, output) in zip(flat_axes(fig), outputs)
        for (name, values) in lines_of(model, output, found[field_of(output)])
            named = join(filter(!isempty, [something(label, ""), name]), ", ")
            lines!(ax, time, values; linewidth=STYLE.line,
                   label=isempty(named) ? nothing : named)
        end
    end
    legends!(fig)
    return fig
end

function replay(model::Model, states, p=nothing; dt=1 / model.run.sample_freq, more...)
    with_theme(THEME) do
        frame = Observable(1)
        fig = geometry_figure(geometries(model, states, p), frame; more...)
        slider = Slider(fig[2, 1]; range=axes(states, 2), startvalue=1)
        connect!(frame, slider.value)
        Label(fig[2, 2], lift(k -> "$(round(k * dt; digits=2)) s", frame))
        return fig
    end
end

function record_flight(path, model::Model, states, p=nothing;
                       dt=1 / model.run.sample_freq, framerate=round(Int, 1 / dt), more...)
    with_theme(THEME) do
        frame = Observable(1)
        fig = geometry_figure(geometries(model, states, p), frame; more...)
        record(k -> frame[] = k, fig, path, axes(states, 2); framerate)
    end
    return path
end

"""Where something at an `elevation` and `azimuth` [rad] is seen: east, north and up."""
direction(elevation, azimuth) =
    Point3d(cos(elevation) * cos(azimuth), cos(elevation) * sin(azimuth), sin(elevation))

"""Circles of equal elevation and arcs of equal azimuth on the upper half of a sphere."""
const SPHERE_GRID = [
    [[direction(elevation, azimuth) for azimuth in deg2rad.(0:5:360)]
     for elevation in deg2rad.(0:15:75)];
    [[direction(elevation, azimuth) for elevation in deg2rad.(0:5:90)]
     for azimuth in deg2rad.(0:30:330)]]

"""Where the names of the world's axes stand beside the sphere."""
const COMPASS = (east=Point3d(1.2, 0, 0), north=Point3d(0, 1.2, 0), up=Point3d(0, 0, 1.2))

function plot_sphere_trajectory(model::Model, states::AbstractMatrix, p=nothing;
                                label=nothing, size=(800, 800))
    return sphere_figure(model, [states], p, [label], size)
end

function plot_sphere_trajectory(model::Model, flights::AbstractVector;
                                labels=string.(eachindex(flights)), size=(800, 800))
    return sphere_figure(model, flights, nothing, labels, size)
end

function sphere_figure(model, flights, p, labels, size)
    with_theme(THEME) do
        fig = Figure(; size)
        ax = Axis3(fig[1, 1]; aspect=:data, limits=(-1.2, 1.2, -1.2, 1.2, 0, 1.2))
        hidedecorations!(ax)
        hidespines!(ax)
        for arc in SPHERE_GRID
            lines!(ax, arc; color=STYLE.axis, linewidth=STYLE.hairline)
        end
        for (name, tip) in pairs(COMPASS)
            lines!(ax, [zero(tip), tip]; color=STYLE.ink, linewidth=STYLE.hairline)
            text!(ax, tip; text=string(name), color=STYLE.ink)
        end
        for (states, label) in zip(flights, labels)
            found = along(model, states, p, ["elevation", "azimuth"])
            lines!(ax, direction.(vec(found["elevation"]), vec(found["azimuth"]));
                   linewidth=STYLE.line, label)
        end
        any(!isnothing, labels) && Legend(fig[1, 2], ax)
        return fig
    end
end

# ---- the wing ----

"""The fields of the wing's panels, refused where it has none."""
function panel_fields(model, x, p, names...)
    "le_b" in fields(model) || throw(ArgumentError("the wing has no panels"))
    return evaluate(of_one_wing(model), x, p, "le_b", "te_b", names...)
end

const WING_LABELS = (angle_of_attack="angle of attack [deg]",
                     lift_coefficient="lift coefficient", circulation="circulation [m²/s]",
                     force="force [N]")

"""
For every panel of the wing, where its middle lies along the wing's `y` [m] and what
[`plot_wing`](@ref) draws over it.
"""
function wing_solution(model::Model, x, p)
    lagged = filter(in(fields(model)), ["effective_alpha"])
    found = panel_fields(model, x, p, "alpha", "polar_lines", "inflow_b", "p.induced_vel",
                         "panel_force_le", "panel_force_te", lagged...)
    le, te = middles(found["le_b"]), middles(found["te_b"])
    alpha = vec(found["alpha"])
    read_at = isempty(lagged) ? alpha : vec(found["effective_alpha"])
    lift_coefficient = found["polar_lines"][1, :] + found["polar_lines"][2, :] .* read_at
    speed = norm.(eachcol(found["inflow_b"] + found["p.induced_vel"]))
    chord = norm.(eachcol(te - le))
    return (; y=(le[2, :] + te[2, :]) / 2, angle_of_attack=rad2deg.(alpha),
            lift_coefficient, circulation=speed .* chord .* lift_coefficient / 2,
            force=norm.(eachcol(found["panel_force_le"] + found["panel_force_te"])))
end

function plot_wing(model::Model, x=nothing, p=nothing; size=(800, 900))
    solution = wing_solution(model, x, p)
    with_theme(THEME) do
        fig = Figure(; size)
        for (row, (name, label)) in enumerate(pairs(WING_LABELS))
            ax = Axis(fig[row, 1]; ylabel=label)
            scatterlines!(ax, solution.y, getproperty(solution, name);
                          linewidth=STYLE.line, markersize=STYLE.point)
        end
        panels = flat_axes(fig)
        linkxaxes!(panels...)
        hidexdecorations!.(panels[1:end-1]; grid=false)
        panels[end].xlabel = "along the span, y [m]"
        return fig
    end
end

"""The coordinates across and up the figure, of x, y and z, as the wing is seen."""
const VIEWS = (front=(2, 3), side=(1, 3), top=(2, 1))

function plot_body_frame(model::Model, x=nothing, p=nothing; dir=:front,
                         extra_points=nothing, size=(800, 600))
    haskey(VIEWS, dir) || throw(ArgumentError("dir is one of $(keys(VIEWS))"))
    found = panel_fields(model, x, p, "strut_le", "strut_te")
    across, up = VIEWS[dir]
    seen(columns) = Point2d.(columns[across, :], columns[up, :])
    with_theme(THEME) do
        fig = Figure(; size)
        ax = Axis(fig[1, 1]; aspect=DataAspect(), xlabel="$("xyz"[across]) [m]",
                  ylabel="$("xyz"[up]) [m]")
        for (edge, name) in (("le", "leading edge"), ("te", "trailing edge"))
            lines!(ax, seen(found["$(edge)_b"]); linewidth=STYLE.line, label=name)
        end
        scatter!(ax, seen([found["strut_le"] found["strut_te"]]); color=STYLE.ink,
                 markersize=STYLE.marker, label="ends of the struts")
        isnothing(extra_points) ||
            scatter!(ax, seen(extra_points); color=STYLE.ink, marker=:xcross,
                     markersize=STYLE.marker + 4, label="extra points")
        Legend(fig[1, 2], ax)
        return fig
    end
end

end
