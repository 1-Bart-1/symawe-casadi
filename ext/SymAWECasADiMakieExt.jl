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

wing_names(model) = [wing.name for wing in model.system.wings]

"""The numbers of the wings that `wing` chooses: all for `nothing`, else that of this name."""
function chosen_wings(model, wing)
    names = wing_names(model)
    isnothing(wing) && return collect(eachindex(names))
    index = wing isa Integer ? wing : findfirst(==(String(wing)), names)
    index in eachindex(names) || throw(KeyError(wing))
    return [index]
end

"""
What is drawn of a system at a state, in the world's frame: its `points`; the two ends of
every segment and of every tube, one after the other; the `tension` of every segment; the
wings' edges at the sides of their panels, and the sections of each wing among them, its
`strips`; from the middle of every panel a line along the force on it, the longest of the
length `reach`; the x, y and z axes of every wing and body, as long; and the `centre` of the
panels, else the first wing's origin, else that of the points.
"""
function geometry(model::Model, x, p)
    found = evaluate(model, x, p, intersect(GEOMETRY_FIELDS, fields(model))...)
    pos, system = found["pos"], model.system
    wings = eachindex(system.wings)
    origins = [[found["wing_pos"][:, k] for k in wings];
               [Vector(origin) for origin in eachcol(found["x.body_pos"])]]
    turns = [[reshape(found["axes"][:, k], 3, 3) for k in wings];
             [rotation(quat) for quat in eachcol(found["x.body_quat"])]]
    of_bodies = length(wings) .+ ends(system, "tubes")
    anchors = (found["c.tube_anchor_a"], found["c.tube_anchor_b"])
    tubes = [Point3d(origins[of_bodies[side, tube]] +
                     turns[of_bodies[side, tube]] * anchors[side][:, tube])
             for tube in axes(of_bodies, 2) for side in 1:2]
    drawn = haskey(found, "le_b") ? panels(model, found, origins, turns) :
            (; leading_edge=Point3d[], trailing_edge=Point3d[], strips=UnitRange{Int}[],
             forces=Point3d[], reach=1.0, centre=isempty(wings) ? middle(pos) : origins[1])
    frame_axes = ntuple(3) do axis
        [Point3d(origin + far * drawn.reach * turn[:, axis])
         for (origin, turn) in zip(origins, turns) for far in 0:1]
    end
    segments = points_of(pos[:, vec(ends(system, "segments"))])
    return (; points=points_of(pos), segments, tension=vec(found["tension"]), tubes,
            frame_axes, drawn...)
end

middle(columns) = vec(sum(columns; dims=2)) / size(columns, 2)

"""
What [`geometry`](@ref) has of the wings with panels, the first of the `origins` and `turns`
being the wings' frames.
"""
function panels(model, found, origins, turns)
    strips, le, te, force = UnitRange{Int}[], Matrix{Float64}[], Matrix{Float64}[],
                            Matrix{Float64}[]
    load = found["panel_force_le"] + found["panel_force_te"]
    for wing in eachindex(model.system.wings)
        sections = wing_columns(model, wing, "sections")
        isempty(sections) && continue
        push!(strips, sections)
        push!(le, origins[wing] .+ turns[wing] * found["le_b"][:, sections])
        push!(te, origins[wing] .+ turns[wing] * found["te_b"][:, sections])
        push!(force, turns[wing] * load[:, wing_columns(model, wing, "panels")])
    end
    from = reduce(hcat, middles((front + back) / 2) for (front, back) in zip(le, te))
    le, te, force = reduce(hcat, le), reduce(hcat, te), reduce(hcat, force)
    reach = sum(norm, eachcol(te - le)) / size(le, 2)
    largest = maximum(norm, eachcol(force))
    to = from + force * (largest > 0 ? reach / largest : 0.0)
    return (; leading_edge=points_of(le), trailing_edge=points_of(te), strips,
            forces=points_of(reshape([from; to], 3, :)), reach, centre=middle([le te]))
end

"""
The two triangles of every panel between the sections of each of the `strips`, the leading
edges of all sections before their trailing ones.
"""
function panel_faces(strips)
    n_sections = sum(length, strips)
    faces = [(k, n_sections + k, n_sections + k + 1, k + 1)
             for strip in strips for k in strip[1:end-1]]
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
    strips = geometries[1].strips
    if !isempty(strips)
        mesh!(ax, lift(now -> [now.leading_edge; now.trailing_edge], drawn),
              panel_faces(strips); color=STYLE.panel, transparency=true, label="panels")
        chords = lift(drawn) do now
            collect(Iterators.flatten(zip(now.leading_edge, now.trailing_edge)))
        end
        linesegments!(ax, chords; color=STYLE.ink, linewidth=STYLE.hairline)
        for edge in (:leading_edge, :trailing_edge), strip in strips
            lines!(ax, lift(now -> getproperty(now, edge)[strip], drawn); color=STYLE.ink,
                   linewidth=STYLE.hairline)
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
    found = [evaluate(model, states[:, k], held(p, k), names...) for k in axes(states, 2)]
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

"""The field and its columns that hold the paths of the wings, or that of a `point`."""
function path_source(model, point)
    isnothing(point) && !isnothing(model.system.wing) &&
        return "wing_pos", eachindex(model.system.wings)
    names = component_names(model.system, "points")
    isnothing(point) && return "pos", [length(names)]
    index = findfirst(==(point), names)
    isnothing(index) && throw(KeyError(point))
    return "pos", [index]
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
    source, columns = path_source(model, point)
    found = along(model, states, p, unique([source; field_of.(outputs)]))
    time = dt .* axes(states, 2)
    path = path_axis(fig)
    for column in columns
        lines!(path, points_of(found[source][:, column, :]); linewidth=STYLE.line)
    end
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

const ANGLES_SEEN = ["elevation", "azimuth"]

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
        names = wing_names(model)
        for (states, label) in zip(flights, labels)
            found = along(model, states, p, ANGLES_SEEN)
            for (wing, name) in enumerate(names)
                named = length(names) == 1 ? label :
                        join(filter(!isnothing, [label, name]), ", ")
                elevation, azimuth = (found[angle][1, wing, :] for angle in ANGLES_SEEN)
                lines!(ax, direction.(elevation, azimuth); linewidth=STYLE.line,
                       label=named)
            end
        end
        (any(!isnothing, labels) || length(names) > 1) && Legend(fig[1, 2], ax)
        return fig
    end
end

# ---- the wing ----

"""
The fields `names` of a wing's panels, sections or struts as a function of the field and the
`part` its columns are of; refused where the wing has no panels.
"""
function wing_fields(model, x, p, wing, names...)
    isempty(wing_columns(model, wing, "panels")) &&
        throw(ArgumentError("the wing $(wing_names(model)[wing]) has no panels"))
    found = evaluate(model, x, p, names...)
    return (name, part) -> found[name][:, wing_columns(model, wing, part)]
end

const WING_LABELS = (angle_of_attack="angle of attack [deg]",
                     lift_coefficient="lift coefficient", circulation="circulation [m²/s]",
                     force="force [N]")

"""
For every panel of the wing number `wing`, where its middle lies along the wing's `y` [m]
and what [`plot_wing`](@ref) draws over it.
"""
function wing_solution(model::Model, x, p, wing)
    read_at = "effective_alpha" in fields(model) ? "effective_alpha" : "alpha"
    of = wing_fields(model, x, p, wing, "le_b", "te_b", "alpha", "polar_lines", "inflow_b",
                     "p.induced_vel", "panel_force_le", "panel_force_te", read_at)
    le, te = middles(of("le_b", "sections")), middles(of("te_b", "sections"))
    lines = of("polar_lines", "panels")
    lift_coefficient = lines[1, :] + lines[2, :] .* vec(of(read_at, "panels"))
    speed = norm.(eachcol(of("inflow_b", "panels") + of("p.induced_vel", "panels")))
    chord = norm.(eachcol(te - le))
    force = of("panel_force_le", "panels") + of("panel_force_te", "panels")
    return (; y=(le[2, :] + te[2, :]) / 2,
            angle_of_attack=rad2deg.(vec(of("alpha", "panels"))), lift_coefficient,
            circulation=speed .* chord .* lift_coefficient / 2, force=norm.(eachcol(force)))
end

function plot_wing(model::Model, x=nothing, p=nothing; wing=nothing, size=(800, 900))
    wings = chosen_wings(model, wing)
    isnothing(wing) && filter!(k -> !isempty(wing_columns(model, k, "panels")), wings)
    isempty(wings) && throw(ArgumentError("no wing has panels"))
    solutions = [wing_solution(model, x, p, k) for k in wings]
    names = length(wings) == 1 ? [nothing] : wing_names(model)[wings]
    with_theme(THEME) do
        fig = Figure(; size)
        for (row, (name, label)) in enumerate(pairs(WING_LABELS))
            ax = Axis(fig[row, 1]; ylabel=label)
            for (solution, of_wing) in zip(solutions, names)
                scatterlines!(ax, solution.y, getproperty(solution, name);
                              linewidth=STYLE.line, markersize=STYLE.point, label=of_wing)
            end
        end
        panels = flat_axes(fig)
        linkxaxes!(panels...)
        hidexdecorations!.(panels[1:end-1]; grid=false)
        panels[end].xlabel = "along the span, y [m]"
        length(wings) > 1 && Legend(fig[1, 2], panels[1])
        return fig
    end
end

"""The coordinates across and up the figure, of x, y and z, as the wing is seen."""
const VIEWS = (front=(2, 3), side=(1, 3), top=(2, 1))

function plot_body_frame(model::Model, x=nothing, p=nothing; wing=1, dir=:front,
                         extra_points=nothing, size=(800, 600))
    haskey(VIEWS, dir) || throw(ArgumentError("dir is one of $(keys(VIEWS))"))
    of = wing_fields(model, x, p, only(chosen_wings(model, wing)), "le_b", "te_b",
                     "strut_le", "strut_te")
    across, up = VIEWS[dir]
    seen(columns) = Point2d.(columns[across, :], columns[up, :])
    with_theme(THEME) do
        fig = Figure(; size)
        ax = Axis(fig[1, 1]; aspect=DataAspect(), xlabel="$("xyz"[across]) [m]",
                  ylabel="$("xyz"[up]) [m]")
        for (edge, name) in (("le", "leading edge"), ("te", "trailing edge"))
            lines!(ax, seen(of("$(edge)_b", "sections")); linewidth=STYLE.line, label=name)
        end
        scatter!(ax, seen([of("strut_le", "struts") of("strut_te", "struts")]);
                 color=STYLE.ink, markersize=STYLE.marker, label="ends of the struts")
        isnothing(extra_points) ||
            scatter!(ax, seen(extra_points); color=STYLE.ink, marker=:xcross,
                     markersize=STYLE.marker + 4, label="extra points")
        Legend(fig[1, 2], ax)
        return fig
    end
end

end
