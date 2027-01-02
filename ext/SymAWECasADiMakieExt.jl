"""Plots of a kite's flights, geometry and wing, on MakieControlPlots."""
module SymAWECasADiMakieExt

using MakieControlPlots.Makie, SymAWECasADi, LinearAlgebra
import MakieControlPlots
import SymAWECasADi: plot_geometry, plot_flight, plot_flight!, plot_wing,
    plot_sphere_trajectory, plot_body_frame, replay, record_flight

"""Colours and sizes of everything drawn."""
const STYLE = (
    series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
            "#ec4647"],
    ink="#191919", grid="#e7e7e7", axis="#c2c2c2", segment="#666666",
    panel=("#257de0", 0.35), force="#f47230", frame=("#ec4647", "#008a17", "#6a4ce2"),
    tension=["#84b9f3", "#0e3d7e"], fabric="#f4c9a8",
    side=("#191919", 0.25), fabric_tension=["#fdeee2", "#f47230", "#6b1d06"],
    ghost="#9a9a9a",
    line=2, hairline=1, tube=5, marker=7, point=5, name=16, pick_reach=30)

const THEME = Theme(
    palette=(color=STYLE.series,),
    Axis=(xgridcolor=STYLE.grid, ygridcolor=STYLE.grid),
    Axis3=(xgridcolor=STYLE.grid, ygridcolor=STYLE.grid, zgridcolor=STYLE.grid),
    Legend=(framevisible=false,))

"""How the names of what the mouse is over are written."""
const NAMES = (color=STYLE.series[end], font=:bold, fontsize=STYLE.name, overdraw=true)

const PROTRUSIONS = (70, 30, 40, 30)
const WORLD = (xlabel="east [m]", ylabel="north [m]", zlabel="up [m]",
               protrusions=PROTRUSIONS)
const FOLLOWED = (xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", protrusions=PROTRUSIONS)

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

const GEOMETRY_FIELDS = ["pos", "tension", "face_tension", "wing_pos", "axes", "le_b",
                         "te_b", "panel_force_le", "panel_force_te", "x.body_pos",
                         "x.body_quat"]

"""The parts that the centre line of a tube is drawn in."""
const TUBE_PARTS = 12

"""The origin and the axes of the world, which a kite is seen from unless it is followed."""
const WORLD_VIEW = (zeros(3), Matrix(1.0I, 3, 3))

middles(edge) = (edge[:, 1:end-1] + edge[:, 2:end]) / 2

wing_names(model) = [wing.name for wing in model.system.wings]

"""The numbers of the wings that `wing` chooses: all for `nothing`, else that of this
name."""
function chosen_wings(model, wing)
    names = wing_names(model)
    isnothing(wing) && return collect(eachindex(names))
    index = wing isa Integer ? wing : findfirst(==(String(wing)), names)
    index in eachindex(names) || throw(KeyError(wing))
    return [index]
end

"""
The origin and the axes that a model at a state is seen from: the world's, or those of the
wing of the number or name `follow`.
"""
function viewpoint(model, x, p, follow)
    isnothing(follow) && return WORLD_VIEW
    wing = only(chosen_wings(model, follow))
    found = evaluate(model, x, p, "wing_pos", "axes")
    return found["wing_pos"][:, wing], reshape(found["axes"][:, wing], 3, 3)
end

"""
What is drawn of a system at a state, in the frame of the origin `eye` and the axes `gaze`:
its `points`; the two ends of every segment and of every part of every tube's centre line,
one after the other; the `tension` of every segment; the `markers`, the points that no
fabric joins; the three corners of every face of `fabric`, one after the other, its `sides`
as segments are and its higher principal membrane force, the `fabric_tension`; the origins
of its `bodies`; the wings' edges at the sides of their panels, and the sections of each
wing among them, its `strips`; from the middle of every panel a line along the force on it,
the longest of the length `reach`; the x, y and z axes of every wing and body, as long; the
`centre` of the panels, else the first wing's origin, else that of the points; and its
`picks`, the bodies at their origins before the segments.
"""
function geometry(model::Model, x, p, (eye, gaze)=WORLD_VIEW)
    found = evaluate(model, x, p, intersect(GEOMETRY_FIELDS, fields(model))...)
    system = model.system
    seen(places) = gaze' * (places .- eye)
    pos, wings = seen(found["pos"]), eachindex(system.wings)
    origins = seen.([[found["wing_pos"][:, k] for k in wings];
                     collect.(eachcol(found["x.body_pos"]))])
    turns = [[gaze' * reshape(found["axes"][:, k], 3, 3) for k in wings];
             [gaze' * rotation(quat) for quat in eachcol(found["x.body_quat"])]]
    lines = seen(reshape(tube_lines(system, found["x.body_pos"], found["x.body_quat"];
                                    parts=TUBE_PARTS), 3, :))
    of_tubes = ends(system, "tubes")
    tubes = points_of(lines[:, [(TUBE_PARTS + 1) * (tube - 1) + part + far
                                for tube in axes(of_tubes, 2) for part in 1:TUBE_PARTS
                                for far in 0:1]])
    drawn = haskey(found, "le_b") ? panels(model, found, origins, turns) :
            (; leading_edge=Point3d[], trailing_edge=Point3d[], strips=UnitRange{Int}[],
             forces=Point3d[], reach=1.0, centre=isempty(wings) ? middle(pos) : origins[1])
    frame_axes = ntuple(3) do axis
        [Point3d(origin + far * drawn.reach * turn[:, axis])
         for (origin, turn) in zip(origins, turns) for far in 0:1]
    end
    bodies = Point3d.(origins[length(wings)+1:end])
    body_picks = [pick(name, (origin, origin), String[], 0.0)
                  for (name, origin) in zip(component_names(system, "bodies"), bodies)]
    picks = [body_picks; segment_picks(system, pos)]
    segments = points_of(pos[:, vec(ends(system, "segments"))])
    faces = ends(system, "faces")
    fabric, sides = (points_of(pos[:, vec(faces[corners, :])])
                     for corners in (1:3, [1, 2, 2, 3, 3, 1]))
    fabric_tension = isempty(faces) ? Float64[] : found["face_tension"][2, :]
    markers = points_of(pos[:, setdiff(axes(pos, 2), faces)])
    return (; points=points_of(pos), markers, segments, tension=vec(found["tension"]),
            fabric, sides, fabric_tension, tubes, bodies, picks, frame_axes, drawn...)
end

"""
What the mouse picks: its `name`, the two `ends` of its line, the names of what is at
them, and the `radius` [m] about its middle that a view of it shows, which grows with its
`extent` [m].
"""
pick(name, ends, end_names, extent) =
    (; name, ends, end_names, radius=0.75 * extent + 1)

"""A pick for every segment between its points at `pos`, named as they are."""
function segment_picks(system, pos)
    points = component_names(system, "points")
    map(component_names(system, "segments"), eachcol(ends(system, "segments"))) do name, at
        from, to = (Point3d(pos[:, k]) for k in at)
        pick(name, (from, to), points[at], norm(to - from))
    end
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

"""The limits of a cube that reaches the `radius` from its `centre` along each axis."""
cube(centre, radius) = limits_around([centre .- radius, centre .+ radius])

extent(drawn) = [drawn.points; drawn.tubes; drawn.leading_edge; drawn.trailing_edge]

"""
The limits that show a `scene`, what is drawn of one or more models: about the pick of the
number `picked` of the first, else within the `radius` of its centre, else `whole`, which is
all of the scene unless given.
"""
function view_limits(scene, picked, radius, whole)
    if picked > 0
        (from, to), reach = scene[1].picks[picked].ends, scene[1].picks[picked].radius
        return cube((from + to) / 2, reach)
    end
    isnothing(radius) || return cube(scene[1].centre, radius)
    return something(whole, limits_around(reduce(vcat, extent.(scene))))
end

"""The distance of a `spot` from the line between `from` and `to`."""
function distance_to_line(spot, from, to)
    along = to - from
    share = iszero(along) ? 0.0 : clamp(dot(spot - from, along) / dot(along, along), 0, 1)
    return norm(spot - from - share * along)
end

"""
The number of the one of the `picks` that is nearest the mouse on the screen, its line or,
of one at a point, its marker; 0 where none is within `STYLE.pick_reach` pixels of it.
"""
function nearest_pick(scene, picks)
    isempty(picks) && return 0
    mouse = Point2d(Makie.mouseposition_px(scene))
    distance, nearest = findmin(picks) do pick
        from, to = (Point2d(Makie.project(scene, place)) for place in pick.ends)
        distance_to_line(mouse, from, to) - (from == to) * STYLE.marker
    end
    return distance < STYLE.pick_reach ? nearest : 0
end

"""
Name in `ax` what the mouse is over of the first model of the scene `in_view`, left of its
middle, with what is at its ends right of them, and on a click keep that in view, or again
what `radius` and `whole` say of [`view_limits`](@ref).
"""
function follow_mouse!(ax, in_view, radius, whole)
    hovered, picked = Observable(0), Observable(0)
    name = text!(ax, Point3d[]; text=String[], align=(:right, :center), offset=(-8, 0),
                 NAMES...)
    end_names = text!(ax, Point3d[]; text=String[], align=(:left, :center), offset=(8, 0),
                      NAMES...)
    onany(hovered, in_view) do over, scene
        picks = scene[1].picks[over == 0 ? (1:0) : (over:over)]
        Makie.update!(name; arg1=Point3d[sum(pick.ends) / 2 for pick in picks],
                      text=String[pick.name for pick in picks])
        Makie.update!(end_names;
                      arg1=Point3d[place for pick in picks
                                   for place in pick.ends[eachindex(pick.end_names)]],
                      text=String[word for pick in picks for word in pick.end_names])
    end
    on(events(ax.scene).mouseposition; priority=2) do _
        over = nearest_pick(ax.scene, in_view[][1].picks)
        over == hovered[] || (hovered[] = over)
    end
    on(events(ax.scene).mousebutton; priority=2) do event
        pressed = event.button == Mouse.left && event.action == Mouse.press
        pressed && picked[] != hovered[] && (picked[] = hovered[])
        return Consume(false)
    end
    onany(in_view, picked) do scene, at
        limits!(ax, view_limits(scene, at, radius, whole)...)
    end
    notify(picked)
end

"""
The colours by its `tension`, one for each of the `inner` ends or corners of a part, of what
is `drawn`, from the lowest to the highest in view or of all the scenes `known`.
"""
function colours_by(tension, inner, colormap, drawn, known)
    of(now) = getproperty(now, tension)
    colorrange = isnothing(known) ? lift(now -> extrema(of(now)), drawn) :
                 extrema(reduce(vcat, (of(scene[1]) for scene in known)))
    return (; color=lift(now -> repeat(of(now); inner), drawn), colormap, colorrange)
end

"""
A figure of the scene in the observable `in_view`, what [`scenery`](@ref) gives of one or
more models, with the keywords of [`plot_geometry`](@ref). Of the scenes `known`, such as
those of a flight, all are in view and the tensions of all have a colour.
"""
function geometry_figure(in_view, known=nothing; tension=false, forces=true, frames=false,
                         radius=nothing, follow=nothing, size=(900, 700))
    fig = Figure(; size)
    ax = Axis3(fig[1, 1]; aspect=:data, (isnothing(follow) ? WORLD : FOLLOWED)...)
    drawn = lift(first, in_view)
    of(name) = lift(now -> getproperty(now, name), drawn)
    if !isempty(drawn[].segments)
        colours = tension ? colours_by(:tension, 2, STYLE.tension, drawn, known) :
                  (; color=STYLE.segment)
        segments = linesegments!(ax, of(:segments); linewidth=STYLE.line, label="segments",
                                 colours...)
        tension && Colorbar(fig[1, 3], segments; label="tension [N]")
    end
    if !isempty(drawn[].fabric)
        colours = tension ?
                  (; shading=NoShading, colours_by(:fabric_tension, 3, STYLE.fabric_tension,
                                                   drawn, known)...) :
                  (; color=STYLE.fabric)
        corners = permutedims(reshape(eachindex(drawn[].fabric), 3, :))
        fabric = mesh!(ax, of(:fabric), corners; backlight=1,
                       label="fabric" => (; color=STYLE.fabric), colours...)
        linesegments!(ax, of(:sides); color=STYLE.side, linewidth=STYLE.hairline)
        place = isempty(drawn[].segments) ? 3 : 4
        tension && Colorbar(fig[1, place], fabric; label="tension of fabric [N/m]")
    end
    isempty(drawn[].tubes) ||
        linesegments!(ax, of(:tubes); color=STYLE.ink, linewidth=STYLE.tube, label="tubes")
    isempty(drawn[].markers) ||
        scatter!(ax, of(:markers); color=STYLE.ink, markersize=STYLE.point, label="points")
    isempty(drawn[].bodies) ||
        scatter!(ax, of(:bodies); color=STYLE.ink, marker=:rect, markersize=STYLE.marker,
                 label="bodies")
    strips = drawn[].strips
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
    for other in 2:length(in_view[])
        ghost = lift(scene -> scene[other], in_view)
        linesegments!(ax, lift(now -> [now.segments; now.sides; now.tubes], ghost);
                      color=STYLE.ghost, linewidth=STYLE.hairline,
                      label=other == 2 ? "other models" : nothing)
        scatter!(ax, lift(now -> now.points, ghost); color=STYLE.ghost,
                 markersize=STYLE.point)
    end
    whole = isnothing(known) ? nothing :
            limits_around(reduce(vcat, extent.(Iterators.flatten(known))))
    follow_mouse!(ax, in_view, radius, whole)
    Legend(fig[1, 2], ax)
    return fig
end

"""
What is drawn of each of the `models` at its state and with its parameters, all seen as
[`viewpoint`](@ref) has the first.
"""
function scenery(models, states, ps, follow)
    view = viewpoint(models[1], states[1], ps[1], follow)
    return [geometry(model, x, p, view) for (model, x, p) in zip(models, states, ps)]
end

"""Nothing for each of the `models`: the state, or the parameters, of its own."""
own(models) = fill(nothing, length(models))

"""What draws the first of the models of a figure again, at other states."""
const REDRAW = WeakKeyDict{Model,Function}()

function plot_geometry(models::AbstractVector{<:Model}, states=own(models),
                       ps=own(models); follow=nothing, more...)
    with_theme(THEME) do
        in_view = Observable(scenery(models, states, ps, follow))
        REDRAW[models[1]] = (now...) -> in_view[] = scenery(now..., follow)
        geometry_figure(in_view; follow, more...)
    end
end

plot_geometry(model::Model, x=nothing, p=nothing; more...) =
    plot_geometry([model], [x], [p]; more...)
plot_geometry(system::System; more...) = plot_geometry(Model(system); more...)

function Makie.plot!(models::AbstractVector{<:Model}, states=own(models), ps=own(models))
    haskey(REDRAW, models[1]) ||
        throw(ArgumentError("a model is drawn again once plot_geometry has drawn it"))
    REDRAW[models[1]](models, states, ps)
    return nothing
end

Makie.plot!(model::Model, x=nothing, p=nothing) = plot!([model], [x], [p])

MakieControlPlots.plot(model::Union{Model,AbstractVector{<:Model}}; more...) =
    plot_geometry(model; more...)

# ---- flights ----

"""The parameters of step `k`: column `k` of a matrix, or `p` itself."""
held(p, k) = p isa AbstractMatrix ? p[:, k] : p

"""The fields of these `names` in each of the `states`, as arrays whose last index is it."""
function along(model, states, p, names)
    found = [evaluate(model, states[:, k], held(p, k), names...) for k in axes(states, 2)]
    return Dict(name => stack(at[name] for at in found) for name in names)
end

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

MakieControlPlots.plot(model::Model, states::AbstractMatrix{<:Number}, p=nothing;
                       more...) = plot_flight(model, states, p; more...)

function MakieControlPlots.plot(models::AbstractVector{<:Model},
                                flights::AbstractVector{<:AbstractMatrix};
                                labels=string.(eachindex(models)), size=(1200, 800),
                                more...)
    fig = plot_flight(models[1], flights[1]; label=labels[1], size, more...)
    for other in eachindex(models)[2:end]
        plot_flight!(fig, models[other], flights[other]; label=labels[other], more...)
    end
    return fig
end

"""
The figure of the `models` in their `flights`, the observable of the number of the state
in view, and how many states all of the flights have.
"""
function flight_figure(models, flights, ps; follow=nothing, more...)
    n_frames = minimum(size(flight, 2) for flight in flights)
    known = [scenery(models, [flight[:, k] for flight in flights],
                     [held(p, k) for p in ps], follow) for k in 1:n_frames]
    frame = Observable(1)
    fig = geometry_figure(lift(k -> known[k], frame), known; follow, more...)
    return fig, frame, n_frames
end

"""
Move the `slider` on by one of its values every `step` [s] of the clock while `playing`,
from its first where it is at its last. At the last it begins again with `loop`, and else
it stops.
"""
function play!(slider, playing, step, loop)
    n_frames = length(slider.range[])
    from, began = slider.value[] == n_frames ? 1 : slider.value[], time()
    while playing[]
        due = from + floor(Int, (time() - began) / step)
        due >= n_frames && !loop && (playing[] = false)
        set_close_to!(slider, loop ? mod1(due, n_frames) : min(due, n_frames))
        sleep(step)
    end
end

"""
Below the figure, a slider through the `n_frames` states of a flight, `dt` [s] apart, that
the `frame` in view follows, the time beside it, and buttons that step it back and forth
and play it with the keywords of [`replay`](@ref).
"""
function controls!(fig, frame, n_frames, dt; speed=1, autoplay=false, loop=false)
    bar = GridLayout(fig[2, 1:2])
    playing = Observable(false)
    back = Button(bar[1, 1]; label="<")
    play = Button(bar[1, 2]; label=lift(now -> now ? "pause" : "play", playing))
    forth = Button(bar[1, 3]; label=">")
    slider = Slider(bar[1, 4]; range=1:n_frames, startvalue=1)
    Label(bar[1, 5], lift(k -> "$(round(k * dt; digits=2)) s", frame))
    connect!(frame, slider.value)
    on(_ -> set_close_to!(slider, max(frame[] - 1, 1)), back.clicks)
    on(_ -> set_close_to!(slider, min(frame[] + 1, n_frames)), forth.clicks)
    on(_ -> playing[] = !playing[], play.clicks)
    on(playing) do now
        now && errormonitor(@async play!(slider, playing, dt / speed, loop))
    end
    on(open -> open || (playing[] = false), events(fig).window_open)
    playing[] = autoplay
    return fig
end

function replay(models::AbstractVector{<:Model}, flights::AbstractVector,
                ps=own(models); dt=1 / models[1].run.sample_freq, speed=1,
                autoplay=false, loop=false, more...)
    with_theme(THEME) do
        fig, frame, n_frames = flight_figure(models, flights, ps; more...)
        controls!(fig, frame, n_frames, dt; speed, autoplay, loop)
    end
end

replay(model::Model, states::AbstractMatrix, p=nothing; more...) =
    replay([model], [states], [p]; more...)

function record_flight(path, models::AbstractVector{<:Model}, flights::AbstractVector,
                       ps=own(models); dt=1 / models[1].run.sample_freq,
                       framerate=round(Int, 1 / dt), more...)
    with_theme(THEME) do
        fig, frame, n_frames = flight_figure(models, flights, ps; more...)
        record(k -> frame[] = k, fig, path, 1:n_frames; framerate)
    end
    return path
end

record_flight(path, model::Model, states::AbstractMatrix, p=nothing; more...) =
    record_flight(path, [model], [states], [p]; more...)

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
