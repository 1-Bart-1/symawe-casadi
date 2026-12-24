# The plots of the extension, drawn without a display from the V3 kite.
using CairoMakie, LinearAlgebra, MakieControlPlots
CairoMakie.activate!()

blocks(fig, kind) = filter(block -> block isa kind, fig.content)
drawn(ax, kind) = filter(plot -> plot isa kind, ax.scene.plots)
places(plot) = Vector.(plot[1][])
heights(plot) = last.(plot[1][])
columns(matrix) = Vector.(eachcol(matrix))

"""The legends' entries of a figure, one list per legend."""
entries(fig) = [[entry.label[] for (_, group) in legend.entrygroups[] for entry in group]
                for legend in blocks(fig, Legend)]

@testset "plots" begin
    model = Model(v3_system(); vortex=VortexSettings())
    x, p = state(model), parameters(model)
    turned = reposition(model, x, (elevation=60, azimuth=20, heading=0))
    states = [simulate!(model, x, p, zeros(1, 4), 0.05) turned]
    at(state, names...) = evaluate(model, state, p, names...)
    wing_frame(state) = (found = at(state, "wing_pos", "axes");
                         (found["wing_pos"], reshape(found["axes"], 3, 3)))

    @testset "the geometry is drawn where the model has its parts" begin
        fig = plot_geometry(model, x, p; tension=true, frames=true)
        ax = only(blocks(fig, Axis3))
        found = at(x, "pos", "length", "tension", "le_b", "te_b", "aero_force_b")
        origin, turn = wing_frame(x)
        @test places(only(drawn(ax, Scatter))) ≈ columns(found["pos"])
        segments, chords, forces, frames... = drawn(ax, LineSegments)
        ends_of(plot) = (all = places(plot); (all[1:2:end], all[2:2:end]))
        @test norm.(.-(ends_of(segments)...)) ≈ vec(found["length"])
        @test segments.color[] ≈ repeat(vec(found["tension"]); inner=2)
        @test only(blocks(fig, Colorbar)).label[] == "tension [N]"
        edges = [origin .+ turn * found["le_b"] origin .+ turn * found["te_b"]]
        corners = Makie.GeometryBasics.coordinates(only(drawn(ax, Mesh))[1][])
        @test Vector.(corners) ≈ columns(edges)
        @test length(places(chords)) == 2 * size(found["le_b"], 2)
        pull = .-(reverse(ends_of(forces))...)
        chord = norm.(columns(found["te_b"] - found["le_b"]))
        @test normalize(sum(pull)) ≈ normalize(turn * vec(found["aero_force_b"]))
        @test maximum(norm, pull) ≈ sum(chord) / length(chord)
        @test length(frames) == 3
        for (axis, frame) in enumerate(frames)
            from, to = ends_of(frame)
            @test from ≈ [vec(origin)]
            @test normalize.(to - from) ≈ [turn[:, axis]]
        end
        @test only(entries(fig)) == ["segments", "points", "panels", "force of the air",
                                     "x axis", "y axis", "z axis"]

        near = only(blocks(plot_geometry(model, x, p; radius=5), Axis3))
        @test collect(near.finallimits[].widths) ≈ fill(10.5, 3)
        plain = only(blocks(plot_geometry(model, x, p; forces=false), Axis3))
        @test length(drawn(plain, LineSegments)) == 2
    end

    @testset "a system is drawn as it is given, its tubes between their bodies" begin
        beam = read_system(joinpath(V3, "v3_beam_structure.yml"),
                           joinpath(V3, "v3_settings.yml"))
        ax = only(blocks(plot_geometry(beam), Axis3))
        tubes = places(drawn(ax, LineSegments)[2])
        rest = evaluate(Model(beam), nothing, nothing, "c.tube_rest_length")
        @test norm.(tubes[2:2:end] - tubes[1:2:end]) ≈ vec(rest["c.tube_rest_length"])
        @test_throws ArgumentError plot_wing(Model(beam))
    end

    @testset "a line without a wing is drawn, and flown by its last point" begin
        line = Model(System(HANGING_LINE, document("v3_settings.yml")))
        ax = only(blocks(plot_geometry(line), Axis3))
        @test places(only(drawn(ax, LineSegments))) == [[0, 0, 10], [0, 0, 8.99]]
        @test collect(ax.finallimits[].origin) ≈ [-0.13, -0.13, 8.96] atol = 0.01
        @test isempty(blocks(plot_flight(line, state(line)[:, :]), Axis))
        flown = fly!(start!(line), 3, 0.01)
        fig = plot_flight(line, flown; outputs=["tension"], dt=0.01)
        @test places(only(drawn(only(blocks(fig, Axis3)), Lines))) ≈
              [vec(part(line, state, "x.pos")) for state in eachcol(flown)]
    end

    @testset "a flight is drawn as its path and its outputs over time" begin
        outputs = ["elevation", "tension" => ["1", "2"], "wing_vel"]
        fig = plot_flight(model, states, p; outputs, dt=0.05, label="first")
        path = places(only(drawn(only(blocks(fig, Axis3)), Lines)))
        @test path ≈ [vec(at(state, "wing_pos")["wing_pos"]) for state in eachcol(states)]
        elevation, tension, velocity = blocks(fig, Axis)
        @test elevation.ylabel[] == "elevation [deg]"
        @test tension.ylabel[] == "tension [N]"
        @test velocity.xlabel[] == "time [s]"
        line = only(drawn(elevation, Lines))
        @test first.(line[1][]) ≈ 0.05:0.05:0.25
        @test heights(line) ≈ [asind(place[3] / norm(place)) for place in path]
        second = findfirst(==("2"), component_names(model.system, "segments"))
        @test heights(drawn(tension, Lines)[2]) ≈
              [at(state, "tension")["tension"][second] for state in eachcol(states)]
        @test length(drawn(velocity, Lines)) == 3
        @test entries(fig) ==
              [["first, 1", "first, 2"], ["first, x", "first, y", "first, z"]]

        plot_flight!(fig, model, states[:, 1:3], p; outputs, dt=0.05, label="second")
        @test length.(drawn.(blocks(fig, Axis), Lines)) == [2, 4, 6]
        @test first(entries(fig)) == ["first", "second"]
        @test length(drawn(only(blocks(fig, Axis3)), Lines)) == 2

        usual = blocks(plot_flight(model, states, p), Axis)
        @test [ax.ylabel[] for ax in usual] ==
              ["elevation [deg]", "azimuth [deg]", "heading [deg]",
               "angle of attack [deg]", "winch force [N]"]
        @test isempty(entries(plot_flight(model, states, p)))
        @test_throws KeyError plot_flight(model, states, p; outputs=["tension" => "none"])
        @test_throws KeyError plot_flight(model, states, p; point="none")
        kcu = plot_flight(model, states, p; point="1", outputs=["distance"])
        @test places(only(drawn(only(blocks(kcu, Axis3)), Lines)))[1] ≈
              at(states[:, 1], "pos")["pos"][:, 1]
    end

    @testset "the wing's solution is drawn along its span" begin
        fig = plot_wing(model, x, p)
        angle, lift, circulation, force = blocks(fig, Axis)
        @test [ax.ylabel[] for ax in blocks(fig, Axis)] ==
              ["angle of attack [deg]", "lift coefficient", "circulation [m²/s]",
               "force [N]"]
        @test force.xlabel[] == "along the span, y [m]"
        found = at(x, "alpha", "le_b", "te_b", "panel_force_le", "panel_force_te",
                   "panel_rho", "inflow_b", "p.induced_vel")
        line(ax) = only(drawn(ax, ScatterLines))
        middle = (found["le_b"] + found["te_b"]) / 2
        @test first.(line(angle)[1][]) ≈ (middle[2, 1:end-1] + middle[2, 2:end]) / 2
        @test heights(line(angle)) ≈ rad2deg.(vec(found["alpha"])) rtol = 1e-4
        loads = norm.(columns(found["panel_force_le"] + found["panel_force_te"]))
        @test heights(line(force)) ≈ loads rtol = 1e-4
        width = norm.(columns(diff(middle; dims=2)))
        speed = norm.(columns(found["inflow_b"] + found["p.induced_vel"]))
        lifts = vec(found["panel_rho"]) .* speed .* heights(line(circulation)) .* width
        @test sum(lifts) ≈ sum(loads) rtol = 0.15
        gap = found["te_b"] - found["le_b"]
        chord = norm.(columns((gap[:, 1:end-1] + gap[:, 2:end]) / 2))
        kutta = speed .* chord .* heights(line(lift)) / 2
        @test heights(line(circulation)) ≈ kutta rtol = 1e-4
    end

    @testset "the wing's way over the sphere is where it is seen from its base" begin
        fig = plot_sphere_trajectory(model, states, p; label="flight")
        ax = only(blocks(fig, Axis3))
        seen = [normalize(vec(at(state, "wing_pos")["wing_pos"]))
                for state in eachcol(states)]
        @test places(last(drawn(ax, Lines))) ≈ seen
        @test only(entries(fig)) == ["flight"]
        both = plot_sphere_trajectory(model, [states, states[:, 1:2]]; labels=["a", "b"])
        @test only(entries(both)) == ["a", "b"]
    end

    @testset "the wing is drawn in its own frame from three sides" begin
        found = at(x, "le_b", "te_b", "strut_le")
        extra = [0.5 0.5; 2.0 -2.0; 0.0 0.0]
        fig = plot_body_frame(model, x, p; dir=:top, extra_points=extra)
        ax = only(blocks(fig, Axis))
        @test (ax.xlabel[], ax.ylabel[]) == ("y [m]", "x [m]")
        leading, trailing = drawn(ax, Lines)
        @test places(leading) ≈ columns(found["le_b"][[2, 1], :])
        @test places(trailing) ≈ columns(found["te_b"][[2, 1], :])
        struts, given = drawn(ax, Scatter)
        @test length(places(struts)) == 2 * size(found["strut_le"], 2)
        @test places(given) ≈ columns(extra[[2, 1], :])
        front = only(blocks(plot_body_frame(model, x, p), Axis))
        @test places(first(drawn(front, Lines))) ≈ columns(found["le_b"][[2, 3], :])
        @test_throws ArgumentError plot_body_frame(model, x, p; dir=:below)
    end

    @testset "a flight is replayed by a slider and written as a film" begin
        fig = replay(model, states, p; dt=0.05)
        points = only(drawn(only(blocks(fig, Axis3)), Scatter))
        set_close_to!(only(blocks(fig, Slider)), 3)
        @test places(points) ≈ columns(at(states[:, 3], "pos")["pos"])
        @test only(blocks(fig, Label)).text[] == "0.15 s"
        mktempdir() do directory
            film = record_flight(joinpath(directory, "flight.gif"), model, states, p)
            @test filesize(film) > 0
        end
    end

    @testset "every wing of two kites is drawn, each where and as it flies" begin
        structure, settings, conditions =
            (read(joinpath(TWO_KITES, name), String)
             for name in ("structure.yml", "settings.json", "conditions.json"))
        slow = VortexSettings(relaxation=0.01, rtol=1e-12, max_iterations=20000)
        pair = Model(System(structure, settings; conditions); vortex=slow)
        y, q = state(pair), parameters(pair)
        names = ["wing", "wing_b"]
        found = evaluate(pair, y, q, "wing_pos", "axes", "le_b", "te_b", "alpha",
                         "strut_le", "panel_force_le", "panel_force_te", "aero_force_b",
                         "elevation")
        sections, of_panels, struts =
            ([wing_columns(pair, wing, part) for wing in 1:2]
             for part in ("sections", "panels", "struts"))
        @test (sections, of_panels, struts) == ([1:7, 8:12], [1:6, 7:10], [1:3, 4:6])
        frames = [(found["wing_pos"][:, wing], reshape(found["axes"][:, wing], 3, 3))
                  for wing in 1:2]
        placed(edge, wing) =
            frames[wing][1] .+ frames[wing][2] * found[edge][:, sections[wing]]

        ax = only(blocks(plot_geometry(pair, y, q; frames=true), Axis3))
        mesh = only(drawn(ax, Mesh))[1][]
        corners = [placed(edge, wing) for edge in ("le_b", "te_b") for wing in 1:2]
        @test Vector.(Makie.GeometryBasics.coordinates(mesh)) ≈
            columns(reduce(hcat, corners))
        @test length(Makie.GeometryBasics.faces(mesh)) == 2 * (6 + 4)
        edges = drawn(ax, Lines)
        @test [places(edge) for edge in edges] ≈ columns.(corners)
        segments, chords, forces, axes_drawn... = drawn(ax, LineSegments)
        @test length(places(chords)) == 2 * 12
        pull = places(forces)[2:2:end] - places(forces)[1:2:end]
        for wing in 1:2
            @test normalize(sum(pull[of_panels[wing]])) ≈
                  normalize(frames[wing][2] * found["aero_force_b"][:, wing])
        end
        for (axis, frame) in enumerate(axes_drawn)
            from, to = places(frame)[1:2:end], places(frame)[2:2:end]
            @test from ≈ first.(frames)
            @test normalize.(to - from) ≈ [turn[:, axis] for (_, turn) in frames]
        end

        fig = plot_wing(pair, y, q)
        angle = first(blocks(fig, Axis))
        @test [heights(line) for line in drawn(angle, ScatterLines)] ≈
              [rad2deg.(vec(found["alpha"])[of_panels[wing]]) for wing in 1:2]
        @test only(entries(fig)) == names
        for chosen in (2, "wing_b")
            one = plot_wing(pair, y, q; wing=chosen)
            load = only(drawn(last(blocks(one, Axis)), ScatterLines))
            loads = (found["panel_force_le"] + found["panel_force_te"])[:, 7:10]
            @test heights(load) ≈ norm.(columns(loads))
            @test isempty(entries(one))
        end
        @test_throws KeyError plot_wing(pair, y, q; wing=3)
        @test_throws KeyError plot_wing(pair, y, q; wing="none")

        top = only(blocks(plot_body_frame(pair, y, q; wing=2, dir=:top), Axis))
        @test places(first(drawn(top, Lines))) ≈ columns(found["le_b"][[2, 1], 8:12])
        @test length(places(only(drawn(top, Scatter)))) == 2 * 3
        first_wing = only(blocks(plot_body_frame(pair, y, q; dir=:top), Axis))
        @test places(first(drawn(first_wing, Lines))) ≈ columns(found["le_b"][[2, 1], 1:7])

        flown = fly!(start!(pair), 3, 0.01)
        flight = plot_flight(pair, flown; outputs=["elevation"], dt=0.01)
        paths = drawn(only(blocks(flight, Axis3)), Lines)
        over_time(field) =
            [evaluate(pair, state, q, field)[field] for state in eachcol(flown)]
        @test [places(path) for path in paths] ≈
              [[of[:, wing] for of in over_time("wing_pos")] for wing in 1:2]
        @test [heights(line) for line in drawn(only(blocks(flight, Axis)), Lines)] ≈
              [[rad2deg(of[wing]) for of in over_time("elevation")] for wing in 1:2]
        @test only(entries(flight)) == names
        sphere = plot_sphere_trajectory(pair, flown; label="flight")
        @test only(entries(sphere)) == ["flight, wing", "flight, wing_b"]
        @test length(drawn(only(blocks(sphere, Axis3)), Lines)) ==
              length(drawn(only(blocks(plot_sphere_trajectory(model, states, p), Axis3)),
                           Lines)) + 1
    end
end
