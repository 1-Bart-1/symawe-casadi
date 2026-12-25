using JSON, MakieControlPlots, SymAWECasADi, Test
using MakieControlPlots: CairoMakie
using MakieControlPlots.Makie

include("../systems.jl")

CairoMakie.activate!()

in_axes(figure) = filter(block -> block isa Union{Axis, Axis3}, figure.content)

"""The positions of every plot of a `kind` in the figure's axes, plot by plot."""
drawn(figure, kind) = [plot[1][] for axis in in_axes(figure)
                       for plot in axis.scene.plots if plot isa kind]

ordinates(figure) = [axis.ylabel[] for axis in in_axes(figure) if axis isa Axis]

"""Whether the figure comes out as a picture with something on it."""
renders(figure) = length(unique(Makie.colorbuffer(figure; backend=CairoMakie))) > 10

@testset "plots" begin
    @testset "a flight of the V3 kite" begin
        model = Model(v3_system())
        flight = JSON.parse(unzipped("v3_flight.json.gz"))[1]
        x = state(model)
        p = parameters(model;
                       induced_vel=Float64.(reduce(vcat, flight["induced_vel"])),
                       chord_weight=Float64.(flight["chord_weight"]))
        n_steps, duration = 5, 0.02
        parameters_flown = repeat(p, 1, n_steps)
        start!(model, x)
        states = fly!(model, parameters_flown, duration)

        n_segments = size(segment_points(model), 2)
        n_reeled = count(>(0), segment_winches(model))
        kite, whole = plot_kite(model, x, p), plot_kite(model, x, p; whole=true)
        lines_of(figure) = last(drawn(figure, LineSegments))
        @test length(lines_of(kite)) == 2 * (n_segments - n_reeled)
        @test length(lines_of(whole)) == 2 * n_segments
        ground = minimum(end_point -> end_point[3], lines_of(whole))
        @test ground < minimum(end_point -> end_point[3], lines_of(kite)) - 50
        canopy = Makie.coordinates(only(drawn(kite, Makie.Mesh)))
        strut_ends = eachcol(evaluate(model, x, p, "pos")["pos"][:, 2:21])
        to_canopy(strut_end) = minimum(vertex -> maximum(abs, vertex - strut_end), canopy)
        @test all(<(1e-3), to_canopy.(strut_ends))
        @test renders(kite) && renders(whole)

        figure = plot_flight(model, parameters_flown, states, duration)
        @test ordinates(figure) ==
              ["height [m]", "tether force [N]", "angle of attack [°]"]
        path, height, force, alpha = drawn(figure, Lines)
        last_state = evaluate(model, states[:, end], p, "wing_pos", "tension", "alpha")
        @test last(path) ≈ Point3f(vec(last_state["wing_pos"]))
        @test last(height) ≈ Point2f(n_steps * duration, last_state["wing_pos"][3])
        @test last(force)[2] ≈
              maximum(last_state["tension"][segment_winches(model) .> 0]) rtol = 1e-5
        @test last(alpha)[2] ≈
              rad2deg(sum(last_state["alpha"]) / length(last_state["alpha"])) rtol = 1e-5
        @test renders(figure)
        @test_throws DimensionMismatch plot_flight(model, parameters_flown[:, 1:2], states,
                                                   duration)
    end

    @testset "a beam kite with its tubes" begin
        model = Model(v3_beam_system())
        x = state(model)
        figure = plot_kite(model, x, parameters(model))
        tubes = first(drawn(figure, LineSegments))
        bodies = part(model, x, "x.body_pos")
        n_reeled = count(>(0), segment_winches(model))
        @test 0 < n_reeled < size(segment_points(model), 2)
        @test length(last(drawn(figure, LineSegments))) ==
              2 * (size(segment_points(model), 2) - n_reeled)
        @test tubes == [Point3f(bodies[:, body]) for body in vec(tube_bodies(model))]
        @test renders(figure)
    end

    @testset "a system without a wing" begin
        model = Model(hanging_line())
        p = repeat(parameters(model), 1, 3)
        states = fly!(start!(model, state(model; pos=[0; 1; 9;;])), p, 0.1)
        @test_throws "point" plot_flight(model, p, states, 0.1)
        figure = plot_flight(model, p, states, 0.1; point=2)
        @test ordinates(figure) == ["height [m]"]
        @test first(drawn(figure, Lines)) ==
              [Point3f(vec(part(model, x, "x.pos"))) for x in eachcol(states)]
        @test renders(figure) && renders(plot_kite(model, states[:, end], p[:, end]))
    end

    @testset "a tether with a winch at each end" begin
        model = Model(hanging_line("""
            tethers: {headers: [name, start_point, end_point, segments],
                      data: [[tether, top, end, [line]]]}
            winches: {headers: [name, tethers, winch_point],
                      data: [[ground, [tether], top], [aboard, [tether], end]]}
            """))
        x, p = state(model), parameters(model)
        figure = plot_flight(model, p, x, 0.1; point=2)
        @test ordinates(figure) == ["height [m]", "tether force [N]"]
        tension = only(evaluate(model, x, p, "tension")["tension"])
        @test only(last(drawn(figure, Lines))) ≈ Point2f(0.1, tension)
    end

    @testset "the circulation of a wing" begin
        wing, le, te, inflow = flat_wing()
        solve!(wing, le, te, inflow)
        figure = plot_circulation(wing, le, te)
        circulation, components... = drawn(figure, ScatterLines)
        middles = range(-4.6875, 4.6875, 16)
        @test circulation ≈ Point2f.(middles, wing.circulation)
        @test last.(reduce(hcat, components)) ≈ wing.induced_vel'
        @test renders(figure)
        @test_throws DimensionMismatch plot_circulation(wing, le', te')
    end
end
