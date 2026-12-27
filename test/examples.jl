# Every script of examples/ runs, and what it finds is what its system must give.
using CairoMakie, MakieControlPlots
CairoMakie.activate!()

"""The names of the scripts of the examples."""
example_scripts() =
    [first(splitext(file)) for file in readdir(EXAMPLES) if endswith(file, ".jl")]

"""The module that the example `name` ran in, with all it defined."""
function ran(name)
    sandbox = Module(Symbol(name))
    redirect_stdout(devnull) do
        Base.include(sandbox, joinpath(EXAMPLES, name * ".jl"))
    end
    return sandbox
end

"""Whether what the example drew is a figure with `n_axes` axes of a `kind`."""
draws(example, n_axes, kind=Axis) =
    count(block -> block isa kind, example.figure.content) == n_axes

"""The files under a `folder`."""
files_under(folder) = [joinpath(root, file) for (root, _, files) in walkdir(folder)
                       for file in files]

const EXAMPLE_CHECKS = Dict(
    "hanging_mass" => function (example)
        weight = (1 + 724 * π / 4 * 0.005^2 * 4 / 2) * 9.81
        @test example.height ≈ 5 - 4 * (1 + weight / 500) atol = 5e-3
        @test example.tension[end] ≈ weight rtol = 1e-2
        @test draws(example, 1, Axis3)
    end,
    "catenary_line" => function (example)
        # a chain of 10 m over 8 m: sinh(u) / u = 10 / 8 and a sag of 4 (cosh(u) - 1) / u
        @test example.sag ≈ 2.659 rtol = 0.04
        @test draws(example, 1, Axis3)
    end,
    "pulley" => function (example)
        @test example.tension["seg1"] > 0.5
        @test example.tension["seg1"] ≈ example.tension["seg2"] rtol = 0.1
    end,
    "saddle_form" => function (example)
        pos = evaluate(example.model, example.states[:, end], parameters(example.model),
                       "pos")["pos"]
        joined = ends(example.model.system, "segments")
        neighbours(point) = [sum(pair) - point for pair in eachcol(joined) if point in pair]
        for point in free_points(example.model)
            around = pos[:, neighbours(point)]
            @test pos[:, point] ≈ sum(around; dims=2) / size(around, 2) atol = 0.02
        end
        @test maximum(example.displacement) > 0.5
    end,
    "airbag" => function (example)
        heights = reshape(evaluate(example.model, example.states[:, end], example.p,
                                   "pos")["pos"][3, :], 5, 5)
        @test heights ≈ heights' rtol = 1e-6
        @test heights ≈ reverse(heights) rtol = 1e-6 # the diagonals turn onto themselves
        @test all(>(0.01), heights[2:4, 2:4])
        flat = evaluate(example.model, state(example.model), example.p, "pos")["pos"]
        @test sum(example.pressure_forces(flat, 100.0); dims=2) ≈ [0, 0, 100] atol = 1e-9
    end,
    "coupled_tether_deflection" => function (example)
        # a line of 8.2 m bent to a parabola over 8 m: its sag is sqrt(3 / 8 * 8 * 0.2)
        @test example.deflection ≈ sqrt(0.6) rtol = 0.03
    end,
    "custom_tape_winch" => function (example)
        @test example.len[findlast(<(15), example.times)] ≈ 45 atol = 1e-2
        @test example.len[end] ≈ 55 atol = 1e-2
        @test 45 - 1e-3 < minimum(example.len) && maximum(example.len) < 55 + 1e-3
        @test maximum(abs, example.speed) ≈ 1.0 rtol = 1e-2
        @test draws(example, 2)
    end,
    "coupled_2plate_kite" => function (example)
        @test all(isfinite, example.states)
        @test example.heading == vec(example.log["heading"])
        @test abs(example.heading[end]) > 1
    end,
    "coupled_2plate_kite_linear_vsm" => function (example)
        @test all(isfinite, example.states)
        heading = evaluate(example.model, example.states[:, end], example.p[:, end],
                           "heading")["heading"]
        @test only(heading) < -1
        @test statistics(example.model).circulation_seconds > 0
    end,
    "coupled_linearize" => function (example)
        @test size(example.A) == (61, 61) && size(example.B) == (61, 1)
        @test size(example.C) == (3, 61) && size(example.D) == (3, 1)
        direction = normalize(sin.(1:61))
        moved(step) = rate(example.model, example.x + step * direction, example.p)
        # a step that the circulation, solved to 1e-5, changes more by and no line falls slack in
        @test example.A * direction ≈ (moved(5e-5) - moved(-5e-5)) / 1e-4 rtol = 1e-5
        # SymbolicAWEModels.jl after `find_steady_state!` of its coupled_linearize.jl
        archive = joinpath(EXAMPLES, "..", "tests", "data", "agreement",
                           "rigid_steady.json.gz")
        settled = JSON.parse(read(`gzip -dc $archive`, String))["log"][2]
        pull = only(settled["outputs"]["winch_force"])
        flown = evaluate(example.model, example.x, example.p, "pos", "winch_force")
        @test maximum(abs, flown["pos"] - reduce(hcat, settled["pos"])) < 7e-3
        @test only(flown["winch_force"]) ≈ pull rtol = 0.02
    end,
    "vsm_linearization" => function (example)
        @test size(example.jacobian) == (6, 8)
        @test 2 < example.jacobian[1, 1] < 2π
        @test draws(example, 48)
    end,
    "sam_tutorial" => function (example)
        @test 1 < example.reeled_in < 20
        @test example.wing.n_states > example.pulley.n_states
    end,
    "menu" => function (example)
        @test sort([example.examples; "menu"]) == sort(example_scripts())
    end,
    "tube_formulations" => function (example)
        laws, energy, saturating = example.deflections
        # Breukels' cantilever of this radius and pressure bends 7.30 mm under 5 N
        @test laws[1] ≈ 7.30e-3 rtol = 0.06
        @test saturating[1] ≈ 7.30e-3 rtol = 0.06
        @test laws ≈ energy rtol = 1e-3
        @test all(saturating .> laws)
        @test issorted(laws)
    end,
    "inflated_beam_fit" => function (example)
        @test example.deflections ≈ example.expected rtol = 0.03
        @test example.deflections[end] > 10 * example.deflections[1]
    end,
    "cosine_steering_trajectory" => function (example)
        @test example.gap < 1e-3
        @test norm(example.cosine_path(0.9 * example.first_zero * example.ω)[:, end]) > 0.1
        @test all(isfinite, example.states)
        @test draws(example, 2)
    end,
    "heading_gate" => function (example)
        @test example.on_sphere[end] < -1 && example.in_wind[end] < -1
        @test example.on_sphere[end] ≈ example.in_wind[end] atol = 0.5
        @test example.wind_frame_heading([0.0, 0, -1], [1.0, 0, 0]) ≈ 0 atol = 1e-12
        @test example.wind_frame_heading([0.0, 1, 0], [1.0, 0, 0]) ≈ π / 2
        @test draws(example, 2)
    end,
    "backend_scaling" => function (example)
        @test issorted(row.states for row in example.rows)
        @test all(row -> row.build > 0 && row.rate > 0 && row.step > 0, example.rows)
    end,
    "cold_start" => function (example)
        @test all(>(0), values(example.seconds))
    end)

@testset "the examples run and find what their systems must give" begin
    there = files_under(EXAMPLES)
    @test sort(example_scripts()) == sort(collect(keys(EXAMPLE_CHECKS)))
    @testset "$name" for name in example_scripts()
        Base.invokelatest(EXAMPLE_CHECKS[name], Base.invokelatest(ran, name))
    end
    @test files_under(EXAMPLES) == there
end
