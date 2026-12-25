using JSON, SparseArrays, SymAWECasADi, Test

include("systems.jl")

"""One vector per logged step, side by side; a list of vectors is flattened."""
logged(flight, key) =
    reduce(hcat, reduce(vcat, entry[key]; init=Float64[]) for entry in flight)

"""What the `flight` logged at one `step`, as a vector."""
logged(flight, key, step) = vec(logged(flight[step:step], key))

"""The state the `flight` logged at a `step`."""
function logged_state(model, flight, step)
    of_point(key) = reshape(logged(flight, key, step), 3, :)[:, free_points(model)]
    lines = (:pulley_len, :pulley_vel, :tether_len, :winch_vel)
    return state(model; pos=of_point("pos"), vel=of_point("vel"),
                 (key => logged(flight, string(key), step) for key in lines)...)
end

@testset "SymAWECasADi" begin
    flight = JSON.parse(unzipped("v3_flight.json.gz"))

    @testset "the V3 kite flies as SymbolicAWEModels.jl logged it" begin
        model = Model(v3_system())
        first, last = 61, 101
        steps = first:last-1
        p = reduce(hcat, parameters(model;
                                    rest_length=logged(flight, "rest_length", k + 1),
                                    induced_vel=logged(flight, "induced_vel", k),
                                    chord_weight=logged(flight, "chord_weight", k))
                   for k in steps)
        start!(model, logged_state(model, flight, first))
        states = fly!(model, p, 0.05)
        expected = reshape(logged(flight, "pos", last), 3, :)[:, free_points(model)]
        @test part(model, states[:, end], "x.pos") ≈ expected atol = 1e-3
        @test statistics(model).steps >= length(steps)
        @test all(==(-50.0), part(model, parameters(model; torque=-50.0), "p.torque"))
    end

    @testset "with its own circulation: linearized, and copied to threads" begin
        settings = VortexSettings(relaxation=0.01, rtol=1e-10, max_iterations=20000)
        model = Model(v3_system(); vortex=settings)
        x = logged_state(model, flight, 251)
        p = parameters(model; rest_length=logged(flight, "rest_length", 251))
        by_state, by_parameters = linearize(model, x, p)
        @test size(by_state) == (length(x), length(x))
        dp = zero(p)
        part(model, dp, "p.rest_length") .= 1e-6 .* part(model, p, "p.rest_length")
        change = (rate(model, x, p + dp) - rate(model, x, p - dp)) / 2
        @test by_parameters * dp ≈ change rtol = 1e-5

        fly(model) = step!(start!(model, x), p, 0.05)
        alone = fly(model)
        copies = [copy(model) for _ in 1:4]
        together = fetch.([Threads.@spawn fly(copy) for copy in copies])
        @test all(==(alone), together)
    end

    @testset "a beam kite is refined and written" begin
        system = v3_beam_system()
        n_tubes = length(component_names(system, "tubes"))
        remove_wing!(split_tubes!(split_lines!(system, 2), 3))
        @test length(component_names(system, "tubes")) == 3n_tubes
        joined = tube_bodies(Model(system))
        @test size(joined) == (2, 3n_tubes)
        @test extrema(joined) == (1, length(component_names(system, "bodies")))
        mktempdir() do directory
            path = write_system(joinpath(directory, "beam.yml"), system, "beam")
            read_back = read_system(path, v3_path("v3_settings.yml"))
            @test state(Model(read_back)) ≈ state(Model(system))
        end
    end

    @testset "a trimmed state is at rest" begin
        model = Model(hanging_line())
        @test segment_points(model) == [1; 2;;]
        @test segment_winches(model) == [0]
        x = find_trim(model, state(model), parameters(model))
        @test maximum(abs, rate(model, x, parameters(model))) < 1e-6
        out = evaluate(model, x, parameters(model), "tension")
        @test only(out["tension"]) > 5 * 9.8
        @test_throws ErrorException evaluate(model, x, parameters(model), "nothing")
        @test_throws DimensionMismatch rate(model, x[1:2], parameters(model))
        @test_throws DimensionMismatch state(model; vel=zeros(1, 3))
    end

    @testset "a flat wing alone" begin
        wing, le, te, inflow = flat_wing()
        n = size(inflow, 2)
        @test_throws ErrorException sensitivity(wing)
        @test_throws DimensionMismatch solve!(wing, le', te', inflow')
        @test_throws DimensionMismatch Wing(zeros(11), zeros(n, 11), zeros(11, n),
                                            zeros(n, 11))
        solve!(wing, le, te, inflow)
        found = coefficients(wing, 1.225, (0.25, 0, 0), 10.0)
        @test 0.7 * 2π / (1 + 2 / 10) < found.cl / 0.1 < 2π
        @test abs(found.cs) < 1e-10
        @test size(sensitivity(wing)) == (4n, 9n + 6)
    end

    @testset "the package loads no plotting library" begin
        @test isnothing(Base.get_extension(SymAWECasADi, :SymAWECasADiMakieExt))
        @test !any(contains("Makie"), string.(keys(Base.loaded_modules)))
        @test_throws MethodError plot_kite(nothing, nothing, nothing)
    end

    if VERSION >= v"1.11"
        @testset "every export is documented" begin
            @test isempty(Docs.undocumented_names(SymAWECasADi))
        end
    end
end
