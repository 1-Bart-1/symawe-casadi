using JSON, SparseArrays, SymAWECasADi, Test

const V3 = joinpath(@__DIR__, "..", "tests", "data", "v3")
unzipped(name) = read(`gzip -dc $(joinpath(V3, name))`, String)
document(name) = read(joinpath(V3, name), String)

v3_system() = System(document("v3_structure.yml"), document("v3_settings.yml");
                     conditions=unzipped("v3_conditions.json.gz"))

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

    @testset "live polars come from the network the package carries" begin
        @test_throws "flies by the pressure" use_live_polars!(v3_system())
        conditions = JSON.parse(unzipped("v3_conditions.json.gz"))
        around = range(0, 2pi, 41)[1:end-1]
        x, y = (1 .+ cos.(around)) ./ 2, 0.06 .* sin.(around)
        per_strut(value) = fill(value, length(conditions["mesh"]["strut_le"]))
        conditions["aero_mode"] = "pressure"
        conditions["mesh"]["surface"] = Dict(
            "alpha" => [-1, 1], "x" => per_strut(x), "y" => per_strut(y),
            "cp" => per_strut(fill([0, 0], 40)), "cf" => per_strut(fill([0, 0], 40)))
        system = System(document("v3_structure.yml"), document("v3_settings.yml");
                        conditions=JSON.json(conditions))
        model = Model(use_live_polars!(system; model_size="xxsmall");
                      vortex=VortexSettings())
        out = evaluate(model, state(model), parameters(model), "p.live_polars")
        polars = out["p.live_polars"]
        @test size(polars, 1) == 27
        @test all(polars[9, :] .> polars[1, :])
    end

    @testset "a beam kite is refined and written" begin
        system = read_system(joinpath(V3, "v3_beam_structure.yml"),
                             joinpath(V3, "v3_settings.yml"))
        n_tubes = length(component_names(system, "tubes"))
        remove_wing!(split_tubes!(split_lines!(system, 2), 3))
        @test length(component_names(system, "tubes")) == 3n_tubes
        mktempdir() do directory
            path = write_system(joinpath(directory, "beam.yml"), system, "beam")
            read_back = read_system(path, joinpath(V3, "v3_settings.yml"))
            @test state(Model(read_back)) ≈ state(Model(system))
        end
    end

    @testset "a state in balance is at rest" begin
        settings = document("v3_settings.yml")
        hanging_text = """
            metadata:
              {name: line, description: "", note: "", awesIO_version: 0.1.0,
               schema: structure_schema.yml, n_points: 2, connectivity_sha:
               d515a8af37debb0d04e7718442eac3160b21b2aac4546bba68e5aefcab5c68da}
            materials:
              headers: [name, law, parameters]
              units: ["-", "-", "-"]
              data: [[line, linear, {density: 724.0, youngs_modulus: 8.0e+9}]]
            points:
              headers: [name, fixed, body, pos_ENU, extra_mass]
              units: ["-", "-", "-", m, kg]
              data: [[top, true, null, [0, 0, 10], 0], [end, false, null, [0, 0, 8.99], 5]]
            segments:
              headers: [name, points, rest_length, diameter, material]
              units: ["-", "-", m, m, "-"]
              data: [[line, [top, end], 1.0, 0.004, line]]
            """
        model = Model(System(hanging_text, settings))
        x, balance = find_equilibrium(model, state(model), parameters(model);
                                      hold_pose=false, rtol=1e-9)
        @test Bool(balance.converged)
        @test maximum(abs, rate(model, x, parameters(model))) < 1e-6
        out = evaluate(model, x, parameters(model), "tension")
        @test only(out["tension"]) > 5 * 9.8
        @test_throws ErrorException evaluate(model, x, parameters(model), "nothing")
        @test_throws DimensionMismatch rate(model, x[1:2], parameters(model))
        @test_throws DimensionMismatch state(model; vel=zeros(1, 3))
        @test isempty(check_run(model, x, parameters(model)))
        @test_throws "mass of end must be positive" check_run(
            model, x, parameters(model; extra_mass=[0 -5.0]))

        held, balance = find_equilibrium(model, x, parameters(model); base_point="top")
        @test Bool(balance.converged) && held ≈ x
        angle, turn_rate = 0.6, -2.5
        swung = state(model; pos=[sin(angle), 0, 10 - cos(angle)], vel=[0, 1.0, 0])
        calm = parameters(model; wind_ground=0)
        circling, found = find_equilibrium(model, swung, calm; base_point="top",
                                           flying=true, turn_rate, rtol=1e-10)
        @test Bool(found.converged)
        @test part(model, circling, "x.vel")[2] ≈ -9.81 * sin(angle) / turn_rate rtol = 1e-6
        @test collect(found.velocity) ≈ vec(part(model, circling, "x.vel"))
        @test steer(model, circling, parameters(model), 0.0; base_point="top") ==
              parameters(model)
        @test steer(model, circling, parameters(model), 1.0; base_point="top") !=
              parameters(model)
        @test_throws "turn rate" find_equilibrium(model, x, parameters(model);
                                                  base_point="top", turn_rate=0.1)
        settled = find_steady_state(model, x, parameters(model); duration=0.2)
        @test settled ≈ x atol = 1e-5
        states = simulate!(model, x, parameters(model), zeros(0, 4), 0.05)
        @test states[:, end] ≈ settled atol = 1e-5
        @test (model.run.abs_tol, model.run.sample_freq) == (1e-6, 20)
        model.run.sample_freq, model.run.sim_time = 10, 0.4
        @test simulate!(model, x, parameters(model)) ==
              simulate!(model, x, parameters(model), zeros(0, 4), 0.1)
        @test copy(model).run.sim_time == 0.4
        by_state, _ = linearize(model, x, parameters(model), "tension", "pos")
        @test size(by_state) == (1 + 3 * 2, length(x))

        aside = (base_point="top", rot_point="end", elevation=-60.0, azimuth=90.0,
                 heading=0.0)
        turned = part(model, reposition(model, x, aside), "x.pos")
        length_hung = hypot((part(model, x, "x.pos") - [0, 0, 10])...)
        @test turned ≈ [0, cosd(60) * length_hung, 10 - sind(60) * length_hung] atol = 1e-9
        colourful = replace(hanging_text, "diameter, material" => "diameter, material, dye",
                            "m, m, \"-\"" => "m, m, \"-\", \"-\"", "0.004, line" => "0.004, line, red")
        @test_throws "segments has the column dye" System(colourful, settings)
        placed = place!(System(colourful, settings; strict=false), aside)
        @test part(model, state(Model(placed)), "x.pos")[2] ≈ cosd(60) * 1.01

        mktempdir() do directory
            file = save_state(joinpath(directory, "state.json"), model, x, parameters(model))
            @test load_state(file, model) == (x, parameters(model))
            write(joinpath(directory, "line.yaml"), hanging_text)
            write(joinpath(directory, "settings.yaml"), settings)
            project = joinpath(directory, "system.yaml")
            write(project, "system: {sim_settings: settings.yaml, " *
                           "structural_geometry: line.yaml}")
            @test state(Model(read_project(project))) == state(model)
            @test_throws "vsm_settings is missing" project_file(project, "vsm_settings")
        end
    end

    @testset "a wing gets its aerodynamic mesh from its files" begin
        recorded = Model(v3_system())
        structure, settings = (joinpath(V3, name) for name in ("v3_structure.yml",
                                                               "v3_settings.yml"))
        named = read_system(structure, settings;
                            aero_geometry=joinpath(V3, "cfd_aero_geometry.yaml"),
                            vsm_settings=joinpath(V3, "vsm_settings.yaml"))
        edges(model) = evaluate(model, state(model), parameters(model), "le_b", "te_b")
        for system in (named, read_project(joinpath(V3, "system.yaml")))
            found, given = edges(Model(system)), edges(recorded)
            @test found["le_b"] ≈ given["le_b"] atol = 1e-9
            @test found["te_b"] ≈ given["te_b"] atol = 1e-9
        end
    end

    if VERSION >= v"1.11"
        @testset "every export is documented" begin
            @test isempty(Docs.undocumented_names(SymAWECasADi))
        end
    end
end
