using CMake_jll, JSON, LinearAlgebra, OrdinaryDiffEqRosenbrock, SparseArrays, SymAWECasADi
using Test, Xfoil

const V3 = joinpath(@__DIR__, "..", "tests", "data", "v3")
const TWO_KITES = joinpath(@__DIR__, "..", "tests", "data", "two_kites")
const EXAMPLES = joinpath(@__DIR__, "..", "examples")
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

"""The CMake on the path, else that of CMake_jll."""
build_tool() = isnothing(Sys.which("cmake")) ? cmake() : `cmake`

"""A weight of 5 kg on a line of 1 m below a point that is held."""
const HANGING_LINE = """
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

"""The rotation of a unit quaternion, scalar first."""
function rotation(quat)
    w, x, y, z = quat
    return [1-2(y^2+z^2) 2(x*y-w*z) 2(x*z+w*y)
            2(x*y+w*z) 1-2(x^2+z^2) 2(y*z-w*x)
            2(x*z-w*y) 2(y*z+w*x) 1-2(x^2+y^2)]
end

"""The quaternion of the rotation `by` after the one of `quat`."""
turned_by(by, quat) =
    [by[1] * quat[1] - dot(by[2:4], quat[2:4]);
     by[1] * quat[2:4] + quat[1] * by[2:4] + cross(by[2:4], quat[2:4])]

"""
The centre line of a tube at `parts` equal parts of its chord as `beam_centerline` of
SymbolicAWEModels.jl's Makie extension has it, with `timoshenko_element_frame`: `now` and
`rest` each hold the place and the rotation of its first end and those of its second.
"""
function beam_centerline(now, rest, parts)
    function element_frame((from, turn, to, _))
        e1 = normalize(to - from)
        e2 = normalize(turn[:, 2] - dot(turn[:, 2], e1) * e1)
        return [e1 e2 cross(e1, e2)]
    end
    frame, at_rest = element_frame(now), element_frame(rest)
    small(turn) = [turn[3, 2] - turn[2, 3], turn[1, 3] - turn[3, 1],
                   turn[2, 1] - turn[1, 2]] / 2
    theta_a = small(frame' * now[2] * (at_rest' * rest[2])')
    theta_b = small(frame' * now[4] * (at_rest' * rest[4])')
    len = norm(now[3] - now[1])
    return map(0:parts) do k
        frac = k / parts
        n2, n4 = len * (frac - 2frac^2 + frac^3), len * (frac^3 - frac^2)
        now[1] + frame * [frac * len, n2 * theta_a[3] + n4 * theta_b[3],
                          -(n2 * theta_a[2] + n4 * theta_b[2])]
    end
end

@testset "SymAWECasADi" begin
    flight = JSON.parse(unzipped("v3_flight.json.gz"))

    @testset "the V3 kite flies as SymbolicAWEModels.jl logged it" begin
        archive = joinpath(V3, "..", "agreement", "v3.json.gz")
        recording = JSON.parse(read(`gzip -dc $archive`, String))
        model = Model(System(document("v3_structure.yml"), document("v3_settings.yml");
                             conditions=JSON.json(recording["conditions"])))
        after = Dict(entry["step"] => [entry] for entry in recording["log"])
        steps = 60:99
        p = reduce(hcat, parameters(model;
                                    rest_length=logged(after[k + 1], "rest_length", 1),
                                    induced_vel=logged(after[k], "induced_vel", 1),
                                    chord_weight=logged(after[k], "chord_weight", 1))
                   for k in steps)
        start!(model, logged_state(model, after[first(steps)], 1))
        states = fly!(model, p, 0.05)
        positions = reshape(logged(after[last(steps) + 1], "pos", 1), 3, :)
        expected = positions[:, free_points(model)]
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

    @testset "a number changed in place is the one the next step reads" begin
        system = v3_system()
        model = Model(system)
        x, dt = logged_state(model, flight, 251), 0.05
        start!(model, x)
        plain, other = step!(copy(model), dt), copy(model)

        name = component_names(system, "segments")[3]
        for segment in (model.system.segments[3], other.system.segments[name])
            segment.unit_stiffness *= 0.5
            segment.has_drag = !segment.has_drag
        end
        point = model.system.points[free_points(model)[5]]
        point.external_force = [0.0, 0.0, 9.0]
        point.external_force[2] = 5
        other.system.points[point.name].external_force = [0.0, 5.0, 9.0]
        @test part(model, parameters(model), "p.external_force", point.name) == [0, 5, 9]
        changed = step!(model, dt)
        @test changed == step!(other, dt)
        @test !isapprox(changed, plain; rtol=1e-9)
        @test point.pos == part(model, changed, "x.pos", point.name)
        @test point.pos !== point.pos && point.pos == present_state(model)[13:15]

        system.segments[3].unit_stiffness = model.system.segments[3].unit_stiffness
        @test Model(system).system.segments[3].unit_stiffness ==
              model.system.segments[3].unit_stiffness
        @test model.system.winches[1].brake isa Bool
        @test model.system.environment.profile_law isa Int
        @test size(model.system.wing.induced_vel, 1) == 3
        @test length(model.system.wings) == 1 &&
              model.system.wings[1].name == model.system.wing.name
        @test :tension in propertynames(model.system.segments[1])

        tension = model.system.segments[3].tension
        x = present_state(model)
        @test tension ≈ evaluate(model, x, nothing, "tension")["tension"][3]
        @test_throws "cannot be changed" model.system.segments[3].tension = 3.0
        @test_throws "cannot be changed" point.acc[1] = 3.0
        @test_throws "is part of what a model is built as" point.fixed = true
        @test_throws "have no stiffness" model.system.segments[3].stiffness
        @test_throws DimensionMismatch point.external_force = [1.0, 2.0]
        @test_throws KeyError model.system.points["nowhere"]
        @test_throws BoundsError model.system.points[0]
        @test_throws MethodError Model(model.system)
        @test_throws "no kind of component" property_names(:kites)

        pos = system.points[2].pos
        split_lines!(system, 2)
        @test_throws "changed as a whole" pos[1]
    end

    @testset "a kite flies on a law of one's own, compiled apart" begin
        build = mktempdir()
        example = joinpath(@__DIR__, "..", "examples", "own_laws")
        run(pipeline(`$(build_tool()) -S $example -B $build
                      -Dsymawe_casadi_DIR=$(cmake_dir())`; stdout=devnull))
        run(pipeline(`$(build_tool()) --build $build`; stdout=devnull))
        load_laws(joinpath(build, "libown_laws.$(Base.Libc.Libdl.dlext)"))
        v3_on(dynamics) =
            System(replace(document("v3_structure.yml"), "model: TorqueWinch" => dynamics),
                   document("v3_settings.yml");
                   conditions=unzipped("v3_conditions.json.gz"))
        function reeling(dynamics)
            model = Model(v3_on(dynamics))
            model.system.winches[1].brake = false
            model.system.winches[1].torque = -200.0
            return model
        end
        built_in, own = reeling("model: TorqueWinch"), reeling("model: PlainTorqueWinch")
        x = logged_state(own, flight, 61)
        @test rate(own, x, nothing) ≈ rate(built_in, x, nothing) rtol = 1e-12
        flights = map((built_in, own)) do model
            start!(model, x; abstol=1e-8, reltol=1e-8)
            fly!(model, 4, 0.05)
        end
        # the circulation is iterated to 1e-6, which lets rounding grow to that
        @test flights[2] ≈ flights[1] rtol = 1e-5
        @test !isapprox(part(own, flights[2][:, end], "x.tether_len"),
                        part(own, x, "x.tether_len"); atol=1e-3)

        braked = reeling("model: GeneratorWinch, generator_gain: 40.0")
        winch = braked.system.winches[1]
        @test winch.generator_gain == 40.0
        @test :generator_gain in propertynames(winch)
        @test !(:generator_gain in propertynames(built_in.system.winches[1]))
        moving = state(braked; winch_vel=0.5)
        acc() = evaluate(braked, moving, nothing, "d.winch_vel")["d.winch_vel"][1]
        before = acc()
        winch.generator_gain = 60.0
        @test acc() - before ≈ -20.0 * 0.5 / winch.inertia
        gain = only(part(braked, 1:length(parameters(braked)), "p.winch_generator_gain"))
        speed = only(part(braked, 1:length(moving), "x.winch_vel"))
        @test linearize(braked, moving, nothing)[2][speed, gain] ≈ -0.5 / winch.inertia
        lagged = reeling("model: LaggedWinch, motor_lag: 0.2, motor_torque: -50.0")
        @test lagged.system.winches[1].motor_torque == -50.0
        @test :motor_torque in propertynames(lagged.system.winches[1])
        @test only(part(lagged, state(lagged), "x.winch_motor_torque")) == -50.0
        @test_throws "generator_gain is missing" v3_on("model: GeneratorWinch")
        @test_throws "is SailWinch, none of the winch laws" v3_on("model: SailWinch")
    end

    @testset "numbers in use keep their model" begin
        vectors = [Model(v3_system()).system.points[k].pos for k in 2:9]
        expected = [copy(vector) for vector in vectors]
        GC.gc()
        crowd = [Model(v3_system()) for _ in 1:4]
        @test vectors == expected && length(crowd) == 4
    end

    @testset "the aerodynamics are solved a step early, on another core" begin
        model = Model(v3_system(); vortex=VortexSettings(relaxation=0.01, rtol=1e-6))
        x, dt = logged_state(model, flight, 251), 0.05
        function flown(when::Symbol)
            late = copy(model)
            late.aero_solve = when
            return fly!(start!(late, x), 8, dt)
        end
        lagged = flown(:lagged)
        @test flown(:threaded) == lagged
        @test flown(:now) != lagged
        @test flown(:now)[:, 1] == lagged[:, 1]
        function frozen(when::Symbol)
            held = copy(model)
            held.aero_solve, held.run.aero_interval = when, 0
            return fly!(start!(held, x), 8, dt)
        end
        @test frozen(:now) == frozen(:lagged)
        @test frozen(:now)[:, 1] == flown(:now)[:, 1] && frozen(:now) != flown(:now)
        from_file = VortexSettings(v3_system()).options
        @test from_file == VortexSettings().options
        @test (from_file.loop, from_file.viscosity, from_file.lifting_line) == (0, 0, 0)
        @test VortexSettings(v3_system(); viscosity=0.035).options.viscosity == 0.035
        @test (from_file.from_last, from_file.newton_iterations, from_file.patience) ==
              (1, 200, 0)
        @test VortexSettings(; from_last=0, relaxation=0).options.from_last == 0
        @test VortexSettings(v3_system(); wing=1).options == from_file
        two_kites = System(read(joinpath(TWO_KITES, "structure.yml"), String),
            read(joinpath(TWO_KITES, "settings.json"), String);
            conditions=read(joinpath(TWO_KITES, "conditions.json"), String))
        own = [VortexSettings(; leg_force=1), VortexSettings(; span_friction=1.81e-5)]
        pair = Model(two_kites; vortex=own)
        on_legs = evaluate(pair, state(pair), parameters(pair), "p.leg_force")
        on_legs = on_legs["p.leg_force"]
        @test !iszero(on_legs[:, 1:7]) && iszero(on_legs[:, 8:12])
        @test_throws "2 wings, not 3" Model(two_kites; vortex=[own; own[1:1]])
        @test Model(v3_system(); aero_solve=:threaded).aero_solve === :threaded
        @test_throws ArgumentError model.aero_solve = :later

        own = start!(copy(model), x)
        solved = solve_aero!(snapshot_aero!(own))
        states = map(1:8) do k
            use_aero!(own, solved)
            k == 1 && return step!(own, dt)
            worker = Threads.@spawn solve_aero!($(snapshot_aero!(own)))
            state = step!(own, dt)
            solved = fetch(worker)
            return state
        end
        @test reduce(hcat, states) == lagged

        mktempdir() do directory
            first = copy(model)
            first.aero_solve = :lagged
            fly!(start!(first, x), 5, dt)
            file = save_flight(joinpath(directory, "flight.json"), first)
            resumed = load_flight!(file, Model(
                v3_system(); vortex=VortexSettings(relaxation=0.01, rtol=1e-6)))
            @test resumed.aero_solve === :lagged && resumed.flight_time == first.flight_time
            @test fly!(resumed, 3, dt) == lagged[:, 6:8]

            p = parameters(model)
            torque = 0.1 * rand(length(part(model, p, "p.torque")), 6)
            whole = simulate!(copy(model), x, p, torque, dt; torque_damp=0.5)
            begun = copy(model)
            simulate!(begun, x, p, torque[:, 1:4], dt; torque_damp=0.5)
            file = save_flight(joinpath(directory, "simulation.json"), begun)
            gone_on = load_flight!(file, copy(model))
            @test simulate!(gone_on, nothing, p, torque[:, 5:6], dt; torque_damp=0.5,
                            go_on=true) == whole[:, 5:6]
            @test simulate!(load_flight!(file, copy(model)), nothing, p, torque[:, 5:6],
                            dt; torque_damp=0.5) != whole[:, 5:6]
        end
    end

    @testset "the solvers of SciML fly the V3 as the library does" begin
        settings = VortexSettings(relaxation=0.01, rtol=1e-10, max_iterations=20000)
        model = Model(v3_system(); vortex=settings)
        model.system.segments[3].unit_stiffness *= 0.9
        start!(model, logged_state(model, flight, 251))
        x, dx = present_state(model), zeros(model.n_states)
        for solved in (false, true)
            solved || refresh!(model, x)
            @test rate!(dx, model, x; solved) ≈ rate(model, x, nothing) rtol = 1e-7
            jacobian = jacobian!(jacobian_prototype(model; solved), model, x; solved)
            direction = [sin(k) for k in eachindex(x)] .* 1e-6
            ahead, behind = (rate!(similar(x), model, x .+ side .* direction; solved)
                             for side in (1, -1))
            @test 2 .* (jacobian * direction) ≈ ahead - behind rtol = 1e-4
        end
        held = jacobian_prototype(model)
        refresh!(model, x)
        calls(dx, model, x, held) =
            (@allocated(rate!(dx, model, x)), @allocated(jacobian!(held, model, x)))
        calls(dx, model, x, held)
        @test calls(dx, model, x, held) == (0, 0)

        problem = ODEProblem(model, (0.0, 0.5))
        pos(x) = part(model, x, "x.pos")
        gaps = map((1e-4, 1e-6, 1e-8)) do tolerance
            options = (abstol=tolerance, reltol=tolerance)
            theirs = solve(problem, Rodas5P(); options..., save_everystep=false)
            ours = fly!(start!(copy(model), x; options...), 10, 0.05)
            maximum(abs, pos(theirs.u[end]) - pos(ours[:, end]))
        end
        @test gaps[3] < 1e-6
        @test issorted(gaps; rev=true)
        @test present_state(model) == x

        solved = ODEProblem(model, (0.0, 0.1); refresh_every=0)
        close = ODEProblem(model, (0.0, 0.1); refresh_every=0.002)
        coarse = ODEProblem(model, (0.0, 0.1); refresh_every=0.02)
        ends = [pos(solve(one, Rodas5P(); abstol=1e-7, reltol=1e-7).u[end])
                for one in (solved, close, coarse)]
        gap(a, b) = maximum(abs, a - b)
        @test gap(ends[1], ends[2]) < 0.3 * gap(ends[1], ends[3])
    end

    @testset "live polars come from the network the package carries" begin
        @test_throws "flies by the pressure" use_live_polars!(v3_system())
        conditions = JSON.parse(unzipped("v3_conditions.json.gz"))
        around = range(0, 2pi, 41)[1:end-1]
        x = (1 .+ cos.(around)) ./ 2
        half = @. 0.6 * (0.2969sqrt(x) - 0.126x - 0.3516x^2 + 0.2843x^3 - 0.1036x^4)
        y = sign.(sin.(around)) .* half # the NACA 0012 with a closed trailing edge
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

        start!(model)
        asked = []
        function given(section, angles)
            push!(asked, (section, angles))
            return [6angles 0angles 0angles]
        end
        check = check_live_polar(model; panel=3, reference=given)
        section, angles = only(asked)
        @test check.panel == 3 && check.alpha == check.requested == angles[end]
        @test angles[1] == 0 && all(diff(angles) .<= deg2rad(1) + 1e-12)
        @test check.cl[2] == 6check.alpha && 0.1 < check.confidence <= 1
        @test length(section.x) == length(section.y) == 40 && section.reynolds > 1e5
        by_xfoil = check_live_polar(model; panel=3)
        @test by_xfoil.requested == check.requested
        @test abs(by_xfoil.alpha - by_xfoil.requested) <= deg2rad(1)
        @test by_xfoil.cl[1] ≈ by_xfoil.cl[2] atol = 0.1
        @test_throws "does not fly by live polars" check_live_polar(
            Model(v3_system(); vortex=VortexSettings()))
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
        model = Model(System(HANGING_LINE, settings))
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
        largest, mean, most = segment_stretch_stats(model, x, parameters(model))
        lengths = evaluate(model, x, parameters(model), "length", "rest_length")
        @test largest ≈ mean ≈ only(lengths["length"]) / only(lengths["rest_length"]) - 1
        @test most == 1 && largest > 0
        @test tube_mass(0.1, 2.0; areal_density=0.05) ≈ 2pi * 0.1 * 2.0 * 0.05
        @test_throws "not negative" tube_mass(-0.1, 2.0; areal_density=0.05)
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
        colourful = replace(HANGING_LINE, "diameter, material" => "diameter, material, dye",
                            "m, m, \"-\"" => "m, m, \"-\", \"-\"",
                            "0.004, line" => "0.004, line, red")
        @test_throws "segments has the column dye" System(colourful, settings)
        placed = place!(System(colourful, settings; strict=false), aside)
        @test part(model, state(Model(placed)), "x.pos")[2] ≈ cosd(60) * 1.01

        mktempdir() do directory
            file = save_state(joinpath(directory, "state.json"), model, x,
                              parameters(model))
            @test load_state(file, model) == (x, parameters(model))
            log = keep_log!(model, "tension")
            p = parameters(model)
            flown = fly!(start!(model, x), 3, 0.05)
            @test log.states == flown && log.time ≈ 0.05 * (1:3)
            @test model.flight_time == log.time[end]
            @test column_names(log, "tension") == ["line"]
            @test vec(log["tension"]) ==
                  [only(evaluate(model, flown[:, k], p, "tension")["tension"]) for k in 1:3]
            kept = load_log(save_log(joinpath(directory, "log.json"), log))
            @test (kept.fields, kept.time, kept["tension"]) ==
                  (log.fields, log.time, log["tension"])
            failure = try
                fly!(start!(model, x), [p p NaN * p], 0.05)
            catch thrown
                thrown
            end
            @test failure isa FlightFailed && failure.states == flown[:, 1:2]
            @test model.log.states == flown[:, 1:2] && present_state(model) == flown[:, 2]
            write(joinpath(directory, "line.yaml"), HANGING_LINE)
            write(joinpath(directory, "settings.yaml"), settings)
            project = joinpath(directory, "system.yaml")
            write(project, "system: {sim_settings: settings.yaml, " *
                           "structural_geometry: line.yaml}")
            @test state(Model(read_project(project))) == state(model)
            @test_throws "vsm_settings is missing" project_file(project, "vsm_settings")
        end
    end

    @testset "the laws of tubes and plates and the frame of a body are functions" begin
        rows = readlines(joinpath(V3, "v3_beam_structure.yml"))
        row = only(filter(contains("{C1:"), rows))
        constants = Dict("C$(found[1])" => parse(Float64, found[2])
                         for found in eachmatch(r"C(\d+): ([-+.e\d]+)", row))
        c(number) = constants["C$number"]
        radius, pressure, bar = 0.1, 4e4, 0.4
        limit = (c(1) * radius + c(2)) * bar^2 + c(3) * radius^3 + c(4)
        slope = (c(5) * radius^5 + c(6)) * bar + c(7) * radius + c(8)
        c1 = (c(13) * radius + c(14)) * bar + c(15) * radius + c(16)
        c2 = c(17) * radius^4 * log(bar) + c(18) * radius^3 + c(19)
        shear = c1 * c2 / (pi * radius^4 / 2) * pi * radius^2
        bending = slope / (3 * (1 - slope / (8 / 9 * shear)))
        rigidities = tube_rigidities(radius, pressure, constants)
        @test collect(rigidities) ≈ [4bending / radius^2, shear, c1 * c2, bending]
        @test rigidities.EI ≈ bending && rigidities.GJ ≈ c1 * c2
        @test tube_rigidities(radius, pressure, constants; membrane_stiffness=5e4).EA ≈
              5e4 * 2pi * radius

        torsion = tube_torsion_law(radius, pressure, constants)
        @test torsion.softening === :arctangent && torsion.rigidity ≈ c1 * c2
        @test law_moment(torsion, 0.5) ≈ c1 * atan(c2 * 0.5)
        @test torsion(0.5) ≈ c1 * atan(c2 * 0.5) / 0.5 && torsion(0.0) == torsion.rigidity
        @test law_moment(torsion, [0.1 0.5]) ≈ c1 .* atan.(c2 .* [0.1 0.5])
        saturating = tube_bending_law(radius, pressure, constants; law="saturating")
        @test law_moment(saturating, 0.2) ≈ limit * (1 - exp(-bending * 0.2 / limit))
        @test breukels_tip_force(0.05, radius, pressure, constants) ≈
              limit * (1 - exp(-slope / limit * 0.05))
        collapse = breukels_collapse_deflection(radius, pressure, constants)
        @test collapse ≈ (c(9) * radius^4 + c(10)) * bar + c(11) * radius^2 + c(12)
        breukels = tube_bending_law(radius, pressure, constants)
        @test [breukels.limit] ≈ breukels_tip_force([collapse], radius, pressure, constants)
        @test breukels.limit ≈ 2breukels.knee && law_map(breukels)["softening"] == "power"
        @test law_map(breukels)["exponent"] == breukels.exponent == breukels.knee_slope
        by_symbol = (; (Symbol(name) => value for (name, value) in constants)...)
        @test tube_bending_law(radius, pressure, by_symbol) == breukels
        @test tube_bending_law(radius, pressure, [c(k) for k in 1:19]) == breukels
        wrinkling = tube_bending_law(radius, pressure; law="comer_levy",
                                     membrane_stiffness=5e4)
        @test wrinkling.rigidity ≈ 5e4 * pi * radius^3
        @test wrinkling.limit ≈ pressure * pi * radius^3 ≈ 2wrinkling.knee
        @test_throws "no law cubic" tube_bending_law(radius, pressure, constants;
                                                     law="cubic")
        @test_throws "C1 to C19" tube_bending_law(radius, pressure)

        cl_of, cd_of = create_plate_interpolations([-10, 0, 10, 20], [-0.5, 0.2, 1.0, 1.1],
                                                   [0.1, 0.05, 0.08, 0.2])
        @test cl_of(10) ≈ 1.0 && cd_of(0.0) ≈ 0.05 && cl_of(40) == cl_of(20)
        # the natural spline through the four has the second derivatives 0.0044 and -0.0116
        @test cl_of(5) ≈ 0.6 + 100 / 6 * (0.5^3 - 0.5) * (0.0044 - 0.0116) atol = 1e-6
        _, shifted = create_plate_interpolations([-10, 0, 10, 20], [-0.5, 0.2, 1.0, 1.1],
                                                 [0.1, 0.05, 0.2]; alpha_cd=[-10, 5, 20])
        @test shifted(5) ≈ 0.05 && shifted(-20) == shifted(-10)

        quat = frame_quaternion([0, 2, 0], [0, 5, 1])
        @test quat ≈ [sqrt(0.5), 0, 0, sqrt(0.5)]
        @test frame_quaternion_xy([0, 2, 0], [-1, 3, 0]) ≈ quat
        @test_throws "not along it" frame_quaternion([0, 2, 0], [0, -1, 0])

        model = Model(System(HANGING_LINE, document("v3_settings.yml")))
        reposition(model, state(model), (; elevation=0, azimuth=0, base_point="end",
                                         rot_point="top", points=["top"]))
        @test model.system.points["top"].pos ≈ [1.01, 0, 8.99]
    end

    @testset "a file is refused with what is wrong with it and where that belongs" begin
        settings = document("v3_settings.yml")
        refused(message, changes...; settings=settings) =
            @test_throws message System(replace(HANGING_LINE, changes...), settings)
        refused("points units item 4 must be m, not mm", "\"-\", m, kg" => "\"-\", mm, kg")
        refused("must be pos_ENU", "body, pos_ENU" => "body, pos_CAD")
        refused("segments row 1 (line) material is missing",
                "diameter, material" => "diameter", "m, m, \"-\"" => "m, m",
                "0.004, line" => "0.004")
        refused("segments row 1 (line) points names hook, which is not there in points",
                "[top, end]" => "[top, hook]")
        refused("(end) extra_mass is -5", "8.99], 5" => "8.99], -5")
        refused("not the number", "n_points: 2" => "n_points: 3")
        refused("segments has no units", "  units: [\"-\", \"-\", m, m, \"-\"]\n" => "")
        refused("points area must be in m^2", "extra_mass" => "extra_mass, area",
                "m, kg" => "m, kg, mm^2", "0, 10], 0]" => "0, 10], 0, 1]",
                "8.99], 5" => "8.99], 5, 1")
        for (more, message) in (
            "kite: {mass: 11.0}" => "kite mass belongs to the structure: the column",
            "winch: {max_force: 1.0}" => "winch max_force belongs to the winch controller",
            "viewer: {zoom: 1}" => "viewer is not known",
            "initial: {rel_tol: 1.0e-3}" => "initial rel_tol belongs to solver",
            "initial: {steerings: [10.0]}" => "steerings belongs to the controller",
            "initial: {l_tethers: [1.0]}" => "one number per winch")
            refused(message; settings="$settings\n$more\n")
        end
        refused("abs_tol must be of the type number";
                settings=replace(settings, "abs_tol: 1.0e-6" => "abs_tol: fine"))
        refused("has no wind_vec"; settings=replace(settings, r" *wind_vec.*\n" => ""))
    end

    @testset "the settings give the run and the air their numbers" begin
        settings = replace(document("v3_settings.yml"),
                           "abs_tol: 1.0e-6" => "abs_tol: 1.0e-4",
                           "rel_tol: 1.0e-6" =>
                               "rel_tol: 1.0e-3\n  aero_interval: 3\n  min_wind: 0.1\n" *
                               "  solver: Rodas5P",
                           "sim_time: 20.0" => "sim_time: 0.3",
                           "sample_freq: 20" => "sample_freq: 50",
                           "g_earth: 9.81" => "g_earth: 1.62")
        model, earth = (Model(System(HANGING_LINE, text))
                        for text in (settings, document("v3_settings.yml")))
        run = model.run
        @test (run.abs_tol, run.rel_tol) == (1e-4, 1e-3)
        @test (run.sample_freq, run.sim_time) == (50, 0.3)
        @test (run.aero_interval, run.aero_keep_last, run.min_wind) == (3, 0, 0.1)
        @test (run.solver, earth.run.solver) == (:Rodas5P, :BDF)
        @test_throws "solver is one of" run.solver = :FBDF
        x, p = state(model), parameters(model)
        lighter = rate(model, x, p)[end] - rate(earth, x, parameters(earth))[end]
        @test lighter ≈ 9.81 - 1.62
        coarse = simulate!(model, x, p)
        @test size(coarse, 2) == 15
        @test coarse == fly!(start!(model, x; abstol=1e-4, reltol=1e-3), 15, 0.02)
        @test coarse != fly!(start!(earth, x), 15, 0.02)
        run.solver = :BDF
        @test coarse != simulate!(model, x, p)
        thick = parameters(model; diameter=4.0)
        told = check_run(model, x, thick)
        @test occursin("p.diameter", only(told))
        @test_logs (:warn, only(told)) simulate!(model, x, thick)
        @test_throws "rest_length of line must be positive" simulate!(
            model, x, parameters(model; rest_length=0.0))
    end

    @testset "settings of KiteUtils.jl are converted as the Python converter did" begin
        cases = joinpath(@__DIR__, "..", "tests", "data", "convert_settings")
        for name in readdir(cases)
            case = JSON.parse(read(`gzip -dc $(joinpath(cases, name))`, String))
            tape = isnothing(case["tape"]) ? nothing : Tuple(case["tape"])
            new = convert_settings(case["settings"], case["structure"]; tape)
            @test new.settings == case["new_settings"]
            @test new.structure == case["new_structure"]
            @test [[key..., what] for (key, what) in new.told] == case["expected"]["told"]
            @test System(new.structure, new.settings) isa System
            mktempdir() do directory
                paths = joinpath.(directory, ["old.yaml", "old.yml", "new.yaml", "new.yml"])
                write(paths[1], case["settings"])
                write(paths[2], case["structure"])
                @test convert_settings(paths...; tape) == new.told
                @test read(paths[3], String) == new.settings
                @test read_system(paths[4], paths[3]) isa System
            end
        end
        @test_throws "no segment middle without depower_lengths" convert_settings(
            document("v3_settings.yml"), document("v3_structure.yml");
            tape=("middle", 0.2, 5.2))
    end

    @testset "what others put in a document is written back" begin
        settings = joinpath(V3, "v3_settings.yml")
        foreign = replace(HANGING_LINE, "diameter, material" => "diameter, material, dye",
                          "m, m, \"-\"" => "m, m, \"-\", \"-\"",
                          "0.004, line" => "0.004, line, red") *
                  "viewer:\n  camera: [1, 2.5]\n"
        mktempdir() do directory
            given = joinpath(directory, "given.yml")
            write(given, foreign)
            system = split_lines!(read_system(given, settings; strict=false), 2)
            path = write_system(joinpath(directory, "line.yml"), system, "line")
            @test_throws "segments has the column dye" read_system(path, settings)
            written = read_system(path, settings; strict=false)
            @test length(component_names(written, "segments")) == 2
            @test state(Model(written)) ≈ state(Model(system))
            text = read(path, String)
            @test count("red", text) == 2
            @test occursin("\"viewer\": {\"camera\": [1, 2.5]}", text)
            @test read(write_system(joinpath(directory, "again.yml"), written, "line"),
                       String) == text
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

    @testset "a segment joins the points at its ends" begin
        model = Model(v3_system())
        found = evaluate(model, nothing, nothing, "pos", "length")
        distances = [norm(found["pos"][:, from] - found["pos"][:, to])
                     for (from, to) in eachcol(ends(model.system, "segments"))]
        @test distances ≈ vec(found["length"])
        @test_throws "only segments and tubes have ends" ends(model.system, "points")
    end

    @testset "a tube's centre line is the one SymbolicAWEModels.jl draws" begin
        beam = Model(read_system(joinpath(V3, "v3_beam_structure.yml"),
                                 joinpath(V3, "v3_settings.yml")))
        tube, parts = 3, 8
        from, to = ends(beam.system, "tubes")[:, tube]
        rest = evaluate(beam, nothing, nothing, "x.body_pos", "x.body_quat",
                        "c.tube_anchor_a", "c.tube_anchor_b")
        pos, quat = copy(rest["x.body_pos"]), copy(rest["x.body_quat"])
        pos[:, to] += [0.02, -0.03, 0.05]
        quat[:, to] = turned_by([cos(0.1); sin(0.1) * normalize([3, 5, 8])], quat[:, to])
        anchored(pos, quat, body, side) =
            (pos[:, body] + rotation(quat[:, body]) * rest["c.tube_anchor_$side"][:, tube],
             rotation(quat[:, body]))
        ends_of(pos, quat) =
            (anchored(pos, quat, from, "a")..., anchored(pos, quat, to, "b")...)
        lines = tube_lines(beam.system, pos, quat; parts)
        @test eachcol(lines[:, :, tube]) ≈
              beam_centerline(ends_of(pos, quat),
                              ends_of(rest["x.body_pos"], rest["x.body_quat"]), parts)
        @test norm(lines[:, 5, tube] - (lines[:, 1, tube] + lines[:, 9, tube]) / 2) > 0.03
        straight = tube_lines(beam.system, rest["x.body_pos"], rest["x.body_quat"]; parts=2)
        @test straight[:, 2, :] ≈ (straight[:, 1, :] + straight[:, 3, :]) / 2
        @test size(straight) == (3, 3, length(beam.system.tubes))
        @test_throws "at least one part" tube_lines(beam.system, pos, quat; parts=0)
        @test_throws DimensionMismatch tube_lines(beam.system, pos[:, 1:2], quat)
    end

    @testset "the package loads without a plotting library" begin
        @test isnothing(Base.get_extension(SymAWECasADi, :SymAWECasADiMakieExt))
        @test !any(package -> endswith(package.name, "Makie"), keys(Base.loaded_modules))
        @test isempty(methods(plot_geometry))
    end

    include("plots.jl")
    include("syslog.jl")
    include("examples.jl")

    if VERSION >= v"1.11"
        @testset "every export is documented" begin
            @test isempty(Docs.undocumented_names(SymAWECasADi))
        end
    end
end
