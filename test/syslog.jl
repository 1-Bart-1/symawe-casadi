# A flight log as the SysLog of KiteUtils.jl, against what SymbolicAWEModels.jl logged of
# the V3 kite and against the model's own fields.
import KiteUtils
using KiteUtils: SysLog

"""The columns `names` of a `SysState`, a row each, at the `slots`."""
columns_of(logged, names, slots) =
    reduce(vcat, (getfield(logged, name)[slots]' for name in names))

@testset "a flight log is the SysLog of KiteUtils.jl" begin
    archive = joinpath(V3, "..", "agreement", "v3.json.gz")
    recording = JSON.parse(read(`gzip -dc $archive`, String))
    model = Model(System(document("v3_structure.yml"), document("v3_settings.yml");
                         conditions=JSON.json(recording["conditions"])))
    after = Dict(entry["step"] => [entry] for entry in recording["log"])
    steps = 60:79
    p = reduce(hcat, parameters(model;
                                rest_length=logged(after[k + 1], "rest_length", 1),
                                induced_vel=logged(after[k], "induced_vel", 1),
                                chord_weight=logged(after[k], "chord_weight", 1))
               for k in steps)
    log = keep_log!(model, SysLog)
    start!(model, logged_state(model, after[first(steps)], 1))
    states = fly!(model, p, 0.05)
    syslog = SysLog(model, log; name="v3")
    last_state = syslog.syslog[end]
    there = only(after[last(steps) + 1])
    recorded(key) = logged(after[last(steps) + 1], key, 1)
    output(key) = Float64.(vcat(there["outputs"][key]...))
    n_points, n_panels = 44, 72
    points, frame = 1:n_points, n_points + 4 * n_panels + 1

    @testset "its size is that of the system" begin
        @test syslog.name == "v3"
        @test length(syslog.syslog) == length(steps)
        @test last_state isa KiteUtils.SysState{frame,1,1,0,6,1,1,95,n_panels,Float32}
        @test syslog.syslog.time ≈ 0.05 .* (1:length(steps))
    end

    @testset "points, lines and winches are where SymbolicAWEModels.jl logged them" begin
        @test columns_of(last_state, (:X, :Y, :Z), points) ≈
              reshape(recorded("pos"), 3, :) atol = 1e-4
        @test columns_of(last_state, (:VX, :VY, :VZ), points) ≈
              reshape(recorded("vel"), 3, :) atol = 1e-3
        @test last_state.spring_force ≈ recorded("tension") atol = 0.01
        @test last_state.l_tether ≈ recorded("tether_len")
        @test last_state.v_reelout ≈ recorded("winch_vel") atol = 1e-6
        @test last_state.pulley_len ≈ recorded("pulley_len") atol = 1e-5
        @test last_state.pulley_vel ≈ recorded("pulley_vel") atol = 1e-3
        @test last_state.winch_force ≈ output("winch_force") rtol = 1e-4
        force = columns_of(last_state, (:force_x, :force_y, :force_z), points)
        @test force ≈ reshape(output("force"), 3, :) rtol = 0.02
    end

    @testset "the wing's frame, angles and loads are those logged there" begin
        position = columns_of(last_state, (:X, :Y, :Z), frame)
        velocity = columns_of(last_state, (:VX, :VY, :VZ), frame)
        @test position ≈ recorded("body_pos") atol = 1e-4
        @test velocity ≈ recorded("body_vel") atol = 1e-3
        @test last_state.vel_kite ≈ recorded("body_vel") atol = 1e-3
        quaternion = columns_of(last_state, (:Qw, :Qx, :Qy, :Qz), 1)
        @test quaternion ≈ recorded("body_quat") atol = 1e-6
        @test Vector(last_state.orient) ≈ quaternion
        @test columns_of(last_state, (:turn_rate_x, :turn_rate_y, :turn_rate_z), 1) ≈
              recorded("body_omega") atol = 1e-5
        @test last_state.turn_rates ≈ recorded("body_omega") atol = 1e-5
        for (name, column) in ("elevation" => :elevations, "azimuth" => :azimuths,
                               "heading" => :headings)
            @test getfield(last_state, column) ≈ output(name) atol = 1e-6
        end
        # the course was half a turn off in the package this was recorded with
        turned = last_state.courses[1] - only(output("course"))
        @test abs(rem2pi(turned, RoundNearest)) ≈ π atol = 1e-6
        aero_force = (:aero_force_KA_x, :aero_force_KA_y, :aero_force_KA_z)
        @test columns_of(last_state, aero_force, 1) ≈ output("aero_force_b") rtol = 0.005
    end

    @testset "what was not recorded there is the model's own field" begin
        found = evaluate(model, states[:, end], p[:, end], "acc", "wind", "aero_force",
                         "drag_force", "wing_acc", "wing_air", "omega_rate", "wing_pos",
                         "angle_of_attack", "side_slip", "apparent_wind_b", "aero_moment_b",
                         "axes", "le_b", "te_b", "d.winch_vel", "winch_friction")
        for (field, stem) in ("acc" => "acc", "wind" => "wind",
                              "aero_force" => "aero_force", "drag_force" => "drag_force")
            names = Symbol.(stem .* ("_x", "_y", "_z"))
            @test columns_of(last_state, names, points) ≈ found[field] rtol = 1e-4
        end
        wing_acc = columns_of(last_state, (:acc_x, :acc_y, :acc_z), frame)
        @test wing_acc ≈ found["wing_acc"] rtol = 1e-4
        @test last_state.acc ≈ norm(found["wing_acc"]) rtol = 1e-4
        @test columns_of(last_state, (:wind_x, :wind_y, :wind_z), frame) ≈ [7.6, 0, 0]
        @test last_state.v_wind_kite ≈ [7.6, 0, 0]
        @test last_state.v_wind_gnd ≈ [7.6, 0, 0]
        @test last_state.v_app ≈ norm(found["apparent_wind_b"]) rtol = 1e-5
        @test last_state.side_slip ≈ only(found["side_slip"]) rtol = 1e-4
        @test last_state.AoAs ≈ vec(found["angle_of_attack"]) rtol = 1e-5
        turn_acc = (:turn_acc_x, :turn_acc_y, :turn_acc_z)
        @test columns_of(last_state, turn_acc, 1) ≈ found["omega_rate"] rtol = 1e-3
        aero_moment = (:aero_moment_KA_x, :aero_moment_KA_y, :aero_moment_KA_z)
        @test columns_of(last_state, aero_moment, 1) ≈ found["aero_moment_b"] rtol = 1e-4
        @test last_state.winch_acc ≈ vec(found["d.winch_vel"]) atol = 1e-6
        @test last_state.winch_friction ≈ vec(found["winch_friction"]) atol = 1e-4
        turn, origin = reshape(found["axes"], 3, 3), found["wing_pos"]
        le, te = found["le_b"], found["te_b"]
        corners(panel) =
            origin .+ turn * [le[:, panel] te[:, panel] te[:, panel+1] le[:, panel+1]]
        for panel in (1, n_panels)
            slots = n_points + 4 * (panel - 1) .+ (1:4)
            @test columns_of(last_state, (:X, :Y, :Z), slots) ≈ corners(panel) rtol = 1e-6
        end
    end

    @testset "it is written as an Arrow file and read back" begin
        path = joinpath(mktempdir(), "v3_flight.arrow")
        save_log(path, syslog)
        read_back = load_log(SysLog, path)
        @test read_back.name == "v3_flight"
        written, read = syslog.syslog, read_back.syslog
        @test all(getproperty(read, column) == getproperty(written, column)
                  for column in propertynames(written))
        @test_throws "not an .arrow file" save_log(joinpath(mktempdir(), "v3.json"), syslog)
    end

    @testset "a rigid wing has its frame, its body's and its stations' twists" begin
        project = joinpath(EXAMPLES, "data", "2plate_kite", "rigid_system.yaml")
        system = read_project(project)
        rigid = Model(system; vortex=VortexSettings(system))
        rigid_log = keep_log!(rigid, SysLog)
        start!(rigid)
        flown = fly!(rigid, 5)
        there = SysLog(rigid, rigid_log).syslog[end]
        found = evaluate(rigid, flown[:, end], parameters(rigid), "pos", "wing_pos",
                         "x.body_pos", "x.body_quat", "x.body_omega", "x.station_twist",
                         "x.station_twist_vel", "omega_b")
        n_points, n_panels = size(found["pos"], 2), 10
        @test there isa KiteUtils.SysState{n_points + 4 * n_panels + 2,2,1,3}
        frames = n_points + 4 * n_panels .+ (1:2)
        @test columns_of(there, (:X, :Y, :Z), frames) ≈
              [found["wing_pos"] found["x.body_pos"]] rtol = 1e-6
        @test columns_of(there, (:Qw, :Qx, :Qy, :Qz), 2) ≈ found["x.body_quat"] rtol = 1e-6
        turn_rate = (:turn_rate_x, :turn_rate_y, :turn_rate_z)
        @test columns_of(there, turn_rate, 1:2) ≈
              [found["omega_b"] found["x.body_omega"]] atol = 1e-6
        @test there.twist_angles ≈ vec(found["x.station_twist"]) atol = 1e-7
        @test there.twist_vel ≈ vec(found["x.station_twist_vel"]) atol = 1e-6
    end

    @testset "a system without a wing has its points and one empty frame" begin
        data(name) = joinpath(EXAMPLES, "data", name)
        mass = Model(read_system(data("hanging_mass.yml"), data("settings.yml")))
        mass_log = keep_log!(mass, SysLog)
        start!(mass)
        fly!(mass, 30)
        there = SysLog(mass, mass_log).syslog[end]
        @test there isa KiteUtils.SysState{3,1,0}
        @test columns_of(there, (:X, :Y, :Z), 1:2) ≈ mass_log["pos"][:, :, end] rtol = 1e-6
        @test there.spring_force ≈ vec(mass_log["tension"][:, :, end]) rtol = 1e-6
        weight = (1 + 724 * π / 4 * 0.005^2 * 4 / 2) * 9.81
        @test only(there.spring_force) ≈ weight rtol = 0.01
        @test there.Z[3] == 0
    end

    @testset "a log without the fields is refused with how to begin one" begin
        other = Model(v3_system())
        @test_throws "begin it with keep_log!(model, SysLog)" SysLog(
            other, keep_log!(other, "tension"))
    end
end
