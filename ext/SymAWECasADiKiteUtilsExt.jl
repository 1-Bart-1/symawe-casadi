"""
A flight log as the `SysLog` of KiteUtils.jl, which its viewers read, and its Arrow file.
"""
module SymAWECasADiKiteUtilsExt

using KiteUtils: KiteUtils, Logger, SysLog, SysState, log!, sys_log
using KiteUtils.Rotations: QuatRotation, params
using LinearAlgebra: norm
using SymAWECasADi
import SymAWECasADi: keep_log!, load_log, save_log

const POINT_COLUMNS = ("pos" => (:X, :Y, :Z), "vel" => (:VX, :VY, :VZ),
                       "acc" => (:acc_x, :acc_y, :acc_z),
                       "wind" => (:wind_x, :wind_y, :wind_z),
                       "force" => (:force_x, :force_y, :force_z),
                       "aero_force" => (:aero_force_x, :aero_force_y, :aero_force_z),
                       "drag_force" => (:drag_force_x, :drag_force_y, :drag_force_z))
const WING_COLUMNS = ("wing_pos" => (:X, :Y, :Z), "wing_vel" => (:VX, :VY, :VZ),
                      "wing_acc" => (:acc_x, :acc_y, :acc_z),
                      "wing_air" => (:wind_x, :wind_y, :wind_z))
const BODY_COLUMNS = ("x.body_pos" => (:X, :Y, :Z), "x.body_vel" => (:VX, :VY, :VZ),
                      "d.body_vel" => (:acc_x, :acc_y, :acc_z))
const FRAME_COLUMNS = (:Qw, :Qx, :Qy, :Qz) => (:turn_rate_x, :turn_rate_y, :turn_rate_z)
const PER_WING = ("elevation" => (:elevations,), "azimuth" => (:azimuths,),
                  "heading" => (:headings,), "course" => (:courses,),
                  "angle_of_attack" => (:AoAs,),
                  "aero_force_b" => (:aero_force_KA_x, :aero_force_KA_y, :aero_force_KA_z),
                  "aero_moment_b" =>
                      (:aero_moment_KA_x, :aero_moment_KA_y, :aero_moment_KA_z),
                  "omega_rate" => (:turn_acc_x, :turn_acc_y, :turn_acc_z))
const PER_COMPONENT = ("tension" => :spring_force, "x.tether_len" => :l_tether,
                       "x.winch_vel" => :v_reelout, "d.winch_vel" => :winch_acc,
                       "winch_force" => :winch_force, "winch_friction" => :winch_friction,
                       "x.pulley_len" => :pulley_len, "x.pulley_vel" => :pulley_vel)
const MORE = ["x.body_quat", "x.body_omega", "x.station_twist", "x.station_twist_vel",
              "flap_deflection", "axes", "omega_b", "apparent_wind_b", "side_slip", "le_b",
              "te_b"]
const FIELDS = [first.(POINT_COLUMNS)..., first.(WING_COLUMNS)..., first.(BODY_COLUMNS)...,
                first.(PER_WING)..., first.(PER_COMPONENT)..., MORE...]

"""Those of the fields a `SysLog` is filled from that the `model` has."""
kept_fields(model) = intersect(FIELDS, fields(model))

"""
    keep_log!(model, SysLog)

Begin a log of the fields that `SysLog(model, log)` fills a `SysLog` from.
"""
keep_log!(model::Model, ::Type{SysLog}) = keep_log!(model, kept_fields(model)...)

"""Write the rows of `vectors`, a column for each of `slots`, to `columns` of `state`."""
function put!(state, columns, slots, vectors)
    isempty(slots) && return state
    for (row, column) in enumerate(columns)
        view(getfield(state, column), slots) .= view(vectors, row, :)
    end
    return state
end

"""The rotation `axes`, its columns one after the other, as a quaternion, scalar first."""
quaternion(axes) = params(QuatRotation(reshape(axes, 3, 3)))

"""
    SysLog(model, log; name="flight", precision=KiteUtils.MyFloat)

The `log` of a flight of the `model`, one begun with `keep_log!(model, SysLog)`, as the
`SysLog` of KiteUtils.jl under a `name`, a `SysState` for each step, filled as
SymbolicAWEModels.jl fills it.

The positions hold the points, then the four corners of every panel, then a frame for each
wing and for each body, and the orientations these frames: a wing's at its origin, with its
axes and its turn rates. Twists are those of the turning stations, followed by a slot for
each flap, whose deflections `flap_angle` holds there. The scalars `acc`, `v_app`,
`side_slip`, `turn_rates`, `vel_kite` and `v_wind_kite` are the first wing's. The
circulation, the settings of the winches and the external forces are not logged and stay
zero, as do the fields of a controller.
"""
function KiteUtils.SysLog(model::Model, log::Log; name="flight",
                          precision=KiteUtils.MyFloat)
    lacking = setdiff(kept_fields(model), log.fields)
    isempty(lacking) || throw(ArgumentError(
        "the log lacks $(join(lacking, ", ")): begin it with keep_log!(model, SysLog)"))
    taken = Dict(field => log[field] for field in kept_fields(model))
    of(field) = get(taken, field, zeros(0, 0, length(log)))
    n(field) = size(of(field), 2)
    sections = [wing_columns(model, wing, "sections")
                for wing in eachindex(model.system.wings)]
    n_panels = sum(range -> max(length(range) - 1, 0), sections; init=0)
    n_wings, n_stations = length(sections), n("x.station_twist")
    first_frame = n("pos") + 4 * n_panels
    n_frames = max(1, n_wings + n("x.body_pos"))
    counts = (; wings=n_wings, orients=n_frames, pulleys=n("x.pulley_len"),
              deflections=n_stations + n("flap_deflection"), winches=n("x.winch_vel"),
              tethers=n("x.tether_len"), segments=n("tension"), panels=n_panels)
    state = SysState(first_frame + n_frames; counts..., precision)
    logger = Logger(first_frame + n_frames, length(log); counts..., precision)
    wings, bodies = 1:n_wings, n_wings .+ (1:n("x.body_pos"))
    for (step, time) in enumerate(log.time)
        at(field) = view(of(field), :, :, step)
        state.time = time
        state.v_wind_gnd .= model.system.environment.wind_ground
        for (field, columns) in POINT_COLUMNS
            put!(state, columns, 1:n("pos"), at(field))
        end
        for (field, columns) in WING_COLUMNS
            put!(state, columns, first_frame .+ wings, at(field))
        end
        for (field, columns) in BODY_COLUMNS
            put!(state, columns, first_frame .+ bodies, at(field))
        end
        for (field, columns) in PER_WING
            put!(state, columns, wings, at(field))
        end
        for (field, column) in PER_COMPONENT
            getfield(state, column) .= vec(at(field))
        end
        quaternions, turn_rates = FRAME_COLUMNS
        put!(state, quaternions, wings,
             reduce(hcat, quaternion.(eachcol(at("axes"))); init=zeros(4, 0)))
        put!(state, quaternions, bodies, at("x.body_quat"))
        put!(state, turn_rates, wings, at("omega_b"))
        put!(state, turn_rates, bodies, at("x.body_omega"))
        view(state.twist_angles, 1:n_stations) .= vec(at("x.station_twist"))
        view(state.twist_vel, 1:n_stations) .= vec(at("x.station_twist_vel"))
        flaps = n_stations+1:counts.deflections
        view(state.flap_angle, flaps) .= vec(at("flap_deflection"))
        corner = n("pos")
        for (wing, range) in enumerate(sections), section in range[1:end-1]
            turn, origin = reshape(at("axes")[:, wing], 3, 3), at("wing_pos")[:, wing]
            edges = (at("le_b"), at("te_b"), at("te_b"), at("le_b"))
            corners = reduce(hcat, origin + turn * edge[:, section+(k in (3, 4))]
                             for (k, edge) in enumerate(edges))
            put!(state, (:X, :Y, :Z), corner .+ (1:4), corners)
            corner += 4
        end
        if n_wings > 0
            state.acc = norm(at("wing_acc")[:, 1])
            state.v_app = norm(at("apparent_wind_b")[:, 1])
            state.side_slip = at("side_slip")[1]
            state.turn_rates .= at("omega_b")[:, 1]
            state.vel_kite .= at("wing_vel")[:, 1]
            state.v_wind_kite .= at("wing_air")[:, 1]
        end
        log!(logger, state)
    end
    return sys_log(logger, name)
end

"""
    save_log(path, syslog::SysLog)

Write a `SysLog` as the Arrow file at `path`, which `load_log(SysLog, path)` and the
viewers of KiteUtils.jl read.
"""
function save_log(path, syslog::SysLog{P}) where {P}
    folder, file = splitdir(abspath(path))
    endswith(file, ".arrow") || throw(ArgumentError("$path is not an .arrow file"))
    named = SysLog{P}(String(chopsuffix(file, ".arrow")), syslog.colmeta, syslog.syslog,
                      syslog.metadata)
    KiteUtils.save_log(named; path=folder)
    return path
end

"""
    load_log(SysLog, path)

The `SysLog` of the Arrow file at `path`.
"""
load_log(::Type{SysLog}, path) = KiteUtils.load_log(abspath(path))

end
