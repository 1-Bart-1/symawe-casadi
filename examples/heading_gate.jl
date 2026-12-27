# Two headings of a kite that turns: the library's, the direction of its nose on the
# sphere about its tether's base, counted from the zenith, and the one in the wind's
# frame, the direction of its nose in the plane across the wind. The kite of two plates
# is flown into a turn, and both and their rates are drawn over the flight.

using CairoMakie, LinearAlgebra, SymAWECasADi

dt = 0.05  # [s]

"""Heading [rad] of a nose along -`x_axis` in the plane across the `wind`, from up."""
function wind_frame_heading(x_axis, wind)
    downwind = normalize(wind)
    across = -x_axis + dot(x_axis, downwind) * downwind
    return atan(dot(across, [downwind[2], -downwind[1], 0.0]), across[3])
end

"""The `angles` [rad] without their jumps of a turn."""
unwrapped(angles) =
    accumulate((last, angle) -> angle + 2π * round((last - angle) / 2π), angles)

system = read_project(joinpath(@__DIR__, "data", "2plate_kite", "system.yaml"))
system.environment.g = 0.0
system.winches["main_winch"].brake = true
model = Model(system; vortex=VortexSettings(system))
log = keep_log!(model, "heading", "axes", "turn_rate")
start!(model, find_steady_state(model, state(model), parameters(model); dt))
model.system.segments["kcu_steering_left"].rest_length -= 0.1
model.system.segments["kcu_steering_right"].rest_length += 0.1
fly!(model, 120, dt)

wind = model.system.environment.wind_ground
on_sphere = unwrapped(vec(log["heading"]))
x_axes = eachcol(log["axes"][1:3, 1, :])
in_wind = unwrapped([wind_frame_heading(x_axis, wind) for x_axis in x_axes])
rate(angles) = diff(angles) ./ dt

figure = Figure(; size=(900, 600))
headings = Axis(figure[1, 1]; ylabel="heading [deg]")
lines!(headings, log.time, rad2deg.(on_sphere); label="on the sphere")
lines!(headings, log.time, rad2deg.(in_wind); label="in the wind's frame")
axislegend(headings; position=:lb)
rates = Axis(figure[2, 1]; xlabel="time [s]", ylabel="heading rate [deg/s]")
lines!(rates, log.time[2:end], rad2deg.(rate(on_sphere)))
lines!(rates, log.time[2:end], rad2deg.(rate(in_wind)))
figure
