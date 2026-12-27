# A kite of two plates as a wing of points, its circulation solved at every step, steered
# into a turn by shortening one steering line and lengthening the other. The counterpart
# of coupled_2plate_kite_linear_vsm.jl, to compare the two for speed.

using CairoMakie, MakieControlPlots, SymAWECasADi

sim_time = 10.0           # [s]
ramp_time = 2.0           # [s]
steering_magnitude = 0.1  # [m]
dt = 0.05                 # [s]

system = read_project(joinpath(@__DIR__, "data", "2plate_kite", "system.yaml"))
system.environment.g = 0.0
system.winches["main_winch"].brake = true
model = Model(system; vortex=VortexSettings(system))
left = model.system.segments["kcu_steering_left"]
right = model.system.segments["kcu_steering_right"]
rest_left, rest_right = left.rest_length, right.rest_length

log = keep_log!(model, "elevation", "azimuth", "heading", "winch_force")
start!(model, find_steady_state(model, state(model), parameters(model); dt))
states = zeros(model.n_states, round(Int, sim_time / dt))
elapsed = @elapsed for step in axes(states, 2)
    steering = steering_magnitude * clamp(step * dt / ramp_time, 0, 1)
    left.rest_length = rest_left - steering
    right.rest_length = rest_right + steering
    states[:, step] = step!(model, dt)
end
println("$(round(sim_time / elapsed; digits=1)) times as fast as real time, ",
        "$(round(1e3 * elapsed / size(states, 2); digits=2)) ms a step")

log_file = joinpath(mktempdir(), "nonlinear_vsm.json")
save_log(log_file, log)
heading = vec(load_log(log_file)["heading"])
figure = plot_flight(model, states; dt)
