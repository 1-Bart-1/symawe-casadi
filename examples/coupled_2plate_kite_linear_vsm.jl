# The kite of two plates as a rigid wing whose coefficients are linear in its motion about
# the state they were last solved at, every 200 steps: the flight of
# coupled_2plate_kite.jl without a solve of the circulation at every step. The steering
# is given as the parameters of each step.

using CairoMakie, MakieControlPlots, SymAWECasADi

sim_time = 10.0           # [s]
ramp_time = 2.0           # [s]
steering_magnitude = 0.1  # [m]
dt = 0.05                 # [s]

system = read_project(joinpath(@__DIR__, "data", "2plate_kite", "rigid_system.yaml"))
system.environment.g = 0.0
system.winches["main_winch"].brake = true
model = Model(system; vortex=VortexSettings(system))
model.run.aero_interval = 200
set_timed!(model)

n_steps = round(Int, sim_time / dt)
p = repeat(parameters(model), 1, n_steps)
for step in 1:n_steps
    steering = steering_magnitude * clamp(step * dt / ramp_time, 0, 1)
    rest_length = part(model, view(p, :, step), "p.rest_length")
    rest_length[column_names(model, "p.rest_length") .== "kcu_steering_left"] .-= steering
    rest_length[column_names(model, "p.rest_length") .== "kcu_steering_right"] .+= steering
end

start!(model, find_steady_state(model, state(model), parameters(model)))
elapsed = @elapsed states = fly!(model, p, dt)
println("$(round(sim_time / elapsed; digits=1)) times as fast as real time, ",
        "$(round(1e3 * elapsed / n_steps; digits=2)) ms a step, of which ",
        "$(round(1e3 * statistics(model).circulation_seconds / n_steps; digits=2)) ms in ",
        "the circulation")
figure = plot_flight(model, states, p; dt)
