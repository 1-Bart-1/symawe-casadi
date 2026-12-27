# The kite of two plates as a rigid wing whose coefficients are linear in its motion about
# the state they were last solved at, every 200 steps, so without a solve of the
# circulation at every step. A rigid wing does not twist by its steering lines, so the
# steering is given as opposite twists of its tips, parameters of each step.

using CairoMakie, MakieControlPlots, SymAWECasADi

sim_time = 10.0           # [s]
ramp_time = 2.0           # [s]
steering_twist = 0.05     # [rad]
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
    steering = steering_twist * clamp(step * dt / ramp_time, 0, 1)
    twist = part(model, view(p, :, step), "p.station_twist")
    twist[column_names(model, "p.station_twist") .== "left"] .+= steering
    twist[column_names(model, "p.station_twist") .== "right"] .-= steering
end

start!(model, find_steady_state(model, state(model), parameters(model)))
elapsed = @elapsed states = fly!(model, p, dt)
println("$(round(sim_time / elapsed; digits=1)) times as fast as real time, ",
        "$(round(1e3 * elapsed / n_steps; digits=2)) ms a step, of which ",
        "$(round(1e3 * statistics(model).circulation_seconds / n_steps; digits=2)) ms in ",
        "the circulation")
figure = plot_flight(model, states, p; dt)
