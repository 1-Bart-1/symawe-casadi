# A kite that turns at the rate A cos(ωt) while it flies at a constant speed traces a
# figure of eight that closes where A/ω is a zero of the Bessel function J₀. The figure
# is drawn for the first zero, and the kite of two plates is steered by such a cosine for
# two periods, its path on the sphere drawn beside.

using CairoMakie, LinearAlgebra, MakieControlPlots, SymAWECasADi

first_zero = 2.4048255576957728
period = 4.0              # [s]
steering_magnitude = 0.1  # [m]
dt = 0.05                 # [s]
ω = 2π / period

"""The plane path of unit speed whose heading is -`amplitude`/ω sin(ωt), over a period."""
function cosine_path(amplitude; n=4000)
    times = range(0, period; length=n + 1)
    headings = [-amplitude / ω * sin(ω * (time + period / 2n)) for time in times[1:n]]
    steps = [[sin(heading), cos(heading)] .* period ./ n for heading in headings]
    return reduce(hcat, accumulate(+, steps; init=zeros(2)))
end

path = cosine_path(first_zero * ω)
gap = norm(path[:, end])
figure = Figure(; size=(1000, 500))
plane = Axis(figure[1, 1]; aspect=DataAspect(), xlabel="x [m]", ylabel="y [m]",
             title="turn rate $(round(first_zero * ω; digits=2)) cos(ωt) rad/s")
lines!(plane, path[1, :], path[2, :])

system = read_project(joinpath(@__DIR__, "data", "2plate_kite", "system.yaml"))
system.environment.g = 0.0
system.winches["main_winch"].brake = true
model = Model(system; vortex=VortexSettings(system))
left = model.system.segments["kcu_steering_left"]
right = model.system.segments["kcu_steering_right"]
rest_left, rest_right = left.rest_length, right.rest_length
start!(model, find_steady_state(model, state(model), parameters(model); dt))
states = zeros(model.n_states, round(Int, 2 * period / dt))
for step in axes(states, 2)
    steering = steering_magnitude * cos(ω * step * dt)
    left.rest_length = rest_left - steering
    right.rest_length = rest_right + steering
    states[:, step] = step!(model, dt)
end

sphere = Axis(figure[1, 2]; aspect=DataAspect(), xlabel="azimuth [deg]",
              ylabel="elevation [deg]", title="the kite of two plates, steered so")
angles = [evaluate(model, x, parameters(model), "azimuth", "elevation")
          for x in eachcol(states)]
lines!(sphere, [rad2deg(only(found["azimuth"])) for found in angles],
       [rad2deg(only(found["elevation"])) for found in angles])
figure
