# What a linearized wing flies by: for every input, the angle of attack, the side slip,
# the three turn rates and the twist of each station, the line that each coefficient
# follows about the state the wing was last solved at, lift, drag, side force, the three
# moments and the moment of each station.

using CairoMakie, SymAWECasADi

system = read_project(joinpath(@__DIR__, "data", "2plate_kite", "rigid_system.yaml"))
model = Model(system; vortex=VortexSettings(system))
start!(model, find_steady_state(model, state(model), parameters(model)))
step!(model)
p = parameters(model)
inputs = vec(part(model, p, "p.aero_inputs"))
coefficients = vec(part(model, p, "p.aero_coefficients"))
jacobian = reshape(part(model, p, "p.aero_jacobian"), length(coefficients), length(inputs))

n_stations = length(inputs) - 5
input_names = ["α [rad]", "β [rad]", "ω₁ [rad/s]", "ω₂ [rad/s]", "ω₃ [rad/s]",
               ("θ$k [rad]" for k in 1:n_stations)...]
coefficient_names = ["CL", "CD", "CS", "CM₁", "CM₂", "CM₃",
                     ("cm$k" for k in 1:n_stations)...]
offsets = range(-0.1, 0.1; length=2)
figure = Figure(; size=(180 * length(inputs), 110 * length(coefficients)))
for (row, coefficient) in enumerate(coefficient_names),
        (column, input) in enumerate(input_names)

    axis = Axis(figure[row, column]; xlabel=row == length(coefficients) ? input : "",
                ylabel=column == 1 ? coefficient : "", xticklabelsize=8, yticklabelsize=8)
    lines!(axis, inputs[column] .+ offsets,
           coefficients[row] .+ jacobian[row, column] .* offsets)
end
figure
