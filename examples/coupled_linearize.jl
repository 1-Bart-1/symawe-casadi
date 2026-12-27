# The kite of two plates as a rigid wing, linearized where it flies steadily: the
# matrices A, B, C and D of a state-space model from the winch's torque to the heading,
# the angle of attack and the force at the winch.

using LinearAlgebra, SymAWECasADi

system = read_project(joinpath(@__DIR__, "data", "2plate_kite", "rigid_system.yaml"))
model = Model(system; vortex=VortexSettings(system))
p = parameters(model)
x = find_steady_state(model, state(model), p)

torque = vec(part(model, 1:model.n_parameters, "p.torque"))
by_state, by_parameters = linearize(model, x, p)
outputs = linearize(model, x, p, "heading", "angle_of_attack", "winch_force")
A, B = Matrix(by_state), Matrix(by_parameters[:, torque])
C, D = Matrix(outputs[1]), Matrix(outputs[2][:, torque])
growth = maximum(real, eigvals(A))
println("$(size(A, 1)) states, $(size(B, 2)) input, $(size(C, 1)) outputs; ",
        "with the winch free its fastest mode grows at $(round(growth; digits=3)) 1/s")
