# The network of LeadingFoil.jl and its answers.
#
#     julia --project=<environment> vsm/reference/leadingfoil_reference.jl
#
# in an environment with NPZ and LeadingFoil.jl at af7766d. Writes
# data/leadingfoil/network_large.npz, which the library is built with: the network `:large`
# in single precision, its outputs but the pressures. Writes leadingfoil_julia.npz, which
# tests/interface/test_airfoil.cpp holds the library to: a row of t, eta, kappa,
# delta [deg], lambda, phi, alpha [deg], Reynolds number, cl, cd, cm and confidence for
# each case.
using LeadingFoil, NPZ

const OUTPUTS = 1:4 # cl, log(cd), cm and the logit of the confidence

function network_arrays(network)
    last_layer = length(network.weights)
    arrays = Dict{String, Array{Float32}}()
    for (i, (weights, biases)) in enumerate(zip(network.weights, network.biases))
        rows = i == last_layer ? OUTPUTS : axes(weights, 1)
        arrays["weights_$i"], arrays["biases_$i"] = weights[rows, :], biases[rows]
    end
    arrays["input_mean"], arrays["input_scale"] = network.input_mean, network.input_scale
    arrays["output_mean"] = network.output_mean[OUTPUTS]
    arrays["output_scale"] = network.output_scale[OUTPUTS]
    return arrays
end

# Shapes inside the trained ranges, then two outside them.
const SHAPES = [(0.0782, 0.1753, 0.0955, 0.0, 0.16, 0.65), (0.1, 0.2, 0.1, -2.0, 0.2, 0.65),
    (0.04, 0.35, 0.06, -7.0, 0.38, 0.65), (0.12, 0.09, 0.15, -4.0, 0.1, 0.65),
    (0.0873, 0.2206, 0.0666, 0.0, 0.0, 0.65), (0.125, 0.42, 0.04, 0.5, 0.2, 0.6)]
const ALPHAS = [-180.0, -95.0, -20.0, -10.0, -3.0, 0.0, 4.5, 12.0, 18.0, 22.0, 24.0, 60.0,
    364.0]

function answer(shape, alpha, reynolds)
    found = coefficients(LEIProfile(shape...), alpha, reynolds)
    return [shape..., alpha, reynolds, found.cl, found.cd, found.cm, found.confidence]
end

const VSM = dirname(@__DIR__)
mkpath(joinpath(VSM, "data", "leadingfoil"))
npzwrite(joinpath(VSM, "data", "leadingfoil", "network_large.npz"),
    network_arrays(LeadingFoil.NETWORKS.large))
answers = [answer(shape, alpha, reynolds)
           for alpha in ALPHAS, shape in SHAPES, reynolds in (8e5, 5e6, 2e7)]
npzwrite(joinpath(@__DIR__, "leadingfoil_julia.npz"),
    Dict("answers" => permutedims(stack(vec(answers)))))
