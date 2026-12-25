#include "neuralfoil.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "npz.hpp"

namespace vsm {

namespace {

constexpr int BATCH = 96; ///< cases evaluated together, few enough to stay in the cache

/// Rows of a scaled output; the boundary layers of the upper and the lower surface follow, each
/// as `n_stations` rows of momentum thickness, shape factor and edge velocity.
enum Row { CONFIDENCE, LIFT, LOG_DRAG, MOMENT, TRANSITION_UPPER, TRANSITION_LOWER, LAYERS };

/// `inputs` with every airfoil and flow mirrored about the chord line.
MatrixXf mirrored_inputs(const MatrixXf &inputs) {
    MatrixXf mirrored = inputs;
    mirrored.topRows<8>() = -inputs.middleRows<8>(8);
    mirrored.middleRows<8>(8) = -inputs.topRows<8>();
    mirrored.row(16) = -inputs.row(16);
    mirrored.row(18) = -inputs.row(18);
    mirrored.row(23) = inputs.row(24);
    mirrored.row(24) = inputs.row(23);
    return mirrored;
}

/// The outputs of mirrored cases as those of the cases themselves.
MatrixXf mirrored_outputs(const MatrixXf &outputs) {
    int n_stations = (outputs.rows() - LAYERS) / 6, half = 3 * n_stations;
    MatrixXf mirrored = outputs;
    mirrored.row(LIFT) = -outputs.row(LIFT);
    mirrored.row(MOMENT) = -outputs.row(MOMENT);
    mirrored.row(TRANSITION_UPPER) = outputs.row(TRANSITION_LOWER);
    mirrored.row(TRANSITION_LOWER) = outputs.row(TRANSITION_UPPER);
    mirrored.middleRows(LAYERS, half) = outputs.middleRows(LAYERS + half, half);
    mirrored.middleRows(LAYERS + half, half) = outputs.middleRows(LAYERS, half);
    for (int first : {LAYERS + 2 * n_stations, LAYERS + half + 2 * n_stations})
        mirrored.middleRows(first, n_stations) *= -1;
    return mirrored;
}

MatrixXd array_named(const std::map<std::string, MatrixXd> &arrays, const std::string &name,
                     const std::string &path) {
    auto found = arrays.find(name);
    if (found == arrays.end()) throw std::invalid_argument(path + " has no " + name);
    return found->second;
}

} // namespace

AirfoilCoefficients NeuralFoilOutput::coefficients() const {
    MatrixXd rows = scaled.topRows<4>().cast<double>();
    return {rows.row(LIFT) / 2,
            ((rows.row(LOG_DRAG).array() - 2) * 2).exp().min(1),
            rows.row(MOMENT) / 20,
            1 / (1 + (-rows.row(CONFIDENCE).array().max(-500).min(500)).exp())};
}

Transition NeuralFoilOutput::transition() const {
    auto fraction = [&](Row row) -> VectorXd {
        return scaled.row(row).cast<double>().cwiseMax(0).cwiseMin(1);
    };
    return {fraction(TRANSITION_UPPER), fraction(TRANSITION_LOWER)};
}

MatrixXd NeuralFoilOutput::edge_velocity(Side side) const {
    int first = LAYERS + (side == Side::UPPER ? 2 : 5) * n_stations();
    return scaled.middleRows(first, n_stations()).cast<double>();
}

BoundaryLayer NeuralFoilOutput::boundary_layer(Side side, const VectorXd &reynolds) const {
    if (reynolds.size() != scaled.cols())
        throw std::invalid_argument(std::to_string(reynolds.size()) + " Reynolds numbers for " +
                                    std::to_string(scaled.cols()) + " cases");
    int first = LAYERS + (side == Side::UPPER ? 0 : 3) * n_stations();
    MatrixXd log_thickness = scaled.middleRows(first, n_stations()).cast<double>();
    MatrixXd log_shape = scaled.middleRows(first + n_stations(), n_stations()).cast<double>();
    BoundaryLayer layer;
    layer.edge_velocity = edge_velocity(side);
    layer.shape_factor = 2.6 * log_shape.array().exp();
    layer.theta = ((log_thickness.array() * std::log(10.0)).exp() - 0.1) /
                  (layer.edge_velocity.cwiseAbs() * reynolds.asDiagonal()).array();
    return layer;
}

NeuralFoil::NeuralFoil(const std::string &directory, const std::string &model_size) {
    std::string path = directory + "/nn-" + model_size + ".npz";
    std::map<std::string, MatrixXd> network = read_npz(path);
    int size = N_INPUTS;
    for (int layer = 0; network.contains("net." + std::to_string(layer) + ".weight");
         layer += 2) {
        std::string name = "net." + std::to_string(layer);
        MatrixXd weights = array_named(network, name + ".weight", path);
        MatrixXd bias = array_named(network, name + ".bias", path);
        if (weights.cols() != size || bias.rows() != weights.rows() || bias.cols() != 1)
            throw std::invalid_argument(path + ": " + name + " does not fit the layer before");
        layers.push_back({weights.cast<float>(), bias.cast<float>()});
        size = weights.rows();
    }
    int n_stations = (size - LAYERS) / 6;
    if (layers.empty() || n_stations < 1 || size != LAYERS + 6 * n_stations)
        throw std::invalid_argument(path + " holds no network of NeuralFoil");
    stations = (VectorXd::LinSpaced(n_stations, 0, n_stations - 1).array() + 0.5) / n_stations;

    std::string distribution_path = directory + "/scaled_input_distribution.npz";
    std::map<std::string, MatrixXd> distribution = read_npz(distribution_path);
    mean_input = array_named(distribution, "mean_inputs_scaled", distribution_path);
    inverse_covariance = array_named(distribution, "inv_cov_inputs_scaled", distribution_path);
    if (mean_input.size() != N_INPUTS || inverse_covariance.rows() != N_INPUTS ||
        inverse_covariance.cols() != N_INPUTS)
        throw std::invalid_argument(distribution_path + " is not of " +
                                    std::to_string(N_INPUTS) + " inputs");
}

Eigen::Vector<float, NeuralFoil::N_INPUTS> NeuralFoil::input_of(const KulfanParameters &airfoil,
                                                                const FlowCondition &flow) {
    if (airfoil.upper_weights.size() != N_WEIGHTS || airfoil.lower_weights.size() != N_WEIGHTS)
        throw std::invalid_argument("NeuralFoil takes airfoils of " + std::to_string(N_WEIGHTS) +
                                    " weights per surface");
    if (!(flow.reynolds > 0))
        throw std::invalid_argument("a Reynolds number of " + std::to_string(flow.reynolds));
    double sine = std::sin(flow.alpha);
    Eigen::Vector<double, N_INPUTS> input;
    input << airfoil.upper_weights, airfoil.lower_weights, airfoil.leading_edge_weight,
        50 * airfoil.te_thickness, std::sin(2 * flow.alpha), std::cos(flow.alpha), sine * sine,
        (std::log(flow.reynolds) - 12.5) / 3.5, (flow.n_crit - 9) / 4.5, flow.xtr_upper,
        flow.xtr_lower;
    return input.cast<float>();
}

MatrixXf NeuralFoil::forward(const MatrixXf &inputs) const {
    MatrixXf values = inputs;
    for (const Layer &layer : layers) {
        MatrixXf sums = (layer.weights * values).colwise() + layer.bias;
        if (&layer != &layers.back()) sums.array() /= 1 + (-sums.array()).exp();
        values = std::move(sums);
    }
    MatrixXd centred = inputs.cast<double>().colwise() - mean_input;
    VectorXd distance = (inverse_covariance * centred).cwiseProduct(centred).colwise().sum();
    values.row(CONFIDENCE) -= (distance / (2 * N_INPUTS)).cast<float>();
    return values;
}

NeuralFoilOutput NeuralFoil::evaluate(const MatrixXf &inputs) const {
    if (inputs.rows() != N_INPUTS)
        throw std::invalid_argument("a case of " + std::to_string(inputs.rows()) +
                                    " inputs, where NeuralFoil takes " +
                                    std::to_string(N_INPUTS));
    MatrixXf outputs(layers.back().weights.rows(), inputs.cols());
    for (int first = 0; first < inputs.cols(); first += BATCH) {
        int count = std::min<int>(BATCH, inputs.cols() - first);
        MatrixXf batch = inputs.middleCols(first, count);
        outputs.middleCols(first, count) =
            (forward(batch) + mirrored_outputs(forward(mirrored_inputs(batch)))) / 2;
    }
    return NeuralFoilOutput(std::move(outputs));
}

} // namespace vsm
