#include "leadingfoil.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>

#include "leadingfoil_network.hpp"
#include "npz.hpp"
#include "swish_layers.hpp"

namespace vsm {

namespace {

constexpr double DEGREE = std::numbers::pi / 180;
constexpr double FIRST_ALPHA = -10, LAST_ALPHA = 22; ///< [deg] of the training

enum Row { LIFT, LOG_DRAG, MOMENT, CONFIDENCE };

struct Network {
    std::vector<Layer<double>> layers;
    VectorXd input_mean, input_scale, output_mean, output_scale;
};

Network read_network() {
    std::map<std::string, MatrixXd> arrays = parse_npz(LEADINGFOIL_NETWORK);
    Network network{{}, arrays.at("input_mean"), arrays.at("input_scale"),
                    arrays.at("output_mean"), arrays.at("output_scale")};
    for (int i = 1; arrays.contains("weights_" + std::to_string(i)); i++)
        network.layers.push_back({arrays.at("weights_" + std::to_string(i)),
                                  arrays.at("biases_" + std::to_string(i))});
    return network;
}

/// The squared distance of `value` outside `low` to `high`, over `width`.
double excess(double value, double low, double high, double width) {
    return std::pow(std::max({low - value, value - high, 0.0}) / width, 2);
}

/// How far a shape and a Reynolds number lie outside those of the training.
double shape_excess(const InflatableProfile &profile, double reynolds) {
    return excess(profile.t, 0.03, 0.12, 0.01) + excess(profile.eta, 0.08, 0.4, 0.03) +
           excess(profile.kappa, std::max(0.04, profile.t / 2), std::min(0.16, 2.5 * profile.t),
                  0.01) +
           excess(profile.delta, -8, 0, 1.5) + excess(profile.lambda, 0.1, 0.4, 0.05) +
           excess(profile.phi, 0.65, 0.65, 0.1) +
           excess(std::log(reynolds), std::log(1e6), std::log(2e7), 0.5);
}

double alpha_excess(double alpha) {
    return excess(std::remainder(alpha, 2 * std::numbers::pi) / DEGREE, FIRST_ALPHA, LAST_ALPHA,
                  5);
}

} // namespace

AirfoilCoefficients leadingfoil(const InflatableProfile &profile, const VectorXd &alpha,
                                double reynolds) {
    static const Network network = read_network();
    if (!(reynolds > 0))
        throw std::invalid_argument("a Reynolds number of " + std::to_string(reynolds));
    MatrixXd inputs(network.input_mean.size(), alpha.size());
    inputs.topRows<5>().colwise() = Eigen::Vector<double, 5>(
        profile.t, profile.eta, profile.kappa, profile.delta, profile.lambda);
    inputs.row(5) = alpha.array().sin();
    inputs.row(6) = alpha.array().cos();
    inputs.row(7) = (2 * alpha.array()).sin();
    inputs.row(8).setConstant(std::log(reynolds));
    if (!inputs.allFinite() || !std::isfinite(profile.phi))
        throw std::invalid_argument("an airfoil or a flow that is not finite");

    inputs = network.input_scale.cwiseInverse().asDiagonal() *
             (inputs.colwise() - network.input_mean);
    MatrixXd outputs = through(network.layers, std::move(inputs));
    outputs = (network.output_scale.asDiagonal() * outputs).colwise() + network.output_mean;
    VectorXd outside = alpha.unaryExpr(&alpha_excess).array() + shape_excess(profile, reynolds);
    return {outputs.row(LIFT), outputs.row(LOG_DRAG).array().exp(), outputs.row(MOMENT),
            (-outside).array().exp() / (1 + (-outputs.row(CONFIDENCE).transpose().array()).exp())};
}

bool leadingfoil_knows(const InflatableProfile &profile, double reynolds) {
    VectorXd alpha = DEGREE * VectorXd::LinSpaced(33, FIRST_ALPHA, LAST_ALPHA);
    return leadingfoil(profile, alpha, reynolds).confidence.maxCoeff() >= TRUSTED;
}

} // namespace vsm
