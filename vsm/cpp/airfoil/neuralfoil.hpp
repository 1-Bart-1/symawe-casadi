/// NeuralFoil: the viscous flow about an airfoil from a network trained on XFoil.
///
/// The networks are Peter Sharpe's, https://github.com/peterdsharpe/NeuralFoil. Every case is
/// evaluated as given and mirrored about the chord line, and the two answers are averaged.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "kulfan.hpp"

namespace vsm {

using Eigen::MatrixXf;

/// The flow about an airfoil.
struct FlowCondition {
    double alpha; ///< angle of attack [rad]
    double reynolds;
    double n_crit = 9; ///< critical amplification factor of the transition
    double xtr_upper = 1, xtr_lower = 1; ///< chord fractions the flow is tripped at
};

/// The least confidence of a network that goes without a warning.
constexpr double TRUSTED = 0.5;

/// Coefficients of a batch of cases and how far the network trusts them, from 0 to 1.
struct AirfoilCoefficients {
    VectorXd cl, cd, cm, confidence;
};

/// Chord fractions at which each case turns turbulent.
struct Transition {
    VectorXd upper, lower;
};

/// The boundary layer on one surface, (stations, cases).
struct BoundaryLayer {
    MatrixXd theta; ///< momentum thickness over chord
    MatrixXd shape_factor;
    MatrixXd edge_velocity; ///< over the free stream, negative against the way to the edge
};

enum class Side { UPPER, LOWER };

/// What the network says of a batch of cases, in its own scaling.
class NeuralFoilOutput {
public:
    explicit NeuralFoilOutput(MatrixXf scaled) : scaled(std::move(scaled)) {}

    int n_stations() const { return (scaled.rows() - 6) / 6; }
    AirfoilCoefficients coefficients() const;
    Transition transition() const;
    MatrixXd edge_velocity(Side side) const;
    /// Takes the Reynolds number of every case.
    BoundaryLayer boundary_layer(Side side, const VectorXd &reynolds) const;

private:
    MatrixXf scaled; ///< (outputs, cases)
};

/// One of the networks, from "xxsmall" to "xxxlarge". Evaluating it changes nothing in it.
class NeuralFoil {
public:
    static constexpr int N_INPUTS = 25;
    static constexpr int N_WEIGHTS = 8; ///< per surface

    /// Reads nn-`model_size`.npz and scaled_input_distribution.npz in `directory`.
    NeuralFoil(const std::string &directory, const std::string &model_size);

    /// The input column of one case.
    static Eigen::Vector<float, N_INPUTS> input_of(const KulfanParameters &airfoil,
                                                   const FlowCondition &flow);
    /// Evaluates one case per column of `inputs`.
    NeuralFoilOutput evaluate(const MatrixXf &inputs) const;

    VectorXd stations; ///< chord fractions of the boundary layers

private:
    struct Layer {
        MatrixXf weights;
        Eigen::VectorXf bias;
    };

    /// The scaled output of each input, less the distance from the training data in the first row.
    MatrixXf forward(const MatrixXf &inputs) const;

    std::vector<Layer> layers;
    VectorXd mean_input;
    MatrixXd inverse_covariance;
};

} // namespace vsm
