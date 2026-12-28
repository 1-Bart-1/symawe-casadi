/// The layers that the networks of airfoils are made of.
#pragma once

#include <Eigen/Core>
#include <utility>
#include <vector>

namespace vsm {

/// One fully connected layer.
template <typename Scalar>
struct Layer {
    Eigen::MatrixX<Scalar> weights;
    Eigen::VectorX<Scalar> bias;
};

/// The output of `layers` for each column of `values`, with x / (1 + exp(-x)) between them.
template <typename Scalar>
Eigen::MatrixX<Scalar> through(const std::vector<Layer<Scalar>> &layers,
                               Eigen::MatrixX<Scalar> values) {
    for (const Layer<Scalar> &layer : layers) {
        Eigen::MatrixX<Scalar> sums = (layer.weights * values).colwise() + layer.bias;
        if (&layer != &layers.back()) sums.array() /= 1 + (-sums.array()).exp();
        values = std::move(sums);
    }
    return values;
}

} // namespace vsm
