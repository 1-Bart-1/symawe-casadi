/// LeadingFoil: the coefficients of a leading edge inflatable kite's airfoil from a network trained
/// on the flows that K. R. G. Masure computed (MSc thesis, TU Delft, 2025).
///
/// Translated from LeadingFoil.jl, https://github.com/OpenSourceAWE/LeadingFoil.jl, with its
/// network `:large`, which the library holds.
#pragma once

#include "neuralfoil.hpp"

namespace vsm {

/// The shape of an airfoil by the parameters of Masure's thesis, over chord but for `delta`.
struct InflatableProfile {
    double t;         ///< diameter of the tube
    double eta;       ///< chordwise position of the largest camber
    double kappa;     ///< largest camber
    double delta;     ///< reflex of the trailing edge [deg]
    double lambda;    ///< tension of the camber
    double phi = 0.65; ///< tension of the leading edge, on which only the confidence depends
};

/// The coefficients at each angle of attack `alpha` [rad], over the whole circle. The confidence
/// falls to zero away from the shapes, angles and Reynolds numbers of the training.
AirfoilCoefficients leadingfoil(const InflatableProfile &profile, const VectorXd &alpha,
                                double reynolds);

/// Whether the network was trained on such airfoils at such a Reynolds number: whether it trusts
/// its answer at any angle of attack of the training.
bool leadingfoil_knows(const InflatableProfile &profile, double reynolds);

} // namespace vsm
