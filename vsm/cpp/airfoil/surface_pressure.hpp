/// Pressure and friction along an airfoil's contour.
#pragma once

#include "kulfan.hpp"

namespace vsm {

/// Length along the contour from its leading edge to every node, positive over the upper
/// surface and negative over the lower.
VectorXd contour_arc(const Contour &contour);

/// Pressure coefficient `1 - ue^2` at every node of `contour`, from the edge velocities `upper`
/// and `lower` over the free stream at the chord fractions `stations`. The velocity is
/// interpolated along the contour, through zero at the stagnation point and to one speed at the
/// trailing edge.
VectorXd contour_pressure(const Contour &contour, const VectorXd &stations, const VectorXd &upper,
                          const VectorXd &lower);

/// Skin friction coefficient of a flat plate at the chord `fraction`, kept on the chord: the
/// larger of Blasius' laminar and Prandtl's turbulent one.
template <typename Number>
Number flat_plate_friction(const Number &fraction, const Number &reynolds) {
    using std::pow, std::sqrt;
    if (!(value_of(reynolds) > 0))
        throw std::invalid_argument("a Reynolds number of " + std::to_string(value_of(reynolds)));
    Number local = clamped(reynolds * clamped(fraction, 1e-3, 1), 1, INFINITY);
    return larger<Number>(0.664 / sqrt(local), 0.027 / pow(local, 1.0 / 7));
}

/// That at each of the chord `fractions`.
inline VectorXd flat_plate_friction(const VectorXd &fractions, double reynolds) {
    return fractions.unaryExpr(
        [&](double fraction) { return flat_plate_friction(fraction, reynolds); });
}

} // namespace vsm
