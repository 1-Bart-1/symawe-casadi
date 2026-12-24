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

/// Skin friction coefficient of a flat plate at the chord fractions `x`, clamped to the chord:
/// the larger of Blasius' laminar and Prandtl's turbulent one.
VectorXd flat_plate_friction(const VectorXd &x, double reynolds);

} // namespace vsm
