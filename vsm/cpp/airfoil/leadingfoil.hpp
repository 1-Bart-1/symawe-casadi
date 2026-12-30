/// Airfoils with an inflated leading edge from the network of LeadingFoil.jl, trained on the flows
/// that K. R. G. Masure computed (MSc thesis, TU Delft, 2025).
#pragma once

#include <leadingfoil.h>

#include "section_aero.hpp"

namespace vsm {

constexpr int INFLATABLE_NODES = 160; ///< of the contour of such an airfoil

/// The coefficients of a profile and its surface at each ascending angle of attack `alpha` [rad],
/// without a deflection.
///
/// The confidence falls to zero away from the shapes, angles and Reynolds numbers of the training.
/// The contour goes round the tube to where the canopy leaves it and along both faces of the
/// canopy, which is without thickness. Its pressure is that of the nearest angle from -10 to 22
/// degrees, its friction that of a flat plate.
SectionSweep leadingfoil(const leadingfoil_profile &profile, const VectorXd &alpha,
                         double reynolds);

/// Whether the network was trained on such airfoils at such a Reynolds number: whether it trusts
/// its answer at any angle of attack of the training.
bool leadingfoil_knows(const leadingfoil_profile &profile, double reynolds);

} // namespace vsm
