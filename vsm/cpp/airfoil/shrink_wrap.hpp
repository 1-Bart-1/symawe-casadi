/// Clean airfoil contours: a slice of a wing wrapped by a rolling ball, and the trailing edge
/// of a contour deflected.
#pragma once

#include <optional>
#include <utility>

#include "kulfan.hpp"

namespace vsm {

/// How `shrink_wrap` traces a cloud of points; lengths are over its chord.
struct ShrinkWrap {
    double clearance = 0.006; ///< kept outside every point, and the radius of convex corners
    double min_concave_radius = 0.02; ///< radius of the ball; what it cannot enter is bridged
    double min_clearance = 0.001; ///< least clearance of a cloud that is no closed loop
    int n_points = 120; ///< stations per surface
    double curvature_weight = 0.05; ///< extra sampling length per radian the contour turns
};

/// The closed contour of `2 n_points - 1` nodes around a cloud of points, from the trailing edge
/// over the upper surface and back, in the normalised frame of the cloud. Points whose first and
/// last coincide are taken as a closed loop.
Contour shrink_wrap(const Contour &cloud, const ShrinkWrap &method = {});

/// The first two panels of a contour, closed by a last panel where it is open, that cross.
std::optional<std::pair<int, int>> crossing_panels(const Contour &contour);

/// Heights of the lower and the upper surface at the chord station `x`.
std::pair<double, double> surface_heights(const Contour &contour, double x);

/// `contour` with every node behind `hinge_x` turned about (`hinge_x`, `hinge_y`) by `angle`
/// [rad], down where it is positive.
Contour turn_trailing_edge(Contour contour, double angle, double hinge_x, double hinge_y);

/// Where and how a trailing edge is deflected.
struct Deflection {
    double crease_frac = 0.9; ///< chord station of the crease
    double thickness_frac = 1; ///< height of the hinge, 0 on the lower and 1 on the upper surface
    /// hinge upward deflections at `1 - thickness_frac` instead, as a membrane folds
    bool flip_thickness_neg = true;
};

/// An airfoil as coordinates and as the weights fitted to them.
struct DeformedSection {
    Contour contour;
    KulfanFit fit;
};

/// `contour` with its trailing edge deflected by `delta` [rad], wrapped again at no clearance by
/// the ball of `wrap`, the method `contour` was made with.
DeformedSection deform_section(const Contour &contour, double delta,
                               const Deflection &deflection = {}, const ShrinkWrap &wrap = {});

} // namespace vsm
