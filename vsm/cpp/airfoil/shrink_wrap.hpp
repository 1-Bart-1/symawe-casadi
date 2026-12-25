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

/// Heights of the lower and the upper surface of the contour (`x`, `y`) at a chord station.
template <typename Numbers, typename Number>
std::pair<Number, Number> surface_heights(const Numbers &x, const Numbers &y,
                                          const Number &station) {
    Number lower = constant(INFINITY, station), upper = constant(-INFINITY, station);
    double at = value_of(station);
    int n_crossings = 0;
    for (int i = 0; i + 1 < int(x.size()); i++) {
        auto [least, most] = std::minmax({value_of(x[i]), value_of(x[i + 1])});
        if (at < least || at >= most) continue;
        Number share = (station - x[i]) / (x[i + 1] - x[i]);
        Number height = y[i] + share * (y[i + 1] - y[i]);
        if (value_of(height) < value_of(lower)) lower = height;
        if (value_of(height) > value_of(upper)) upper = height;
        n_crossings++;
    }
    if (n_crossings < 2)
        throw std::invalid_argument("a contour with " + std::to_string(n_crossings) +
                                    " surfaces at x = " + std::to_string(at) +
                                    ", where a closed one has two");
    return {lower, upper};
}

/// Turn every node of the contour (`x`, `y`) behind `hinge_x` about (`hinge_x`, `hinge_y`) by
/// `angle` [rad], down where it is positive.
template <typename Numbers, typename Number>
void turn_trailing_edge(Numbers &x, Numbers &y, const Number &angle, const Number &hinge_x,
                        const Number &hinge_y) {
    using std::cos, std::sin;
    Number cosine = cos(angle), sine = sin(angle);
    for (int i = 0; i < int(x.size()); i++) {
        Number along = x[i] - hinge_x, up = y[i] - hinge_y;
        if (value_of(along) <= 0) continue;
        x[i] = hinge_x + along * cosine + up * sine;
        y[i] = hinge_y - along * sine + up * cosine;
    }
}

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
