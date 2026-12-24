#include "surface_pressure.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vsm {

namespace {

constexpr double EPSILON = std::numeric_limits<double>::epsilon();
constexpr double SAME_ARC = 1e-9; ///< knots of the velocity no further apart are one

/// A value at a place on the contour.
struct Knot {
    double arc, value;
};
using Curve = std::vector<Knot>;

/// The value at `arc` of the line through two knots.
double on_line(const Knot &from, const Knot &to, double arc) {
    return to.value + (arc - to.arc) / (to.arc - from.arc + EPSILON) * (to.value - from.value);
}

/// Arc length of the chord fractions `stations`, read off the nodes `first` to `last`.
VectorXd arc_at(const Contour &contour, const VectorXd &arc, int first, int last,
                const VectorXd &stations) {
    if (last <= first) throw std::invalid_argument("a contour with a surface of one node");
    std::vector<std::pair<double, double>> nodes; // chord fraction and arc length
    for (int k = first; k <= last; k++) nodes.push_back({contour.x(k), arc(k)});
    auto x_of = [](const std::pair<double, double> &node) { return node.first; };
    std::ranges::stable_sort(nodes, {}, x_of);
    VectorXd at(stations.size());
    for (int i = 0; i < stations.size(); i++) {
        int next = std::ranges::lower_bound(nodes, stations(i), {}, x_of) - nodes.begin();
        next = std::clamp<int>(next, 1, nodes.size() - 1);
        auto [x_before, arc_before] = nodes[next - 1];
        auto [x_after, arc_after] = nodes[next];
        at(i) = arc_before + (stations(i) - x_before) / std::max(x_after - x_before, EPSILON) *
                                 (arc_after - arc_before);
    }
    return at;
}

/// The edge velocity along the contour from the lower to the upper trailing edge, negative over
/// the lower surface.
Curve velocity_curve(const Contour &contour, const VectorXd &arc, const VectorXd &stations,
                     const VectorXd &upper, const VectorXd &lower) {
    int nose = contour.leading_edge(), last = stations.size() - 1;
    VectorXd upper_arc = arc_at(contour, arc, 0, nose, stations);
    VectorXd lower_arc = arc_at(contour, arc, nose, contour.size() - 1, stations);
    double upper_end = arc(0), lower_end = arc(contour.size() - 1);
    double edge_speed = std::abs(upper(last));
    if (last > 0)
        edge_speed = (std::abs(on_line({upper_arc(last - 1), upper(last - 1)},
                                       {upper_arc(last), upper(last)}, upper_end)) +
                      std::abs(on_line({lower_arc(last - 1), lower(last - 1)},
                                       {lower_arc(last), lower(last)}, lower_end))) /
                     2;
    double share = std::abs(lower(0)) /
                   std::max(std::abs(lower(0)) + std::abs(upper(0)), EPSILON);

    Curve curve{{lower_end, -edge_speed}};
    for (int k = last; k >= 0; k--) curve.push_back({lower_arc(k), -std::abs(lower(k))});
    curve.push_back({lower_arc(0) + share * (upper_arc(0) - lower_arc(0)), 0});
    for (int k = 0; k <= last; k++) curve.push_back({upper_arc(k), std::abs(upper(k))});
    curve.push_back({upper_end, edge_speed});
    std::ranges::stable_sort(curve, {}, &Knot::arc);
    Curve distinct{curve[0]};
    for (std::size_t k = 1; k < curve.size(); k++)
        if (curve[k].arc > curve[k - 1].arc + SAME_ARC) distinct.push_back(curve[k]);
    if (distinct.size() < 2) throw std::invalid_argument("a contour without a length");
    return distinct;
}

/// The cubic of Fritsch and Butland (1984) through the knots of a curve, monotone between them.
class MonotoneCubic {
public:
    explicit MonotoneCubic(Curve curve) : curve(std::move(curve)), slope(this->curve.size()) {
        int last = slope.size() - 1;
        slope.front() = secant(0);
        slope.back() = secant(last - 1);
        for (int k = 1; k < last; k++) {
            double before = secant(k - 1), after = secant(k);
            if (before * after <= 0) continue;
            double weight = (1 + step(k) / (step(k - 1) + step(k))) / 3;
            slope[k] = before * after / (weight * after + (1 - weight) * before);
        }
    }

    /// The value at `arc`, that of the nearest end beyond them.
    double operator()(double arc) const {
        arc = std::clamp(arc, curve.front().arc, curve.back().arc);
        int k = std::ranges::lower_bound(curve, arc, {}, &Knot::arc) - curve.begin();
        k = std::max(k - 1, 0);
        double along = arc - curve[k].arc, width = step(k), mean = secant(k);
        double square = (3 * mean - 2 * slope[k] - slope[k + 1]) / width;
        double cube = (slope[k] + slope[k + 1] - 2 * mean) / (width * width);
        return curve[k].value + along * (slope[k] + along * (square + along * cube));
    }

private:
    double step(int k) const { return curve[k + 1].arc - curve[k].arc; }
    double secant(int k) const { return (curve[k + 1].value - curve[k].value) / step(k); }

    Curve curve;
    std::vector<double> slope;
};

} // namespace

VectorXd contour_arc(const Contour &contour) {
    int nose = contour.leading_edge();
    VectorXd arc = VectorXd::Zero(contour.size());
    auto edge = [&](int k) {
        return std::hypot(contour.x(k + 1) - contour.x(k), contour.y(k + 1) - contour.y(k));
    };
    for (int k = nose - 1; k >= 0; k--) arc(k) = arc(k + 1) + edge(k);
    for (int k = nose + 1; k < contour.size(); k++) arc(k) = arc(k - 1) - edge(k - 1);
    return arc;
}

VectorXd contour_pressure(const Contour &contour, const VectorXd &stations, const VectorXd &upper,
                          const VectorXd &lower) {
    check_contour(contour, 3);
    if (stations.size() < 1 || upper.size() != stations.size() || lower.size() != stations.size())
        throw std::invalid_argument(std::to_string(upper.size()) + " and " +
                                    std::to_string(lower.size()) + " edge velocities at " +
                                    std::to_string(stations.size()) + " stations");
    VectorXd arc = contour_arc(contour);
    MonotoneCubic velocity(velocity_curve(contour, arc, stations, upper, lower));
    return arc.unaryExpr([&](double at) { return 1 - std::pow(velocity(at), 2); });
}

VectorXd flat_plate_friction(const VectorXd &x, double reynolds) {
    if (!(reynolds > 0))
        throw std::invalid_argument("a Reynolds number of " + std::to_string(reynolds));
    return x.unaryExpr([&](double fraction) {
        double local = std::max(reynolds * std::clamp(fraction, 1e-3, 1.0), 1.0);
        return std::max(0.664 / std::sqrt(local), 0.027 / std::pow(local, 1.0 / 7));
    });
}

} // namespace vsm
