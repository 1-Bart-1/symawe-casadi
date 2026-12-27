/// The coefficients of a section over its angle of attack.
#pragma once

#include <cmath>
#include <type_traits>
#include <utility>
#include <vector>

#include "jet.hpp"

namespace vsm {

/// The line a coefficient follows at an angle, `at` + `slope` times the angle, and its second
/// derivative there.
struct Line {
    double at, slope, curvature = 0;
};

enum Coefficient { LIFT, DRAG, MOMENT };

/// The lift coefficient of a section past stall at `alpha` [rad].
template <typename Scalar>
Scalar stalled_lift(const Scalar &alpha) {
    using std::cos, std::sin;
    return 2.0 * cos(alpha) * sin(alpha) * sin(alpha);
}
/// Its drag coefficient.
template <typename Scalar>
Scalar stalled_drag(const Scalar &alpha) {
    using std::sin;
    return 2.0 * sin(alpha) * sin(alpha) * sin(alpha);
}

/// Coefficients of one section: `n` values, `stride` apart, at the angles `alpha` [rad], linear
/// in between and level beyond, or without angles the coefficients of a polynomial, lowest
/// power first. Beyond a `stall_angle` [rad] either side of zero the lift and the drag of
/// polynomials are those of a stalled section.
struct Polar {
    int n, stride;
    const double *alpha;
    const double *values[3];
    double stall_angle = INFINITY;

    /// Whether `angle` lies where the coefficient does not follow its polynomial.
    bool is_stalled(Coefficient which, double angle) const {
        return !alpha && which != MOMENT && std::fabs(angle) > stall_angle;
    }

    /// The cell of the table that holds `angle`, sought from the cell `near`; -1 and `n` - 1
    /// where it lies beyond.
    int cell(double angle, int near = 0) const {
        if (!(angle > alpha[0])) return -1;
        if (angle >= alpha[n - 1]) return n - 1;
        int found = near < 0 ? 0 : near > n - 2 ? n - 2 : near;
        while (alpha[found] > angle) found--;
        while (alpha[found + 1] <= angle) found++;
        return found;
    }
    Line line(Coefficient which, double angle, int cell) const {
        auto value = [&](int k) { return values[which][long(k) * stride]; };
        if (cell < 0 || cell >= n - 1) return {value(cell < 0 ? 0 : n - 1), 0};
        double slope = (value(cell + 1) - value(cell)) / (alpha[cell + 1] - alpha[cell]);
        return {value(cell) - slope * alpha[cell], slope};
    }
    Line line(Coefficient which, double angle) const {
        if (alpha) return line(which, angle, cell(angle, middle(angle)));
        double value = 0, slope = 0, curvature = 0;
        if (is_stalled(which, angle)) {
            using Taylor = Jet<4>;
            Taylor at({1, 1}, {angle, 1, 1, 0});
            Taylor found = which == LIFT ? stalled_lift(at) : stalled_drag(at);
            value = found[0], slope = found[1], curvature = found[3];
        } else {
            for (int k = n - 1; k >= 0; k--) {
                curvature = curvature * angle + 2 * slope;
                slope = slope * angle + value;
                value = value * angle + values[which][long(k) * stride];
            }
        }
        return {value - slope * angle, slope, curvature};
    }
    double value(Coefficient which, double angle) const {
        Line on = line(which, angle);
        return on.at + on.slope * angle;
    }
    /// The coefficient at an angle that carries derivatives, or not.
    template <typename Number>
    Number at(Coefficient which, const Number &angle) const {
        Line on = line(which, value_of(angle));
        double value = on.at + on.slope * value_of(angle);
        if constexpr (std::is_same_v<Number, double>) return value;
        else return angle.mapped(value, on.slope, on.curvature);
    }

    /// Angles between which the lift is smooth or close to it, with the lift there; none where it
    /// is a polynomial at any angle.
    std::vector<std::pair<double, double>> lift_samples() const {
        std::vector<std::pair<double, double>> samples;
        for (int k = 0; alpha && k < n; k++)
            samples.push_back({alpha[k], values[LIFT][long(k) * stride]});
        if (alpha || std::isinf(stall_angle)) return samples;
        constexpr int STEPS = 400;
        auto add = [&](double angle) { samples.push_back({angle, value(LIFT, angle)}); };
        add(std::nextafter(-stall_angle, -INFINITY));
        for (int k = 0; k <= STEPS; k++) add(stall_angle * (2.0 * k / STEPS - 1));
        add(std::nextafter(stall_angle, INFINITY));
        return samples;
    }

private:
    /// Where the cell of `angle` lies in a table of equal steps.
    int middle(double angle) const {
        double share = (angle - alpha[0]) / (alpha[n - 1] - alpha[0]);
        return share > 0 && share < 1 ? int(share * (n - 1)) : 0;
    }
};

} // namespace vsm
