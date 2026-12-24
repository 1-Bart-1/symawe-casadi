/// The coefficients of a section over its angle of attack.
#pragma once

namespace vsm {

/// The line a coefficient follows at an angle, `at` + `slope` times the angle.
struct Line {
    double at, slope;
};

enum Coefficient { LIFT, DRAG, MOMENT };

/// Coefficients of one section: `n` values, `stride` apart, at the angles `alpha` [rad], linear
/// in between and level beyond, or without angles the coefficients of a polynomial, lowest
/// power first.
struct Polar {
    int n, stride;
    const double *alpha;
    const double *values[3];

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
        double value = 0, slope = 0;
        for (int k = n - 1; k >= 0; k--) {
            slope = slope * angle + value;
            value = value * angle + values[which][long(k) * stride];
        }
        return {value - slope * angle, slope};
    }
    double value(Coefficient which, double angle) const {
        Line on = line(which, angle);
        return on.at + on.slope * angle;
    }

private:
    /// Where the cell of `angle` lies in a table of equal steps.
    int middle(double angle) const {
        double share = (angle - alpha[0]) / (alpha[n - 1] - alpha[0]);
        return share > 0 && share < 1 ? int(share * (n - 1)) : 0;
    }
};

} // namespace vsm
