#include "history.hpp"

#include <algorithm>
#include <cmath>

namespace symawe {
namespace {

constexpr double MARGIN_ABOVE = 10;  ///< of the error of a higher order
constexpr double LEAST_GROWTH = 1.5; ///< below which a step is not worth a new size

/// out += factor * x
void add(int n, double *__restrict out, double factor, const double *__restrict x) {
    for (int i = 0; i < n; i++) out[i] += factor * x[i];
}

} // namespace

double norm(int n, const double *x, const double *per_tolerance) {
    double sum = 0;
    for (int i = 0; i < n; i++) {
        double error = x[i] * per_tolerance[i];
        sum += error * error;
    }
    return std::sqrt(sum / n);
}

double growth(double error, double margin, int order) {
    return 1 / (std::pow(margin * error, 1.0 / (order + 1)) + 1e-6);
}

History::History(int n_states) : n(n_states) {
    now.array.assign(long(MAX_ORDER + 1) * n, 0.0);
}

bool History::ends_in(const double *x) const {
    return now.order && std::equal(x, x + n, now.array.begin());
}

void History::begin(const double *x, const double *rate, double step) {
    now.order = 1;
    now.wait = 2;
    now.step = step;
    now.kept_raise = 0;
    now.past_steps.fill(step);
    std::ranges::fill(now.array, 0.0);
    std::copy_n(x, n, own(0));
    add(n, own(1), step, rate);
}

void History::resize(double step) {
    double ratio = step / now.step, factor = 1;
    if (ratio == 1) return;
    for (int j = 1; j <= now.order; j++) {
        factor *= ratio;
        for (double *z = own(j), *end = z + n; z != end; z++) *z *= factor;
    }
    now.step = step;
}

void History::predict() {
    for (int k = 0; k < now.order; k++)
        for (int j = now.order - 1; j >= k; j--) add(n, own(j), 1, own(j + 1));
    find_coefficients();
}

void History::take_back() {
    for (int k = 0; k < now.order; k++)
        for (int j = now.order - 1; j >= k; j--) add(n, own(j), -1, own(j + 1));
}

/// The correction's coefficients are those of the polynomial that is 1 at the new state, 0 at the
/// past ones but the last, and has there the slope that keeps the leading one fixed.
void History::find_coefficients() {
    int q = now.order;
    auto &l = coefficients;
    l.fill(0);
    l[0] = l[1] = 1;
    double per_time = 1, per_last = 1, fixed = -1, variable = -1, time = now.step;
    for (int j = 2; j <= q; j++) {
        time += now.past_steps[j - 2];
        per_time = now.step / time;
        fixed -= 1.0 / j;
        double root = per_time;
        if (j == q) {
            per_last = root = -l[1] - fixed;
            variable = -l[1] - per_time;
        }
        for (int i = j; i >= 1; i--) l[i] += l[i - 1] * root;
    }
    double a1 = 1 - variable + fixed, a2 = 1 + q * a1;
    at_order = std::fabs(a1 / (fixed * a2));
    raise = std::fabs(a2 * per_last / (l[q] * per_time));
    below = q > 1 ? std::fabs(per_last / l[q] * (1 - (variable + per_time) + fixed + 1.0 / q)
                              / (fixed + 1.0 / q))
                  : 1;
    per_time = now.step / (time + now.past_steps[q - 1]);
    double a5 = fixed - 1.0 / (q + 1), a6 = variable - per_time;
    above = std::fabs((1 - a6 + a5) / a2 / (per_time * (q + 2) * a5));
}

double History::accept(const double *correction, const double *per_tolerance, double error,
                       bool may_grow) {
    int q = now.order;
    double before = now.past_steps[0];
    std::shift_right(now.past_steps.begin(), now.past_steps.end(), 1);
    now.past_steps[0] = now.step;
    for (int j = 0; j <= q; j++) add(n, own(j), coefficients[j], correction);
    now.wait--;
    auto keep_correction = [&] {
        if (q < MAX_ORDER) std::copy_n(correction, n, own(MAX_ORDER));
    };
    if (now.wait == 1) {
        keep_correction();
        now.kept_raise = q < highest_order ? raise : 0;
    }
    if (!may_grow) {
        now.wait = std::max(now.wait, 2);
        return 1;
    }
    double same = growth(error, MARGIN, q), lower = 0, higher = 0;
    if (now.wait == 0) {
        now.wait = 2;
        if (q > 1) lower = growth(below * norm(n, own(q), per_tolerance), MARGIN, q - 1);
        if (now.kept_raise) {
            double part = raise / now.kept_raise * std::pow(now.step / before, q + 1);
            double *change = own(MAX_ORDER);
            for (int i = 0; i < n; i++) change[i] = correction[i] - part * change[i];
            higher = growth(above * norm(n, change, per_tolerance), MARGIN_ABOVE, q + 1);
        }
    }
    double most = std::max({same, lower, higher});
    if (most < LEAST_GROWTH) return 1;
    if (most == lower && lower > same) {
        lower_order();
    } else if (most == higher && higher > same) {
        keep_correction();
        raise_order();
    }
    return most;
}

void History::follow(const double *x, double share) {
    double *state = own(0), *slope = own(1), *curvature = own(2);
    for (int i = 0; i < n; i++) {
        double rise = x[i] - (state[i] - curvature[i]);
        curvature[i] = share / 2 * (rise - slope[i]);
        slope[i] += 2 * curvature[i];
        state[i] = x[i];
    }
    std::shift_right(now.past_steps.begin(), now.past_steps.end(), 1);
    now.past_steps[0] = now.step;
    now.order = 2;
    now.wait = 3;
    now.kept_raise = 0;
}

/// Add the column of the next order from the kept correction.
void History::raise_order() {
    int q = now.order;
    std::array<double, MAX_ORDER + 1> l{};
    l[2] = 1;
    double fixed = -1, sum = 1, product = 1, last = 1, time = now.step;
    for (int j = 1; j < q; j++) {
        time += now.past_steps[j];
        double at = time / now.step;
        product *= at;
        fixed -= 1.0 / (j + 1);
        sum += 1 / at;
        for (int i = j + 2; i >= 2; i--) l[i] = l[i] * last + l[i - 1];
        last = at;
    }
    double factor = (-fixed - sum) / product;
    const double *kept = column(MAX_ORDER);
    double *added = own(q + 1);
    for (int i = 0; i < n; i++) added[i] = factor * kept[i];
    for (int j = 2; j <= q; j++) add(n, own(j), l[j], added);
    now.order = q + 1;
    now.wait = q + 2;
}

bool History::lower_order() {
    int q = now.order;
    if (q == 1) return false;
    std::array<double, MAX_ORDER + 1> l{};
    l[2] = 1;
    double time = 0;
    for (int j = 1; j <= q - 2; j++) {
        time += now.past_steps[j - 1];
        double at = time / now.step;
        for (int i = j + 2; i >= 2; i--) l[i] = l[i] * at + l[i - 1];
    }
    for (int j = 2; j < q; j++) add(n, own(j), -l[j], own(q));
    now.order = q - 1;
    now.wait = q;
    return true;
}

} // namespace symawe
