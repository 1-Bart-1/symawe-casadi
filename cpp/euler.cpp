/// The steps of an `Integrator` of a fixed size by implicit Euler steps, corrected by how the rate
/// changes slowly: motions far slower than `CUTOFF` are hardly damped, those near it in part, and
/// faster ones die out as by implicit Euler steps. A linear system that decays does so at any step
/// size.
#include <algorithm>
#include <cmath>

#include "integrator.hpp"

namespace symawe {
namespace {

constexpr double CUTOFF = 2 * M_PI * 20;    ///< [rad/s] of the change of the rate that is kept
constexpr int MOST_ITERATIONS = 5;          ///< of Newton's method in a step, and at least two
constexpr double LAST_CHANGE = 0.003;       ///< [m/s, rad/s] of the state, in its last iteration
constexpr double SLOWEST_CONTRACTION = 0.9; ///< of the changes from an iteration to the next
constexpr int JACOBIAN_LASTS = 10;          ///< steps

} // namespace

/// Solve next = base + h rate(next) from the guess `x` on the factors at hand. Returns whether
/// it converges.
bool Integrator::iterate_euler(double h, const double *x) {
    int n = plan->n_states;
    std::copy_n(x, n, next.data());
    double last = INFINITY;
    for (int k = 0; k < MOST_ITERATIONS; k++) {
        const double *f = rate(next.data());
        for (int i = 0; i < n; i++) change[i] = f[i] - (next[i] - at_start[i]) / h;
        solve(change.data());
        double sum = 0;
        for (int i = 0; i < n; i++) {
            next[i] += change[i];
            sum += change[i] * change[i];
        }
        double size = std::sqrt(sum / n);
        if (k && size < LAST_CHANGE) return true;
        if (!(size < SLOWEST_CONTRACTION * last)) return false;
        last = size;
    }
    return false;
}

/// Go on from the state `x`, on a new history where the last does not end in it.
void Integrator::begin_euler(const double *x) {
    if (!history.ends_in(x)) {
        step_size = fixed_step;
        history.begin(x, rate(x), step_size);
    }
    jacobian_age = JACOBIAN_LASTS;
}

double Integrator::step_euler(double *x, double left) {
    double h = left / std::ceil(left / std::min(step_size, fixed_step) * (1 - 1e-9));
    history.resize(h);
    const double *curvature = history.column(2);
    for (int i = 0; i < plan->n_states; i++) at_start[i] = x[i] - curvature[i];
    for (bool renew = jacobian_age >= JACOBIAN_LASTS;; renew = true) {
        if (renew) {
            rate(x);
            differentiate();
            jacobian_age = 0;
        }
        if (renew || factored_shift != 1 / h) {
            factor(1 / h);
            factored_shift = 1 / h;
        }
        if (iterate_euler(h, x)) break;
        if (jacobian_age == 0) {
            step_size = h / 2;
            return 0;
        }
    }
    jacobian_age++;
    history.follow(next.data(), CUTOFF * h / (1 + CUTOFF * h));
    std::ranges::copy(next, x);
    step_size = std::min(2 * h, fixed_step);
    return h;
}

} // namespace symawe
