/// The steps of an `Integrator` by backward differentiation formulas, BDF, of order one to five,
/// whose equations Newton's method solves on a Jacobian that serves for many steps.
#include <algorithm>
#include <cmath>

#include "integrator.hpp"

namespace symawe {
namespace {

constexpr double STEP_SHARE = 0.1;        ///< of the tolerances that the error of a step may be
constexpr int MOST_ITERATIONS = 3;        ///< of Newton's method in a step
constexpr double ITERATION_SHARE = 0.1;   ///< of a step's error that its last change may be
constexpr double LEAST_CONTRACTION = 0.3; ///< taken over from an iteration to the next
constexpr int JACOBIAN_LASTS = 20;        ///< steps
constexpr double FACTORS_REACH = 0.3;     ///< change of the shift that they are still used at
constexpr double MOST_GROWTH = 10;        ///< of the step size from a step to the next

} // namespace

/// Iterate the correction of the predicted state, whose rate is `f`, on the factors at hand.
/// Returns whether it converges.
bool Integrator::iterate(const double *f) {
    int n = plan->n_states;
    const double *predicted = history.column(0), *slope = history.column(1);
    double leading = history.leading(), h = history.place().step, last = 0;
    double relaxation = 2 / (1 + leading / h / factored_shift);
    std::ranges::fill(correction, 0.0);
    for (int k = 0; k < MOST_ITERATIONS; k++) {
        if (k) f = rate(next.data());
        for (int i = 0; i < n; i++) change[i] = f[i] - (slope[i] + leading * correction[i]) / h;
        solve(change.data());
        for (int i = 0; i < n; i++) {
            correction[i] += relaxation * change[i];
            next[i] = predicted[i] + correction[i];
        }
        double size = relaxation * norm(n, change.data(), per_tolerance.data());
        if (!std::isfinite(size)) return false;
        if (k) contraction = std::max(LEAST_CONTRACTION * contraction, size / last);
        if (size * std::min(1.0, contraction) * history.error_share() < ITERATION_SHARE)
            return true;
        if (k && size > 2 * last) return false;
        last = size;
    }
    return false;
}

/// Find the correction of the predicted state, on a Jacobian found there where the last one is
/// old or does not serve. Returns whether there is one.
bool Integrator::correct() {
    double shift = history.leading() / history.place().step;
    for (bool renew = jacobian_age >= JACOBIAN_LASTS;; renew = true) {
        const double *f = rate(history.column(0));
        if (renew) {
            differentiate();
            jacobian_age = 0;
        }
        if (renew || std::fabs(factored_shift / shift - 1) > FACTORS_REACH) {
            factor(shift);
            factored_shift = shift;
            contraction = 1;
        }
        if (iterate(f)) return true;
        if (renew) return false;
    }
}

/// The error over the tolerance of a step of size `h` from `x`, root mean square over the states,
/// or infinity where the step has no solution.
double Integrator::error_of_bdf(double h, const double *x) {
    for (int i = 0; i < plan->n_states; i++)
        per_tolerance[i] =
            1 / (STEP_SHARE * (tolerances.absolute + tolerances.relative * std::fabs(x[i])));
    history.resize(h);
    history.predict();
    jacobian_age++;
    if (!correct()) return INFINITY;
    return norm(plan->n_states, correction.data(), per_tolerance.data()) * history.error_share();
}

/// Go on from the state `x`, on a new history where the last does not end in it.
void Integrator::begin_bdf(const double *x) {
    if (!history.ends_in(x)) {
        step_size = FIRST_STEP;
        history.begin(x, rate(x), step_size);
    }
    jacobian_age = JACOBIAN_LASTS;
}

double Integrator::step_bdf(double *x, double left) {
    double h = left / std::ceil(left / step_size * (1 - 1e-9));
    double error = error_of_bdf(h, x);
    if (error <= 1) {
        double longer =
            history.accept(correction.data(), per_tolerance.data(), error, n_failed == 0);
        std::copy_n(history.column(0), plan->n_states, x);
        step_size = std::max(step_size, h * std::min(longer, MOST_GROWTH));
        return h;
    }
    history.take_back();
    if (!std::isfinite(error)) {
        step_size = h / 4;
    } else if (n_failed < 2) {
        step_size = h * std::clamp(growth(error, MARGIN, history.order()), 0.1,
                                   n_failed ? 0.2 : 1.0);
    } else {
        step_size = h / 10;
        if (!history.lower_order()) history.begin(x, rate(x), h);
    }
    return 0;
}

} // namespace symawe
