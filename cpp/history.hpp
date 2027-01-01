/// The past of a flight stepped by a backward differentiation formula, BDF, of variable order, or
/// by corrected Euler steps.
#pragma once

#include <array>

#include "compiled_network.hpp"

namespace symawe {

using namespace vsm;

constexpr int MAX_ORDER = 5; ///< above which no such formula is stable
constexpr double MARGIN = 6; ///< of a step's error, in the size of the next

/// The Nordsieck array of a flight: h^j / j! times the j-th derivative of the polynomial through
/// its last states, j up to the order, for the step size h. The formulas and the choice of the
/// order are those of Byrne and Hindmarsh (ACM Transactions on Mathematical Software 1, 1975)
/// with a fixed leading coefficient, as CVODE has them (the same 31, 2005).
///
/// A step is `resize`, `predict`, the correction of the predicted state found, and then `accept`
/// or `take_back`.
class History {
public:
    explicit History(int n_states);

    /// Where a history is, to go on from it to the last bit.
    struct Place {
        int order = 0;         ///< 0 where there is no past
        int wait = 0;          ///< steps until another order is considered
        double step = 0;       ///< [s] that the array is scaled to
        double kept_raise = 0; ///< `raise` of the step whose correction is kept
        std::array<double, MAX_ORDER + 1> past_steps{}; ///< [s] the last first
        Numbers array; ///< the kept correction in its last column where the order is lower
    };
    const Place &place() const { return now; }
    void go_on_from(const Place &place) { now = place; }

    /// Whether the past ends in the state `x`.
    bool ends_in(const double *x) const;
    /// Begin at order one from the state `x` and its `rate`, scaled to `step` [s].
    void begin(const double *x, const double *rate, double step);
    /// Have no past.
    void forget() { now.order = 0; }

    /// Scale the array to `step` [s].
    void resize(double step);
    /// Extrapolate the array over its step, and find the coefficients of that step.
    void predict();
    /// Undo `predict`.
    void take_back();
    /// Go on to the predicted state and its `correction`, whose error estimate is `error`, and to
    /// the order that allows the longest step. Returns how much longer than this one that is;
    /// where the step `may_grow` not, the order stays and it is 1.
    double accept(const double *correction, const double *per_tolerance, double error,
                  bool may_grow);
    /// Go on at order two to the state `x` of a corrected Euler step: the second column takes the
    /// `share` of the change of the rate since the first, which follows it.
    void follow(const double *x, double share);
    /// Go on with the order below, where there is one.
    bool lower_order();

    const double *column(int j) const { return now.array.data() + long(j) * n; }
    int order() const { return now.order; }
    double leading() const { return coefficients[1]; } ///< the rate's change, times h
    double error_share() const { return at_order; } ///< of the correction's norm

    /// The order is raised up to this one. Up to 2 every mode that decays dies out; above, one that
    /// is fast and hardly damped may ring on at about the tolerance.
    int highest_order = MAX_ORDER;

private:
    double *own(int j) { return now.array.data() + long(j) * n; }
    void find_coefficients();
    void raise_order();

    int n;
    Place now;
    std::array<double, MAX_ORDER + 1> coefficients{}; ///< of the correction in each column
    double at_order = 0, below = 0, above = 0; ///< error over norm, at this order and the next
    double raise = 0; ///< scales the correction for the error at a higher order
};

/// The root mean square of `x` over the tolerances.
double norm(int n, const double *x, const double *per_tolerance);
/// How much longer a step of an error may be by a method of `order`, with a `margin`.
double growth(double error, double margin, int order);

} // namespace symawe
