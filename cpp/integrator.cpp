#include "integrator.hpp"

#ifdef __APPLE__ // macOS before 10.12 has no clock_gettime
#include <mach/mach.h>
#include <pthread.h>
#else
#include <time.h>
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace symawe {
namespace {

/// [s] of processor time this thread has used.
double thread_seconds() {
#ifdef __APPLE__
    thread_basic_info_data_t used;
    mach_msg_type_number_t count = THREAD_BASIC_INFO_COUNT;
    thread_info(pthread_mach_thread_np(pthread_self()), THREAD_BASIC_INFO,
                reinterpret_cast<thread_info_t>(&used), &count);
    return used.user_time.seconds + used.system_time.seconds
           + 1e-6 * (used.user_time.microseconds + used.system_time.microseconds);
#else
    timespec time;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
    return time.tv_sec + 1e-9 * time.tv_nsec;
#endif
}

constexpr double FIRST_STEP = 1e-4; ///< [s] tried where there is no history
constexpr int MOST_TRIES = 100000;  ///< step sizes tried before one call to advance gives up

constexpr double STEP_SHARE = 0.1;        ///< of the tolerances that the error of a step may be
constexpr int MOST_ITERATIONS = 3;        ///< of Newton's method in a step
constexpr double ITERATION_SHARE = 0.1;   ///< of a step's error that its last change may be
constexpr double LEAST_CONTRACTION = 0.3; ///< taken over from an iteration to the next
constexpr int JACOBIAN_LASTS = 20;        ///< steps
constexpr double FACTORS_REACH = 0.3;     ///< change of the shift that they are still used at
constexpr double MOST_GROWTH = 10;        ///< of the step size from a step to the next
constexpr double MARGIN = 6;              ///< of the error, in the size of the next try

/// Whether `fields` lie one after the other, in columns, from `start`.
bool in_one_run(const std::vector<const Field *> &fields, int start) {
    for (const Field *field : fields) {
        if (field->order != Order::COLUMNS || field->offset != start) return false;
        start += field->extent();
    }
    return true;
}

int extent_of(const std::vector<const Field *> &fields) {
    int extent = 0;
    for (const Field *field : fields) extent += field->extent();
    return extent;
}

} // namespace

/// The state's, parameters' and rates' fields of a network the driver can step.
struct SteppingPlan::Shape {
    std::vector<const Field *> states, parameters, constants, rates;
    Indices widths; ///< of the nodes of the LU, one per column of the state

    explicit Shape(const Network &network)
        : states(network.fields_of("x.")), parameters(network.fields_of("p.")),
          constants(network.fields_of("c.")), rates(network.fields_of("d.")) {
        std::vector<const Field *> given = states;
        for (const auto *more : {&parameters, &constants})
            given.insert(given.end(), more->begin(), more->end());
        bool alike = !states.empty()
                     && std::ranges::equal(states, rates, [](const Field *x, const Field *d) {
                            return x->name.substr(2) == d->name.substr(2) && x->size == d->size
                                   && x->count == d->count;
                        });
        if (!alike || !in_one_run(given, 0) || !in_one_run(rates, rates[0]->offset))
            throw std::invalid_argument(
                "the driver steps a network that begins with its fields x.*, p.* and c.*, with "
                "d.* in the order of x.*, each added in columns");
        for (const Field *field : states) widths.insert(widths.end(), field->count, field->size);
    }
};

SteppingPlan::SteppingPlan(const Network &network) : SteppingPlan(network, Shape(network)) {}

SteppingPlan::SteppingPlan(const Network &network, const Shape &shape)
    : n_states(extent_of(shape.states)), n_parameters(extent_of(shape.parameters)),
      n_constants(extent_of(shape.constants)), rate_offset(shape.rates[0]->offset),
      network(network, n_states + n_parameters + n_constants),
      jacobian(network, network.names_of("x."), network.names_of("d.")),
      lu(shape.widths, jacobian.rows, jacobian.columns) {
    for (Resting resting = 0; resting < 1u << network.idle_stages.size(); resting++)
        rates.push_back(pass_to(network, network.names_of("d."), resting));
}

Integrator::Integrator(std::shared_ptr<const SteppingPlan> plan)
    : history(plan->n_states), plan(std::move(plan)),
      network_values{this->plan->network.values(), this->plan->network.values()},
      pool(this->plan->jacobian.pool()), jacobian_blocks(this->plan->lu.size, 0.0),
      factors(this->plan->lu.size), next(this->plan->n_states),
      correction(this->plan->n_states), change(this->plan->n_states),
      per_tolerance(this->plan->n_states) {}

double Integrator::now() const { return timed ? thread_seconds() : 0; }

void Integrator::start(Tolerances wanted) {
    tolerances = wanted;
    history.forget();
    evaluations = {};
    seconds = {};
}

void Integrator::use(const double *p) {
    given = p;
    if (!given) return;
    double *to = std::copy_n(p, plan->n_parameters, values() + plan->n_states);
    std::copy_n(own_numbers() + plan->n_parameters, plan->n_constants, to);
}

const double *Integrator::rate(const double *x) {
    double since = now();
    std::copy_n(x, plan->n_states, values());
    plan->network.run(plan->rates[resting], values());
    evaluations.rates++;
    add_time(Part::RIGHT_HAND_SIDE, since);
    return values() + plan->rate_offset;
}

void Integrator::differentiate() {
    double since = now();
    const Derivative &jacobian = plan->jacobian;
    jacobian.evaluate(plan->network, values(), pool.data(), resting);
    for (size_t k = 0; k < jacobian.rows.size(); k++)
        jacobian_blocks[plan->lu.slots[k]] = jacobian.entry(pool.data(), k);
    evaluations.jacobians++;
    add_time(Part::JACOBIAN, since);
}

SparseMatrix Integrator::jacobian() {
    differentiate();
    return plan->jacobian.matrix(pool.data());
}

void Integrator::add_jacobian(const Indices &slots, double *values) {
    differentiate();
    for (size_t k = 0; k < slots.size(); k++)
        values[slots[k]] += plan->jacobian.entry(pool.data(), k);
}

/// Factor `shift` I - J.
void Integrator::factor(double shift) {
    double since = now();
    for (long i = 0; i < plan->lu.size; i++) factors[i] = -jacobian_blocks[i];
    for (long slot : plan->lu.diagonal_slots) factors[slot] += shift;
    plan->lu.factor(factors.data());
    evaluations.factorizations++;
    add_time(Part::FACTORIZATION, since);
}

void Integrator::solve(double *b) {
    double since = now();
    plan->lu.solve(factors.data(), b);
    add_time(Part::SOLVE, since);
}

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
double Integrator::error_of_step(double h, const double *x) {
    for (int i = 0; i < plan->n_states; i++)
        per_tolerance[i] =
            1 / (STEP_SHARE * (tolerances.absolute + tolerances.relative * std::fabs(x[i])));
    history.resize(h);
    history.predict();
    jacobian_age++;
    if (!correct()) return INFINITY;
    return norm(plan->n_states, correction.data(), per_tolerance.data()) * history.error_share();
}

/// Give the flight up, so that it goes on from nowhere.
void Integrator::fail(const std::string &problem) {
    history.forget();
    throw std::runtime_error(problem);
}

void Integrator::advance(double *x, double duration) {
    if (!history.ends_in(x)) {
        step_size = FIRST_STEP;
        history.begin(x, rate(x), step_size);
    }
    jacobian_age = JACOBIAN_LASTS;
    double time = 0;
    int n_failed = 0;
    for (int tries = 0; duration - time > 1e-12 * duration; tries++) {
        if (tries == MOST_TRIES) fail("the step did not end in " + std::to_string(MOST_TRIES)
                                      + " tries");
        double left = duration - time, h = left / std::ceil(left / step_size * (1 - 1e-9));
        double error = error_of_step(h, x);
        if (error <= 1) {
            double longer =
                history.accept(correction.data(), per_tolerance.data(), error, n_failed == 0);
            std::copy_n(history.column(0), plan->n_states, x);
            time += h;
            evaluations.steps++;
            n_failed = 0;
            step_size = std::max(step_size, h * std::min(longer, MOST_GROWTH));
            continue;
        }
        evaluations.rejected++;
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
        n_failed++;
        if (step_size < 1e-14 * duration) fail("no step size meets the tolerance");
    }
}

} // namespace symawe
