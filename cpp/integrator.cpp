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

constexpr int MOST_TRIES = 100000; ///< step sizes tried before one call to advance gives up

/// Steinebach's coefficients (BIT Numerical Mathematics 63, 2023), in the form whose stages
/// need no product with the Jacobian.
constexpr int STAGES = 8;
constexpr double GAMMA = 0.21193756319429014;
constexpr double A[STAGES][STAGES] = {
    {0},
    {3.0},
    {2.849394379747939, 0.45842242204463923},
    {-6.954028509809101, 2.489845061869568, -10.358996098473584},
    {2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256,
     0.030198172008377946},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256,
     0.030198172008377946, 1},
    {-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256,
     0.030198172008377946, 1, 1}};
constexpr double C[STAGES][STAGES] = {
    {0},
    {-14.155112264123755},
    {-17.97296035885952, -2.859693295451294},
    {147.12150275711716, -1.41221402718213, 71.68940251302358},
    {165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306},
    {24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125,
     -0.6610691825249471},
    {30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783,
     -19.097331116725623, -28.087943162872662},
    {37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047,
     -40.06618937091002, -54.66780262877968, -9.48861652309627}};

/// out = base + scale * sum of weights[j] stages[j] over the first `count` stages.
void add_stages(int n, double *__restrict out, const double *__restrict base, double scale,
                int count, const double *weights, const double *__restrict stages) {
    std::copy_n(base, n, out);
    for (int j = 0; j < count; j++) {
        double weight = scale * weights[j];
        const double *__restrict stage = stages + long(j) * n;
        for (int i = 0; i < n; i++) out[i] += weight * stage[i];
    }
}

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

Method method_of(double number) {
    if (number != 0 && number != 1 && number != 2)
        throw std::invalid_argument("the solver of a flight is 0, BDF, 1, Rodas5P, or 2, Euler");
    return Method(int(number));
}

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
      factors(this->plan->lu.size), at_start(this->plan->n_states),
      next(this->plan->n_states), stages(long(STAGES) * this->plan->n_states),
      change(this->plan->n_states), correction(this->plan->n_states),
      per_tolerance(this->plan->n_states) {}

double Integrator::now() const { return timed ? thread_seconds() : 0; }

void Integrator::start(Tolerances wanted) {
    tolerances = wanted;
    step_size = FIRST_STEP;
    history.forget();
    evaluations = {};
    seconds = {};
}

void Integrator::step_by(Method wanted) {
    if (wanted != method) history.forget();
    method = wanted;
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

/// One step of Rodas5P of size `h` from `x`, whose rate is `at_start`, to `next`. Returns the
/// error estimate over the tolerance, root mean square over the states.
double Integrator::error_of_rodas5p(double h, const double *x) {
    int n = plan->n_states;
    factor(1 / (h * GAMMA));
    for (int k = 0; k < STAGES; k++) {
        const double *f = at_start.data();
        if (k) {
            add_stages(n, next.data(), x, 1, k, A[k], stages.data());
            f = rate(next.data());
        }
        double *stage = stages.data() + long(k) * n;
        add_stages(n, stage, f, 1 / h, k, C[k], stages.data());
        solve(stage);
    }
    const double *last = stages.data() + long(STAGES - 1) * n;
    double sum = 0;
    for (int i = 0; i < n; i++) {
        next[i] += last[i];
        double size = std::max(std::fabs(x[i]), std::fabs(next[i]));
        double error = last[i] / (tolerances.absolute + tolerances.relative * size);
        sum += error * error;
    }
    return std::sqrt(sum / n);
}

double Integrator::step_rodas5p(double *x, double left) {
    double h = step_size >= left ? left : std::min(step_size, left / 2);
    if (!n_failed) {
        std::copy_n(rate(x), plan->n_states, at_start.data());
        differentiate();
    }
    double error = error_of_rodas5p(h, x);
    double growth = std::isfinite(error) ? 0.9 * std::pow(std::max(error, 1e-12), -0.2) : 0.2;
    double suggested = h * std::clamp(growth, 0.2, 6.0);
    if (error <= 1) {
        std::ranges::copy(next, x);
        step_size = h < step_size ? std::max(step_size, suggested) : suggested;
        return h;
    }
    step_size = suggested;
    return 0;
}

/// Give the flight up, so that it goes on from nowhere.
void Integrator::fail(const std::string &problem) {
    history.forget();
    throw std::runtime_error(problem);
}

void Integrator::advance(double *x, double duration) {
    if (method == Method::BDF) begin_bdf(x);
    else if (method == Method::EULER) begin_euler(x);
    double time = 0;
    n_failed = 0;
    for (int tries = 0; duration - time > 1e-12 * duration; tries++) {
        if (tries == MOST_TRIES)
            fail("the step did not end in " + std::to_string(MOST_TRIES) + " tries");
        double left = duration - time;
        double h = method == Method::BDF     ? step_bdf(x, left)
                   : method == Method::EULER ? step_euler(x, left)
                                             : step_rodas5p(x, left);
        if (h > 0) {
            time += h;
            evaluations.steps++;
            n_failed = 0;
            continue;
        }
        evaluations.rejected++;
        n_failed++;
        if (step_size < 1e-14 * duration)
            fail("no step size meets the tolerance or has a solution");
    }
}

} // namespace symawe
