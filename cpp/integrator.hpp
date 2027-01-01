/// Time integration of a network on its sparse Jacobian, by backward differentiation formulas,
/// BDF, by Rodas5P, a stiffly accurate, L-stable Rosenbrock method of order five, or by corrected
/// implicit Euler steps of a fixed size.
#pragma once

#include <array>
#include <memory>
#include <string>

#include "compiled_network.hpp"
#include "factorization.hpp"
#include "history.hpp"

namespace symawe {

using namespace vsm;

/// A network laid out to be stepped in time; one serves any number of integrators.
class SteppingPlan {
public:
    /// `network` begins with the fields `x.*`, `p.*` and `c.*` in columns, and holds its rates in
    /// `d.*`, field by field as `x.*`; any other is refused. The constants `c.*` start at the
    /// bases of their fields.
    explicit SteppingPlan(const Network &network);

    int n_states, n_parameters, n_constants, rate_offset;
    CompiledNetwork network;
    /// the stages the state's rate depends on, for each set of kinds of idle stages: those
    /// left while these add nothing
    std::vector<Pass> rates;
    Derivative jacobian; ///< of the rate to the state
    BlockLU lu;

private:
    struct Shape;
    SteppingPlan(const Network &network, const Shape &shape);
};

/// What an integrator sums the CPU seconds of where it is timed, the whole flight last.
enum class Part { RIGHT_HAND_SIDE, JACOBIAN, FACTORIZATION, SOLVE, CIRCULATION, FLIGHT, COUNT };

/// What a flight is stepped by, and the names that settings and files have for them.
enum class Method { BDF, RODAS5P, EULER };
constexpr const char *METHOD_NAMES[] = {"BDF", "Rodas5P", "Euler"};
/// The method of a `number`, refused where there is none of it.
Method method_of(double number);

/// Of a state. They bound the error of a step of Rodas5P, and a tenth of them that of BDF; Euler
/// steps go by none.
struct Tolerances {
    double absolute, relative;
};

constexpr double FIRST_STEP = 1e-4; ///< [s] tried where a flight begins

struct Evaluations {
    long rates = 0, jacobians = 0, factorizations = 0, steps = 0, rejected = 0;
};

/// One flight of a network, continued from call to call on its last step size and, by BDF and by
/// Euler steps, on its history. The Jacobian is found anew in each call, so that going on depends
/// on no more.
class Integrator {
public:
    explicit Integrator(std::shared_ptr<const SteppingPlan> plan);

    /// Begin a new flight, without a history.
    void start(Tolerances tolerances);
    /// Take the steps from here on by the method `wanted`, without a history where it is another.
    void step_by(Method wanted);
    Method stepped_by() const { return method; }
    /// Go on with the parameters `p`, or where that is null with the flight's own, which any
    /// others leave alone.
    void use(const double *p);
    /// Whether `use` was given parameters last, and going on as it was before.
    bool uses_given() const { return given; }
    void go_on(bool with_given) { given = with_given; }
    /// The flight's own parameters and after them the constants, that every flight has as its
    /// own. They may be changed between calls.
    double *own_numbers() { return network_values[0].data() + plan->n_states; }
    const double *own_numbers() const { return network_values[0].data() + plan->n_states; }
    /// Integrate the state `x` over `duration` [s], by BDF and Euler steps on a new history where
    /// the last does not end in it; throws where no step size meets the tolerances or has a
    /// solution, and where 100000 tried do not reach its end.
    void advance(double *x, double duration);

    /// The state's rate at `x`, valid until the next call.
    const double *rate(const double *x);
    /// The Jacobian of the rate to the state where `rate` was last called.
    SparseMatrix jacobian();
    /// Add its entries, in the order of the plan's, to the `values` at their `slots`.
    void add_jacobian(const Indices &slots, double *values);
    /// The values of the whole network, where `rate` was last called.
    double *values() { return network_values[given].data(); }

    /// CPU seconds of this thread, or 0 where the flight is not timed.
    double now() const;
    void add_time(Part part, double since) { seconds[int(part)] += now() - since; }

    Tolerances tolerances;
    double fixed_step = 0; ///< [s] of Euler steps, of which a call takes a whole number
    double step_size = 0;  ///< [s] that the next step may have
    History history;
    bool timed = false;
    Resting resting = 0; ///< the kinds of idle stages that add nothing, and are left out
    std::array<double, int(Part::COUNT)> seconds{};
    Evaluations evaluations;
    const std::shared_ptr<const SteppingPlan> plan;

private:
    void differentiate();
    void factor(double shift);
    void solve(double *b);
    /// Try one step of at most `left` [s] from `x`, move `x` where it meets the tolerances, and
    /// choose the next step size. Returns how far [s] it went, 0 where it did not.
    double step_rodas5p(double *x, double left);
    double step_bdf(double *x, double left);
    double step_euler(double *x, double left);
    double error_of_rodas5p(double h, const double *x);
    void begin_bdf(const double *x);
    void begin_euler(const double *x);
    bool iterate_euler(double h, const double *x);
    bool iterate(const double *f);
    bool correct();
    double error_of_bdf(double h, const double *x);
    [[noreturn]] void fail(const std::string &problem);

    Method method = Method::BDF;
    bool given = false;
    std::array<Numbers, 2> network_values; ///< with the flight's own parameters, and with others
    Numbers pool, jacobian_blocks, factors;
    int n_failed = 0;         ///< tries of the step at hand
    Numbers next;             ///< state in the step that is tried
    Numbers at_start, stages; ///< of Rodas5P: the rate where the step starts, and its stages; of an
                              ///< Euler step: the state it adds its rate to
    Numbers change;            ///< of the state, in an iteration of a step of BDF or Euler
    double factored_shift = 0; ///< [1/s] of the factors at hand, by BDF and Euler
    int jacobian_age = 0;      ///< steps since it was found, by BDF and Euler
    Numbers correction, per_tolerance; ///< of BDF
    double contraction = 1;            ///< of BDF's last iterations on these factors
};

} // namespace symawe
