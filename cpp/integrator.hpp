/// Time integration of a network by backward differentiation formulas, BDF, of order one to
/// five, whose equations Newton's method solves on the network's sparse Jacobian.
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

struct Tolerances {
    double absolute, relative; ///< of a state, a tenth of which bounds the error of a step
};

struct Evaluations {
    long rates = 0, jacobians = 0, factorizations = 0, steps = 0, rejected = 0;
};

/// One flight of a network, continued from call to call on its history. The Jacobian is found
/// anew in each call, so that the history is all that going on depends on.
class Integrator {
public:
    explicit Integrator(std::shared_ptr<const SteppingPlan> plan);

    /// Begin a new flight, without a history.
    void start(Tolerances tolerances);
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
    /// Integrate the state `x` over `duration` [s], as a new flight where the history does not end
    /// in it; throws where no step size meets the
    /// tolerances, and where 100000 tried do not reach its end.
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
    double step_size = 0; ///< [s] that the next step may have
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
    bool iterate(const double *f);
    bool correct();
    double error_of_step(double h, const double *x);
    [[noreturn]] void fail(const std::string &problem);

    bool given = false;
    std::array<Numbers, 2> network_values; ///< with the flight's own parameters, and with others
    Numbers pool, jacobian_blocks, factors;
    Numbers next, correction, change; ///< of the state in the step that is tried
    Numbers per_tolerance;
    double factored_shift = 0; ///< [1/s]
    int jacobian_age = 0;      ///< steps tried since it was found
    double contraction = 1;    ///< of the last iterations on these factors
};

} // namespace symawe
