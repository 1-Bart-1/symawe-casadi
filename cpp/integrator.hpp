/// Time integration of a network by Rodas5P, a stiffly accurate, L-stable Rosenbrock method
/// of order five, on its sparse Jacobian.
#pragma once

#include <array>
#include <memory>

#include "compiled_network.hpp"
#include "factorization.hpp"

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
    Indices rate_stages;      ///< those the state's rate depends on,
    Indices busy_rate_stages; ///< and of them those left while the idle stages add nothing
    Derivative jacobian; ///< of the rate to the state
    BlockLU lu;

private:
    struct Shape;
    SteppingPlan(const Network &network, const Shape &shape);
};

/// What an integrator sums the CPU seconds of where it is timed, the whole flight last.
enum class Part { RIGHT_HAND_SIDE, JACOBIAN, FACTORIZATION, SOLVE, CIRCULATION, FLIGHT, COUNT };

struct Tolerances {
    double absolute, relative; ///< bound the local error of every state
};

struct Evaluations {
    long rates = 0, jacobians = 0, factorizations = 0, steps = 0, rejected = 0;
};

/// One flight of a network, continued from call to call on the last step size.
class Integrator {
public:
    explicit Integrator(std::shared_ptr<const SteppingPlan> plan);

    /// Begin a new flight.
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
    /// Integrate the state `x` over `duration` [s]; throws where no step size meets the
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
    double step_size = 0; ///< [s] that the next step tries
    bool timed = false;
    bool idle = false; ///< whether the network's idle stages add nothing, and are left out
    std::array<double, int(Part::COUNT)> seconds{};
    Evaluations evaluations;
    const std::shared_ptr<const SteppingPlan> plan;

private:
    void differentiate();
    void factor(double shift);
    void solve(double *b);
    double try_step(double h, const double *x);

    bool given = false;
    std::array<Numbers, 2> network_values; ///< with the flight's own parameters, and with others
    Numbers pool, jacobian_blocks, factors, at_start, next, stages;
};

} // namespace symawe
