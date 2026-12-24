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
    /// `network` begins with the fields `x.*` and `p.*` in columns, and holds its rates in
    /// `d.*`, field by field as `x.*`; any other is refused.
    explicit SteppingPlan(const Network &network);

    int n_states, n_parameters, rate_offset;
    CompiledNetwork network;
    Indices rate_stages; ///< those the state's rate depends on
    Derivative jacobian; ///< of the rate to the state
    BlockLU lu;

private:
    struct Shape;
    SteppingPlan(const Network &network, const Shape &shape);
};

/// What an integrator sums the CPU seconds of where it is timed, the whole flight last.
enum class Part { RIGHT_HAND_SIDE, JACOBIAN, FACTORIZATION, SOLVE, CIRCULATION, FLIGHT, COUNT };

struct Tolerances {
    double absolute = 1e-6, relative = 1e-6; ///< bound the local error of every state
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
    /// Set the parameters the flight goes on with.
    void set_parameters(const double *p);
    /// Integrate the state `x` over `duration` [s]; throws where no step size meets the
    /// tolerances.
    void advance(double *x, double duration);

    /// The state's rate at `x`, valid until the next call.
    const double *rate(const double *x);
    /// The Jacobian of the rate to the state where `rate` was last called.
    SparseMatrix jacobian();
    /// The values of the whole network, where `rate` was last called.
    double *values() { return network_values.data(); }

    /// CPU seconds of this thread, or 0 where the flight is not timed.
    double now() const;
    void add_time(Part part, double since) { seconds[int(part)] += now() - since; }

    bool timed = false;
    std::array<double, int(Part::COUNT)> seconds{};
    Evaluations evaluations;
    const std::shared_ptr<const SteppingPlan> plan;

private:
    void differentiate();
    void factor(double shift);
    void solve(double *b);
    double try_step(double h, const double *x);

    Tolerances tolerances;
    double step_size = 0;
    Numbers network_values, pool, jacobian_blocks, factors, at_start, next, stages;
};

} // namespace symawe
