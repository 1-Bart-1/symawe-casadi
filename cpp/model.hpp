/// A kite system assembled into one model: evaluated, flown, linearized and trimmed.
#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "integrator.hpp"
#include "vortex_wing.hpp"
#include "wiring.hpp"

namespace symawe {

/// The derivatives of the state's rate: d(rate) = by_state dx + by_parameters dp.
struct Linearization {
    SparseMatrix by_state, by_parameters;
};

/// The model of a system. Copies share what does not change, so that each thread can cheaply
/// have its own.
///
/// With `VortexSettings` the wing's circulation follows the state: it is solved wherever the
/// model is evaluated or linearized, and at the start of every step, over which the induced
/// velocity is held. The parameters `induced_vel` and `chord_weight` then have no effect.
class Model {
public:
    explicit Model(const KiteSystem &system, std::optional<VortexSettings> vortex = {});

    const Network &network() const { return plan->network; }
    int n_states() const { return plan->stepping->n_states; }
    int n_parameters() const { return plan->stepping->n_parameters; }
    /// The state of the system as given, at rest, and its parameters.
    const std::vector<double> &initial_state() const { return plan->initial_state; }
    const std::vector<double> &initial_parameters() const { return plan->initial_parameters; }
    const Indices &free_points() const { return plan->free_points; }
    /// The two points each segment joins, one pair after the other.
    const Indices &segment_points() const { return plan->segment_points; }
    /// The winch whose tether each segment belongs to, -1 where it has none.
    const Indices &segment_winches() const { return plan->segment_winches; }
    /// The two bodies each tube joins, one pair after the other.
    const Indices &tube_bodies() const { return plan->tube_bodies; }

    /// Find every field of the network at the state `x` and parameters `p`, for `read`.
    void evaluate(const VectorXd &x, const VectorXd &p);
    /// The field `name` where the model was last evaluated, (numbers, columns).
    MatrixXd read(const std::string &name) { return network().field(name).read(flight.values()); }

    /// The derivatives at `x` and `p`, the circulation's response included.
    Linearization linearize(const VectorXd &x, const VectorXd &p);

    /// The state at rest near `x_guess` where every free point, pulley rope and body is in
    /// equilibrium, to within an acceleration of `tolerance` [m/s^2].
    ///
    /// The unknowns are the free points' positions, the pulleys' splits and the bodies'
    /// poses; the tethers keep the lengths of `x_guess`. Throws where Newton's method does
    /// not converge.
    VectorXd find_trim(const VectorXd &x_guess, const VectorXd &p, double tolerance);

    /// Begin a flight at the state `x`.
    void start(const VectorXd &x, Tolerances tolerances);
    /// Fly on for `duration` [s] with the parameters `p` held, and return the state.
    const VectorXd &step(const VectorXd &p, double duration);

    const Integrator &integrator() const { return flight; }
    /// Whether flights add up the CPU seconds of their parts.
    void set_timed(bool timed) { flight.timed = timed; }

private:
    /// A derivative planned when it is first asked for.
    class Planned {
    public:
        const Derivative &get(const Network &network, const std::vector<std::string> &from,
                              const std::vector<std::string> &to) const;

    private:
        mutable std::once_flag once;
        mutable std::unique_ptr<const Derivative> derivative;
    };
    /// What copies of a model share.
    struct Plan {
        Plan(const KiteSystem &system, std::optional<VortexSettings> settings);

        Network network;
        std::shared_ptr<const SteppingPlan> stepping;
        std::shared_ptr<const VortexPlan> vortex;
        Indices section_stages; ///< those the wing's flow depends on
        std::vector<double> initial_state, initial_parameters;
        Indices free_points, moving_bodies, segment_points, segment_winches, tube_bodies;
        Planned rate_by_parameters, sections_by_state;
    };

    void check(const VectorXd &x, const VectorXd &p) const;
    void set(const VectorXd &x, const VectorXd &p);
    void solve_circulation(const double *x);
    SparseMatrix evaluated(const Derivative &derivative);

    std::shared_ptr<const Plan> plan;
    Integrator flight;
    std::optional<VortexWing> vortex_wing;
    VectorXd state, flown_circulation;
};

} // namespace symawe
