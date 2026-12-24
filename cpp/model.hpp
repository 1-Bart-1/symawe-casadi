/// A kite system assembled into one model: evaluated, flown, linearized and trimmed.
#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "integrator.hpp"
#include "live_sections.hpp"
#include "transforms.hpp"
#include "vortex_wing.hpp"
#include "wiring.hpp"

namespace symawe {

using namespace vsm;

/// The derivatives of some numbers y of a model, such as the state's rate:
/// dy = by_state dx + by_parameters dp.
struct Linearization {
    SparseMatrix by_state, by_parameters;
};

/// The model of a system. Copies share what does not change, so that each thread can cheaply
/// have its own.
///
/// With `VortexSettings` the wing's circulation follows the state: it is solved wherever the
/// model is evaluated or linearized, and at the start of every step, over which the induced
/// velocity is held. The parameters `induced_vel` and `chord_weight` then have no effect. The
/// forces a wing of `AeroMode::DIRECT` holds are likewise those of the state wherever the model is
/// evaluated or linearized, and of the start of every step; so are the coefficients of a wing of
/// `AeroMode::LINEARIZED` and their derivatives.
///
/// Live polars are sampled with the circulation: about the angles of attack of the step before,
/// or anew wherever the model is evaluated. A linearization leaves them as they are.
class Model {
public:
    explicit Model(const KiteSystem &system, std::optional<VortexSettings> vortex = {});

    const KiteNetwork &network() const { return plan->network; }
    int n_states() const { return plan->stepping->n_states; }
    int n_parameters() const { return plan->stepping->n_parameters; }
    /// The state of the system as given, at rest, and its parameters.
    const std::vector<double> &initial_state() const { return plan->initial.state; }
    const std::vector<double> &initial_parameters() const { return plan->initial.parameters; }
    const Indices &free_points() const { return plan->free_points; }
    /// Refuse a state or parameters of another size.
    void check(const VectorXd &x, const VectorXd &p) const;

    /// Find every field of the network at the state `x` and parameters `p`, for `read`.
    void evaluate(const VectorXd &x, const VectorXd &p);
    /// Find only the `fields`, with the parameters as they are given: a circulation or forces
    /// that follow the state are not solved for.
    void evaluate_only(const std::vector<std::string> &fields, const VectorXd &x,
                       const VectorXd &p);
    /// The field `name` where the model was last evaluated, (numbers, columns).
    MatrixXd read(const std::string &name) { return network().field(name).read(flight.values()); }

    /// The derivatives at `x` and `p` of the numbers of the `fields`, the state's rate where
    /// none are named, field by field and column by column. The responses of the circulation and
    /// of held forces are included.
    Linearization linearize(const VectorXd &x, const VectorXd &p,
                            const std::vector<std::string> &fields = {});

    /// The state at rest near `x_guess` where every free point, pulley rope and body is in
    /// equilibrium, to within an acceleration of `tolerance` [m/s^2].
    ///
    /// The unknowns are the free points' positions, the pulleys' splits and the bodies'
    /// poses; the tethers keep the lengths of `x_guess`. Throws where Newton's method does
    /// not converge.
    VectorXd find_trim(const VectorXd &x_guess, const VectorXd &p, double tolerance);

    /// The state `x` with what `transforms` turn turned to their elevation, azimuth and heading,
    /// each about its base where it stands. Its velocities turn along or, with `update_vel`, are
    /// those of the transforms' rates. Refuses to turn a fixed point.
    VectorXd reposition(const VectorXd &x, const std::vector<Transform> &transforms,
                        bool update_vel);
    const KiteSystem &system() const { return plan->system; }

    /// How the model is flown, as the system's settings have it until it is changed.
    RunSettings run_settings;
    /// Begin a flight at the state `x`, with the tolerances of `run_settings` or others.
    void start(const VectorXd &x) { start(x, {run_settings.abs_tol, run_settings.rel_tol}); }
    void start(const VectorXd &x, Tolerances tolerances);
    /// Fly on for `duration` [s] with the parameters `p` held, and return the state.
    const VectorXd &step(const VectorXd &p, double duration);

    const Integrator &integrator() const { return flight; }
    /// Whether flights add up the CPU seconds of their parts.
    void set_timed(bool timed) { flight.timed = timed; }

private:
    /// Derivatives of a network, each planned when it is first asked for.
    class Derivatives {
    public:
        const Derivative &get(const Network &network, const std::vector<std::string> &from,
                              const std::vector<std::string> &to) const;

    private:
        using Ends = std::pair<std::vector<std::string>, std::vector<std::string>>;
        mutable std::mutex planning;
        mutable std::map<Ends, std::unique_ptr<const Derivative>> planned;
    };
    /// What copies of a model share.
    struct Plan {
        Plan(const KiteSystem &system, std::optional<VortexSettings> settings);

        KiteSystem system;
        KiteNetwork network;
        std::shared_ptr<const SteppingPlan> stepping;
        std::shared_ptr<const VortexPlan> vortex;
        std::optional<const LiveSections> live;
        std::vector<std::string> held_fields, holding_parameters;
        std::vector<std::string> section_fields;
        Indices section_stages; ///< those the wing's flow depends on
        Indices held_stages;    ///< those that what it holds depends on
        Initial initial;
        Indices free_points, moving_bodies;
        Derivatives derivatives;
    };

    /// Where everything is and how it moves in the state `x`.
    Pose pose_at(const VectorXd &x);
    void check_state(const VectorXd &x) const;
    void set(const VectorXd &x, const VectorXd &p);
    void run(const Indices &stages, const double *x);
    void solve_circulation();
    void solve_live(const WingFlow &flow);
    void hold(const double *x);
    MatrixXd coefficient_slopes();
    SparseMatrix derivative(const std::vector<std::string> &from,
                            const std::vector<std::string> &to);
    /// The derivatives of all parameters that follow the state and the others.
    Linearization response();

    std::shared_ptr<const Plan> plan;
    Integrator flight;
    std::optional<VortexWing> vortex_wing;
    std::optional<LiveSections> live;
    bool becalmed = false; ///< a wing that holds forces, in too little wind to have any
    VectorXd state, flown_circulation;
};

} // namespace symawe
