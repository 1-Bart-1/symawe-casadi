/// A kite system assembled into one model: evaluated, flown and linearized.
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

/// The places of a sparse matrix's entries, column by column, and which of them each entry of
/// the planned Jacobian is.
struct JacobianPattern {
    std::vector<int> column_start, row;
    Indices slots;
};

/// When what a step holds of the wing's aerodynamics, the circulation above all, is solved: at
/// the start of the step, or at the start of the step before it, on the thread that steps or on
/// one more, which solves while that step is flown. The two that lag fly alike to the last bit.
enum class AeroSolve { NOW, LAGGED, THREADED };

/// What a copy does not take along.
template <typename Value>
struct Unshared : std::shared_ptr<Value> {
    Unshared() = default;
    Unshared(const Unshared &) {}
    Unshared(Unshared &&) = default;
    Unshared &operator=(const Unshared &) {
        this->reset();
        return *this;
    }
    Unshared &operator=(Unshared &&) = default;
    using std::shared_ptr<Value>::operator=;
};

/// Which of a wing's circulations a solve ends in where it has several in one flow: it starts from
/// that of the wing as given in a uniform wind at a normal angle of attack, or at one past stall.
enum class Branch { ATTACHED, STALLED };

/// The time [s] of a flight and some of its fields after each of its steps.
struct FlightLog {
    struct Kept {
        std::string name;
        int size, count;
        std::vector<std::string> names; ///< of the components of its columns, where they have any
    };
    std::vector<Kept> fields;
    std::vector<double> time;
    std::vector<double> numbers; ///< step by step, field by field, column by column

    int n_steps() const { return time.size(); }
    /// How many numbers a step has before those of the field `name`; throws where there is none.
    int first_of(const std::string &name) const;
    const Kept &field(const std::string &name) const;
};

/// What a solve of what a step holds starts from: a state, the parameters and constants, the
/// circulation before and that of a branch, if any.
struct AeroSnapshot {
    VectorXd state, numbers, circulation, branch;
    double min_wind; ///< [m/s] from which on a wing has all its wake, below half none
};

/// Where a flight is: all that going on with it depends on.
struct FlightState {
    double time;
    long steps;
    Tolerances tolerances;
    double step_size;
    History::Place history;
    AeroSolve aero_solve;
    Method solver;
    double fixed_step;
    VectorXd state, numbers, circulation, branch; ///< the numbers are the model's own
    std::optional<AeroSnapshot> awaited;
    std::optional<VectorXd> given_aero;
    std::optional<VectorXd> last_solved;
    long steps_since_solve;
    std::optional<VectorXd> holding; ///< of a simulation
};

/// The model of a system. Copies share what does not change, so that each thread can cheaply
/// have its own.
///
/// A model has numbers of its own, that may be changed where they are: the state its flight is
/// at, its parameters `p.*`, and the constants `c.*`, that every call goes by. Calls that are
/// given parameters, or a state, go by those instead and leave the model's own alone.
///
/// With `VortexSettings`, one for all wings or one for each wing of the system in turn, the
/// circulation of every wing that flies by panels follows the state, each wing in a wake of its
/// own: it is solved wherever the model is evaluated or linearized, and at the start of every
/// step, over which the induced velocity is held. The parameters `induced_vel`, `chord_weight`,
/// `induced_gap` and `leg_force` then have no effect. The forces a wing of `AeroMode::DIRECT`
/// holds are likewise those of the state wherever the model is evaluated or linearized, and of
/// the start of every step; so are the coefficients of a wing of `AeroMode::LINEARIZED` and
/// their derivatives, solved as if its stations did not turn.
///
/// Live polars are sampled with the circulation: about the angles of attack of the step before,
/// or anew wherever the model is evaluated. A linearization leaves them as they are.
class Model {
public:
    explicit Model(const KiteSystem &system, const std::vector<VortexSettings> &vortex = {});

    const KiteNetwork &network() const { return plan->network; }
    int n_states() const { return plan->stepping->n_states; }
    int n_parameters() const { return plan->stepping->n_parameters; }
    /// The state of the system as given.
    const std::vector<double> &initial_state() const { return plan->initial.state; }
    const VectorXd &present_state() const { return state; }
    /// The model's own parameters.
    VectorXd parameters() const;
    /// The numbers of the field `x.*`, `p.*` or `c.*` that are the model's own, at `place` of the
    /// network's.
    double *own_number(int place);
    /// Whether the number at `place` is read by the model and not worked out by it.
    bool has_effect(int place) const { return plan->has_effect[place]; }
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
    /// The field `name` at the model's own state and parameters. What `read` gives stays.
    MatrixXd read_present(const std::string &name);

    /// The derivatives at `x` and `p` of the numbers of the `fields`, the state's rate where
    /// none are named, field by field and column by column. The responses of the circulation and
    /// of held forces are included.
    Linearization linearize(const VectorXd &x, const VectorXd &p,
                            const std::vector<std::string> &fields = {});

    /// The state `x` with what `transforms` turn turned to their elevation, azimuth and heading,
    /// each about its base where it stands. Its velocities turn along or, with `update_vel`, are
    /// those of the transforms' rates. A fixed point that a transform names is moved where it
    /// is held, in the model's own numbers.
    VectorXd reposition(const VectorXd &x, const std::vector<Transform> &transforms,
                        bool update_vel);
    const KiteSystem &system() const { return plan->system; }

    /// Solve the wing's circulation in every state that is evaluated from that of the `branch`,
    /// scaled to its wind, or without one from the last.
    void solve_from(std::optional<Branch> branch);
    /// Go on solving it from the last.
    void solve_from_last() { branch_circulation.resize(0); }

    /// How the model is flown, as the system's settings have it until it is changed.
    RunSettings run_settings;
    /// Begin a flight at the state `x` and the time 0, with the tolerances of `run_settings` or
    /// others, and empty the log. A `warm` one takes the wing's circulation from where the model
    /// was last evaluated, others solve it from none.
    void start(const VectorXd &x) { start(x, {run_settings.abs_tol, run_settings.rel_tol}); }
    void start(const VectorXd &x, Tolerances tolerances, bool warm = false);
    /// Go on with the flight from the state `x`, as from a start.
    void go_on_from(const VectorXd &x);
    /// Fly on for `duration` [s] with the parameters `p` held, by default the model's own, and
    /// return the state.
    const VectorXd &step(const VectorXd &p, double duration);
    const VectorXd &step(double duration) { return step_with(nullptr, duration); }

    /// Fly by formulas up to order 2, under which whatever is damped comes to rest.
    void settle_all_modes() { flight.history.highest_order = 2; }

    /// The time [s] and the steps of the flight since its start.
    double time() const { return flown_time; }
    long steps_flown() const { return flown_steps; }
    /// The torque [N m] that holds each winch as a simulation last filtered it, kept for the
    /// flight to go on with; none in a flight that is not a simulation's.
    const std::optional<VectorXd> &holding() const { return held_torque; }
    void keep_holding(const VectorXd &torque) { held_torque = torque; }
    /// Keep from here on, in a log that starts empty, the time, the state and the `fields` after
    /// every step: each as it is at the new state with what the step held.
    void keep_log(const std::vector<std::string> &fields);
    const FlightLog &log() const { return kept; }
    /// What the model warned of since this was last asked, a line each.
    std::string take_warnings() { return std::exchange(warnings, {}); }
    /// Warn, unless the flight has warned of this `kind` of thing before.
    void warn_once(const std::string &kind, const std::string &warning);
    /// A panel of a wing on live polars, solved in the model's own state and with its own
    /// numbers, which stay as they are; with a `panel` of -1 the one whose polar the network
    /// trusts least.
    LivePanel live_panel(int panel) const;
    /// Where the flight is, and going on from there as the flight that was there would.
    FlightState flight_state() const;
    void resume(const FlightState &from);

    /// The rate of the state at `x` with the model's own parameters, for a solver of others.
    /// Where it is `solved`, what the model holds over a step, the circulation above all, is
    /// found anew at `x`; else it stays as `refresh` last found it, and nothing is allocated.
    void rate(const double *x, bool solved, double *rate);
    void refresh(const double *x);
    /// Whether the model holds anything over a step.
    bool holds_anything() const { return solves() || !plan->held_fields.empty(); }
    /// The Jacobian of `rate` to the state, its entries as `jacobian_pattern` places them. Where
    /// it is `solved`, it includes the response of what is found anew.
    void jacobian(const double *x, bool solved, double *values);
    const JacobianPattern &jacobian_pattern(bool solved);

    /// When the steps solve what they hold. Where they lag, a step goes by the solve from the
    /// state and the numbers that the step before it began with; one that has no step before it,
    /// the first after `start`, `refresh` or a change of this, by a solve of its own, which the
    /// step after it goes by as well. An error of a solve is thrown by the step that would go by
    /// it, and the step after that begins anew.
    AeroSolve aero_solve() const { return when_solved; }
    void set_aero_solve(AeroSolve when);
    /// How many numbers a solve of what a step holds finds.
    int n_solved() const { return solved_places.size() + flown_circulation.size(); }
    /// Take the state the flight is at and the model's own numbers as what `solve_aero` starts
    /// from, once no such solve is running.
    void snapshot_aero();
    /// Solve what a step holds there, into `solved`. It works in memory of its own, so another
    /// thread may call it while the model flies on.
    void solve_aero(double *solved);
    /// Let the next step go by `solved` in place of a solve of its own.
    void use_aero(const double *solved);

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
        Plan(const KiteSystem &given, const std::vector<VortexSettings> &vortex_settings);

        KiteSystem system;
        KiteNetwork network;
        std::shared_ptr<const SteppingPlan> stepping;
        Indices paneled; ///< the wings that fly by panels
        std::vector<std::shared_ptr<const VortexPlan>> vortex; ///< of each of these, if solved
        std::vector<std::optional<LiveSections>> live; ///< of the paneled wings
        std::vector<std::string> held_fields, holding_parameters;
        std::vector<std::string> section_fields;
        /// the offsets of the sections from the struts, where they are laid with the circulation
        std::vector<std::string> laid_parameters;
        std::vector<std::string> solved_parameters; ///< those and what the circulation gives
        Indices section_stages; ///< those the wing's flow depends on
        Indices held_stages;    ///< those that what it holds depends on
        Indices still_places;   ///< in the state, of the twist rates of wings that hold loads
        Initial initial;
        std::vector<char> has_effect; ///< of the numbers of the network
        int profile_law;              ///< its place among them
        Indices confining; ///< the parameters that confine a point where set, among theirs
        Indices free_points;
        Derivatives derivatives;
    };

    using Snapshot = AeroSnapshot;
    class Solver;

    Snapshot snapshot();
    void solve_at(const Snapshot &from, double *solved);
    void take(const double *solved);
    void take_lagged(bool due);
    void solve_for_step(const double *p);
    void gather(const VectorXd &circulation, double *solved) const;
    Solver &own_solver();
    /// Where everything is and how it moves in the state `x`.
    Pose pose_at(const VectorXd &x);
    void check_state(const VectorXd &x) const;
    void use(const double *p);
    VectorXd solved_at(const VectorXd &x) const;
    void set(const VectorXd &x, const double *p);
    const VectorXd &step_with(const double *p, double duration);
    void run(const Indices &stages, const double *x);
    /// Whether the model solves its wings' circulation.
    bool solves() const { return !vortex_wings.empty(); }
    /// The circulation of the wings that fly by panels, one after the other.
    VectorXd circulation() const;
    void set_circulation(const VectorXd &of_all);
    WingFlow wing_flow(int wing);
    void solve_circulation();
    void lay_sections();
    MatrixXd offset_slopes();
    void solve(int paneled, const WingFlow &flow);
    void solve_live(int paneled, const WingFlow &flow);
    bool flies_live() const {
        return std::ranges::any_of(live, [](const auto &wing) { return wing.has_value(); });
    }
    void look_at_live_polars();
    Eigen::RowVectorXd given_weights(int wing) const;
    MatrixXd wake_slopes() const;
    MatrixXd sensitivity();
    void hold(const double *x);
    void record();
    MatrixXd coefficient_slopes();
    Indices held_rows(int wing) const;
    SparseMatrix derivative(const std::vector<std::string> &from,
                            const std::vector<std::string> &to);
    /// The derivatives of all parameters that follow the others and the state to the fields
    /// `from`, the state's or all parameters'.
    SparseMatrix response(const std::vector<std::string> &from);
    /// The `response` at the state `x` that the network is evaluated at, of what is solved
    /// there: with the stations of linearized wings still.
    SparseMatrix response_at(const VectorXd &x, const std::vector<std::string> &from);

    std::shared_ptr<const Plan> plan;
    Integrator flight;
    std::vector<VortexWing> vortex_wings; ///< of the wings that fly by panels, where solved
    std::vector<std::optional<LiveSections>> live; ///< of the paneled wings
    /// How much of its wake a wing has in its mean inflow, and how that follows each panel's.
    struct Wake {
        double share = 0;
        Vector3d by_inflow = Vector3d::Zero();
    };
    std::vector<Wake> wakes; ///< of each wing
    VectorXd state, step_start, flown_circulation;
    double flown_time = 0;
    long flown_steps = 0;
    std::optional<VectorXd> held_torque;
    std::optional<VectorXd> last_solved; ///< the numbers of the last solve of what a step holds
    long steps_since_solve = 0;
    std::string warnings;
    std::vector<std::string> warned; ///< the kinds of things this flight has warned of
    FlightLog kept;
    Indices kept_stages; ///< those the log's fields depend on
    AeroSolve when_solved = AeroSolve::NOW;
    std::optional<Snapshot> awaited; ///< what the solve that the next step goes by starts from
    std::optional<VectorXd> given_aero; ///< what the next step goes by, where it was handed in
    Unshared<Solver> solver;
    Indices solved_places; ///< of the numbers that a solve of what a step holds finds
    std::array<std::optional<JacobianPattern>, 2> patterns; ///< of the rate held and solved
    Numbers read_at; ///< the model's own numbers where all its fields were last found with them
    VectorXd branch_circulation; ///< [m] per wind speed that solves start from, if any
};

} // namespace symawe
