/// A wing whose circulation follows its shape, with exact derivatives, for a model to fly.
///
/// The wing is a row of panels between consecutive sections, each section a leading and a
/// trailing edge point. Every panel carries a horseshoe vortex: a bound filament on the
/// quarter chord, two legs to the trailing edge and two semi-infinite filaments along the
/// panel's inflow. All vectors are in one frame, the caller's.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>

#include "compiled_network.hpp"
#include "vortex_step_method.h"

namespace vsm {

using Eigen::Matrix3Xd;

/// What the loops of the circulation go by where nothing else is said: they follow one another
/// as in VortexStepMethod.jl.
inline vsm_circulation_settings default_loop() {
    vsm_circulation_settings loop;
    vsm_default_circulation_settings(VSM_AS_JULIA, &loop);
    return loop;
}

/// How the circulation is solved, by default by relaxed fixed-point iteration: the loops follow
/// one another as `default_loop` says, and a root counts only where every panel induces less
/// than the inflow it meets.
struct VortexSettings {
    /// Under-relaxation factor of the relaxed loop's update [-], or 0 for 0.8 of the largest
    /// that is stable in attached flow.
    double relaxation = 0.03;
    double rtol = 1e-5; ///< unrelaxed change over the largest circulation to stop at [-]
    int max_iterations = 5000; ///< of the relaxed and the accelerated loop
    double core_fraction = 0.05; ///< bound filament core radius over its length [-]
    int loop = 0; ///< VSM_RELAXED, VSM_ANDERSON, the same accelerated, or VSM_NEWTON
    /// Factor of the artificial viscosity along the span where a panel is past stall, 0 for
    /// none [-]; not for a lift over deflections.
    double viscosity = 0;
    bool elliptic_start = false; ///< whether a solve from no circulation starts from an ellipse
    /// Whether the panels see the flow at their aerodynamic centres, of the trailed vortices
    /// alone: the lifting line theory, in place of the flow at their control points.
    bool lifting_line = false;
    /// Whether the wake's velocity at the aerodynamic centres is found as well, with what the
    /// bound vortex being curved, swept or cut by oblique ribs induces there, for forces that
    /// turn by the angle of attack there; not on a lifting line, which is solved there.
    bool correct_aoa = false;
    double smallest_circulation = 1e-3; ///< [m^2/s] the least the change is compared with
    int patience = default_loop().patience; ///< iterations without improvement to stop at, or 0
    double improvement = default_loop().improvement; ///< share the change must fall by in them
    int anderson_depth = default_loop().anderson_depth; ///< updates the accelerated loop mixes
    double anderson_mixing = default_loop().anderson_mixing; ///< share of the mixed update taken
    bool anderson_falls_back = false; ///< whether the relaxed loop follows where it fails
    int newton_iterations = 200;
    double pseudo_time_step = default_loop().pseudo_time_step; ///< of Newton's where it stalls
    bool newton_falls_back = true; ///< whether the relaxed loop follows where it fails
    /// Change of the circulation [m^2/s] that Newton's method may stop at as well, on top of
    /// `rtol` of the largest.
    double atol = 1e-5;
    /// Whether a solve starts from the circulation of the last one, where it is handed none.
    bool from_last = true;
    /// Whether the force on the vortices' legs from the bound vortex to the trailing edge is
    /// found as well (Gaunaa, Li and Pirrung 2026).
    bool leg_force = false;
    /// Dynamic viscosity of the air [Pa s] with which the flow along the span adds to a
    /// section's friction (Gaunaa et al. 2024), 0 for none: of the forces, not of the solve.
    double span_friction = 0;
};

/// An entry of a `solver_settings` block that a wing flown by a model does not take.
struct RefusedSetting : std::invalid_argument {
    RefusedSetting(const std::string &key, const std::string &problem)
        : std::invalid_argument(key + " " + problem), key(key), problem(problem) {}
    std::string key, problem;
};

/// What the block `solver_settings` of the package's settings files says of a wing's solve: its
/// entries by key, each value as it is written and `null` for none. Every key of the package's
/// solver settings acts or is refused; `density` and `n_panels`, which say nothing of a solve,
/// are numbers left to the caller, and so is `mu` but for the friction of the flow along the
/// span.
VortexSettings solver_settings(const std::map<std::string, std::string> &block);

/// Lift coefficient of every panel, (panels, angles), on angles of attack [rad]; level beyond
/// them. With `deflections` [rad] of the trailing edge the table holds all angles for each of
/// these in turn, and goes on linearly beyond them. Without angles every solve samples its own.
struct LiftTable {
    std::vector<double> alpha_grid;
    MatrixXd cl;
    std::vector<double> deflections = {};

    bool is_sampled() const { return alpha_grid.empty(); }
};

/// Lift coefficients of every panel at angles of attack of its own [rad], ascending, (samples,
/// panels); level beyond them.
struct SampledLift {
    MatrixXd alpha, cl;
};
/// The lift about the angle of attack [rad] of every panel.
using LiftSampler = std::function<SampledLift(const VectorXd &)>;

/// Section edges (3, panels + 1) [m], the inflow of each panel (3, panels) [m/s] and, where the
/// lift is over one, its deflection [rad].
struct WingFlow {
    Matrix3Xd le, te, inflow;
    VectorXd deflection = {};
};

/// The wing's equations laid out for the driver; one plan serves any number of solvers.
class VortexPlan {
public:
    VortexPlan(LiftTable lift, VortexSettings settings);

    int n_panels() const { return lift.cl.rows(); }

    const LiftTable lift;
    const VortexSettings settings;
    const Network network;
    const CompiledNetwork compiled;
    const Indices geometry; ///< the stages the circulation does not enter
    const Indices response; ///< the stages it does
    /// of the induced velocity, the chord weights, the legs' force and the circulation's balance
    /// to the section edges, the inflow, the deflection and the circulation
    const Derivative derivative;
    /// with an artificial viscosity, of the angle of attack, the width and the chord to the same
    std::vector<std::unique_ptr<const Derivative>> of_weights;
};

/// A wing whose circulation is solved flow after flow, each from the last one's.
class VortexWing {
public:
    explicit VortexWing(std::shared_ptr<const VortexPlan> plan);

    /// Find the circulation in `flow` from the `circulation` as it is; throws where the
    /// iterations run out. Where the plan has no
    /// table, `sample` gives the lift about the angles of attack at the circulation as it was.
    void solve(const WingFlow &flow, const LiftSampler &sample = {});
    /// The derivative of the `induced_velocity`, below it the `chord_weights`, below them the
    /// `induced_gap` and below that the `leg_force` last solved to the section edges, the inflow
    /// and any deflection, each column by column.
    MatrixXd sensitivity();

    /// The velocity [m/s] the wake induces at each panel's control point, (3, panels).
    MatrixXd induced_velocity() const { return read("solved.induced_vel"); }
    /// The velocity [m/s] the wake induces at each panel's aerodynamic centre less that at its
    /// control point, (3, panels); none where the angle of attack is not corrected.
    MatrixXd induced_gap() const { return read("solved.induced_gap"); }
    /// The force over the air's density [m^4/s^2] on each section's leg from the bound vortex to
    /// the trailing edge, which acts where the control points lie along it, (3, panels + 1); none
    /// where it is not asked for.
    MatrixXd leg_force() const { return read("solved.leg_force"); }
    /// The angle of attack [rad] of each panel in the wake.
    VectorXd angle_of_attack() const { return read("alpha").transpose(); }
    /// Share of each panel's first section in its chord line.
    MatrixXd chord_weights() const { return read("solved.chord_weight"); }

    const std::shared_ptr<const VortexPlan> plan;
    VectorXd circulation; ///< [m^2/s] per panel

private:
    MatrixXd read(const std::string &field) const;
    /// The lift of every panel at its deflection, (panels, angles), or its `rate` over the
    /// deflection there [1/rad].
    MatrixXd lift_at(const VectorXd &deflection, bool rate = false) const;

    Numbers values, pool;
    Numbers tried; ///< the values with a circulation that is looked at
    Eigen::Matrix3Xd induced; ///< what the rings induce at the panels with that circulation
    /// The artificial viscosity where the circulation was last solved, empty where it is past
    /// no stall: its weight per panel and the derivatives of that to the panel's angle of attack,
    /// width and deflection and to the wing's area.
    VectorXd weight, weight_by_alpha, weight_by_width, weight_by_deflection, weight_by_area;
};

} // namespace vsm
