/// A wing whose circulation follows its shape, with exact derivatives, for a model to fly.
///
/// The wing is a row of panels between consecutive sections, each section a leading and a
/// trailing edge point. Every panel carries a horseshoe vortex: a bound filament on the
/// quarter chord, two legs to the trailing edge and two semi-infinite filaments along the
/// panel's inflow. All vectors are in one frame, the caller's.
#pragma once

#include <functional>
#include <memory>

#include "compiled_network.hpp"

namespace vsm {

using Eigen::Matrix3Xd;

/// How the circulation is solved, by default by relaxed fixed-point iteration.
struct VortexSettings {
    double relaxation = 0.03; ///< fixed under-relaxation factor of the circulation update [-]
    double rtol = 1e-5; ///< unrelaxed change over max(max |circulation|, 1e-3) to stop at [-]
    int max_iterations = 5000;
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
};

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
    /// of the induced velocity, the chord weights and the circulation's balance to the
    /// section edges, the inflow, the deflection and the circulation
    const Derivative derivative;
    /// with an artificial viscosity, of the angle of attack, the width and the chord to the same
    std::vector<std::unique_ptr<const Derivative>> of_weights;
};

/// A wing whose circulation is solved flow after flow, each from the last one's.
class VortexWing {
public:
    explicit VortexWing(std::shared_ptr<const VortexPlan> plan);

    /// Find the circulation in `flow`; throws where the iterations run out. Where the plan has no
    /// table, `sample` gives the lift about the angles of attack at the circulation as it was.
    void solve(const WingFlow &flow, const LiftSampler &sample = {});
    /// The derivative of the `induced_velocity`, below it the `chord_weights` and below them the
    /// `induced_gap` last solved to the section edges, the inflow and any deflection, each column
    /// by column.
    MatrixXd sensitivity();

    /// The velocity [m/s] the wake induces at each panel's control point, (3, panels).
    MatrixXd induced_velocity() const { return read("solved.induced_vel"); }
    /// The velocity [m/s] the wake induces at each panel's aerodynamic centre less that at its
    /// control point, (3, panels); none where the angle of attack is not corrected.
    MatrixXd induced_gap() const { return read("solved.induced_gap"); }
    /// The angle of attack [rad] of each panel in the wake.
    VectorXd angle_of_attack() const { return read("alpha").transpose(); }
    /// Share of each panel's first section in its chord line.
    MatrixXd chord_weights() const { return read("solved.chord_weight"); }

    const std::shared_ptr<const VortexPlan> plan;
    VectorXd circulation; ///< [m^2/s] per panel

private:
    MatrixXd read(const std::string &field) const;
    /// The lift of every panel at its deflection, (panels, angles).
    MatrixXd lift_at(const VectorXd &deflection) const;

    Numbers values, pool;
    /// The artificial viscosity where the circulation was last solved, empty where it is past
    /// no stall: its weight per panel and the derivatives of that to the panel's angle of attack
    /// and width and to the wing's area.
    VectorXd weight, weight_by_alpha, weight_by_width, weight_by_area;
};

} // namespace vsm
