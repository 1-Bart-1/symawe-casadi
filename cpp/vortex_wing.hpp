/// The Vortex-Step-Method: circulation, induced velocity and forces of a wing.
///
/// The wing is a row of panels between consecutive sections, each section a leading and a
/// trailing edge point. Every panel carries a horseshoe vortex: a bound filament on the
/// quarter chord, two legs to the trailing edge and two semi-infinite filaments along the
/// panel's inflow. The circulation balances `0.5 |v x y| chord cl(alpha)` at the
/// three-quarter-chord control points, found by relaxed fixed-point iteration as
/// VortexStepMethod.jl does. All vectors are in one frame, the caller's.
#pragma once

#include <memory>

#include "compiled_network.hpp"

namespace symawe {

using Eigen::Matrix3Xd;

/// How the circulation is solved.
struct VortexSettings {
    double relaxation = 0.03; ///< fixed under-relaxation factor of the circulation update [-]
    double rtol = 1e-5; ///< unrelaxed change over max(max |circulation|, 1e-3) to stop at [-]
    int max_iterations = 5000;
    double core_fraction = 0.05; ///< bound filament core radius over its length [-]
};

/// Polar tables of every panel, (panels, angles), on angles of attack [rad]; flat beyond them.
struct Polars {
    std::vector<double> alpha_grid;
    MatrixXd cl, cd, cm;
};

/// Section edges (3, panels + 1) [m] and the inflow of each panel (3, panels) [m/s].
struct WingFlow {
    Matrix3Xd le, te, inflow;
};

/// The wing's equations laid out for the driver; one plan serves any number of solvers.
class VortexPlan {
public:
    VortexPlan(Polars polars, VortexSettings settings);

    int n_panels() const { return polars.cl.rows(); }
    /// Panels of whole lanes.
    int n_wide() const { return blocks_of(n_panels()) * LANES; }

    const Polars polars;
    const VortexSettings settings;
    const Network network;
    const CompiledNetwork compiled;
    const Indices geometry; ///< the stages the circulation does not enter
    const Indices response; ///< the stages it does
    const LineTable lift;
    /// of the induced velocity, the chord weights and the circulation's balance to the
    /// section edges, the inflow and the circulation
    const Derivative derivative;
};

/// A wing whose circulation is solved flow after flow, each from the last one's.
class VortexWing {
public:
    explicit VortexWing(std::shared_ptr<const VortexPlan> plan);

    /// Find the circulation in `flow`; throws where the iterations run out.
    void solve(const WingFlow &flow);
    /// The derivative of the `induced_velocity` and, below it, the `chord_weights` last solved
    /// to the section edges and the inflow, each column by column.
    MatrixXd sensitivity();

    /// The velocity [m/s] the wake induces at each panel's control point, (3, panels).
    MatrixXd induced_velocity() const { return read("solved.induced_vel"); }
    /// Share of each panel's first section in its chord line.
    MatrixXd chord_weights() const { return read("solved.chord_weight"); }

    const std::shared_ptr<const VortexPlan> plan;
    VectorXd circulation; ///< [m^2/s] per panel
    long n_iterations = 0;

private:
    MatrixXd read(const std::string &field) const;

    Numbers values, pool;
};

/// Coefficients of a whole wing on a reference area and the largest panel chord.
struct WingCoefficients {
    double lift, drag, side;
    Vector3d moment;
};

/// Coefficients of `wing`, as last solved, in the uniform inflow `flow.inflow` of density
/// `rho`, on the reference `area` [m^2] and about `reference_point`; lift is square to the
/// inflow and to `spanwise`.
WingCoefficients coefficients(const VortexWing &wing, const WingFlow &flow, double rho,
                              const Vector3d &reference_point, double area,
                              const Vector3d &spanwise);

} // namespace symawe
