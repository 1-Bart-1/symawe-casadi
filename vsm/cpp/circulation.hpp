/// The circulation of a wing's panels, at which each carries the lift of its section.
///
/// Every loop finds where `circulation = smooth(0.5 speed chord cl(alpha))`, the angle and the
/// speed following from the inflow and what all the panels induce. The smoothing is the
/// artificial viscosity of Li, Gaunaa, Pirrung and Lonbaek (TORQUE 2026), which acts where a
/// panel is past stall and is the identity otherwise.
#pragma once

#include <Eigen/Core>
#include <vector>

#include "polars.hpp"
#include "simd.hpp"
#include "vortex_step_method.h"

namespace vsm {

using CirculationSettings = vsm_circulation_settings;
using CirculationReport = vsm_circulation_report;

/// What a wing in a flow holds still while its circulation is found. The velocities are those
/// along the chord, `_x`, and the normal, `_z`, of the panel that sees them.
struct WingInFlow {
    int n;
    const double *ring_x, *ring_z; ///< of unit circulations, [block of panels][ring][lane]
    const double *far_x, *far_z;   ///< of the inflow
    const double *chord, *width;   ///< in whole lanes, as the inflow
    std::vector<Polar> polars;
};

/// The flow and circulation of the panels, in whole lanes.
struct PanelFlow {
    explicit PanelFlow(int n);
    Numbers chordwise, normal, alpha, speed;
    Numbers target; ///< the circulation that carries the lift
    std::vector<int> cells; ///< of the polars, where the next search starts
};

/// The flow `circulation` gives, in whole lanes, and the circulation asked for, unsmoothed.
void evaluate(const WingInFlow &wing, const double *circulation, PanelFlow &flow);

/// Solve `circulation`, starting from what it holds, in whole lanes; `flow` is left at the
/// circulation it was last evaluated at.
CirculationReport solve(const WingInFlow &wing, const CirculationSettings &settings,
                        double *circulation, PanelFlow &flow);

/// The artificial viscosity: `target` smoothed is `s` with `s - weight L s = target`, `L` the
/// second difference along the span with the circulation falling to zero at the tips.
class Smoothing {
public:
    Smoothing(const WingInFlow &wing, double factor);
    /// The weights at the angles `alpha`; false where no panel is past stall.
    bool weigh(const double *alpha);
    /// Smooth `target` in place with the weights last found.
    void apply(double *target) const;
    /// The second difference along the span of `values` at panel `i`.
    double difference(const double *values, int i) const;
    /// Its factors at the panels `i` - 1, `i` and `i` + 1.
    static void stencil(int n, int i, double factors[3]);

    const double factor, area;
    std::vector<double> weight, by_alpha; ///< and its derivative

private:
    const WingInFlow &wing;
    std::vector<double> stall, negative_stall; ///< angles where the lift first falls [rad]
};

/// The derivative to the circulation of what is left of its balance at `flow`, smoothed where
/// `smoothing` is given. A `rounded` one takes the slope of the lift over some reach, so that
/// the corners of the polars do not trap a solve.
Eigen::MatrixXd balance_jacobian(const WingInFlow &wing, const double *circulation,
                                 const PanelFlow &flow, const Smoothing *smoothing,
                                 bool rounded);

/// The largest relaxation the relaxed loop converges with in attached flow (Li et al., Eq. 11),
/// for control points on the bound vortex or, half of it, well behind.
double relaxation_limit(const WingInFlow &wing, bool at_aero_centre);

} // namespace vsm
