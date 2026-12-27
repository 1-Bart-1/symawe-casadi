/// The circulation of a wing's panels, at which each carries the lift of its section.
///
/// Every loop finds where `circulation = smooth(0.5 speed chord cl(alpha))`, the angle and the
/// speed following from the inflow and what all the panels induce. The smoothing is the
/// artificial viscosity of Li, Gaunaa, Pirrung and Lonbaek (TORQUE 2026), which acts where a
/// panel is past stall and is the identity otherwise.
#pragma once

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <functional>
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
    double viscosity = 0; ///< factor of the artificial viscosity past stall
};

/// The flow and circulation of the panels, in whole lanes.
struct PanelFlow {
    explicit PanelFlow(int n);
    Numbers chordwise, normal, alpha, speed;
    Numbers target; ///< the circulation that carries the lift
    /// The line the lift of each lane follows, held while its angle stays in a cell of its table:
    /// at or above `from` and below `to`.
    Numbers lift_at, lift_slope, from, to;
    std::vector<const double *> tables;
    std::vector<int> cells;
};

/// The flow `circulation` gives, in whole lanes, and the circulation asked for, unsmoothed.
void evaluate(const WingInFlow &wing, const double *circulation, PanelFlow &flow);

/// Solve `circulation`, starting from what it holds, in whole lanes; `flow` is left at the
/// circulation it was last evaluated at.
CirculationReport solve(const WingInFlow &wing, const CirculationSettings &settings,
                        double *circulation, PanelFlow &flow);

/// How the loops of a solve follow one another, as in VortexStepMethod.jl 6.3.1: the first
/// `loop`, where it is the accelerated one or Newton's method, runs with a relaxation of its
/// own and hands over to the relaxed loop where it fails and `falls_back`; a relaxed loop that
/// fails runs once more with half its `relaxation` or, where that is less, the stable one.
struct LoopSequence {
    static constexpr double ACCELERATED_RELAXATION = 0.03; ///< of the loops that are not relaxed
    static constexpr double LEAST_RETRIED = 1e-3; ///< relaxation a failed loop is run again above

    int loop;
    int max_iterations, newton_iterations;
    double relaxation;   ///< of the relaxed loop, or 0 for 0.8 of `relaxation_limit`
    bool falls_back;
    double atol;         ///< [m^2/s] change that Newton's method may also stop at
    bool at_aero_centre; ///< where the control points are, for `relaxation_limit`
};

/// How the last loop of a sequence went: it converged only where its root is physical.
struct SequenceReport : CirculationReport {
    int loop;
    double relaxation;
    bool physical;
};

/// Whether every panel induces less than the inflow it meets, both (3, n) [m/s]: what a
/// circulation that a wing can carry does.
bool below_onset(int n, const double *induced, const double *inflow);

/// Solve `circulation` by the loops of `sequence`, each from what it holds, with `settings` for
/// what the sequence does not say; `is_physical` says so of a circulation in whole lanes.
SequenceReport solve_in_turn(const WingInFlow &wing, CirculationSettings settings,
                             const LoopSequence &sequence, double *circulation, PanelFlow &flow,
                             const std::function<bool(const double *)> &is_physical);

/// The artificial viscosity: `target` smoothed is `s` with `s - weight L s = target`, `L` the
/// second difference along the span with the circulation falling to zero at the tips.
class Smoothing {
public:
    explicit Smoothing(const WingInFlow &wing);
    /// The weights at the angles `alpha`; false where no panel is past stall.
    bool weigh(const double *alpha);
    /// Smooth `target` in place with the weights last found.
    void apply(double *target) const;
    /// The second difference along the span of `values` at panel `i`.
    double difference(const double *values, int i) const;
    /// Its factors at the panels `i` - 1, `i` and `i` + 1.
    static void stencil(int n, int i, double factors[3]);
    /// The derivatives of the weights to the angles `alpha`.
    std::vector<double> weight_slopes(const double *alpha) const;
    /// The derivatives of the weights at the angles `alpha` to the panel's width and to the
    /// wing's area, one after the other.
    std::vector<double> weight_slopes_to_size(const double *alpha) const;
    /// Those to the lift `REACH` above the angles and to that below them, one after the other.
    std::vector<double> weight_slopes_to_lift(const double *alpha) const;

    static constexpr double REACH = 0.5 * M_PI / 180; ///< [rad] the lift's slope is taken over
    std::vector<double> weight;

private:
    /// What the kernel of the weight reads for the block of panels from `first` on.
    void gather(const double *alpha, int first, double *inputs) const;
    /// The derivatives of the weights at the angles `alpha` to two `inputs` of the kernel, one
    /// after the other.
    std::vector<double> weight_slopes_to(const double *alpha, std::array<int, 2> inputs) const;

    const WingInFlow &wing;
    double area;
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

/// A strip of the bound vorticity of a thin airfoil: where along the chord it lies, as a share
/// of it, and its share of the whole.
struct ChordStrip {
    double chordwise, share;
};
/// The `count` strips that a curved bound vortex is spread over, 24 in a solve.
inline std::vector<ChordStrip> chord_strips(int count = 24) {
    std::vector<ChordStrip> strips;
    double whole = 0;
    for (int strip = 0; strip < count; strip++) {
        double phi = (strip + 0.5) * M_PI / 2 / count;
        strips.push_back({std::pow(std::sin(phi), 2), std::pow(std::cos(phi), 2)});
        whole += strips.back().share;
    }
    for (ChordStrip &strip : strips) strip.share /= whole;
    return strips;
}

} // namespace vsm
