/// Airfoils as class-shape transformations: Kulfan's weights fitted to a contour, deformed by a
/// deflection and turned back into coordinates.
///
/// Lengths are over chord. A contour runs in Selig order, from the trailing edge along the
/// upper surface to the leading edge and back along the lower one.
#pragma once

#include <Eigen/Core>

namespace vsm {

using Eigen::MatrixXd;
using Eigen::VectorXd;

/// Points of an airfoil's surface in Selig order.
struct Contour {
    VectorXd x, y;

    int size() const { return x.size(); }
    /// The first node furthest forward.
    int leading_edge() const;
};

/// Throws unless `contour` has as many x as y and at least `n_least` nodes, all finite.
void check_contour(const Contour &contour, int n_least);

/// Weights of an airfoil, the modification of the leading edge both surfaces share and the
/// thickness of the trailing edge.
struct KulfanParameters {
    VectorXd upper_weights, lower_weights;
    double leading_edge_weight = 0;
    double te_thickness = 0;
};

/// Where the chord line of an airfoil lay before it was normalised.
struct ChordFrame {
    double x, y; ///< leading edge
    double chord;
    double angle; ///< of the chord line to the x axis [rad]
};

/// The nodes a chord line runs between.
enum class Chord {
    FOREMOST_TO_REAREST, ///< as VortexStepMethod.jl takes it
    /// from the node furthest from the middle of the contour's ends to that middle, as
    /// AeroSandbox does
    TO_MIDDLE_OF_ENDS
};

/// `contour` moved, turned and scaled to a chord from (0, 0) to (1, 0) and, where `frame` is
/// given, the chord line it had.
Contour normalized(const Contour &contour, Chord chord = Chord::FOREMOST_TO_REAREST,
                   ChordFrame *frame = nullptr);

/// The class function times each Bernstein polynomial at the chord fractions `x`,
/// (x, n_weights): what a change of the weights is multiplied by for the change in height.
MatrixXd shape_matrix(const VectorXd &x, int n_weights);

/// Weights fitted to a contour.
struct KulfanFit {
    KulfanParameters parameters;
    int n_dropped; ///< directions the contour's stations leave open, dropped from the fit
};

/// The weights that pass closest to every node of `contour`, in least squares, once it is
/// normalised. Singular values below 1e-4 of the largest are dropped.
KulfanFit fit_kulfan(const Contour &contour, int n_weights = 8,
                     Chord chord = Chord::FOREMOST_TO_REAREST);

/// The contour of an airfoil at `n_points` cosine-spaced stations per surface.
Contour contour_of(const KulfanParameters &parameters, int n_points = 100);

/// The straight line through the ends of a deflection.
struct ChordLine {
    double offset, slope;
};

/// The line through the first and last of `deflection`, sampled at the chord fractions `x`.
ChordLine chord_line(const VectorXd &x, const VectorXd &deflection);

/// `deflection` less its `chord_line`: the part a class-shape transformation can carry.
VectorXd chord_residual(const VectorXd &x, const VectorXd &deflection);

/// The stations a deflection is sampled at and the fixed matrix that turns it into weights.
class KulfanBasis {
public:
    /// `ridge` is the Tikhonov weight over the square of the largest singular value.
    explicit KulfanBasis(int n_stations = 60, int n_weights = 8, double ridge = 1e-3);

    /// `base` with its surfaces moved by the deflections `upper` and `lower` at `x`.
    KulfanParameters deform(const KulfanParameters &base, const VectorXd &upper,
                            const VectorXd &lower) const;

    const VectorXd x; ///< cosine-spaced chord fractions
    const MatrixXd projection; ///< (n_weights, x)
};

/// The deflection known at the chord `fractions`, in any order, interpolated linearly to the
/// chord fractions `x` and flat beyond the outermost.
VectorXd resampled_deflection(const VectorXd &fractions, const VectorXd &deflections,
                              const VectorXd &x);

} // namespace vsm
