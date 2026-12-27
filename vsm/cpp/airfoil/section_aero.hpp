/// Tables of an airfoil over angle of attack and trailing edge deflection.
///
/// A table over both holds a column for every angle of attack at the first deflection, then for
/// every one at the second and so on.
#pragma once

#include "neuralfoil.hpp"
#include "shrink_wrap.hpp"

namespace vsm {

/// Where a value lies on a grid: from node `low` on by `share` of the way to the next.
struct GridPlace {
    int low;
    double share;
};

/// The place of `value` in ascending `grid`, extrapolated beyond its ends.
GridPlace place_in(const VectorXd &grid, double value);

/// Whether two grids hold the same angles, which `==` tells only of grids as long.
inline bool same_grid(const VectorXd &one, const VectorXd &other) {
    return one.size() == other.size() && one == other;
}

/// The contour of an airfoil with the pressure and friction coefficient at its nodes.
struct SurfaceState {
    Contour contour;
    VectorXd cp, cf;
};

/// The surface of an airfoil at every angle of attack and trailing edge deflection of a grid.
class SectionAero {
public:
    /// `alpha` and `delta` [rad] ascend; `x` and `y` are (nodes, deflections), `cp` and `cf`
    /// (nodes, angles x deflections). A single deflection holds at every other.
    SectionAero(VectorXd alpha, VectorXd delta, MatrixXd x, MatrixXd y, MatrixXd cp, MatrixXd cf);

    int n_nodes() const { return x.rows(); }
    /// The surface at `alpha` and `delta` [rad], linear between the grid's nodes and along its
    /// edges' slope beyond them.
    SurfaceState at(double alpha, double delta) const;
    /// `share` of this surface and the rest of `other`, on the same grid.
    SectionAero blended(const SectionAero &other, double share) const;

    const VectorXd alpha, delta;
    const MatrixXd x, y, cp, cf;
};

/// Replace each value of `table` that is not a number by the mean of its nearest neighbours,
/// weighted by the inverse of their distance; how many there were. Throws where all are.
int fill_nans(Eigen::Ref<MatrixXd> table);

/// How NeuralFoil is swept over an airfoil.
struct SweepSettings {
    double n_crit = 9;
    double xtr_upper = 1, xtr_lower = 1;
    Deflection deflection;
    ShrinkWrap wrap; ///< the method the contour was made with
};

/// Coefficients (angles, deflections) of an airfoil and its surface over the same grid.
struct SectionSweep {
    MatrixXd cl, cd, cm, confidence;
    SectionAero surface;
};

/// The polars of `contour` at every `alpha` and trailing edge deflection `delta` [rad].
SectionSweep sweep_section(const NeuralFoil &network, const Contour &contour,
                           const VectorXd &alpha, const VectorXd &delta, double reynolds,
                           const SweepSettings &settings = {});

} // namespace vsm
