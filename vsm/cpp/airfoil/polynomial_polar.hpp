/// The regression of Breukels for the polars of leading edge inflatable kites.
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <numbers>

namespace vsm {

/// Polynomials in the angle of attack [rad]: a row per power, the constant term first, for each of
/// cl, cd and cm.
using PolynomialPolar = Eigen::Matrix<double, Eigen::Dynamic, 3>;

/// Breukels' regression for an airfoil of tube diameter `t` and camber `kappa`, over chord.
inline PolynomialPolar breukels_polar(double t, double kappa) {
    double k = kappa;
    PolynomialPolar polar = PolynomialPolar::Zero(4, 3);
    polar.col(0) <<
        (7.201140 * t * t - 0.676007 * t + 0.806629) * k +
            (0.170454 * t * t - 0.390563 * t + 0.101966),
        -3.371000 * t * t + 0.858039 * t + 0.141600,
        (0.001243 * t * t - 0.009288 * t - 0.002124) * k +
            (0.012267 * t * t - 0.002398 * t - 0.000274),
        (-0.008011 * t * t - 0.000336 * t + 0.000992) * k +
            (0.013936 * t * t - 0.003838 * t - 0.000161);
    polar(0, 1) = (0.123685 * t + 0.143755) * k +
                               (0.495159 * t * t - 0.105362 * t + 0.033468);
    polar(2, 1) = (0.546094 * t + 0.022247) * k * k +
                               (-0.071462 * t - 0.006527) * k + (0.002733 * t + 0.000686);
    polar(0, 2) = (-1.787703 * t + 0.352443) * k + (-0.839323 * t + 0.137932);
    polar(2, 2) = (-0.284793 * t - 0.026199) * k + (-0.024060 * t + 0.000559);
    // the regression is in degrees
    for (int power = 1; power < 4; power++)
        polar.row(power) *= std::pow(180 / std::numbers::pi, power);
    return polar;
}

} // namespace vsm
