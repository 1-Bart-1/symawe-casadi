/// Polars given as polynomials: the regression of Breukels for leading edge inflatable kites and
/// thin airfoil theory.
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <numbers>

namespace vsm {

/// Coefficients of an airfoil at one angle of attack.
template <typename Scalar>
struct SectionCoefficients {
    Scalar cl, cd, cm;
};

/// Polynomials in the angle of attack [rad] up to the stall angle. Beyond it the lift
/// coefficient is `2 cos(alpha) sin(alpha)^2` and the drag coefficient `2 sin(alpha)^3`.
struct PolynomialPolar {
    /// A row per power of the angle, the constant term first, for each of cl, cd and cm.
    using Coefficients = Eigen::Matrix<double, Eigen::Dynamic, 3>;

    Coefficients coefficients;
    double stall_angle = std::numbers::pi / 9; ///< [rad] either side of zero

    /// `alpha` [rad] may be a number that carries derivatives.
    template <typename Scalar>
    SectionCoefficients<Scalar> at(const Scalar &alpha) const {
        using std::cos, std::sin;
        Scalar value[3];
        for (int i = 0; i < 3; i++) {
            value[i] = alpha * 0.0;
            for (int power = coefficients.rows() - 1; power >= 0; power--)
                value[i] = value[i] * alpha + coefficients(power, i);
        }
        if (alpha > stall_angle || alpha < -stall_angle) {
            const Scalar sine = sin(alpha);
            value[0] = 2.0 * cos(alpha) * sine * sine;
            value[1] = 2.0 * sine * sine * sine;
        }
        return {value[0], value[1], value[2]};
    }
};

/// Breukels' regression for an airfoil of tube diameter `t` and camber `kappa`, over chord.
inline PolynomialPolar breukels_polar(double t, double kappa) {
    double k = kappa;
    PolynomialPolar polar{PolynomialPolar::Coefficients::Zero(4, 3)};
    polar.coefficients.col(0) <<
        (7.201140 * t * t - 0.676007 * t + 0.806629) * k +
            (0.170454 * t * t - 0.390563 * t + 0.101966),
        -3.371000 * t * t + 0.858039 * t + 0.141600,
        (0.001243 * t * t - 0.009288 * t - 0.002124) * k +
            (0.012267 * t * t - 0.002398 * t - 0.000274),
        (-0.008011 * t * t - 0.000336 * t + 0.000992) * k +
            (0.013936 * t * t - 0.003838 * t - 0.000161);
    polar.coefficients(0, 1) = (0.123685 * t + 0.143755) * k +
                               (0.495159 * t * t - 0.105362 * t + 0.033468);
    polar.coefficients(2, 1) = (0.546094 * t + 0.022247) * k * k +
                               (-0.071462 * t - 0.006527) * k + (0.002733 * t + 0.000686);
    polar.coefficients(0, 2) = (-1.787703 * t + 0.352443) * k + (-0.839323 * t + 0.137932);
    polar.coefficients(2, 2) = (-0.284793 * t - 0.026199) * k + (-0.024060 * t + 0.000559);
    // the regression is in degrees
    for (int power = 1; power < 4; power++)
        polar.coefficients.row(power) *= std::pow(180 / std::numbers::pi, power);
    return polar;
}

/// A lift coefficient of `2 pi alpha` and neither drag nor moment, at any angle.
inline PolynomialPolar inviscid_polar() {
    PolynomialPolar polar{PolynomialPolar::Coefficients::Zero(2, 3),
                          std::numeric_limits<double>::infinity()};
    polar.coefficients(1, 0) = 2 * std::numbers::pi;
    return polar;
}

} // namespace vsm
