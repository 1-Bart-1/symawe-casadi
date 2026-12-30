#include "leadingfoil.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "surface_pressure.hpp"

namespace vsm {

namespace {

constexpr double DEGREE = std::numbers::pi / 180;
constexpr double FIRST_ALPHA = -10, LAST_ALPHA = 22; ///< [deg] of the training
constexpr int FRONT_NODES = 24; ///< of the canopy up to its highest point
constexpr int TOP_NODES = 12;   ///< of the tube from the canopy's upper face to the leading edge

void check(int status) {
    if (status != LEADINGFOIL_OK)
        throw std::invalid_argument(
            "LeadingFoil takes numbers that are finite, a tube wider than 0 and at most the chord, "
            "and a Reynolds number above 0");
}

/// The contour of a profile, and where its pressure is read.
struct Outline {
    Contour contour;
    VectorXd tube_angles; ///< [deg] round the tube from its leading edge, positive over the top
    int n_canopy;         ///< nodes on each face of the canopy
};

Outline outline_of(const leadingfoil_profile &profile) {
    int n_points = leadingfoil_canopy_points(FRONT_NODES);
    VectorXd x(n_points), y(n_points), tube_x(FRONT_NODES), tube_y(FRONT_NODES);
    check(leadingfoil_shape(&profile, FRONT_NODES, tube_x.data(), tube_y.data(), x.data(),
                            y.data()));
    double radius = profile.t / 2, seam = std::atan2(y[0], radius - x[0]) / DEGREE;
    int n_canopy = n_points - 1, n_under = INFLATABLE_NODES - TOP_NODES - 2 * n_canopy;
    VectorXd angles(TOP_NODES + n_under);
    angles << VectorXd::LinSpaced(TOP_NODES, seam, 0),
        VectorXd::LinSpaced(n_under + 1, 0, seam - 360).tail(n_under);
    Outline outline{{VectorXd(INFLATABLE_NODES), VectorXd(INFLATABLE_NODES)}, angles, n_canopy};
    outline.contour.x << x.tail(n_canopy).reverse(),
        radius * (1 - (DEGREE * angles.array()).cos()), x.tail(n_canopy);
    outline.contour.y << y.tail(n_canopy).reverse(), radius * (DEGREE * angles.array()).sin(),
        y.tail(n_canopy);
    return outline;
}

/// The rows of `values` at ascending `stations`, linear between them and level beyond, at `places`.
MatrixXd interpolated(const VectorXd &stations, const MatrixXd &values, const VectorXd &places) {
    MatrixXd found(places.size(), values.cols());
    for (int i = 0; i < places.size(); i++) {
        auto [low, share] =
            place_in(stations, std::clamp(places(i), stations(0), stations(stations.size() - 1)));
        found.row(i) = (1 - share) * values.row(low) + share * values.row(low + 1);
    }
    return found;
}

/// The pressure coefficient (nodes, angles) round a profile at the angles of attack `degrees`.
MatrixXd pressure_on(const Outline &outline, const leadingfoil_profile &profile,
                     const VectorXd &degrees, double reynolds) {
    int n = degrees.size();
    VectorXd trained = degrees.unaryExpr([](double angle) {
        return std::clamp(std::remainder(angle, 360), FIRST_ALPHA, LAST_ALPHA);
    });
    MatrixXd tube(+LEADINGFOIL_TUBE_STATIONS, n), upper(+LEADINGFOIL_CANOPY_STATIONS, n),
        lower = upper;
    leadingfoil_result result{};
    result.tube = tube.data(), result.upper = upper.data(), result.lower = lower.data();
    check(leadingfoil_evaluate(&profile, LEADINGFOIL_LARGE, reynolds, n, trained.data(), &result));
    VectorXd tube_angles(+LEADINGFOIL_TUBE_STATIONS), canopy_x(+LEADINGFOIL_CANOPY_STATIONS);
    leadingfoil_pressure_stations(tube_angles.data(), canopy_x.data());
    const VectorXd &x = outline.contour.x;
    MatrixXd pressure(INFLATABLE_NODES, n);
    pressure << interpolated(canopy_x, upper, x.head(outline.n_canopy)),
        interpolated(tube_angles, tube, outline.tube_angles),
        interpolated(canopy_x, lower, x.tail(outline.n_canopy));
    return pressure;
}

} // namespace

SectionSweep leadingfoil(const leadingfoil_profile &profile, const VectorXd &alpha,
                         double reynolds) {
    int n = alpha.size();
    VectorXd degrees = alpha / DEGREE;
    MatrixXd cl(n, 1), cd = cl, cm = cl, confidence = cl;
    leadingfoil_result result{};
    result.cl = cl.data(), result.cd = cd.data(), result.cm = cm.data();
    result.confidence = confidence.data();
    check(leadingfoil_evaluate(&profile, LEADINGFOIL_LARGE, reynolds, n, degrees.data(), &result));
    Outline outline = outline_of(profile);
    return {cl, cd, cm, confidence,
            SectionAero(alpha, VectorXd::Zero(1), outline.contour.x, outline.contour.y,
                        pressure_on(outline, profile, degrees, reynolds),
                        flat_plate_friction(outline.contour.x, reynolds).replicate(1, n))};
}

bool leadingfoil_knows(const leadingfoil_profile &profile, double reynolds) {
    VectorXd degrees = VectorXd::LinSpaced(33, FIRST_ALPHA, LAST_ALPHA), confidence(33);
    leadingfoil_result result{};
    result.confidence = confidence.data();
    check(leadingfoil_evaluate(&profile, LEADINGFOIL_LARGE, reynolds, 33, degrees.data(), &result));
    return confidence.maxCoeff() >= TRUSTED;
}

} // namespace vsm
