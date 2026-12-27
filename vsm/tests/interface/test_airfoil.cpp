/// Holds the airfoils to the packages they were first written in, through the C interface.
///
///     test_airfoil <vsm/data/neuralfoil> <vsm/reference> [report]
///
/// With `report` it prints how far each answer lies from its reference.
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include "airfoil/npz.hpp"
#include "vsm_airfoil.h"

using namespace vsm;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace {

int n_failed = 0;
bool reports = false;

void check(bool holds, const std::string &what) {
    if (holds) return;
    std::cerr << "FAILED: " << what << "\n";
    n_failed++;
}

void check_close(const MatrixXd &found, const MatrixXd &expected, double tolerance,
                 const std::string &what) {
    bool same_shape = found.rows() == expected.rows() && found.cols() == expected.cols();
    double off = same_shape ? (found - expected).cwiseAbs().maxCoeff() : INFINITY;
    if (reports) std::cout << what << ": " << off << "\n";
    check(off <= tolerance, what + " is off by " + std::to_string(off));
}

void succeed(int status) {
    if (status != 0) throw std::runtime_error(std::string(vsm_last_error()));
}

void check_refused(int status, const std::string &message, const std::string &what) {
    check(status == -1, what + " is not refused");
    check(std::string(vsm_last_error()).find(message) != std::string::npos,
          what + " is refused for another reason: " + std::string(vsm_last_error()));
}

using Arrays = std::map<std::string, MatrixXd>;

/// A contour as (nodes, 2).
struct Nodes {
    explicit Nodes(int n) : xy(n, 2) {}
    explicit Nodes(MatrixXd xy) : xy(std::move(xy)) {}
    int size() const { return xy.rows(); }
    double *x() { return xy.data(); }
    double *y() { return xy.data() + xy.rows(); }
    MatrixXd xy;
};

vsm_shrink_wrap_settings wrap_of(int n_points) {
    vsm_shrink_wrap_settings settings;
    vsm_default_shrink_wrap_settings(&settings);
    settings.n_points = n_points;
    return settings;
}

void test_network(const std::string &directory, const Arrays &python) {
    const MatrixXd &airfoils = python.at("airfoils"), &flow = python.at("flow");
    int n = flow.cols();
    VectorXd alpha = flow.row(0) * std::numbers::pi / 180, reynolds = flow.row(1);
    VectorXd n_crit = flow.row(2), xtr_upper = flow.row(3), xtr_lower = flow.row(4);
    for (const char *size : {"xxsmall", "xsmall", "small", "medium", "large", "xlarge",
                             "xxlarge", "xxxlarge"}) {
        vsm_neuralfoil *network;
        int n_stations;
        succeed(vsm_load_neuralfoil(directory.c_str(), size, &network));
        succeed(vsm_neuralfoil_station_count(network, &n_stations));
        VectorXd stations(n_stations);
        succeed(vsm_neuralfoil_stations(network, stations.data()));
        check(std::abs(stations(0) - 0.5 / n_stations) < 1e-15,
              "the boundary layer is given in the middle of equal panels");

        MatrixXd scalars(n, 6), layers(n_stations * n, 6);
        vsm_airfoil_flow cases{alpha.data(), reynolds.data(), n_crit.data(), xtr_upper.data(),
                               xtr_lower.data()};
        vsm_airfoil_response out{&scalars(0, 1), &scalars(0, 2), &scalars(0, 3), &scalars(0, 0),
                                 &scalars(0, 4), &scalars(0, 5), &layers(0, 0),  &layers(0, 3),
                                 &layers(0, 1),  &layers(0, 4),  &layers(0, 2),  &layers(0, 5)};
        succeed(vsm_evaluate_neuralfoil(network, n, airfoils.data(), &cases, &out));
        vsm_free_neuralfoil(network);

        const MatrixXd &expected = python.at(size);
        std::string name = std::string("NeuralFoil ") + size;
        check_close(scalars, expected.topRows(6).transpose(), 5e-5, name + " coefficients");
        MatrixXd expected_layers(n_stations * n, 6);
        for (int i = 0; i < 6; i++)
            expected_layers.col(i) = expected.middleRows(6 + i * n_stations, n_stations).reshaped();
        for (int side : {0, 3}) {
            // the momentum thickness grows without bound where the edge velocity goes to zero
            for (MatrixXd *given : {&layers, &expected_layers}) {
                given->col(side).array() *= 100 * given->col(side + 2).array().abs();
                given->col(side + 1) = given->col(side + 1).array().log();
            }
            check_close(layers.middleCols(side, 3), expected_layers.middleCols(side, 3), 5e-5,
                        name + " boundary layer" + (side ? " below" : " above"));
        }
    }
}

void test_fits(const Arrays &python) {
    for (std::string name : {"naca", "blunt", "crossed"}) {
        Nodes contour(python.at(name + "_contour"));
        VectorXd airfoil(VSM_AIRFOIL_SIZE);
        int n_dropped;
        succeed(vsm_fit_airfoil(contour.size(), contour.x(), contour.y(), VSM_AIRFOIL_WEIGHTS,
                                VSM_TO_MIDDLE_OF_ENDS, airfoil.data(), &n_dropped));
        check_close(airfoil, python.at(name + "_fit"), 1e-9, "aerosandbox's fit of " + name);
        check(n_dropped == 0, "a full contour leaves no direction of the fit open");
    }

    VectorXd airfoil(VSM_AIRFOIL_SIZE), again(VSM_AIRFOIL_SIZE);
    airfoil << 0.2, 0.22, 0.25, 0.2, 0.18, 0.2, 0.21, 0.2, -0.1, -0.08, -0.05, 0, 0.02, 0.03, 0.02,
        0.05, 0.1, 0;
    Nodes contour(199);
    succeed(vsm_airfoil_contour(VSM_AIRFOIL_WEIGHTS, airfoil.data(), 100, contour.x(),
                                contour.y()));
    succeed(vsm_fit_airfoil(199, contour.x(), contour.y(), VSM_AIRFOIL_WEIGHTS,
                            VSM_FOREMOST_TO_REAREST, again.data(), nullptr));
    check_close(again, airfoil, 1e-5, "the fit of an airfoil's own contour");

    // all stations of the upper surface but its ends lie in a hundredth of the chord
    VectorXd x = contour.xy.col(0), y = contour.xy.col(1);
    x.segment(1, 98) = VectorXd::LinSpaced(98, 0.31, 0.3);
    y.segment(1, 98) = 0.1 + 0.005 * (40 * std::numbers::pi * x.segment(1, 98)).array().sin();
    int n_dropped;
    succeed(vsm_fit_airfoil(199, x.data(), y.data(), VSM_AIRFOIL_WEIGHTS,
                            VSM_FOREMOST_TO_REAREST, again.data(), &n_dropped));
    succeed(vsm_airfoil_contour(VSM_AIRFOIL_WEIGHTS, again.data(), 100, contour.x(),
                                contour.y()));
    check(n_dropped > 0 && contour.xy.col(1).cwiseAbs().maxCoeff() < 2 * y.cwiseAbs().maxCoeff(),
          "stations crowded into a narrow band leave the airfoil bounded");
}

void test_normalisation() {
    Nodes diamond(MatrixXd{{1, 0}, {0.5, 0.1}, {0, 0}, {0.5, -0.1}, {1, 0}});
    double frame[4], angle = 0.3;
    Eigen::Matrix2d turn{{std::cos(angle), std::sin(angle)}, {-std::sin(angle), std::cos(angle)}};
    Nodes moved((2.5 * diamond.xy * turn).rowwise() + Eigen::RowVector2d(4, -1));
    for (int chord : {VSM_FOREMOST_TO_REAREST, VSM_TO_MIDDLE_OF_ENDS}) {
        Nodes unit(5);
        succeed(vsm_normalize_contour(5, moved.x(), moved.y(), chord, unit.x(), unit.y(), frame));
        check_close(unit.xy, diamond.xy, 1e-15, "a contour turned, scaled, moved and normalised");
        check_close(Eigen::Vector4d(frame), Eigen::Vector4d(4, -1, 2.5, angle), 1e-14,
                    "the chord line it had");
    }
}

/// Distance of a point to the nearest edge of a closed polyline (nodes, 2).
double distance_to(const MatrixXd &outline, const Eigen::RowVector2d &point) {
    double nearest = INFINITY;
    for (int k = 0; k < outline.rows(); k++) {
        Eigen::RowVector2d start = outline.row(k), edge = outline.row((k + 1) % outline.rows());
        edge -= start;
        double length = std::max(edge.squaredNorm(), 1e-300);
        double share = std::clamp(edge.dot(point - start) / length, 0.0, 1.0);
        nearest = std::min(nearest, (point - start - share * edge).norm());
    }
    return nearest;
}

void test_contours(const Arrays &julia) {
    vsm_shrink_wrap_settings wrap = wrap_of(60);
    vsm_deflection_settings hinge{0.75, 0.8, 1};
    for (std::string name : {"loop", "inflatable"}) {
        Nodes cloud(julia.at(name + "_cloud")), wrapped(119), turned(119);
        succeed(vsm_shrink_wrap(cloud.size(), cloud.x(), cloud.y(), &wrap, wrapped.x(),
                                wrapped.y()));
        if (name == "loop") {
            VectorXd off(119);
            for (int i = 0; i < 119; i++)
                off(i) = distance_to(julia.at("loop_outline"), wrapped.xy.row(i));
            check_close(off, VectorXd::Zero(119), 1e-12, "the outline of the loop");
            VectorXd panels = (wrapped.xy.bottomRows(118) - wrapped.xy.topRows(118))
                                  .rowwise()
                                  .norm();
            check(std::max(panels(0), panels(117)) < panels.mean() / 4,
                  "short panels round the trailing edge");
        } else {
            check_close(wrapped.xy, julia.at(name + "_wrap"), 1e-12, "the wrap of the " + name);
        }
        int panels[2];
        succeed(vsm_crossing_panels(119, wrapped.x(), wrapped.y(), panels));
        check(panels[0] == -1 && panels[1] == -1, "the wrap of the " + name + " is simple");

        wrapped = Nodes(julia.at(name + "_wrap"));
        VectorXd airfoil(VSM_AIRFOIL_SIZE);
        succeed(vsm_fit_airfoil(119, wrapped.x(), wrapped.y(), VSM_AIRFOIL_WEIGHTS,
                                VSM_FOREMOST_TO_REAREST, airfoil.data(), nullptr));
        check_close(airfoil, julia.at(name + "_fit"), 1e-8, "the fit of the wrapped " + name);
        for (auto [side, delta] : {std::pair("_down", 0.2), std::pair("_up", -0.15)}) {
            succeed(vsm_deform_section(119, wrapped.x(), wrapped.y(), delta, &hinge, &wrap,
                                       turned.x(), turned.y(), airfoil.data()));
            check_close(turned.xy, julia.at(name + side), 1e-10,
                        "the trailing edge of the " + name + side);
            check_close(airfoil, julia.at(name + side + "_fit"), 1e-8,
                        "the fit of the " + name + side);
        }
    }

    Nodes bow(MatrixXd{{1, 0}, {0, 0.1}, {0, -0.1}, {1, 0.1}});
    int panels[2];
    succeed(vsm_crossing_panels(4, bow.x(), bow.y(), panels));
    check(panels[0] == 0 && panels[1] == 2, "the panels that cross are named");
    check_refused(vsm_crossing_panels(4, bow.x(), bow.y(), nullptr), "no array",
                  "an answer without a place");
    double lower, upper, middle = 0.5;
    check_refused(vsm_surface_heights(2, {}, bow.x(), bow.y(), &middle, &lower, &upper),
                  "1 surfaces", "a hinge on an open contour");
}

void test_deflections(const Arrays &julia) {
    VectorXd x(60), airfoil = julia.at("live_base").col(0), moved(VSM_AIRFOIL_SIZE);
    MatrixXd projection(8, 60);
    succeed(vsm_deflection_basis(60, 8, 1e-3, x.data(), projection.data()));
    check_close(projection, julia.at("projection"), 1e-11, "the projection of deflections");

    VectorXd line = 0.02 + 0.05 * x.array(), residual(60);
    succeed(vsm_deform_airfoil(60, 8, 1e-3, airfoil.data(), line.data(), line.data(),
                               moved.data()));
    check_close(moved, airfoil, 1e-12, "an airfoil whose chord line moves");
    double offset, slope;
    succeed(vsm_chord_line(60, {}, x.data(), line.data(), &offset, &slope, residual.data()));
    check(std::abs(offset - 0.02) < 1e-15 && std::abs(slope - 0.05) < 1e-15,
          "the chord line of a straight deflection is itself");
    check(residual.cwiseAbs().maxCoeff() < 1e-15, "a straight deflection has no residual");

    // without a ridge the basis returns the weights a deflection was made from
    VectorXd change = VectorXd::LinSpaced(8, 0.01, -0.02);
    MatrixXd shape(60, 8);
    succeed(vsm_shape_matrix(60, {}, x.data(), 8, shape.data()));
    VectorXd upper = shape * change, lower = VectorXd::Zero(60);
    succeed(vsm_deform_airfoil(60, 8, 0, airfoil.data(), upper.data(), lower.data(),
                               moved.data()));
    VectorXd expected = airfoil;
    expected.head(8) += change;
    check_close(moved, expected, 1e-7, "the weights behind an upper surface's deflection");

    double fractions[] = {0.6, 0.2, 1.0}, deflections[] = {3, 1, 7}, at[] = {0.1, 0.4, 0.7, 1.2};
    Eigen::Vector4d resampled;
    succeed(vsm_resample_deflection(3, {}, fractions, deflections, 4, at, resampled.data()));
    check_close(resampled, Eigen::Vector4d(1, 2, 4, 7), 1e-14, "resampled deflections");
    fractions[2] = 0.2;
    check_refused(vsm_resample_deflection(3, {}, fractions, deflections, 4, at, resampled.data()),
                  "two deflections", "a chord fraction given twice");
}

void test_live_polars(const vsm_neuralfoil *network, const Arrays &julia) {
    MatrixXd base = julia.at("live_base"), flow = julia.at("live_flow");
    vsm_live_polars *live;
    succeed(vsm_make_live_polars(network, 2, base.data(), 9, nullptr, 9, 60, &live));
    succeed(vsm_deform_live_polars(live, julia.at("live_deflection").data()));
    MatrixXd airfoils(VSM_AIRFOIL_SIZE, 2), polars(18, 4);
    VectorXd confidence(2);
    succeed(vsm_live_airfoils(live, airfoils.data()));
    check_close(airfoils, julia.at("live_airfoils"), 1e-11, "live airfoils");
    succeed(vsm_sample_live_polars(live, flow.data(), &flow(0, 1), &polars(0, 0), &polars(0, 1),
                                   &polars(0, 2), &polars(0, 3), confidence.data()));
    check_close(polars, julia.at("live_polars"), 5e-6, "live polars");
    check_close(confidence, julia.at("live_confidence"), 5e-5, "live confidence");
    double drift, flown[] = {0.15, 0.1};
    succeed(vsm_live_polar_drift(live, flown, &drift));
    check_close(VectorXd::Constant(1, drift), julia.at("live_drift"), 1e-13, "drift");

    const MatrixXd &contour = julia.at("pressure_contour"), &expected = julia.at("pressure");
    int n = contour.rows(), start[] = {0, n, 2 * n};
    VectorXd x = contour.col(0).replicate(2, 1), y = contour.col(1).replicate(2, 1);
    MatrixXd cp(n, 2), cf(n, 2), offset(n, 2);
    double alpha[] = {0.12, -0.02};
    succeed(vsm_live_pressure(live, start, x.data(), y.data(), alpha, &flow(0, 1), cp.data()));
    check_close(cp, expected.leftCols(2), 2e-4, "live pressure");
    for (int panel = 0; panel < 2; panel++)
        succeed(vsm_flat_plate_friction(n, {}, x.data(), &flow(panel, 1), &cf(0, panel)));
    check_close(cf, expected.middleCols(2, 2), 1e-15, "live friction");
    succeed(vsm_live_shape_offset(live, start, x.data(), offset.data()));
    check_close(offset, expected.rightCols(2), 1e-12, "live contour offset");

    succeed(vsm_deform_live_polars(live, nullptr));
    succeed(vsm_live_airfoils(live, airfoils.data()));
    check(airfoils == base, "live airfoils go back to those given");
    vsm_free_live_polars(live);

    double ahead[] = {0.1, 0.2};
    check_refused(vsm_make_live_polars(network, 2, base.data(), 2, ahead, 9, 60, &live),
                  "sample offsets", "samples on one side of the angle flown");
}

void test_tables(const std::string &directory, const Arrays &julia) {
    vsm_neuralfoil *network;
    succeed(vsm_load_neuralfoil(directory.c_str(), "medium", &network));
    Nodes contour(julia.at("grid_contour"));
    const MatrixXd &alpha = julia.at("grid_alpha"), &delta = julia.at("grid_delta");
    vsm_sweep_settings settings;
    vsm_default_sweep_settings(&settings);
    settings.deflection.crease_frac = 0.75;
    settings.wrap = wrap_of(30);
    int n = 59;
    MatrixXd polars(6, 4), x(n, 2), y(n, 2), cp(n, 6), cf(n, 6);
    vsm_sweep out{&polars(0, 0), &polars(0, 1), &polars(0, 2), &polars(0, 3),
                  x.data(),      y.data(),      cp.data(),     cf.data()};
    succeed(vsm_sweep_section(network, contour.size(), contour.x(), contour.y(), 3, alpha.data(),
                              2, delta.data(), 2e6, &settings, &out));
    vsm_free_neuralfoil(network);
    check_close(polars, julia.at("grid_polars"), 5e-6, "swept polars");

    vsm_section_aero *aero, *same;
    succeed(vsm_make_section_aero(n, 3, alpha.data(), 2, delta.data(), x.data(), y.data(),
                                  cp.data(), cf.data(), &aero));
    succeed(vsm_blend_section_aero(aero, aero, 0.3, &same));
    const MatrixXd &points = julia.at("grid_points");
    MatrixXd surface(4 * n, points.rows());
    for (int i = 0; i < points.rows(); i++)
        succeed(vsm_section_surface(same, points(i, 0), points(i, 1), &surface(0, i),
                                    &surface(n, i), &surface(2 * n, i), &surface(3 * n, i)));
    check_close(surface, julia.at("grid_surface"), 1e-3, "the surface between and off the grid");
    vsm_free_section_aero(same);
    vsm_free_section_aero(aero);

    MatrixXd holes = julia.at("holes");
    int n_filled, n_holes = holes.array().isNaN().count();
    succeed(vsm_fill_nans(1, 7, 5, holes.data(), &n_filled));
    check(n_filled == n_holes, "every hole of a table is counted");
    check_close(holes, julia.at("filled"), 1e-14, "a table with its holes filled");
    holes.setConstant(std::nan(""));
    check_refused(vsm_fill_nans(1, 7, 5, holes.data(), nullptr), "without a number",
                  "a table of holes");
}

void test_polynomials(const Arrays &python) {
    const MatrixXd &expected = python.at("breukels");
    int n = expected.rows();
    MatrixXd coefficients(4, 3), angles(n, 2), found(n, 3), ahead(n, 3);
    angles << expected.col(0), VectorXd::Constant(n, 2);
    succeed(vsm_breukels_polynomial(0.11, 0.08, coefficients.data()));
    MatrixXd cl(n, 2), cd(n, 2), cm(n, 2);
    double stall = std::numbers::pi / 9, step = 1e-7;
    succeed(vsm_stalling_polynomial(n, {1, 0}, 4, coefficients.data(), stall, angles.data(),
                                    cl.data(), cd.data(), cm.data()));
    found << cl.col(0), cd.col(0), cm.col(0);
    check_close(found, expected.rightCols(3), 1e-14, "Breukels' regression and its stall");

    VectorXd nudged = angles.col(0).array() + 2 * step;
    succeed(vsm_stalling_polynomial(n, {}, 4, coefficients.data(), stall, nudged.data(),
                                    &ahead(0, 0), &ahead(0, 1), &ahead(0, 2)));
    MatrixXd slopes = (ahead - found) / step, directions(n, 3);
    directions << cl.col(1), cd.col(1), cm.col(1);
    for (int i = 0; i < n; i++)
        if (std::abs(angles(i, 0) - stall) < 1e-3) slopes.row(i) = directions.row(i);
    check_close(directions, slopes, 1e-4, "the directions of Breukels' regression");

    double thin[] = {0, 2 * std::numbers::pi, 0, 0, 0, 0}, alpha = 1, lift, drag, moment;
    succeed(vsm_stalling_polynomial(1, {}, 2, thin, std::numeric_limits<double>::infinity(),
                                    &alpha, &lift, &drag, &moment));
    check(lift == 2 * std::numbers::pi && drag == 0 && moment == 0,
          "thin airfoil theory knows no stall");
}

/// The first and second derivatives of `evaluate`, which takes and fills in arrays in slabs of
/// the directions it is given, against differences.
template <typename Evaluate>
void check_directions(const std::string &name, const VectorXd &given, Evaluate &&evaluate) {
    std::srand(3);
    VectorXd one = VectorXd::Random(given.size()), other = VectorXd::Random(given.size()),
             both = VectorXd::Random(given.size());
    const double step = 1e-6;
    auto joined = [](const VectorXd &values, const VectorXd &more) {
        return (VectorXd(values.size() + more.size()) << values, more).finished();
    };
    auto check_last = [&](vsm_directions with, const VectorXd &at, vsm_directions without,
                          const VectorXd &by, const std::string &what) {
        VectorXd found = evaluate(with, joined(at, by));
        VectorXd difference = (evaluate(without, at + step * by)
                               - evaluate(without, at - step * by)) / (2 * step);
        double scale = 1 + difference.cwiseAbs().maxCoeff();
        check_close(found.tail(difference.size()) / scale, difference / scale, 1e-7,
                    what + " of " + name);
    };
    check_last({1, 0}, given, {}, one, "the derivatives");
    check_last({1, 1}, joined(given, one), {1, 0}, joined(other, both), "the second derivatives");
}

void test_directions() {
    // numbers that lie one after the other in each slab, taken apart into the arrays of a call
    auto part = [](const VectorXd &slabs, int n_slabs, int first, int size) -> VectorXd {
        int n = slabs.size() / n_slabs;
        VectorXd taken(size * n_slabs);
        for (int slab = 0; slab < n_slabs; slab++)
            taken.segment(slab * size, size) = slabs.segment(slab * n + first, size);
        return taken;
    };
    auto count = [](vsm_directions directions) {
        return (1 + directions.first) * (1 + directions.second);
    };
    auto join = [](std::initializer_list<VectorXd> parts) {
        std::vector<double> numbers;
        for (const VectorXd &each : parts) numbers.insert(numbers.end(), each.begin(), each.end());
        return VectorXd(Eigen::Map<VectorXd>(numbers.data(), numbers.size()));
    };
    VectorXd fractions{{0.05, 0.3, 0.62, 0.97}}, heights{{0.01, 0.04, -0.03, 0.02}};
    check_directions("a shape matrix", fractions, [&](auto directions, const VectorXd &at) {
        VectorXd matrix(4 * 8 * count(directions));
        succeed(vsm_shape_matrix(4, directions, at.data(), 8, matrix.data()));
        return matrix;
    });
    check_directions("a chord line", heights, [&](auto directions, const VectorXd &at) {
        int n = count(directions);
        VectorXd offset(n), slope(n), residual(4 * n);
        succeed(vsm_chord_line(4, directions, fractions.data(), at.data(), offset.data(),
                               slope.data(), residual.data()));
        VectorXd all(6 * n);
        for (int slab = 0; slab < n; slab++)
            all.segment(6 * slab, 6) << offset(slab), slope(slab), residual.segment(4 * slab, 4);
        return all;
    });
    check_directions("a resampled deflection", join({fractions, heights}),
                     [&](auto directions, const VectorXd &at) {
        int n = count(directions);
        VectorXd stations{{0.01, 0.2, 0.5, 0.7, 1}}, found(5 * n);
        succeed(vsm_resample_deflection(4, directions, part(at, n, 0, 4).data(),
                                        part(at, n, 4, 4).data(), 5, stations.data(),
                                        found.data()));
        return found;
    });
    for (double reynolds : {5e4, 3e6})
        check_directions("a flat plate's friction", join({fractions, VectorXd{{1.0}}}),
                         [&](auto directions, const VectorXd &at) {
            int n = count(directions);
            VectorXd found(4 * n);
            succeed(vsm_flat_plate_friction(4, directions, part(at, n, 0, 4).data(),
                                            (reynolds * part(at, n, 4, 1)).eval().data(),
                                            found.data()));
            return found;
        });
    VectorXd x{{1, 0.6, 0.2, 0, 0.3, 0.7, 1}}, y{{0, 0.05, 0.06, 0, -0.04, -0.02, 0}};
    check_directions("the surfaces of a contour", join({x, y, VectorXd{{0.55}}}),
                     [&](auto directions, const VectorXd &at) {
        int n = count(directions);
        VectorXd lower(n), upper(n), all(2 * n);
        succeed(vsm_surface_heights(7, directions, part(at, n, 0, 7).data(),
                                    part(at, n, 7, 7).data(), part(at, n, 14, 1).data(),
                                    lower.data(), upper.data()));
        for (int slab = 0; slab < n; slab++) all.segment(2 * slab, 2) << lower(slab), upper(slab);
        return all;
    });
    check_directions("a turned trailing edge", join({x, y, VectorXd{{0.2, 0.55, 0.01}}}),
                     [&](auto directions, const VectorXd &at) {
        int n = count(directions);
        VectorXd turned_x = part(at, n, 0, 7), turned_y = part(at, n, 7, 7), all(14 * n);
        succeed(vsm_turn_trailing_edge(7, directions, turned_x.data(), turned_y.data(),
                                       part(at, n, 14, 1).data(), part(at, n, 15, 1).data(),
                                       part(at, n, 16, 1).data()));
        for (int slab = 0; slab < n; slab++)
            all.segment(14 * slab, 14) << turned_x.segment(7 * slab, 7),
                turned_y.segment(7 * slab, 7);
        return all;
    });
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "usage: test_airfoil <vsm/data/neuralfoil> <vsm/reference> [report]\n";
        return 2;
    }
    std::string directory = argv[1], reference = argv[2];
    reports = argc > 3;
    try {
        Arrays python = read_npz(reference + "/airfoil_python.npz");
        Arrays julia = read_npz(reference + "/airfoil_julia.npz");
        test_network(directory, python);
        test_fits(python);
        test_normalisation();
        test_contours(julia);
        test_deflections(julia);
        test_tables(directory, julia);
        test_polynomials(python);
        vsm_neuralfoil *network;
        succeed(vsm_load_neuralfoil(directory.c_str(), "xlarge", &network));
        test_live_polars(network, julia);
        vsm_free_neuralfoil(network);
        check_refused(vsm_load_neuralfoil(directory.c_str(), "huge", &network), "cannot open",
                      "a network that does not exist");
    } catch (const std::exception &error) {
        check(false, error.what());
    }
    return n_failed > 0;
}
