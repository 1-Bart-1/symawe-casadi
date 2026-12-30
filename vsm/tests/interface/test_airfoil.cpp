/// Holds the airfoils to the packages they were first written in and to what is known of airfoils,
/// through the C interface.
///
///     test_airfoil <vsm/data/neuralfoil> <vsm/reference> [report]
///
/// With `report` it prints how far each answer lies from its reference.
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "airfoil/npz.hpp"
#include "vortex_step_method.h"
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

Nodes wrapped(Nodes cloud, const vsm_shrink_wrap_settings &wrap) {
    Nodes found(2 * wrap.n_points - 1);
    succeed(vsm_shrink_wrap(cloud.size(), cloud.x(), cloud.y(), &wrap, found.x(), found.y()));
    return found;
}

Nodes read_nodes(const std::string &path) {
    int count;
    succeed(vsm_read_contour(path.c_str(), 0, &count, nullptr, nullptr));
    Nodes found(count);
    succeed(vsm_read_contour(path.c_str(), count, &count, found.x(), found.y()));
    return found;
}

VectorXd fitted(Nodes contour) {
    VectorXd airfoil(VSM_AIRFOIL_SIZE);
    succeed(vsm_fit_airfoil(contour.size(), contour.x(), contour.y(), VSM_AIRFOIL_WEIGHTS,
                            VSM_FOREMOST_TO_REAREST, airfoil.data(), nullptr));
    return airfoil;
}

/// An airfoil whose weights are alike on each side, without leading edge weight or thickness of
/// its trailing edge.
VectorXd plain_airfoil(double upper, double lower) {
    VectorXd airfoil(VSM_AIRFOIL_SIZE);
    airfoil << VectorXd::Constant(VSM_AIRFOIL_WEIGHTS, upper),
        VectorXd::Constant(VSM_AIRFOIL_WEIGHTS, lower), 0, 0;
    return airfoil;
}

Nodes contour_of(const VectorXd &airfoil, int n_points) {
    Nodes contour(2 * n_points - 1);
    succeed(vsm_airfoil_contour(VSM_AIRFOIL_WEIGHTS, airfoil.data(), n_points, contour.x(),
                                contour.y()));
    return contour;
}

/// The panels of a contour that cross, both -1 where none do.
std::pair<int, int> crossing(Nodes contour) {
    int panels[2];
    succeed(vsm_crossing_panels(contour.size(), contour.x(), contour.y(), panels));
    return {panels[0], panels[1]};
}

constexpr std::pair<int, int> NONE = {-1, -1};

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
    check(std::abs(again(17)) < 1e-10, "the fit of a sharp trailing edge is sharp");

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

/// The numbers of aerosandbox 4.2.9, get_kulfan_parameters(n_weights_per_side=8).
void test_fit_of_drawn_airfoil(const Nodes &drawn) {
    VectorXd expected(VSM_AIRFOIL_SIZE);
    expected << 0.19725544843504217, 0.010915219977460575, 0.5941307473734625,
        -0.27110843470789603, 0.5355058274193715, -0.17717585452753137, 0.23021043555024268,
        -0.00473923052893821, -0.3653153052872525, -0.5523615615783967, 0.13925743643180583,
        -0.5611284190191309, 0.11545728044627838, -0.3801887792186299, -0.022461606251837227,
        -0.176490579153197, 0.9180525576877088, 0;
    VectorXd found = fitted(drawn);
    check_close(found, expected, 1e-9, "aerosandbox's fit of a drawn airfoil");
    check(std::abs(found(17)) < 1e-12, "a drawn airfoil that closes has no trailing edge");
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

/// The largest distance of a point to a closed polyline.
double farthest(const MatrixXd &outline, const MatrixXd &points) {
    double found = 0;
    for (int k = 0; k < points.rows(); k++)
        found = std::max(found, distance_to(outline, points.row(k)));
    return found;
}

double enclosed_area(const MatrixXd &xy) {
    double twice = 0;
    for (int k = 0; k < xy.rows(); k++) {
        int next = (k + 1) % xy.rows();
        twice += xy(k, 0) * xy(next, 1) - xy(next, 0) * xy(k, 1);
    }
    return std::abs(twice) / 2;
}

void test_wrap(Nodes drawn) {
    Nodes unit(drawn.size());
    succeed(vsm_normalize_contour(drawn.size(), drawn.x(), drawn.y(), VSM_FOREMOST_TO_REAREST,
                                  unit.x(), unit.y(), nullptr));
    auto wrap_at = [&](double clearance) {
        vsm_shrink_wrap_settings wrap = wrap_of(120);
        wrap.clearance = clearance;
        Nodes found = wrapped(drawn, wrap);
        double nearest = INFINITY;
        for (int k = 0; k < unit.size(); k++)
            nearest = std::min(nearest, distance_to(found.xy, unit.xy.row(k)));
        return std::pair(found, nearest);
    };
    auto [loose, off_loose] = wrap_at(0.005);
    check(off_loose > 0.004 && loose.xy.col(0).minCoeff() < -0.003,
          "a wrap keeps its clearance of the points");
    check(loose.xy.row(0) == loose.xy.row(loose.size() - 1), "a wrap is closed");
    check(wrap_at(0.02).second > 0.016, "a wrap keeps a wider clearance as well");
    auto [tight, off_tight] = wrap_at(0);
    check(off_tight < 0.002, "a wrap without clearance touches the points");
    check(std::abs(tight.xy.col(0).maxCoeff() - 1) < 1e-6,
          "a wrap without clearance keeps a sharp trailing edge");

    vsm_shrink_wrap_settings wrap = wrap_of(120);
    wrap.clearance = 0;
    Nodes clean = contour_of(plain_airfoil(0.2, -0.2), 60);
    Nodes clean_unit(clean.size());
    succeed(vsm_normalize_contour(clean.size(), clean.x(), clean.y(), VSM_FOREMOST_TO_REAREST,
                                  clean_unit.x(), clean_unit.y(), nullptr));
    check(farthest(clean_unit.xy, wrapped(clean, wrap).xy) < 1e-9,
          "a wrap without clearance lies on a clean airfoil");

    vsm_deflection_settings hinge{0.9, 1, 1};
    wrap = wrap_of(120);
    Nodes padded = wrapped(drawn, wrap), again(239);
    succeed(vsm_deform_section(239, padded.x(), padded.y(), 0, &hinge, &wrap, again.x(),
                               again.y(), nullptr));
    double area = enclosed_area(padded.xy), wrapped_again = enclosed_area(again.xy);
    check(crossing(again) == NONE, "a wrap that is wrapped again is simple");
    check(std::abs(area - wrapped_again) < 0.05 * std::max(area, wrapped_again),
          "a wrap that is wrapped again keeps its area");
}

/// Lines with waves narrower than the clearance or the ball, open and as a thin loop.
void test_wrap_of_waves() {
    using std::numbers::pi;
    auto camber = [](const VectorXd &x) -> VectorXd {
        return 0.05 * (pi * x).array().sin() + 0.02 * (20 * pi * x).array().sin();
    };
    VectorXd x = VectorXd::LinSpaced(400, 0, 1);
    vsm_shrink_wrap_settings wrap = wrap_of(120);
    wrap.clearance = 0.05;
    check(crossing(wrapped(Nodes((MatrixXd(400, 2) << x, camber(x)).finished()), wrap)) == NONE,
          "the loops that a wide clearance makes are cut");
    auto loop = [&](double half) {
        VectorXd back = VectorXd::LinSpaced(800, 1, 0), forth = back.reverse().tail(799);
        MatrixXd xy(1599, 2);
        xy << back, camber(back).array() + half, forth, camber(forth).array() - half;
        return Nodes(xy);
    };
    wrap.clearance = 0;
    check(crossing(wrapped(loop(1e-3), wrap)) == NONE, "a thin loop has a simple wrap");
    check(crossing(wrapped(loop(1e-4), wrap)) != NONE,
          "that of a loop too thin for its ball is known to cross");
}

void test_crossings() {
    Nodes contour = contour_of(plain_airfoil(0.15, -0.15), 60);
    check(crossing(contour) == NONE, "an airfoil is a simple curve");
    contour.xy.col(1).segment(19, 21) *= -3;
    check(crossing(contour) != NONE, "an upper surface driven through the lower one crosses it");
    check(crossing(Nodes(MatrixXd{{0, 0}, {1, 2}, {1, -2}, {2, 1}})) == std::pair(1, 3),
          "the panel that closes a contour can cross as well");
    // panels apart on one straight edge, on whose sides rounding decides
    check(crossing(Nodes(MatrixXd{{0.0008647734705084547, 0.0044110473582233455},
                                  {0.000648580102881341, 0.003308285518667509},
                                  {0.00043238673525422734, 0.0022055236791116727},
                                  {0.00021619336762711367, 0.0011027618395558364},
                                  {0, 0},
                                  {0.001, -0.002}})) == NONE,
          "panels in line do not cross");
}

void test_surface_heights() {
    auto camber = [](double x) { return 0.1 * std::sin(std::numbers::pi * x); };
    auto thickness = [](double x) { return 0.1 * std::sqrt(x) * (1 - x); };
    Nodes contour(799);
    for (int k = 0; k < 799; k++) {
        double x = std::abs(399 - k) / 399.0;
        contour.xy.row(k) << x, camber(x) + (k < 400 ? 1 : -1) * thickness(x);
    }
    double station = 0.9, lower, upper;
    succeed(vsm_surface_heights(799, {}, contour.x(), contour.y(), &station, &lower, &upper));
    check(camber(station) > thickness(station), "both surfaces lie above the chord there");
    check(std::abs(lower - camber(station) + thickness(station)) < 1e-5
              && std::abs(upper - camber(station) - thickness(station)) < 1e-5,
          "the surfaces are found at the station asked for");
}

/// The triangles of an .obj file.
struct Mesh {
    std::vector<double> vertices;
    std::vector<int> faces;

    explicit Mesh(const std::string &path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open " + path);
        for (std::string line, kind, corner; std::getline(file, line);) {
            std::istringstream words(line);
            words >> kind;
            if (kind == "v")
                for (double number; words >> number;) vertices.push_back(number);
            for (int k = 0; kind == "f" && k < 3 && words >> corner; k++)
                faces.push_back(std::stoi(corner) - 1); // up to its first slash
        }
    }

    vsm_surface_mesh view() const {
        return {int(vertices.size() / 3), int(faces.size() / 3), vertices.data(), faces.data()};
    }
};

/// The stations along a mesh, and the slices at them.
struct March {
    const Mesh &mesh;
    int count;
    Eigen::Matrix3Xd le, te, point, tangent;

    March(const Mesh &mesh, int n_bins)
        : mesh(mesh), le(3, 1000), te(le), point(le), tangent(le) {
        auto y = Eigen::Map<const Eigen::Matrix3Xd>(mesh.vertices.data(), 3,
                                                    mesh.vertices.size() / 3).row(1);
        vsm_surface_mesh view = mesh.view();
        succeed(vsm_march_edges(&view, (y.maxCoeff() - y.minCoeff()) / n_bins, 1000, &count,
                                le.data(), te.data(), point.data(), tangent.data()));
        check(count <= 1000, "there is room for all stations");
    }

    /// The contour at the station `k`, without nodes where it closes to none.
    Nodes slice(int k) const {
        vsm_surface_mesh view = mesh.view();
        int room = 0, n_outline = 0, n_contour = 0;
        MatrixXd outline, xy;
        auto cut = [&] {
            room = std::max(n_outline, n_contour) + 1;
            outline.resize(3, room), xy.resize(room, 2);
            succeed(vsm_slice(&view, &le(0, k), &te(0, k), &point(0, k), &tangent(0, k), room,
                              &n_outline, outline.data(), &n_contour, &xy(0, 0), &xy(0, 1)));
        };
        cut(); // says how many nodes there are
        cut();
        return Nodes(MatrixXd(xy.topRows(n_contour)));
    }

    std::vector<int> spread(int n) const {
        std::vector<int> stations(n);
        succeed(vsm_spread_stations(count, le.data(), te.data(), n, 0, 0.01, stations.data()));
        return stations;
    }
};

void test_slices(const std::string &data) {
    Mesh kite(data + "/ram_air_kite/ram_air_kite_body.obj");
    for (int n_bins : {60, 90}) {
        March march(kite, n_bins);
        for (int k = 0; k < march.count; k++) {
            Nodes slice = march.slice(k);
            check(slice.size() > 0
                      && slice.xy.col(1).maxCoeff() - slice.xy.col(1).minCoeff() < 0.3,
                  "every station cuts across the surface, those at the closing tips included");
        }
        if (n_bins == 60)
            for (int k : march.spread(4))
                check((march.te.col(k) - march.le.col(k)).norm() > 0 && march.slice(k).size() > 0,
                      "the stations spread over a wing have airfoils");
    }

    Mesh canopy(data + "/TUDELFT_V3_KITE/V3_25.obj");
    March march(canopy, 100);
    vsm_deflection_settings hinge{0.9, 1, 1};
    for (int k : march.spread(18)) {
        Nodes slice = march.slice(k);
        check(slice.size() > 0, "a canopy has airfoils up to its tips");
        vsm_shrink_wrap_settings wrap = wrap_of(120);
        check(crossing(wrapped(slice, wrap)) == NONE, "the wrap of a canopy's slice is simple");
        wrap.clearance = 0;
        for (double radius : {0.02, 0.2}) {
            wrap.min_concave_radius = radius;
            Nodes base = wrapped(slice, wrap), turned(239);
            for (double delta : {0.0, 5 * std::numbers::pi / 180}) {
                succeed(vsm_deform_section(239, base.x(), base.y(), delta, &hinge, &wrap,
                                           turned.x(), turned.y(), nullptr));
                check(crossing(turned) == NONE, "a slice wrapped and wrapped again is simple");
            }
        }
    }
}

/// A straight leading edge between tips over which it runs 40 mm aft for every 3 mm of span.
void test_spread_stations() {
    constexpr int CAP = 20, STRAIGHT = 41, N = 2 * CAP + STRAIGHT;
    Eigen::Matrix3Xd le = Eigen::Matrix3Xd::Zero(3, N), te = le;
    for (int k = 0; k < N; k++) {
        int beyond = std::max(std::abs(k - N / 2) - STRAIGHT / 2, 0);
        double y = beyond ? 1 + 0.003 * beyond : 0.05 * std::abs(k - N / 2);
        le(0, k) = 0.04 * beyond, te(0, k) = 1;
        le(1, k) = te(1, k) = k < N / 2 ? -y : y;
    }
    auto places = [&](double wingtip_distance) {
        int stations[9];
        succeed(vsm_spread_stations(N, le.data(), te.data(), 9, wingtip_distance, 0.01, stations));
        VectorXd y(9);
        for (int k = 0; k < 9; k++) y(k) = le(1, stations[k]);
        return y;
    };
    constexpr double HALF_SPAN = 1.06;
    VectorXd y = places(0);
    check_close(y.tail(8) - y.head(8), VectorXd::Constant(8, HALF_SPAN / 4), 0.05,
                "stations spread evenly over the span past raked tips: the step between them");
    y = places(0.3);
    check_close(Eigen::Vector2d(y(0), y(8)), Eigen::Vector2d(0.3 - HALF_SPAN, HALF_SPAN - 0.3),
                0.05, "the outermost stations moved in from the tips");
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

    VectorXd camber = 0.02 * x.array() * (1 - x.array());
    VectorXd tilted = camber.array() + 0.03 * x.array() + 0.01;
    succeed(vsm_chord_line(60, {}, x.data(), tilted.data(), &offset, &slope, residual.data()));
    check(std::abs(offset - 0.01) < 1e-12 && std::abs(slope - 0.03) < 1e-12,
          "the chord line of a deflection goes through its ends");
    check_close(residual, camber, 1e-12, "a cambered deflection without its chord line");
    check(std::abs(residual(0)) < 1e-12 && std::abs(residual(59)) < 1e-12,
          "a deflection without its chord line is zero at both ends");

    VectorXd sampled(60), shuffled(60);
    double points[] = {0, 0.7, 0.8, 1}, heights[] = {0, 0.03, 0.025, 0};
    double mixed_points[] = {0.8, 0, 1, 0.7}, mixed_heights[] = {0.025, 0, 0, 0.03};
    succeed(vsm_resample_deflection(4, {}, points, heights, 60, x.data(), sampled.data()));
    succeed(vsm_resample_deflection(4, {}, mixed_points, mixed_heights, 60, x.data(),
                                    shuffled.data()));
    check(std::abs(sampled(0)) < 1e-12 && std::abs(sampled(59)) < 1e-12
              && std::abs(sampled.maxCoeff() - 0.03) < 1e-3,
          "a resampled deflection keeps its ends and its peak");
    check_close(shuffled, sampled, 1e-15, "control points in another order");

    double fractions[] = {0.6, 0.2, 1.0}, deflections[] = {3, 1, 7}, at[] = {0.1, 0.4, 0.7, 1.2};
    Eigen::Vector4d resampled;
    succeed(vsm_resample_deflection(3, {}, fractions, deflections, 4, at, resampled.data()));
    check_close(resampled, Eigen::Vector4d(1, 2, 4, 7), 1e-14, "resampled deflections");
    fractions[2] = 0.2;
    check_refused(vsm_resample_deflection(3, {}, fractions, deflections, 4, at, resampled.data()),
                  "two deflections", "a chord fraction given twice");
}

/// What NeuralFoil says of one airfoil at `alpha` [rad].
struct Response {
    VectorXd cl, cd, cm;
    MatrixXd upper, lower; ///< edge velocities (stations, angles)

    Response(const vsm_neuralfoil *network, const VectorXd &airfoil, const VectorXd &alpha,
             double reynolds)
        : cl(alpha.size()), cd(cl), cm(cl) {
        int n = alpha.size(), n_stations;
        succeed(vsm_neuralfoil_station_count(network, &n_stations));
        upper = lower = MatrixXd(n_stations, n);
        MatrixXd airfoils = airfoil.replicate(1, n);
        VectorXd each = VectorXd::Constant(n, reynolds);
        vsm_airfoil_flow flow = {alpha.data(), each.data(), nullptr, nullptr, nullptr};
        vsm_airfoil_response out = {};
        out.cl = cl.data(), out.cd = cd.data(), out.cm = cm.data();
        out.edge_velocity_upper = upper.data(), out.edge_velocity_lower = lower.data();
        succeed(vsm_evaluate_neuralfoil(network, n, airfoils.data(), &flow, &out));
    }
};

constexpr double DEGREE = std::numbers::pi / 180;

void test_symmetric_airfoil(const vsm_neuralfoil *network) {
    VectorXd symmetric = plain_airfoil(0.2, -0.2);
    VectorXd cl = Response(network, symmetric, Eigen::Vector3d(-4, 0, 4) * DEGREE, 5e5).cl;
    check(std::abs(cl(1)) < 0.02 && std::abs(cl(0) + cl(2)) < 0.02,
          "a symmetric airfoil lifts alike to both sides");
    check(cl(0) < cl(1) && cl(1) < cl(2), "lift grows with the angle of attack");

    Response at(network, symmetric, VectorXd::Constant(1, 6 * DEGREE), 5e5);
    Eigen::ArrayXd load = at.upper.col(0).array().square() - at.lower.col(0).array().square();
    check(load.sum() > 0 && (load > 0).count() > load.size() / 2,
          "the pressure below a lifting airfoil is above that on top");

    Nodes contour = contour_of(symmetric, 120);
    vsm_shrink_wrap_settings wrap = wrap_of(120);
    auto turned = [&](double delta, double crease) {
        vsm_deflection_settings hinge{crease, 1, 1};
        Nodes found(239);
        VectorXd airfoil(VSM_AIRFOIL_SIZE);
        succeed(vsm_deform_section(contour.size(), contour.x(), contour.y(), delta, &hinge, &wrap,
                                   found.x(), found.y(), airfoil.data()));
        VectorXd y = contour_of(airfoil, 120).xy.col(1);
        return std::pair(found.xy, (y.head(120).reverse() + y.tail(120)).cwiseAbs().maxCoeff() / 2);
    };
    check(turned(0, 0.9).second < 5e-3, "a symmetric airfoil has no camber");
    auto [flapped, camber] = turned(10 * DEGREE, 0.75);
    check(camber > 0.02, "a deflected trailing edge has camber");
    int front, rear;
    double first = flapped.col(0).minCoeff(&front), last = flapped.col(0).maxCoeff(&rear);
    check(std::abs(first) < 0.01 && std::abs(last - 1) < 0.01
              && std::abs(flapped(front, 1)) < 0.01 && std::abs(flapped(rear, 1)) < 0.01,
          "a deflected section has its chord on the unit one");
}

/// One airfoil sampled about 6 degrees, against the network and as it is bent.
void test_live_airfoil(const std::string &directory, const vsm_neuralfoil *xlarge) {
    VectorXd base = plain_airfoil(0.15, -0.05), x(60);
    double alpha = 6 * DEGREE, reynolds = 3e6;
    succeed(vsm_deflection_basis(60, 8, 1e-3, x.data(), nullptr));
    VectorXd camber = 0.02 * x.array() * (1 - x.array());
    MatrixXd polar(9, 4);
    double confidence;
    auto lift_at = [&](const VectorXd &angles) {
        std::vector<vsm_polar> polars(
            angles.size(), {9, 0, &polar(0, 0), &polar(0, 1), &polar(0, 2), &polar(0, 3), 0});
        VectorXd cl(angles.size()), cd = cl, cm = cl;
        succeed(vsm_coefficients(angles.size(), {}, polars.data(), angles.data(), cl.data(),
                                 cd.data(), cm.data()));
        return cl;
    };
    auto sample = [&](vsm_live_polars *live) {
        succeed(vsm_sample_live_polars(live, &alpha, &reynolds, &polar(0, 0), &polar(0, 1),
                                       &polar(0, 2), &polar(0, 3), &confidence));
    };
    vsm_live_polars *live;
    succeed(vsm_make_live_polars(xlarge, 1, base.data(), 9, nullptr, 9, 60, &live));
    sample(live);
    check(confidence > 0 && confidence <= 1, "a live polar has a confidence");
    auto off = [&](int n, double last) -> double {
        VectorXd angles = alpha + VectorXd::LinSpaced(n, -12, last).array() * DEGREE;
        return (lift_at(angles) - Response(xlarge, base, angles, reynolds).cl)
            .cwiseAbs().maxCoeff();
    };
    check(off(9, 12) < 2e-6, "the samples of a live polar are the network's own answers");
    check(off(37, 6) < 0.02, "between its samples a live polar follows the network");
    check(off(49, 12) < 0.08, "and round the stall as well");
    double drift, away = 18 * DEGREE;
    succeed(vsm_live_polar_drift(live, &alpha, &drift));
    check(std::abs(drift) < 1e-12, "a panel that flies where it is sampled has not drifted");
    succeed(vsm_live_polar_drift(live, &away, &drift));
    check(std::abs(drift - 1) < 1e-12, "a drift of 1 is the reach of the samples");
    double flat = lift_at(VectorXd::Constant(1, alpha))(0);
    succeed(vsm_deform_live_polars(live, camber.data()));
    sample(live);
    check(lift_at(VectorXd::Constant(1, alpha))(0) > flat, "camber gives a live polar more lift");

    int start[] = {0, 60};
    VectorXd offset(60);
    succeed(vsm_live_shape_offset(live, start, x.data(), offset.data()));
    check_close(offset, camber, 0.02 * camber.maxCoeff(), "the camber a contour follows");
    VectorXd turn = 0.05 * x;
    succeed(vsm_deform_live_polars(live, turn.data()));
    succeed(vsm_live_shape_offset(live, start, x.data(), offset.data()));
    check(offset.cwiseAbs().maxCoeff() < 1e-12, "a turned chord moves no node of a contour");
    vsm_free_live_polars(live);

    vsm_neuralfoil *large;
    succeed(vsm_load_neuralfoil(directory.c_str(), "large", &large));
    succeed(vsm_make_live_polars(large, 1, base.data(), 9, nullptr, 9, 60, &live));
    Nodes contour = contour_of(base, 100);
    int whole[] = {0, 199};
    auto pressure = [&] {
        VectorXd cp(199);
        succeed(vsm_live_pressure(live, whole, contour.x(), contour.y(), &alpha, &reynolds,
                                  cp.data()));
        return cp;
    };
    auto loading = [](const VectorXd &cp) { return cp.tail(99).mean() - cp.head(100).mean(); };
    VectorXd before = pressure();
    check(before.allFinite() && before.head(100).minCoeff() < -0.5,
          "there is suction on the upper surface");
    check(loading(before) > 0, "there is pressure under the lower one");
    succeed(vsm_deform_live_polars(live, camber.data()));
    check(loading(pressure()) > loading(before), "camber loads a section harder");
    vsm_free_live_polars(live);
    vsm_free_neuralfoil(large);
}

void test_friction() {
    VectorXd x{{1, 0.5, 0, 0.5, 1}}, fast(5), slow(5);
    double higher = 3e6, lower = 1e6;
    succeed(vsm_flat_plate_friction(5, {}, x.data(), &higher, fast.data()));
    succeed(vsm_flat_plate_friction(5, {}, x.data(), &lower, slow.data()));
    check((slow.array() > fast.array()).all(), "a lower Reynolds number has more friction");
    int nose;
    fast.maxCoeff(&nose);
    check(nose == 2, "friction is highest at the nose");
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

    vsm_live_polars *copy;
    succeed(vsm_copy_live_polars(live, &copy));
    succeed(vsm_deform_live_polars(live, nullptr));
    succeed(vsm_live_airfoils(live, airfoils.data()));
    check(airfoils == base, "live airfoils go back to those given");
    succeed(vsm_live_airfoils(copy, airfoils.data()));
    check_close(airfoils, julia.at("live_airfoils"), 1e-11, "a copy, deformed apart");
    vsm_free_live_polars(copy);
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

/// The lift and the quarter-chord moment, nose up, of the pressure `cp` on a closed contour.
Eigen::RowVector2d loads_of(const VectorXd &x, const VectorXd &y, const VectorXd &cp,
                            double alpha) {
    double along = 0, up = 0, moment = 0;
    for (int k = 0, n = x.size(); k < n; k++) {
        int next = (k + 1) % n;
        double pressure = (cp(k) + cp(next)) / 2;
        double force_x = -pressure * (y(next) - y(k)), force_y = pressure * (x(next) - x(k));
        along += force_x, up += force_y;
        moment += (y(k) + y(next)) / 2 * force_x - ((x(k) + x(next)) / 2 - 0.25) * force_y;
    }
    return {up * std::cos(alpha) - along * std::sin(alpha), moment};
}

void test_leadingfoil() {
    constexpr int N = VSM_INFLATABLE_NODES;
    vsm_inflatable_profile profile{0.1, 0.2, 0.1, -2, 0.2, 0.65};
    VectorXd alpha = std::numbers::pi / 180 * VectorXd{{-5, 5, 15, 22, 60}};
    MatrixXd polars(5, 4), cp(N, 5), cf(N, 5);
    VectorXd x(N), y(N), friction(N);
    vsm_sweep out{&polars(0, 0), &polars(0, 1), &polars(0, 2), &polars(0, 3),
                  x.data(),      y.data(),      cp.data(),     cf.data()};
    succeed(vsm_sweep_leadingfoil(&profile, 5e6, 5, alpha.data(), &out));
    check_close(polars.topLeftCorner(3, 3),
                MatrixXd{{-0.10242865, 0.0593004, 0.03607905},
                         {1.071059, 0.01684575, -0.09063102},
                         {1.96585613, 0.05074344, -0.08730754}},
                2e-6, "LeadingFoil.jl's coefficients");
    check(polars.col(3).head(3).minCoeff() > 0.9 && polars(4, 3) < 1e-6,
          "they are trusted where the network was trained");

    MatrixXd loads(4, 2);
    for (int i = 0; i < 4; i++) loads.row(i) = loads_of(x, y, cp.col(i), alpha(i));
    check_close(loads.col(0), polars.col(0).head(4), 0.02, "the lift of the pressure");
    check_close(loads.col(1), polars.col(2).head(4), 0.004, "the moment of the pressure");
    check(cp.col(4) == cp.col(3), "past the training the pressure is that at its last angle");
    double reynolds = 5e6;
    succeed(vsm_flat_plate_friction(N, {}, x.data(), &reynolds, friction.data()));
    check_close(cf, friction.replicate(1, 5), 1e-15, "the friction is a flat plate's");

    auto known = [](const vsm_inflatable_profile &asked, double reynolds) {
        int answer = -1;
        succeed(vsm_leadingfoil_knows(&asked, reynolds, &answer));
        return answer;
    };
    check(known(profile, 1e6) == 1, "an airfoil of the training is known");
    check(known(profile, 1e4) == 0, "but not in a flow far from the training");
    check(known({0.04, 0.2, 0.16, -2, 0.2, 0.65}, 5e6) == 0,
          "nor is a camber of four times the tube");

    check_refused(vsm_sweep_leadingfoil(&profile, 0, 1, alpha.data(), &out), "Reynolds number",
                  "a flow without a Reynolds number");
    profile.kappa = std::nan("");
    check_refused(vsm_sweep_leadingfoil(&profile, 1e6, 1, alpha.data(), &out), "finite",
                  "a profile without a camber");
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

    for (int i = 0; i < n; i++) {
        double alpha = angles(i, 0);
        if (std::abs(alpha) <= stall + 1e-9) continue;
        check(std::abs(found(i, 0) - 2 * std::cos(alpha) * std::pow(std::sin(alpha), 2)) < 1e-14
                  && std::abs(found(i, 1) - 2 * std::pow(std::sin(alpha), 3)) < 1e-14,
              "past stall an airfoil has the force of a flat plate");
    }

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
        Nodes drawn = read_nodes(reference + "/../test/airfoil_aero/data/test_airfoil.dat");
        test_fit_of_drawn_airfoil(drawn);
        test_normalisation();
        test_wrap(drawn);
        test_wrap_of_waves();
        test_crossings();
        test_surface_heights();
        test_slices(reference + "/../data");
        test_spread_stations();
        test_contours(julia);
        test_deflections(julia);
        test_tables(directory, julia);
        test_leadingfoil();
        test_polynomials(python);
        vsm_neuralfoil *network;
        succeed(vsm_load_neuralfoil(directory.c_str(), "xlarge", &network));
        test_symmetric_airfoil(network);
        test_live_polars(network, julia);
        test_live_airfoil(directory, network);
        test_friction();
        test_directions();
        vsm_free_neuralfoil(network);
        check_refused(vsm_load_neuralfoil(directory.c_str(), "huge", &network), "cannot open",
                      "a network that does not exist");
    } catch (const std::exception &error) {
        check(false, error.what());
    }
    return n_failed > 0;
}
