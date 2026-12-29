/// The vortices of wings: what a straight one, a horseshoe and a curved bound one induce, against
/// the equations of the thesis and stored numbers of the Python package 2.3.0, and what their
/// course on and behind a wing means for its loads.
#include <Eigen/Geometry>
#include <map>
#include <string>
#include <utility>

#include "airfoil/npz.hpp"
#include "checks.hpp"
#include "thesis.hpp"
#include "vortex_step_method.hpp"

namespace {

using thesis::Edges;
using thesis::PI;
using thesis::Spacing;
using thesis::straight_wing;
using thesis::swept_wing;
using thesis::Vector;
using thesis::vector_at;
using vortex_step_method::Body;
using vortex_step_method::Flight;
using vortex_step_method::Layout;
using vortex_step_method::Legs;
using vortex_step_method::Polar;
using vortex_step_method::Settings;
using vortex_step_method::Solution;
using vortex_step_method::Wing;

constexpr double ROUNDING = 1e-12;
constexpr double DEGREE = PI / 180;
constexpr vsm_directions NONE = {0, 0};
const Vector ORIGIN(0, 0, 0), ALONG(1, 0, 0);

/* ---- Straight vortices ---- */

Vector velocity_of(vsm_filament filament, const Vector &point, const Vector &start,
                   const Vector &end, double shape) {
    Vector velocity;
    checked(vsm_filament_velocity(filament, 1, NONE, point.data(), start.data(), end.data(),
                                  &shape, velocity.data()));
    return velocity;
}

/// Velocity of the vortex from the origin to (1, 0, 0), its core 0.01 long.
Vector bound_velocity(const Vector &point, double core = 0.01) {
    return velocity_of(VSM_BOUND, point, ORIGIN, ALONG, core);
}

/// Velocity of the wake from the origin along x in a flow of `speed` [m/s].
Vector wake_velocity(const Vector &point, double speed = 1) {
    return velocity_of(VSM_WAKE, point, ORIGIN, ALONG, speed);
}

/// Whether `velocity` at `point` goes round the x axis.
bool is_round_x(const Vector &velocity, const Vector &point) {
    Vector radial(0, point.y(), point.z());
    return velocity.allFinite() && velocity.norm() > 1e-8 && std::abs(velocity.x()) < 1e-10
           && std::abs(velocity.dot(radial)) < 1e-10;
}

void check_bound_vortices() {
    for (const Vector &point : {Vector(0.5, 1, 0), Vector(0.5, 1e6, 0), Vector(-2, 0.3, 1)})
        check((bound_velocity(point) - thesis::segment_velocity(point, ORIGIN, ALONG)).norm()
                  < ROUNDING,
              "a straight vortex follows the law of Biot and Savart");
    for (double place : {0.0, 0.5, 1.0})
        check(bound_velocity({place, 0, 0}).norm() == 0, "a vortex does not move itself");
    Vector far = velocity_of(VSM_BOUND, {5e5, 1, 0}, ORIGIN, {1e6, 0, 0}, 0.01);
    check(std::abs(far.x()) < 1e-8 && std::abs(far.y()) < 1e-8, "a long vortex has none along it");
    double at_core = thesis::segment_velocity({5e5, 1e4, 0}, ORIGIN, {1e6, 0, 0}).z();
    check(std::abs(far.z() * 1e4 / at_core - 1) < 1e-9, "inside its core it turns as a solid");
    check(bound_velocity({0.5, 1e6, 0}).norm() < ROUNDING, "a vortex is not felt far away");
    check((bound_velocity({0.5, 1, 0}) + bound_velocity({0.5, -1, 0})).norm() < ROUNDING
              && (bound_velocity({0.5, 0.01, 0}) + bound_velocity({0.5, -0.01, 0})).norm()
                     < ROUNDING,
          "a vortex turns the air the other way on its other side");
}

void check_the_core_of_a_bound_vortex() {
    for (double radius : {0.05, 0.15, 0.25})
        for (double angle : {0.3, 1.1, 2.2}) {
            Vector point(0.5, radius * std::cos(angle), radius * std::sin(angle));
            check(is_round_x(bound_velocity(point, 0.2), point),
                  "the air goes round a vortex inside and outside its core");
        }
    double inside = bound_velocity({0.5, 0.01 - 1e-5, 0}).norm();
    double at = bound_velocity({0.5, 0.01, 0}).norm();
    double outside = bound_velocity({0.5, 0.01 + 1e-5, 0}).norm();
    check(at > inside && at > outside, "the air is fastest at the radius of the core");
    check(at - inside < 1e-8 + 1e-3 * at && at - outside < 1e-8 + 1e-3 * at,
          "the velocity is continuous at the radius of the core");
}

void check_wake_vortices() {
    for (const Vector &point : {Vector(0.5, 0.5, 2), Vector(0, 1, 0), Vector(0, 1e6, 0)})
        check((wake_velocity(point) - thesis::wake_velocity(point, ORIGIN, ALONG)).norm()
                  < ROUNDING,
              "a wake follows the law of Biot and Savart");
    check((wake_velocity({0, 2, 0}, 1) - wake_velocity({0, 2, 0}, 10)).norm() < ROUNDING,
          "outside its core a wake does not depend on the speed");
    for (double place : {0.0, 0.5, 5.0})
        check(wake_velocity({place, 0, 0}, 10).norm() == 0, "a wake does not move itself");
    check((wake_velocity({0, 1, 0}) + wake_velocity({0, -1, 0})).norm() < ROUNDING,
          "a wake turns the air the other way on its other side");
}

void check_the_core_of_a_wake() {
    Vector point(0.5, 1e-4, 2e-4);
    check(is_round_x(wake_velocity(point, 0.01), point), "the air goes round a wake in its core");
    check(wake_velocity({0.5, 1e-10, 0}).allFinite(), "a wake has a velocity close to it");
    double radius = 4 * 1.25643 * 1.48e-5; // of Lamb and Oseen's core, as wide as the distance
    double inside = wake_velocity({0.5, radius * (1 - 1e-6), 0}).norm();
    double outside = wake_velocity({0.5, radius * (1 + 1e-6), 0}).norm();
    check(std::abs(inside / outside - 1) < 1e-5, "the velocity is continuous at a wake's core");
    // a quarter as far off the core, by the square root of the distance, is half as wide
    double deep = wake_velocity({0.5, radius / 4, 0}).norm();
    check(std::abs(deep / outside / 2 - 1) < 1e-5, "inside its core a wake is as fast as on it");
}

/* ---- Horseshoes ---- */

/// Velocity (3) per unit circulation of each of the panels at each point.
struct Induction {
    int n_points, n;
    Numbers numbers;

    Induction(int n_points, int n) : n_points(n_points), n(n), numbers(3 * n * n_points) {}

    Vector at(int point, int panel) const {
        Vector velocity;
        for (int axis = 0; axis < 3; axis++)
            velocity[axis] = numbers[(axis * n_points + point) * n + panel];
        return velocity;
    }
};

void check_three_horseshoes() {
    // bound vortices on x = 0 between y = 3, 1, -1 and -3, wakes along x
    Numbers le = {0, 3, 0, 0, 1, 0, 0, -1, 0, 0, -3, 0}, te = le;
    Numbers inflow = {1, 0, 0, 1, 0, 0, 1, 0, 0};
    for (int k = 0; k < 4; k++) te[3 * k] = 1;
    PanelArrays panels(le, te, 0, 0.75);
    double core = 1e-5;
    Induction induction(1, 3);
    checked(vsm_induction(VSM_WHOLE, 1, 3, NONE, ORIGIN.data(), &panels.view, inflow.data(), &core,
                          induction.numbers.data()));
    Numbers circulation = {5, 10, 2}, upward = {0.2653, -1.5915, 0.1061}, sum(3), all(3);
    for (int k = 0; k < 3; k++) {
        Numbers alone(3), found(3);
        alone[k] = circulation[k];
        checked(vsm_add_induced(1, 3, NONE, induction.numbers.data(), alone.data(), found.data()));
        checked(vsm_add_induced(1, 3, NONE, induction.numbers.data(), alone.data(), sum.data()));
        check(gap(found, {0, 0, upward[k]}) < 1e-4,
              "a horseshoe induces what is worked out by hand");
        Vector right(0, 1 - 2 * k, 0), left(0, 3 - 2 * k, 0), behind(100, 0, 0);
        Vector closed = velocity_of(VSM_TRAILED, ORIGIN, left, left + behind, 1)
                        + velocity_of(VSM_TRAILED, ORIGIN, right + behind, right, 1);
        check((circulation[k] * closed - Vector(0, 0, upward[k])).norm() < 1e-4,
              "so does one whose legs end far behind");
    }
    checked(vsm_add_induced(1, 3, NONE, induction.numbers.data(), circulation.data(), all.data()));
    check(gap(all, sum) < ROUNDING, "velocities add up and grow with the circulation");
}

/// The largest norm along an axis of what an induction is off that of the thesis for panels with
/// their wakes along `inflow`, at their control points or without the bound vortices at their
/// aerodynamic centres.
double off_the_thesis(const Edges &edges, const std::vector<Vector> &inflow, bool at_centre) {
    int n = edges.n_panels();
    PanelArrays panels(edges.le, edges.te);
    Numbers flow;
    for (const Vector &each : inflow) flow.insert(flow.end(), each.begin(), each.end());
    double core = 1e-20;
    Induction found(n, n);
    if (at_centre)
        checked(vsm_aero_centre_induction(n, 1, &n, NONE, &panels.view, 0.25, flow.data(), &core, 0,
                                          found.numbers.data()));
    else
        checked(vsm_induction(VSM_WITHOUT_OWN_2D, n, n, NONE, panels.view.control_point,
                              &panels.view, flow.data(), &core, found.numbers.data()));
    std::vector<thesis::Panel> rings = thesis::lay_panels(edges);
    Eigen::Array3d squares = Eigen::Array3d::Zero();
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            Vector point = at_centre ? rings[i].aero_centre : rings[i].control_point;
            Vector expected = thesis::ring_velocity(point, rings[k], inflow[k].normalized(),
                                                    !at_centre);
            if (i == k && !at_centre) expected -= thesis::line_velocity(point, rings[k]);
            squares += (found.at(i, k) - expected).array().square();
        }
    return std::sqrt(squares.maxCoeff());
}

void check_the_induction_of_an_elliptic_wing() {
    Edges edges = thesis::elliptical_wing(1, 2.36, 4, Spacing::cosine);
    double alpha = 5.7106 * DEGREE;
    std::vector<Vector> uniform(3, 20 * Vector(std::cos(alpha), 0, std::sin(alpha)));
    check(off_the_thesis(edges, uniform, false) < 1e-8,
          "the induction at the control points is that of the thesis");
    check(off_the_thesis(edges, uniform, true) < 1e-5,
          "the induction at the aerodynamic centres is that of the thesis");
}

/* ---- Wakes ---- */

/// A wing of the chord 1 around an arc of 110 degrees.
Edges arc_wing(int n) { return thesis::curved_wing(1, 55 * DEGREE, 4, n + 1, Spacing::linear); }

/// The panels between the sections of `edges`, all with one polar.
Wing wing_of(const Edges &edges, const Polar &polar = Polar::inviscid(),
             const Vector &spanwise = {0, 1, 0}) {
    std::vector<vortex_step_method::Section> sections;
    for (int k = 0; k <= edges.n_panels(); k++) {
        const double *le = &edges.le[3 * k], *te = &edges.te[3 * k];
        sections.push_back({{le[0], le[1], le[2]}, {te[0], te[1], te[2]}, polar});
    }
    return Wing(sections, {.n_panels = edges.n_panels(), .spacing = VSM_SPLIT,
                           .spanwise = {spanwise.x(), spanwise.y(), spanwise.z()}});
}

/// Settings that solve down to rounding.
Settings closely() {
    Settings settings;
    settings.loops.loop = VSM_NEWTON;
    settings.loops.tolerance = 1e-12;
    return settings;
}

Solution solved(const Body &body, const Flight &flight) {
    Solution found = vortex_step_method::solve(body, flight, closely());
    check(found.converged(), "a wing in attached flow is solved");
    return found;
}

/// The inflow of panels in a wind of 10 m/s at 5 degrees that turn at `yaw_rate` about the origin.
std::vector<Vector> turning_inflow(const PanelArrays &panels, double yaw_rate) {
    std::vector<Vector> inflow;
    for (int k = 0; k < panels.size(); k++)
        inflow.push_back(10 * Vector(std::cos(5 * DEGREE), 0, std::sin(5 * DEGREE))
                         - Vector(0, 0, yaw_rate).cross(vector_at(panels.view.control_point, k)));
    return inflow;
}

/// The yawing moment and circulation of a wing that turns at `yaw_rate`, its wakes along the
/// inflow of each panel or all along the mean one.
std::pair<double, Numbers> loads_with_wakes(double yaw_rate, bool along_mean) {
    constexpr int N = 12;
    Edges edges = straight_wing(N);
    PanelArrays panels(edges.le, edges.te);
    Numbers flow, wakes;
    std::vector<Vector> inflow = turning_inflow(panels, yaw_rate);
    Vector mean = ORIGIN;
    for (const Vector &each : inflow) mean += each / N;
    for (const Vector &each : inflow) {
        flow.insert(flow.end(), each.begin(), each.end());
        wakes.insert(wakes.end(), (along_mean ? mean : each).begin(),
                     (along_mean ? mean : each).end());
    }
    Settings settings = closely();
    vsm_wing_settings with = settings.view();
    Induction induction(N, N);
    checked(vsm_induction(VSM_WITHOUT_OWN_2D, N, N, NONE, panels.view.control_point, &panels.view,
                          wakes.data(), &settings.core_fraction, induction.numbers.data()));
    Numbers circulation(N), alpha(N), speed(N), velocity = flow, moment(3);
    vsm_circulation_report report;
    Body({wing_of(edges)}).view([&](const vsm_wings &wings) {
        vsm_wing_flow wing = {induction.numbers.data(), flow.data(), panels.view.x, panels.view.z,
                              panels.view.chord, panels.view.width, wings.polars, nullptr};
        checked(vsm_solve_circulation(N, NONE, &wing, &with.loops, circulation.data(),
                                      alpha.data(), speed.data(), &report));
        checked(vsm_add_induced(N, N, NONE, induction.numbers.data(), circulation.data(),
                                velocity.data()));
        Vector wind = turning_inflow(panels, 0)[0], rates(0, 0, yaw_rate);
        vsm_onset onset = {1, wind.data(), rates.data(), ORIGIN.data(), nullptr, nullptr};
        vsm_wing_state state = {circulation.data(), alpha.data(), speed.data(), velocity.data()};
        vsm_wing_loads loads = {};
        loads.total_moment = moment.data();
        checked(vsm_load_wings(NONE, &wings, &onset, &with, &state, &loads));
    });
    check(report.converged, "a wing is solved with wakes of its own");
    return {moment[2], circulation};
}

/// The largest difference of two circulations over the largest of the second.
double relative_gap(const Numbers &one, const Numbers &other) {
    return gap(one, other) / *std::max_element(other.begin(), other.end());
}

void check_wakes_along_the_inflow_of_each_panel() {
    Edges edges = straight_wing(12);
    std::vector<Vector> turning = turning_inflow(PanelArrays(edges.le, edges.te), 0.3);
    double angle = std::acos(turning.front().normalized().dot(turning.back().normalized()));
    check(angle > 0.5 * DEGREE && off_the_thesis(edges, turning, false) < 1e-8,
          "the wake of each panel follows its own inflow");

    auto [steady_moment, steady] = loads_with_wakes(0, false);
    check(relative_gap(steady, loads_with_wakes(0, true).second) < ROUNDING,
          "in one wind the wakes follow the mean inflow");
    auto [moment, circulation] = loads_with_wakes(0.3, false);
    auto [mean_moment, mean_circulation] = loads_with_wakes(0.3, true);
    check(relative_gap(circulation, mean_circulation) > 1e-4,
          "of a turning wing they do not, which changes its circulation");
    check(std::abs(moment / mean_moment - 1) < 0.1, "but its yawing moment only a little");
    Flight flight = {.speed = 10, .alpha = 5 * DEGREE, .rates = {0, 0, 0.3}};
    check(relative_gap(solved(Body({wing_of(edges)}), flight).circulation, circulation) < 1e-9,
          "a solve lets each wake follow its own inflow");

    PanelArrays panels(edges.le, edges.te);
    Numbers still(36, 1.0), out(3 * 12 * 12);
    std::fill_n(&still[3], 3, 0.0);
    double core = 0.05;
    check(vsm_induction(VSM_WHOLE, 12, 12, NONE, panels.view.control_point, &panels.view,
                        still.data(), &core, out.data()) == -1,
          "a panel without inflow, which has no wake, is refused");
}

/* ---- Curved bound vortices ---- */

/// What the shape of the bound vortex adds to the flow at the aerodynamic centres of a wing in a
/// flow of 20 m/s along its chords.
Induction shape_of(const Edges &edges) {
    int n = edges.n_panels();
    PanelArrays panels(edges.le, edges.te);
    Numbers inflow = panels.arrays[0];
    for (double &number : inflow) number *= 20;
    double core = 0.05;
    Induction found(n, n);
    checked(vsm_curved_bound_induction(n, NONE, &panels.view, inflow.data(), 0.25, &core, 0,
                                       nullptr, nullptr, found.numbers.data()));
    return found;
}

double largest(const Numbers &numbers) { return gap(numbers, Numbers(numbers.size())); }

/// The same wing turned by `turn` about the origin.
Edges turned(Edges edges, const Eigen::Matrix3d &turn) {
    for (Numbers *edge : {&edges.le, &edges.te})
        for (size_t k = 0; k < edge->size(); k += 3) {
            Eigen::Map<Vector> point(&(*edge)[k]);
            point = turn * Vector(point);
        }
    return edges;
}

void check_the_shape_of_the_bound_vortex() {
    check(largest(shape_of(straight_wing(20)).numbers) < 1e-9,
          "a straight bound vortex adds nothing at itself");
    check(largest(shape_of(arc_wing(20)).numbers) > 1e-3, "a curved one does");
    Eigen::Matrix3d turn = Eigen::AngleAxisd(5 * DEGREE, Vector::UnitY()).toRotationMatrix();
    Induction plain = shape_of(arc_wing(16)), found = shape_of(turned(arc_wing(16), turn));
    double off = 0;
    for (int i = 0; i < 16; i++)
        for (int k = 0; k < 16; k++)
            off = std::max(off, (found.at(i, k) - turn * plain.at(i, k)).cwiseAbs().maxCoeff());
    check(off < ROUNDING, "what a curved bound vortex adds turns with the wing");
}

void check_the_strips_of_a_thin_airfoil(const std::map<std::string, Eigen::MatrixXd> &reference) {
    for (int count : {24, 5}) {
        Eigen::VectorXd place(count), share(count);
        checked(vsm_chord_strips(count, place.data(), share.data()));
        std::string strips = "strips/" + std::to_string(count);
        auto off = [&](const Eigen::VectorXd &found, const std::string &name) {
            Eigen::ArrayXd expected = reference.at(strips + name).col(0).array();
            return (found.array() / expected - 1).abs().maxCoeff();
        };
        check(off(place, "/x") < 1e-14 && off(share, "/w") < 1e-14,
              "the strips of a thin airfoil are those of the Python package 2.3.0");
        check(std::abs(share.sum() - 1) < ROUNDING && std::abs(share.dot(place) - 0.25) < ROUNDING,
              "their vorticity adds up to 1 about the quarter chord");
    }
}

void check_the_shape_against_the_python_package(
    const std::map<std::string, Eigen::MatrixXd> &reference) {
    for (std::string wing : {"arc", "arc_forward", "swept_few_strips", "swept_forward_other_centre",
                             "swept_off_the_bound", "one_panel"}) {
        auto given = [&](const char *name) { return reference.at(wing + "/" + name); };
        Eigen::MatrixXd bound_1 = given("bound_point_1"), bound_2 = given("bound_point_2");
        int n = int(bound_1.rows());
        // the library's panels run from the second point of each to the first of the next
        bool runs_back = n > 1 && (bound_1.row(0) - bound_2.row(1)).norm()
                                      < (bound_2.row(0) - bound_1.row(1)).norm();
        auto place = [&](int k) { return runs_back ? n - 1 - k : k; };
        PanelArrays panels(n);
        Numbers inflow(3 * n);
        auto fill = [&](double *into, const Eigen::MatrixXd &rows) {
            for (int k = 0; k < n; k++)
                for (int axis = 0; axis < rows.cols(); axis++)
                    into[rows.cols() * place(k) + axis] = rows(k, axis);
        };
        Eigen::MatrixXd span = bound_1 - bound_2;
        fill(panels.view.x, given("chord_dir")), fill(panels.view.y, span.rowwise().normalized());
        fill(panels.view.chord, given("chords")), fill(panels.view.width, span.rowwise().norm());
        fill(panels.view.aero_centre, given("eval_points"));
        fill(panels.view.bound_1, bound_1), fill(panels.view.bound_2, bound_2);
        fill(panels.view.te_1, given("TE_point_1")), fill(panels.view.te_2, given("TE_point_2"));
        fill(inflow.data(), given("va_norm") * Eigen::RowVector3d(1, 0, 0));
        Eigen::MatrixXd strip = given("strip_x"), share = given("strip_w");
        double core = given("core_radius_fraction")(0), centre = given("ac_fraction")(0);
        Induction found(n, n);
        checked(vsm_curved_bound_induction(n, NONE, &panels.view, inflow.data(), centre, &core,
                                           int(strip.size()), strip.data(), share.data(),
                                           found.numbers.data()));
        Eigen::MatrixXd expected = given("correction"); // the axes below each other
        bool holds = expected.rows() == 3 * n && expected.cols() == n;
        for (int axis = 0; holds && axis < 3; axis++)
            for (int i = 0; i < n; i++)
                for (int k = 0; k < n; k++) {
                    double number = expected(axis * n + i, k);
                    holds &= std::abs(found.at(place(i), place(k))[axis] - number)
                             <= 1e-13 + 1e-9 * std::abs(number);
                }
        check(holds, ("the bound vortex adds what it does in the Python package 2.3.0: " + wing)
                         .c_str());
    }
}

void check_against_the_python_package() {
    auto reference = vsm::read_npz(std::string(VSM_TESTS)
                                   + "/BodyAerodynamics/data/curved_bound_reference.npz");
    check_the_strips_of_a_thin_airfoil(reference);
    check_the_shape_against_the_python_package(reference);
}

/// The drag on a wing of a thin airfoil over that of its far wake.
double drag_over_that_of_the_wake(const Edges &edges, const Flight &flight,
                                  const Layout &layout = {}) {
    Solution found = solved(Body({wing_of(edges)}, layout), flight);
    return found.drag / found.induced_drag;
}

void check_the_drag_of_the_far_wake() {
    Flight steady = {.speed = 20, .alpha = 5 * DEGREE}, steep = {.speed = 10, .alpha = 8 * DEGREE};
    check(std::abs(drag_over_that_of_the_wake(straight_wing(40), steady) - 1) < 2e-3,
          "a straight wing has the drag of its far wake");
    std::map<int, double> ratio;
    for (int n : {20, 40, 80}) {
        ratio[n] = drag_over_that_of_the_wake(arc_wing(n), steep);
        check(std::abs(ratio[n] - 1) < 1e-2, "so has a curved one, however fine its panels");
    }
    check(std::abs(ratio[80] - ratio[40]) < 3e-3, "its drag does not depend on the panels");
}

/* ---- Legs on the wing ---- */

void check_loads_whichever_way_ribs_are_drawn() {
    Flight flight = {.speed = 20, .alpha = 5 * DEGREE};
    Solution straight = solved(Body({wing_of(straight_wing(20))}), flight);
    Wing skewed = wing_of(straight_wing(20, 0.4));
    for (Legs legs : {Legs::square, Legs::downstream}) {
        Solution found = solved(Body({skewed}, {.legs = legs}), flight);
        check(std::abs(found.lift / straight.lift - 1) < 1e-6
                  && std::abs(found.drag / straight.drag - 1) < 1e-5,
              "legs that do not follow the ribs carry the same however those are drawn");
        if (legs == Legs::square)
            check(std::abs(found.drag / found.induced_drag - 1) < 1e-3,
                  "a wing with skewed ribs has the drag of its far wake");
    }
    check(std::abs(solved(Body({skewed}), flight).drag / straight.drag - 1) > 5e-3,
          "legs along skewed ribs change the drag");
}

void check_a_kinked_wing_with_square_legs() {
    Flight flight = {.speed = 20, .alpha = 5 * DEGREE};
    double ratio = drag_over_that_of_the_wake(thesis::kinked_wing(40, 30 * DEGREE), flight,
                                              {.legs = Legs::square});
    check(0.9 < ratio && ratio < 1.1, "a kinked wing has about the drag of its far wake");
}

/* ---- Several wings, and wings turned ---- */

/// A polar that is not linear in the angle.
Polar curved_polar() {
    Polar polar;
    for (int k = 0; k <= 25; k++) {
        double alpha = (2 * k - 20) * DEGREE;
        polar.alpha.push_back(alpha);
        polar.cl.push_back(2 * PI * std::sin(alpha) * std::cos(alpha));
        polar.cd.push_back(0.01 + 0.1 * alpha * alpha);
        polar.cm.push_back(-0.05 + 0.02 * alpha);
    }
    return polar;
}

/// The flight of a body in `wind` that turns at `rates` about the origin.
Flight flight_in(const Vector &wind, const Vector &rates) {
    return {.speed = wind.norm(), .alpha = std::atan2(wind.z(), wind.x()),
            .beta = std::asin(wind.y() / wind.norm()), .rates = {rates.x(), rates.y(), rates.z()}};
}

const Vector WIND(15 * std::cos(8 * DEGREE), 1, 15 * std::sin(8 * DEGREE)), RATES(0.1, 0.2, 0.3);

double relative_off(const vortex_step_method::Vector &found, const Vector &expected) {
    return (vector_at(found.data(), 0) - expected).norm() / expected.norm();
}

void check_a_turned_wing() {
    Eigen::Matrix3d turn =
        Eigen::AngleAxisd(0.7, Vector(0.2, -0.5, 1).normalized()).toRotationMatrix();
    Solution plain = solved(Body({wing_of(swept_wing(12), curved_polar())}),
                            flight_in(WIND, RATES));
    Wing wing = wing_of(turned(swept_wing(12), turn), curved_polar(), turn * Vector::UnitY());
    Solution found = solved(Body({wing}), flight_in(turn * WIND, turn * RATES));
    check(relative_off(found.force, turn * vector_at(plain.force.data(), 0)) < 1e-9
              && relative_off(found.moment, turn * vector_at(plain.moment.data(), 0)) < 1e-9,
          "a turned wing in a turned inflow carries the turned load");
}

/// The norm of the difference of two lists of numbers over that of the second.
double relative_off(const Numbers &one, const Numbers &other) {
    auto as_column = [](const Numbers &of) {
        return Eigen::Map<const Eigen::VectorXd>(of.data(), of.size());
    };
    return (as_column(one) - as_column(other)).norm() / as_column(other).norm();
}

/// `one` and then `other`.
Numbers joined(Numbers one, const Numbers &other) {
    one.insert(one.end(), other.begin(), other.end());
    return one;
}

void check_wings_far_apart() {
    Flight flight = flight_in(WIND, ORIGIN);
    Wing wing = wing_of(swept_wing(12), curved_polar());
    Solution alone = solved(Body({wing}), flight);
    Wing far = wing_of(swept_wing(12, {0, 1e5, 0}), curved_polar());
    Solution pair = solved(Body({wing, far}), flight);
    check(relative_off(pair.force, 2 * vector_at(alone.force.data(), 0)) < 1e-8
              && relative_off(pair.panel_force, joined(alone.panel_force, alone.panel_force))
                     < 1e-8,
          "wings far apart do not feel each other");
    check(std::abs(pair.induced_drag / alone.induced_drag / 2 - 1) < 1e-8,
          "nor do their far wakes");
}

void check_wings_in_any_order() {
    Flight flight = flight_in(WIND, RATES);
    Wing front = wing_of(swept_wing(12), curved_polar());
    Wing tail = wing_of(swept_wing(6, {5, 0.3, 0.4}), curved_polar());
    Solution found = solved(Body({front, tail}), flight);
    Solution swapped = solved(Body({tail, front}), flight);
    check(relative_off(swapped.force, vector_at(found.force.data(), 0)) < 1e-9
              && relative_off(swapped.moment, vector_at(found.moment.data(), 0)) < 1e-9,
          "wings may come in any order");
    auto front_last = [](const Numbers &of, int size) {
        return joined(Numbers(of.begin() + 12 * size, of.end()),
                      Numbers(of.begin(), of.begin() + 12 * size));
    };
    check(relative_off(swapped.alpha, front_last(found.alpha, 1)) < 1e-9
              && relative_off(swapped.panel_force, front_last(found.panel_force, 3)) < 1e-9,
          "each wing keeps its own flow and loads");
    double lift = 0;
    for (int k = 12; k < 18; k++) lift += found.panel_force[3 * k + 2];
    check(lift < 0.95 * solved(Body({tail}), flight).force[2],
          "a wing behind another flies in its downwash");
    check(std::isnan(found.induced_drag), "no far wake lies behind a body that turns");
}

void check_the_far_wake_of_two_wings() {
    Edges behind = straight_wing(40);
    for (Numbers *edge : {&behind.le, &behind.te})
        for (int k = 0; k <= 40; k++) (*edge)[3 * k] += 6, (*edge)[3 * k + 2] += 1;
    Wing front = wing_of(straight_wing(40));
    Flight flight = {.speed = 10, .alpha = 5 * DEGREE};
    Solution pair = solved(Body({front, wing_of(behind)}), flight);
    check(std::abs(pair.induced_drag / pair.drag - 1) < 1e-3,
          "the wakes of two wings carry their induced drag");
    check(pair.induced_drag > 2.2 * solved(Body({front}), flight).induced_drag,
          "a wing in the downwash of another has more drag");
}

/* ---- Cables ---- */

constexpr int N_CABLES = 4;

/// The forces (3, cables) on four cables from the origin up to a wing in air of the density `rho`
/// where the body turns at `rates` in a wind of 15 m/s at 6 degrees.
Numbers cable_forces(const Vector &rates, double rho = 1.225) {
    Edges edges;
    for (double y : thesis::spread(4, 13, Spacing::linear)) edges.add({0, y, 6}, {1.2, y, 6});
    Layout layout;
    for (double y : {-3, -1, 1, 3}) layout.cables.push_back({{0, 0, 0}, {0, y, 6}, 0.004});
    Settings settings = closely();
    settings.rho = rho;
    vsm_wing_settings with = settings.view();
    double speed = 15, alpha = 6 * DEGREE, beta = 0;
    Numbers wind(3), circulation(12), angle(12), fast(12), velocity(36);
    Numbers force(3 * N_CABLES), point(3 * N_CABLES);
    checked(vsm_wind(NONE, &speed, &alpha, &beta, wind.data()));
    vsm_onset onset = {1, wind.data(), rates.data(), ORIGIN.data(), nullptr, nullptr};
    vsm_wing_state state = {circulation.data(), angle.data(), fast.data(), velocity.data()};
    vsm_wing_loads loads = {};
    loads.cable_force = force.data(), loads.cable_point = point.data();
    vsm_circulation_report report;
    Body({wing_of(edges)}, layout).view([&](const vsm_wings &wings) {
        checked(vsm_solve_wings(NONE, &wings, &onset, &with, &state, &loads, &report));
    });
    check(gap(point, {0, -1.5, 3, 0, -0.5, 3, 0, 0.5, 3, 0, 1.5, 3}) < ROUNDING,
          "the force on a cable acts in its middle");
    return force;
}

/// The forces on the same cables in the inflow at their middles.
Numbers expected_cable_forces(const Vector &rates) {
    Vector wind = 15 * Vector(std::cos(6 * DEGREE), 0, std::sin(6 * DEGREE));
    Numbers lower(3 * N_CABLES), upper, inflow, diameter(N_CABLES, 0.004), force(3 * N_CABLES);
    for (double y : {-3, -1, 1, 3}) {
        Vector met = wind - rates.cross(Vector(0, y / 2, 3));
        upper.insert(upper.end(), {0, y, 6});
        inflow.insert(inflow.end(), met.begin(), met.end());
    }
    double rho = 1.225;
    checked(vsm_cable_drag(N_CABLES, NONE, lower.data(), upper.data(), diameter.data(),
                           inflow.data(), 1.1, 0.01, &rho, force.data()));
    return force;
}

void check_the_inflow_of_cables() {
    Vector turning(0, 0.1, -0.6);
    for (const Vector &rates : {turning, ORIGIN})
        check(relative_off(cable_forces(rates), expected_cable_forces(rates)) < ROUNDING,
              "each cable meets the inflow at its own middle");
    check(relative_off(cable_forces(turning), expected_cable_forces(ORIGIN)) > 1e-3,
          "which of a turning body is not the wind");
    Numbers heavy = cable_forces(turning, 2.45), light = cable_forces(turning);
    for (double &number : light) number *= 2;
    check(relative_off(heavy, light) < 1e-9, "the force on a cable grows with the density");
}

} // namespace

int main() {
    return run({check_bound_vortices, check_the_core_of_a_bound_vortex, check_wake_vortices,
                check_the_core_of_a_wake, check_three_horseshoes,
                check_the_induction_of_an_elliptic_wing, check_wakes_along_the_inflow_of_each_panel,
                check_the_shape_of_the_bound_vortex, check_against_the_python_package,
                check_the_drag_of_the_far_wake, check_loads_whichever_way_ribs_are_drawn,
                check_a_kinked_wing_with_square_legs, check_a_turned_wing, check_wings_far_apart,
                check_wings_in_any_order, check_the_far_wake_of_two_wings,
                check_the_inflow_of_cables});
}
