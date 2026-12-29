/// Wings solved as a whole against the answers of the packages before this one, and what a solve
/// has to give whatever its loop, its units and the frame it is in.
#include <functional>

#include "airfoil/npz.hpp"
#include "flown.hpp"
#include "thesis.hpp"

namespace {

const std::string V3 = VSM_DATA "/TUDELFT_V3_KITE/CAD_derived_geometry/";

// ---- Answers of the Python package 2.3.0 ----

Polar rounded_polar() {
    Polar polar;
    for (int k = -10; k <= 15; k++) {
        double alpha = 2 * k * DEGREE;
        polar.alpha.push_back(alpha), polar.cm.push_back(-0.05 + 0.02 * alpha);
        polar.cl.push_back(2 * PI * std::sin(alpha) * std::cos(alpha));
        polar.cd.push_back(0.01 + 0.1 * alpha * alpha);
    }
    return polar;
}

/// A swept, tapered, twisted wing with anhedral.
Wing swept_wing() {
    std::vector<Section> sections;
    for (double y : {5.0, 2.0, 0.0, -2.0, -5.0}) {
        Vector le = {0.3 * std::abs(y), y, -0.015 * y * y};
        Vector te = {le[0] + 1.5 - 0.1 * std::abs(y), y, le[2] + 0.02 * std::abs(y)};
        sections.push_back({le, te, rounded_polar()});
    }
    return Wing(sections, {.n_panels = 12});
}

/// The elliptic wing of the thesis.
Body elliptic_wing() {
    auto edges = thesis::elliptical_wing(1, 15.709, 40, thesis::Spacing::cosine);
    return Body({wing_between(edges.le, edges.te, straight_polar())});
}

/// tests/data/solver_reference.csv, by reference/solver_reference.py, holds them.
void check_the_python_package() {
    static const Stored stored(VSM_TESTS "/data/solver_reference.csv");
    const Wind straight = {{15 * std::cos(8 * DEGREE), 1, 15 * std::sin(8 * DEGREE)}};
    const Wind turning = {straight.velocity, {0.1, 0.2, 0.3}, {0.3, 0, -0.1}};
    const Wind stalled = Wind::at(10, 21 * DEGREE);
    Settings settings = {.moment_point = {0.3, 0, -0.1}};
    settings.loops.tolerance = 1e-11, settings.loops.max_iterations = 50000;
    settings.loops.relaxation = 0.03;
    auto compare = [&](const std::string &name, const Body &body, const Wind &wind,
                       const Settings &with) {
        Flown found = fly(body, wind, with);
        auto same = [&](const char *quantity, const Numbers &own, double least = 0) {
            const Numbers &expected = stored(name, quantity);
            check(within(own, expected, std::max(least, 1e-9 * largest(expected))),
                  (name + ": " + quantity).c_str());
        };
        check(found.report.converged, name.c_str());
        same("force", found.total_force), same("moment", found.total_moment);
        same("gamma_distribution", found.circulation), same("alpha_at_ac", found.direction);
        same("F_distribution", found.force);
        if (with.with_leg_forces) same("F_attached_trailed_distribution", found.leg_force);
        else check(largest(found.leg_force) == 0, "no forces on the legs where they are off");
        if (body.layout.cables.size()) same("bridle_line_forces", found.cable_force);
        if (name == "straight flight") same("drag_induced_trefftz", found.induced_drag);
    };
    Body body({swept_wing()}), stalling({plate(stalling_polar(), 4, {.n_panels = 4})});
    compare("rib legs", body, turning, settings);
    compare("perpendicular legs", Body({swept_wing()}, {.legs = Legs::square}), turning, settings);
    compare("streamwise legs", Body({swept_wing()}, {.legs = Legs::downstream}), turning,
            settings);
    compare("straight flight", body, straight, settings);
    compare("another control point", Body({swept_wing()}, {.control_point = 0.8}), turning,
            settings);
    compare("bridle lines",
            Body({swept_wing()}, {.cables = {{{0.3, 0.1, -4}, {0.5, 1, -0.2}, 0.004},
                                             {{0.3, -0.1, -4}, {0.5, -1, -0.2}, 0.006}}}),
            turning, settings);
    Settings other = settings;
    other.loops.at_aero_centre = 1;
    compare("lifting line", body, turning, other);
    other = settings, other.with_span_friction = true;
    compare("friction along the span", body, turning, other);
    other = settings, other.turns_at_aero_centre = false;
    compare("forces turned at the control points", body, turning, other);
    Settings plain = other;
    plain.with_leg_forces = false;
    compare("plain forces", body, turning, plain);
    compare("stalled plate", stalling, stalled, settings);
    compare("stalled plate with plain forces", stalling, stalled, plain);
    other = settings, other.core_fraction = 1e-20, other.moment_point = {0, 1, 0};
    other.with_leg_forces = false;
    compare("elliptic wing", elliptic_wing(), Wind::at(20, 5 * DEGREE), other);
}

/// A wing between the edges of `sections`, whose area is what its coefficients are over.
Body body_of(const std::vector<Section> &sections, int n_panels) {
    Numbers le, te;
    for (const Section &section : sections)
        le.insert(le.end(), section.le.begin(), section.le.end()),
            te.insert(te.end(), section.te.begin(), section.te.end());
    Body body({Wing(sections, {.n_panels = n_panels})});
    Vector up = {0, 0, 1};
    checked(vsm_wing_area(int(sections.size()), {0, 0}, le.data(), te.data(), up.data(),
                          &body.area));
    return body;
}

/// A wing of 16 panels with unit chords along x behind the leading edge `at` shares from -1 to 1.
Body unit_chords(const std::function<Vector(double)> &at) {
    Polar polar = {range(-25 * DEGREE, 25 * DEGREE, 100), {}, {}, {}};
    for (double alpha : polar.alpha) {
        polar.cl.push_back(2 * PI * alpha), polar.cd.push_back(0.01 + 0.05 * alpha * alpha);
        polar.cm.push_back(-0.1 - 0.02 * alpha);
    }
    std::vector<Section> sections;
    for (double place : range(-1, 1, 16)) {
        Vector le = at(place);
        sections.push_back({le, {le[0] + 1, le[1], le[2]}, polar});
    }
    return body_of(sections, 16);
}

/// The sections of the TU Delft V3 kite, with their polars at angles half a degree apart.
std::vector<Section> v3_sections() {
    std::map<int, Polar> polars;
    std::vector<Section> sections;
    for (const Numbers &row : rows_of(V3 + "aero_geometry_CAD_CFD_polars.yaml")) {
        int id = int(row[0]);
        if (!polars.count(id)) {
            Polar given = Polar::read(V3 + "2D_polars_CFD/" + std::to_string(id) + ".csv");
            Polar &own = polars[id] = {range(-10 * DEGREE, 31 * DEGREE, 82), {}, {}, {}};
            for (double alpha : own.alpha) {
                own.cl.push_back(between(given.alpha, given.cl, alpha));
                own.cd.push_back(between(given.alpha, given.cd, alpha));
                own.cm.push_back(between(given.alpha, given.cm, alpha));
            }
        }
        sections.push_back({{row[1], row[2], row[3]}, {row[4], row[5], row[6]}, polars[id]});
    }
    return sections;
}

/// The wind of angles [deg] as the commit of the reference took it, not quite of the length
/// `speed`.
Wind recorded_wind(double speed, double alpha, double beta) {
    alpha *= DEGREE, beta *= DEGREE;
    return {{speed * std::cos(alpha) * std::cos(beta), speed * std::sin(beta),
             speed * std::sin(alpha)}};
}

/// Every number equals that of the Vortex-Step-Method at its commit 1201f6f to round-off, but for
/// lift, drag and side force: there the sums of those of each panel in its own inflow, which are
/// not of the total where the inflows differ. What vanishes by symmetry is compared with what
/// cancels in it. BodyAerodynamics/panel_kernel_cases.py wrote the file.
void check_the_commit_of_the_kernels() {
    static const auto stored =
        vsm::read_npz(VSM_TESTS "/BodyAerodynamics/data/panel_kernel_reference.npz");
    struct Case {
        std::string name;
        Body body;
        Wind wind;
        Settings settings = {};
    };
    Body straight = unit_chords([](double at) { return Vector{0, 4 * at, 0}; });
    Body swept = unit_chords([](double at) {
        return Vector{std::tan(30 * DEGREE) * std::abs(4 * at), 4 * at, 0};
    });
    Body arc = unit_chords([](double at) {
        return Vector{0, 4 * std::sin(55 * DEGREE * at), 4 * std::cos(55 * DEGREE * at)};
    });
    Body kite = body_of(v3_sections(), 20);
    Wind onto_kite = recorded_wind(10, 8, 3), yawing = onto_kite;
    yawing.rates = {0, 0, 0.4};
    for (Case own : {Case{"straight", straight, Wind::at(20, 5 * DEGREE)},
                     Case{"swept", swept, recorded_wind(15, 6, 2)},
                     Case{"arc", arc, Wind::at(10, 8 * DEGREE)}, Case{"v3", kite, onto_kite},
                     Case{"v3_viscous_noAT", kite, onto_kite,
                          {.with_leg_forces = false, .with_span_friction = true}},
                     Case{"v3_yaw_rate", kite, yawing, {.moment_point = {0.1, 0, 0.5}}}})
        for (bool corrected : {true, false}) {
            std::string prefix = own.name + (corrected ? "|True|" : "|False|");
            own.settings.turns_at_aero_centre = corrected;
            own.settings.loops.tolerance = 1e-10;
            Flown found = fly(own.body, own.wind, own.settings);
            check(found.report.converged, (prefix + "converged").c_str());
            auto numbers = [&](const std::string &key) { // rows one after the other
                Eigen::MatrixXd rows = stored.at(prefix + key).transpose();
                return Numbers(rows.data(), rows.data() + rows.size());
            };
            auto cancelling = [&](const std::string &key) { // the sum of the sizes along an axis
                return stored.at(prefix + key).cwiseAbs().colwise().sum().maxCoeff();
            };
            double force = cancelling("F_distribution"), moment = cancelling("M_distribution");
            double other = std::max(std::abs(numbers("cl")[0]), std::abs(numbers("cd")[0]));
            auto same = [&](const std::string &key, const Numbers &own_numbers,
                            const Numbers &expected, double scale) {
                bool none = expected.size() && std::isnan(expected[0]);
                bool holds = none ? std::isnan(own_numbers.at(0)) // one for all three of a point
                                  : within(own_numbers, expected,
                                           1e-12 * std::max(largest(expected), 1e-3 * scale));
                check(holds, (prefix + key).c_str());
            };
            auto stays = [&](const std::string &key, const Numbers &own_numbers, double scale) {
                same(key, own_numbers, numbers(key), scale);
            };
            for (int axis = 0; axis < 3; axis++) {
                std::string along(1, "xyz"[axis]);
                stays("F" + along, {found.total_force[axis]}, force);
                stays("M" + along, {found.total_moment[axis]}, moment);
                stays("cm" + along, {found.moment_coefficient[axis]}, other);
            }
            double pressure = 0.5 * 1.225 * dot(found.wind.data(), found.wind.data());
            double load = pressure * own.body.area;
            Numbers parts = {found.lift[0], found.drag[0], found.side[0]};
            Numbers expected = {numbers("lift")[0], numbers("drag")[0], numbers("side")[0]};
            if (own.name == "v3_yaw_rate") {
                Numbers total = {numbers("Fx")[0], numbers("Fy")[0], numbers("Fz")[0]};
                Numbers along = numbers("va_ref");
                along = times(1 / std::sqrt(dot(along.data(), along.data())), along);
                double across = std::hypot(along[0], along[2]);
                Numbers up = {-along[2] / across, 0, along[0] / across};
                expected = {dot(up.data(), total.data()), dot(along.data(), total.data()),
                            dot(cross(up.data(), along.data()).data(), total.data())};
            }
            for (int k = 0; k < 3; k++) {
                std::string name = std::vector<std::string>{"lift", "drag", "side"}[k];
                same(name, {parts[k]}, {expected[k]}, force);
                same("c" + name.substr(0, 1), {parts[k] / load}, {expected[k] / load}, other);
            }
            stays("drag_induced_trefftz", found.induced_drag, force);
            stays("F_distribution", found.force, force);
            if (own.settings.with_leg_forces)
                stays("F_attached_trailed_distribution", found.leg_force, force);
            stays("M_distribution", found.moment, moment);
            stays("cl_distribution", found.own_lift, other);
            stays("cd_distribution", found.own_drag, other);
            stays("cs_distribution", found.own_side, other);
            stays("cm_panel_dist", found.cm, other);
            stays("alpha_at_ac", found.direction, other);
            stays("alpha_uncorrected", found.alpha, other);
            stays("gamma_distribution", found.circulation, other);
            stays("va_distribution", found.inflow, other);
            stays("va_ref", found.wind, other), stays("q_ref", {pressure}, other);
            stays("projected_area", {own.body.area}, other);
            stays("wing_span", {own.body.span()}, other);
            stays("center_of_pressure", found.centre_of_pressure, other);
            // it took these about the origin instead of the point of the moments
            if (own.name != "v3_yaw_rate")
                stays("panel_cp_locations", found.centres_of_pressure, other);
        }
}

// ---- Loads ----

/// The force of each section by the polars of the panels, turned to the flow at the aerodynamic
/// centre and summed as the thesis does.
void check_the_loads_of_an_elliptic_wing() {
    constexpr double PRESSURE = 0.5 * 1.225 * 400, ANGLE = 5 * DEGREE;
    Body body = elliptic_wing();
    Wind wind = Wind::at(20, ANGLE);
    Settings settings = {.core_fraction = 1e-20, .moment_point = {0, 1, 0},
                         .with_leg_forces = false};
    settings.loops.tolerance = 1e-10;
    Flown found = fly(body, wind, settings);
    PanelFlow flow(body, wind);
    double lift = 0, drag = 0;
    for (int k = 0; k < flow.n; k++) {
        double force = PRESSURE * 2 * PI * found.alpha[k] * flow.chord[k] * flow.width[k];
        lift += force * std::cos(ANGLE - found.direction[k]);
        drag += force * std::sin(ANGLE - found.direction[k]);
    }
    check(std::abs(found.lift[0] / lift - 1) < 1e-4 && std::abs(found.drag[0] / drag - 1) < 1e-4
              && std::abs(found.side[0]) < 1e-12 * PRESSURE * body.area,
          "lift and drag are those of the polars in the flow at the aerodynamic centres");
    double load = PRESSURE * body.area;
    check(agree(found.force_coefficient, times(1 / load, found.total_force), 1e-12),
          "coefficients are over the area and the pressure of the wind");
    const Numbers &force = found.total_force, &moment = found.total_moment;
    check(within({-moment[0], moment[2]}, {force[2], force[0]}, 1e-4 * force[2])
              && std::abs(moment[1]) < 1e-3,
          "a point a metre aside has the force as its moment");
    settings.loops = loops(), settings.loops.loop = VSM_NEWTON;
    settings.loops.tolerance = settings.loops.atol = 1e-8;
    check(within(fly(body, wind, settings).circulation, found.circulation, 1e-4),
          "by Newton's method as well");
}

void check_the_flow_of_the_sections() {
    Polar polar = {{-20 * DEGREE, 0, 20 * DEGREE}, {-1.8, 0.2, 2.2}, Numbers(3, 0.02),
                   Numbers(3, -0.05)};
    Body body({Wing({{{1.5, 4, 0.3}, {2.2, 4, 0.1}, polar}, {{0, 0, 0}, {2, 0, 0}, polar},
                     {{1.5, -4, 0.3}, {2.2, -4, 0.1}, polar}}, {.n_panels = 8})});
    Wind wind = {{15, 1, 1.5}};
    PanelFlow behind(body, wind), at_centre(body, wind, true);
    for (bool corrected : {false, true}) {
        Settings settings = as_julia();
        settings.turns_at_aero_centre = corrected;
        Flown found = fly(body, wind, settings);
        auto [alpha, speed] = behind.at(found.circulation);
        check(found.report.converged && within(found.alpha, alpha, 1e-6),
              "a swept, tapered wing has the angles of attack across its span");
        check(within(found.direction,
                     corrected ? at_centre.at(found.circulation).first : found.alpha, 1e-8),
              "its forces turn with the flow at the aerodynamic centre, or at the control point");
    }
}

/// One wind of each panel, each faster than the last, on panels of unequal width and chord.
void check_a_wind_of_each_panel() {
    Polar polar = straight_polar();
    Body body({Wing({{{0, 2, 0}, {0.5, 2, 0}, polar}, {{0, -2, 0}, {1, -2, 0}, polar}},
                    {.n_panels = 4, .spacing = VSM_COSINE})});
    Wind wind;
    for (double share : range(0.8, 1.2, 3))
        for (double number : {10 * share, 0.0, share}) wind.velocity.push_back(number);
    Flown found = fly(body, wind);
    PanelFlow flow(body, wind);
    double area = 0, squares = 0;
    for (int k = 0; k < 4; k++) {
        double own = flow.chord[k] * flow.width[k];
        area += own;
        squares += own * dot(&wind.velocity[3 * k], &wind.velocity[3 * k]);
    }
    double speed = std::sqrt(squares / area), length = std::hypot(10, 1);
    check(found.report.converged
              && agree(found.wind, {speed * 10 / length, 0, speed / length}, 1e-12),
          "coefficients are over the root mean square of the winds over the area");
    check(std::isfinite(found.lift[0]) && std::isfinite(found.drag[0])
              && std::isnan(found.induced_drag[0]),
          "where the far wake has no drag of its own");
}

void check_sideslip() {
    Body body({plate(straight_polar(), 4, {.n_panels = 4})});
    check(std::abs(fly(body, Wind::at(10, 5 * DEGREE, 10 * DEGREE)).side[0]) > 1e-6 * 245,
          "a wing in sideslip has a side force");
}

void check_centres_of_pressure() {
    Wing wing = plate(straight_polar(), 8, {.n_panels = 10});
    Wind wind = Wind::at(12, 5 * DEGREE);
    Flown found = fly(Body({wing}), wind, as_julia());
    check(within(found.centre_of_pressure, {0.25, 0, 0}, 1e-6)
              && within(found.centres_of_pressure, PanelFlow(Body({wing}), wind).aero_centre,
                        1e-7),
          "a plate without section moments is pushed at its quarter chord");
    Wing half = plate(straight_polar(), 4, {.n_panels = 10});
    Flown gapped = fly(Body({moved(half, {0, 4, 0}), moved(half, {0, -4, 0})}), wind, as_julia());
    check(std::isnan(gapped.centre_of_pressure[0]) && std::isnan(gapped.centre_of_pressure[1])
              && std::isnan(gapped.centre_of_pressure[2]),
          "the force on two wings acts through the gap between them");
    Body kite = body_of(v3_sections(), 20);
    Settings aside = {.moment_point = {1, -2, 7}};
    check(within(fly(kite, recorded_wind(10, 8, 3)).centres_of_pressure,
                 fly(kite, recorded_wind(10, 8, 3), aside).centres_of_pressure, 1e-9),
          "where panels are pushed does not depend on the point of the moments");
}

/// At one inflow and one set of coefficients forces grow with the square of all lengths and
/// moments with the cube.
void check_the_units() {
    Polar polar = {{-10 * DEGREE, 0, 10 * DEGREE}, {-0.6, 0.4, 1.4}, Numbers(3, 0.02),
                   Numbers(3, -0.08)};
    auto flown = [&](double size) {
        Settings settings = as_julia();
        settings.moment_point = {-0.4 * size, 0.3 * size, 0.2 * size};
        return fly(Body({plate(polar, 6 * size, {.n_panels = 10}, 1.5 * size)}), {{20, 0, 2}},
                   settings);
    };
    Flown small = flown(1), large = flown(2);
    check(small.report.converged && large.report.converged, "both sizes are solved");
    check(agree(large.total_force, times(4, small.total_force), 1e-6)
              && agree(large.total_moment, times(8, small.total_moment), 1e-6)
              && agree(large.moment, times(8, small.moment), 1e-6)
              && agree(large.section_moment, times(8, small.section_moment), 1e-6),
          "forces grow with the square of the size and moments with the cube");
    check(largest(small.section_moment) > 0
              && agree(large.moment_coefficient, small.moment_coefficient, 1e-6)
              && agree(large.cm, small.cm, 1e-6),
          "their coefficients do not change");
}

// ---- Several wings ----

/// A second wing a quarter turned about the wind, too far off to feel the first.
void check_a_turned_wing() {
    Polar polar = {{-10 * DEGREE, 0, 10 * DEGREE}, {-0.6, 0.4, 1.4}, Numbers(3, 0.02),
                   Numbers(3, -0.08)};
    Wing level = plate(polar, 6, {.n_panels = 10}, 1.5);
    Wing upright({{{0, 1000, 3}, {1.5, 1000, 3}, polar}, {{0, 1000, -3}, {1.5, 1000, -3}, polar}},
                 {.n_panels = 10, .spanwise = {0, 0, 1}});
    Wind wind = {{20, 0, 0}};
    Flown alone = fly(Body({level}), wind, as_julia());
    Flown both = fly(Body({level, upright}), wind, as_julia());
    Numbers turned;
    for (int k = 0; k < 10; k++)
        for (double number : {alone.force[3 * k], -alone.force[3 * k + 2], alone.force[3 * k + 1]})
            turned.push_back(number);
    check(both.report.converged && agree(part(both.force, 0, 30), alone.force, 1e-5)
              && agree(part(both.force, 30, 30), turned, 1e-5),
          "a wing turned about the wind has its loads turned");
    check(agree(part(both.own_lift, 10, 10), alone.own_lift, 1e-5)
              && agree(part(both.own_drag, 10, 10), alone.own_drag, 1e-5)
              && within(part(both.own_side, 10, 10), alone.own_side, 1e-8),
          "its sections lift square to its own span");
    check(within({both.drag[0], both.side[0], both.lift[0]}, both.total_force,
                 1e-10 * largest(both.total_force)),
          "all of it lifts square to the span of the first");
}

void check_two_wings() {
    Wing wing = plate(straight_polar(), 4, {.n_panels = 6});
    Wind wind = {{10, 0, 1}};
    Body alone({wing}), apart({wing, moved(wing, {0, -1e4, 0})});
    Flown one = fly(alone, wind, as_julia()), two = fly(apart, wind, as_julia());
    Numbers twice = one.circulation;
    twice.insert(twice.end(), one.circulation.begin(), one.circulation.end());
    check(std::abs(apart.area - 2 * alone.area) < 1e-9 && two.report.converged
              && agree(two.circulation, twice, 1e-6)
              && agree(two.total_force, times(2, one.total_force), 1e-6)
              && agree(two.force_coefficient, one.force_coefficient, 1e-6),
          "two wings far apart fly as one alone");
    Flown near = fly(Body({wing, moved(wing, {0, -5, 0})}), wind, as_julia());
    Numbers mirrored(near.circulation.rbegin(), near.circulation.rend());
    check(near.report.converged && agree(near.circulation, mirrored, 1e-6)
              && near.circulation[5] > 1.05 * one.circulation[5]
              && near.total_force[2] > 2 * one.total_force[2],
          "a chord apart each lifts more in the upwash of the other");
    Body joined({moved(wing, {0, 2, 0}), moved(wing, {0, -2, 0})});
    check(std::abs(joined.span() - 8) < 1e-12 && std::abs(joined.area - 8) < 1e-12,
          "the span and area of wings side by side are of all");
}

// ---- Corrections ----

/// An elliptic wing of the aspect ratio 4 whose quarter-chord line runs back and down towards the
/// tips along parabolas, its sections square to that line.
Body bent_wing(double sweep, double anhedral) {
    Numbers le, te;
    for (int k = 0; k <= 60; k++) {
        double place = std::cos(PI * k / 60) * (1 - 1e-5);
        double chord = 2 / PI * std::sqrt(1 - place * place);
        Vector centre = {sweep * place * place, place, -anhedral * place * place};
        Vector tangent = {2 * sweep * place, 1, -2 * anhedral * place};
        double length = std::sqrt(dot(tangent.data(), tangent.data())), along = tangent[0] / length;
        Vector chordwise;
        for (int axis = 0; axis < 3; axis++)
            chordwise[axis] = (axis == 0) - along * tangent[axis] / length;
        length = std::sqrt(dot(chordwise.data(), chordwise.data()));
        for (int axis = 0; axis < 3; axis++) {
            double ahead = chord * chordwise[axis] / length;
            le.push_back(centre[axis] - 0.25 * ahead), te.push_back(centre[axis] + 0.75 * ahead);
        }
    }
    return Body({wing_between(le, te, straight_polar())});
}

/// Gaunaa, Li and Pirrung (TORQUE 2026, Sec. 5): without the force on the vortices along the
/// chord the lift of a curved wing is about 2 % high.
void check_the_forces_on_the_legs() {
    Wind wind = Wind::at(20, 10 * DEGREE);
    for (int at_aero_centre : {0, 1}) {
        Settings without = as_julia();
        without.loops.at_aero_centre = at_aero_centre;
        Settings with = without;
        with.with_leg_forces = true;
        Body level = bent_wing(0, 0), bent = bent_wing(0.1, 0.25);
        double change = fly(level, wind, with).lift[0] / fly(level, wind, without).lift[0] - 1;
        check(std::abs(change) < 0.005, "forces on the legs hardly change the lift of a flat wing");
        Flown off = fly(bent, wind, without), on = fly(bent, wind, with);
        change = on.lift[0] / off.lift[0] - 1;
        check(-0.03 < change && change < -0.015, "they lower that of a curved one by 2 %");
        check(on.lift[0] * on.lift[0] / on.drag[0] > off.lift[0] * off.lift[0] / off.drag[0],
              "and raise its efficiency");
    }
}

void check_the_shares_of_the_legs() {
    Body body = bent_wing(0.1, 0.25);
    Settings without = as_julia();
    without.moment_point = {0.1, 0, -0.2};
    Settings with = without;
    with.with_leg_forces = true;
    Flown off = fly(body, Wind::at(20, 10 * DEGREE), without);
    Flown on = fly(body, Wind::at(20, 10 * DEGREE), with);
    int n = body.n_panels();
    Numbers shared = off.force;
    for (int k = 0; k < n; k++)
        for (int axis = 0; axis < 3; axis++) {
            shared[3 * k + axis] += on.leg_force[3 * k + axis] * (k == 0 ? 1 : 0.5)
                                    + on.leg_force[3 * k + 3 + axis] * (k == n - 1 ? 1 : 0.5);
        }
    check(agree(on.force, shared, 1e-12),
          "each panel carries half of the forces on the legs beside it, at the tips all");
}

/// Gaunaa, Sorensen and Li (2024, J. Phys.: Conf. Ser. 2767 022068), with the Reynolds number and
/// both coefficients on the speed across the span: f0 = 0.062 Re^(-1/7), the drag rises by
/// f0 (cos(b)^(-5/7) - 1) and f0 tan(b) cos(b)^(-5/7) pulls along the span.
struct Friction {
    double drag, along_span;

    Friction(double across, double along, double chord, double rho = 1.225,
             double viscosity = 1.81e-5) {
        double skew = std::pow(std::cos(std::atan2(along, across)), -5.0 / 7);
        double least = 0.062 * std::pow(rho * across * chord / viscosity, -1.0 / 7);
        drag = least * (skew - 1), along_span = least * along / across * skew;
    }
};

void check_the_friction_of_a_section() {
    constexpr double CHORD = 0.8, SPEED = 25;
    double x[3] = {1, 0, 0}, y[3] = {0, 1, 0}, z[3] = {0, 0, 1}, chord = CHORD, width = 1;
    double angles[2] = {-1, 1}, none[2] = {0, 0}, zero = 0, rho = 1.225, viscosity = 1.81e-5;
    double point[3] = {0, 0, 0};
    vsm_panels panel = {x, y, z, &chord, &width, point, point, point, point, point, point};
    vsm_polar polar = {2, 0, angles, none, none, none, 0};
    for (double sideslip : {-40.0, -5.0, 0.0, 10.0, 35.0}) {
        double across = SPEED * std::cos(sideslip * DEGREE);
        double along = SPEED * std::sin(sideslip * DEGREE);
        double velocity[3] = {across, along, 0}, drag, span, coefficient[3], force[3], moment[3];
        vsm_section_loads loads = {&coefficient[0], &coefficient[1], &coefficient[2], &drag, &span,
                                   force, moment};
        checked(vsm_make_section_loads(1, {0, 0}, &panel, &polar, &zero, &across, &zero, velocity,
                                       nullptr, &rho, &viscosity, &loads));
        Friction expected(across, along, CHORD);
        check(within({drag, span}, {expected.drag, expected.along_span}, 1e-14),
              "the flow along the span adds the friction of Gaunaa et al.");
        check(sideslip != 0 || (drag == 0 && span == 0), "and none where there is no such flow");
    }
}

void check_the_friction_of_a_wing() {
    Body body({plate(straight_polar(), 8, {.n_panels = 12})});
    Settings without = as_julia(), with = without;
    with.with_span_friction = true;
    for (double sideslip : {12 * DEGREE, 0.0}) {
        Wind wind = Wind::at(20, 6 * DEGREE, sideslip);
        Flown off = fly(body, wind, without), on = fly(body, wind, with);
        PanelFlow flow(body, wind);
        for (int k = 0; k < flow.n; k++) {
            double across = on.speed[k], along = dot(&on.velocity[3 * k], &flow.y[3 * k]);
            double load = 0.5 * 1.225 * across * across * flow.chord[k] * flow.width[k];
            Friction expected(across, along, flow.chord[k]);
            Numbers added = sum(part(on.force, 3 * k, 3), part(off.force, 3 * k, 3), -1);
            double pull = dot(added.data(), &flow.y[3 * k]);
            Numbers rest = sum(added, part(flow.y, 3 * k, 3), -pull);
            check(within({pull, std::sqrt(dot(rest.data(), rest.data()))},
                         {load * expected.along_span, load * expected.drag}, 1e-12),
                  "each panel of a wing has the friction of its own flow along the span");
            if (sideslip == 0) continue;
            check(std::abs(along / dot(wind.velocity.data(), &flow.y[3 * k]) - 1) < 0.05
                      && dot(added.data(), wind.velocity.data()) > 0,
                  "sideslip drives that flow and it adds drag");
        }
    }
}

/// By thin airfoil theory a section that turns at `rate` has the moment coefficient
/// -pi / 4 rate c / (2 V) more about its quarter chord.
double damping(double rate, double chord, double speed) {
    return -PI / 4 * rate * chord / (2 * speed);
}

void check_the_damping_of_pitching() {
    constexpr double SPEED = 20, RATE = 0.5;
    Body body({plate(straight_polar(), 8, {.n_panels = 12})});
    Settings without = as_julia(), with = without;
    with.with_pitching = true;
    for (double rate : {RATE, -RATE}) {
        Wind wind = {{SPEED, 0, 0}, {0, rate, 0}};
        Flown off = fly(body, wind, without), on = fly(body, wind, with);
        Numbers added = sum(on.total_moment, off.total_moment, -1);
        double expected = PI * 1.225 * SPEED * 8 / 16 * RATE; // of rho V S c^2 / 16 a radian/s
        check(added[1] * rate < 0
                  && std::abs(std::sqrt(dot(added.data(), added.data())) / expected - 1) < 0.05,
              "the curved flow of a pitching wing holds against it");
        for (int k = 0; k < 12; k++)
            check(std::abs(on.cm[k] - off.cm[k] - damping(rate, 1, on.speed[k])) < 1e-12,
                  "by the moment of thin airfoil theory");
    }
    Wind still = {{SPEED, 0, 0}};
    check(fly(body, still, with).total_moment == fly(body, still, without).total_moment,
          "a wing at rest has none of it");
    Wind twisting = still;
    PanelFlow flow(body, still);
    for (int k = 0; k < 12; k++)
        twisting.pitch_rate.push_back(flow.aero_centre[3 * k + 1] > 0 ? 1 : -1);
    Flown found = fly(body, twisting, with), base = fly(body, still, with);
    for (int k = 0; k < 12; k++)
        check(std::abs(found.cm[k] - base.cm[k]
                       - damping(twisting.pitch_rate[k], 1, found.speed[k])) < 1e-12,
              "sections that turn each at a rate of their own have each their own");
    check((found.cm[0] - base.cm[0]) * (found.cm[11] - base.cm[11]) < 0,
          "halves that turn against each other are held against each other");
}

// ---- Drag of the far wake ----

void check_the_far_wake() {
    Settings settings;
    settings.loops.tolerance = 1e-8;
    Settings behind = settings;
    behind.turns_at_aero_centre = false;
    Body wing({plate(straight_polar(), 8, {.n_panels = 60})});
    Flown found = fly(wing, Wind::at(20, 5 * DEGREE), settings);
    double far = found.induced_drag[0], pressure = 0.5 * 1.225 * 400;
    check(std::abs(found.drag[0] / far - 1) < 1e-3,
          "the drag on an inviscid wing is that of its far wake");
    check(std::abs(far / (found.lift[0] * found.lift[0] / (pressure * PI * 64)) - 1) < 2e-2,
          "and nearly that of an elliptic load");
    check(std::abs(fly(wing, Wind::at(20, 5 * DEGREE), behind).drag[0] / far - 1) > 0.1,
          "but not where forces follow the flow at the control points");
    Wing plain = plate(straight_polar(), 8, {.n_panels = 40});
    Flown both = fly(Body({plain, moved(plain, {6, 0, 1})}), Wind::at(10, 5 * DEGREE), settings);
    Flown alone = fly(Body({plain}), Wind::at(10, 5 * DEGREE));
    check(std::abs(both.induced_drag[0] / both.drag[0] - 1) < 1e-3
              && both.induced_drag[0] > 2.2 * alone.induced_drag[0],
          "the wakes of two wings carry the drag of both, one in the downwash of the other");
}

// ---- The kite's size ----

void check_the_size_of_the_kite() {
    constexpr double AREA = 19.422, SPAN = 8.27;
    std::vector<Section> sections = v3_sections();
    Wing wing(sections, {.n_panels = int(sections.size()) - 1, .spacing = VSM_SPLIT});
    Body body({wing});
    check(std::abs(wing.area - AREA) < 1e-2 && std::abs(body.area - wing.area) < 1e-12
              && std::abs(body.span() - SPAN) < 1e-2
              && std::abs(body.span() * body.span() / body.area - SPAN * SPAN / AREA) < 1e-2,
          "the V3 kite has the area, span and aspect ratio of its drawings");
    for (int n_panels : {20, 30, 40, 50}) {
        Body meshed({Wing(sections, {.n_panels = n_panels})});
        PanelFlow flow(meshed, Wind::at(10, 0));
        double surface = 0;
        for (int k = 0; k < flow.n; k++) surface += flow.chord[k] * flow.width[k];
        check(std::abs(meshed.span() - 8.247) < 0.05, "whatever the number of its panels");
        check(std::abs(meshed.area - AREA) < 1e-2,
              "a mesh of any number of panels is over the area of the kite");
        check(1.1 < surface / meshed.area && surface / meshed.area < 1.4,
              "whose surface is larger than what is seen from above");
    }
}

// ---- Stability ----

/// A wing with the lift 2 pi alpha + 0.1 and the section moment `cm`.
Body trimmable_wing(double cm) {
    Polar polar = {range(-10 * DEGREE, 20 * DEGREE, 6), {}, Numbers(7, 0.02), Numbers(7, cm)};
    for (double alpha : polar.alpha) polar.cl.push_back(2 * PI * alpha + 0.1);
    return Body({plate(polar, 6, {.n_panels = 10})});
}

void check_the_stability_derivatives() {
    constexpr double STEP = 1e-4;
    Body body = trimmable_wing(0.05);
    Settings settings = as_julia();
    settings.moment_point = {0.25, 0.5, 0.1};
    Flight flight = {20, 4 * DEGREE, 3 * DEGREE, {0.1, -0.05, 0.08}, settings.moment_point};
    auto coefficients = [&](const Flight &at) {
        Solution found = solve(body, at, settings);
        Coefficients all;
        std::copy_n(found.force_coefficient.begin(), 3, all.begin());
        std::copy_n(found.moment_coefficient.begin(), 3, all.begin() + 3);
        return all;
    };
    auto near = [](const Coefficients &found, const Coefficients &expected) {
        Numbers own(found.begin(), found.end()), wanted(expected.begin(), expected.end());
        return within(own, wanted, std::max(1e-6, 1e-4 * largest(wanted)));
    };
    for (bool turning : {false, true}) {
        if (!turning) flight.rates = {0, 0, 0};
        else flight.rates = {0.1, -0.05, 0.08};
        Stability relaxed = stability(body, flight, settings);
        Stability by_newton = stability(body, flight, with_loop(settings, VSM_NEWTON, 1e-5));
        check(relaxed.converged && by_newton.converged && near(relaxed.value, coefficients(flight)),
              "derivatives come with the coefficients of a solve");
        for (int way = 0; way < 5; way++) {
            Flight ahead = flight, behind = flight;
            auto number = [&](Flight &own) -> double & {
                return way == 0 ? own.alpha : way == 1 ? own.beta : own.rates[way - 2];
            };
            double unit = way < 2 ? 1 : 2 * flight.speed / (way == 3 ? 1 : 6);
            number(ahead) += STEP, number(behind) -= STEP;
            Coefficients high = coefficients(ahead), low = coefficients(behind), slope;
            for (int k = 0; k < 6; k++) slope[k] = (high[k] - low[k]) / (2 * STEP) * unit;
            auto of = [&](const Stability &own) {
                return std::array{own.by_alpha, own.by_beta, own.by_roll, own.by_pitch,
                                  own.by_yaw}[way];
            };
            check(slope != Coefficients{} && near(of(relaxed), slope),
                  "stability derivatives are the slopes of solves, rates over 2 V by the length");
            check(near(of(by_newton), of(relaxed)), "whichever loop they are taken from");
        }
    }
}

void check_the_trims() {
    Numbers angles = range(-10 * DEGREE, 15 * DEGREE, 25);
    auto pitching = [](const Body &body, Flight flight, const Settings &settings, double alpha) {
        flight.alpha = alpha;
        return solve(body, flight, settings).moment_coefficient[1];
    };
    Body ahead = trimmable_wing(0.05), behind = trimmable_wing(-0.05);
    Settings settings = as_julia(), at_tail = settings;
    at_tail.moment_point = {1, 0, 0};
    std::vector<Trim> stable = trims(ahead, {.speed = 20}, angles, settings);
    check(stable.size() == 1 && stable.at(0).slope < 0
              && std::abs(pitching(ahead, {.speed = 20}, settings, stable[0].alpha)) < 1e-5,
          "a wing held at its leading edge has one trim and is stable");
    Flight there = {.speed = 20, .alpha = stable.at(0).alpha};
    check(std::abs(stable[0].slope / stability(ahead, there, settings).by_alpha[4] - 1) < 1e-6,
          "with the slope of its stability derivative");
    std::vector<Trim> unstable = trims(behind, {.speed = 20}, angles, at_tail);
    check(unstable.size() == 1 && unstable.at(0).slope > 0
              && std::abs(pitching(behind, {.speed = 20}, at_tail, unstable[0].alpha)) < 1e-5,
          "one held at its trailing edge has one that is not");
    Flight turning = {.speed = 20, .rates = {0, 0.5, 0}, .about = {1, 0, 0}};
    std::vector<Trim> turned = trims(behind, turning, angles, at_tail);
    check(turned.size() == 1 && std::abs(pitching(behind, turning, at_tail, turned.at(0).alpha))
                                    < 1e-5 * std::abs(turned[0].slope),
          "a pitching wing trims in the flow of its own turning");
    std::vector<Trim> other = trims(ahead, {.speed = 20}, angles,
                                    with_loop(settings, VSM_NEWTON, 1e-5));
    check(other.size() == 1 && std::abs(other.at(0).alpha - stable[0].alpha) < 1e-4
              && std::abs(other[0].slope / stable[0].slope - 1) < 1e-4,
          "Newton's method finds the same trim");
    check(trims(ahead, {.speed = 20}, range(4 * DEGREE, 12 * DEGREE, 4), settings).empty(),
          "where the moment keeps its sign there is no trim");
    settings.loops.max_iterations = 2;
    bool refused = false;
    try {
        trims(ahead, {.speed = 20}, angles, settings);
    } catch (const Error &) {
        refused = true;
    }
    check(refused, "no trim is given from solves that fail");
}

} // namespace

int main() {
    return run({check_the_python_package, check_the_commit_of_the_kernels,
                check_the_loads_of_an_elliptic_wing, check_the_flow_of_the_sections,
                check_a_wind_of_each_panel, check_sideslip, check_centres_of_pressure,
                check_the_units, check_a_turned_wing, check_two_wings,
                check_the_forces_on_the_legs, check_the_shares_of_the_legs,
                check_the_friction_of_a_section, check_the_friction_of_a_wing,
                check_the_damping_of_pitching, check_the_far_wake, check_the_size_of_the_kite,
                check_the_stability_derivatives, check_the_trims});
}
