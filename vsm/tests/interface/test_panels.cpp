/// The panels between the sections of a wing, the legs of their vortices and the flow in their
/// sections, against the geometry of the thesis and what is worked out by hand.
#include "checks.hpp"
#include "thesis.hpp"

namespace {

using thesis::Edges;
using thesis::kinked_wing;
using thesis::PI;
using thesis::Spacing;
using thesis::straight_wing;
using thesis::Vector;
using thesis::vector_at;

constexpr double ROUNDING = 1e-12;
constexpr vsm_directions NONE = {0, 0};

PanelArrays panels_of(const Edges &edges) { return {edges.le, edges.te}; }

/// `panels_of` with legs square to the bound vortex, or along `direction` where one is given.
PanelArrays turned_panels_of(const Edges &edges, const Vector *direction = nullptr) {
    PanelArrays panels = panels_of(edges);
    checked(vsm_turn_legs(edges.n_panels(), NONE, edges.te.data(), 0.25, 0.75,
                          direction ? direction->data() : nullptr, &panels.view));
    return panels;
}

/// The legs from the bound vortex to the trailing edge, one more than there are panels.
std::vector<Vector> legs_of(const PanelArrays &panels) {
    int n = panels.size();
    std::vector<Vector> legs;
    for (int k = 0; k < n; k++)
        legs.push_back(vector_at(panels.view.te_1, k) - vector_at(panels.view.bound_1, k));
    legs.push_back(vector_at(panels.view.te_2, n - 1) - vector_at(panels.view.bound_2, n - 1));
    return legs;
}

bool near(const Vector &one, const Vector &other, double tolerance) {
    return (one - other).norm() < tolerance;
}

/* ---- Geometry ---- */

void check_a_flat_panel() {
    Edges edges;
    edges.add({1, 12, 3}, {2, 12, 3});
    edges.add({1, 2, 3}, {2, 2, 3});
    PanelArrays panels = panels_of(edges);
    const vsm_panels &panel = panels.view;
    check(gap(panels.arrays[0], {1, 0, 0}) < ROUNDING && gap(panels.arrays[1], {0, 1, 0}) < ROUNDING
              && gap(panels.arrays[2], {0, 0, 1}) < ROUNDING,
          "a panel's axes are along its chord, along its span and normal to both");
    check(std::abs(panel.chord[0] - 1) < ROUNDING && std::abs(panel.width[0] - 10) < ROUNDING,
          "a rectangle has its own chord and width");
    check(gap(panels.arrays[5], {1.25, 7, 3}) < ROUNDING
              && gap(panels.arrays[6], {1.75, 7, 3}) < ROUNDING,
          "the two points of a panel lie at their shares of the chord in its middle");
    check(gap(panels.arrays[7], {1.25, 12, 3}) < ROUNDING
              && gap(panels.arrays[8], {1.25, 2, 3}) < ROUNDING,
          "the bound vortex runs along the quarter chord");
    check(gap(panels.arrays[9], {2, 12, 3}) < ROUNDING
              && gap(panels.arrays[10], {2, 2, 3}) < ROUNDING,
          "the wake leaves at the trailing edge of the sections");
}

void check_against_the_thesis() {
    constexpr int N_SECTIONS = 40;
    double off_points = 0, off_axes = 0, off_chord = 0;
    for (const Edges &edges :
         {thesis::rectangular_wing(1, 17, 0.5, 2, N_SECTIONS, Spacing::linear),
          thesis::curved_wing(1, PI / 4, 5, N_SECTIONS, Spacing::cosine),
          thesis::elliptical_wing(1, 17, N_SECTIONS, Spacing::cosine)}) {
        PanelArrays panels = panels_of(edges);
        const vsm_panels &found = panels.view;
        std::vector<thesis::Panel> expected = thesis::lay_panels(edges);
        for (int k = 0; k < edges.n_panels(); k++) {
            const thesis::Panel &panel = expected[k];
            auto away = [k](const double *from, const Vector &point) {
                return (vector_at(from, k) - point).norm();
            };
            off_points = std::max({off_points, away(found.aero_centre, panel.aero_centre),
                                   away(found.control_point, panel.control_point),
                                   away(found.bound_1, panel.bound_1),
                                   away(found.bound_2, panel.bound_2),
                                   away(found.te_1, panel.te_1), away(found.te_2, panel.te_2)});
            // the thesis leaves the chord slanted where it is not square to the bound vortex
            Vector square = panel.tangential
                            - panel.tangential.dot(panel.along_span) * panel.along_span;
            off_axes = std::max({off_axes, away(found.x, square.normalized()),
                                 away(found.y, panel.along_span), away(found.z, panel.normal)});
            off_chord = std::max(off_chord,
                                 std::abs(found.chord[k] - panel.chord * square.norm()));
        }
    }
    check(off_points < ROUNDING, "the points of the panels are those of the thesis");
    check(off_axes < 1e-11, "the axes of the panels are those of the thesis");
    check(off_chord < 1e-4, "the chords of the panels are those of the thesis");
}

/// A panel between two sections, swept by more than its width and twisted by 35 degrees.
Edges swept_twisted_panel() {
    double twist = 35 * PI / 180;
    Edges edges;
    edges.add({0, 0, 0}, {2, 0, 0});
    edges.add({1.2, 1, 0}, {1.2 + 1.4 * std::cos(twist), 1, -1.4 * std::sin(twist)});
    return edges;
}

void check_the_frame_of_a_swept_twisted_panel() {
    Edges edges = swept_twisted_panel();
    PanelArrays panels = panels_of(edges);
    Vector x = vector_at(panels.view.x, 0), y = vector_at(panels.view.y, 0);
    Vector z = vector_at(panels.view.z, 0);
    Vector bound = vector_at(panels.view.bound_1, 0) - vector_at(panels.view.bound_2, 0);
    Vector leading_edge = vector_at(edges.le.data(), 0) - vector_at(edges.le.data(), 1);
    double apart = std::acos(std::abs(x.cross(leading_edge).normalized().dot(z)));
    check(apart > 5 * PI / 180, "a normal square to the leading edge would be another one");
    check(std::abs(z.dot(bound)) < ROUNDING && std::abs(z.dot(y)) < ROUNDING
              && std::abs(z.dot(x)) < ROUNDING,
          "the normal is square to the bound vortex and the chord");
    check(near(x.cross(y).normalized(), z, ROUNDING), "the axes close as z = x cross y");
}

/* ---- Flow in the sections ---- */

/// Angle of attack [rad] and speed [m/s] of `velocity` in the one panel of `panels`.
std::array<double, 2> flow_in(const PanelArrays &panels, const Vector &velocity) {
    std::array<double, 2> found;
    checked(vsm_section_flow(1, NONE, velocity.data(), panels.view.x, panels.view.z, &found[0],
                             &found[1]));
    return found;
}

void check_the_flow_in_a_flat_section() {
    Edges edges;
    edges.add({0, 10, 0}, {1, 10, 0});
    edges.add({0, 0, 0}, {1, 0, 0});
    auto [alpha, speed] = flow_in(panels_of(edges), {11, 1, 1});
    check(std::abs(alpha - std::atan(1.0 / 11)) < ROUNDING
              && std::abs(speed - std::sqrt(122.0)) < ROUNDING,
          "a section sees the velocity across its span, at its angle to the chord");
}

void check_the_flow_across_a_swept_twisted_panel() {
    PanelArrays panels = panels_of(swept_twisted_panel());
    Vector x = vector_at(panels.view.x, 0), y = vector_at(panels.view.y, 0);
    Vector z = vector_at(panels.view.z, 0);
    double lift = 1, none = 0, rho = 1.2, viscosity = 1.8e-5;
    vsm_polar polar = {1, 0, nullptr, &lift, &none, &none, 0};
    for (const Vector &velocity : {Vector(1, 0, 0), Vector(1, 0.3, 0.1)}) {
        auto [alpha, speed] = flow_in(panels, velocity);
        Vector chord_in_plane = (x - x.dot(y) * y).normalized();
        check(std::abs(alpha - std::atan2(velocity.dot(z), velocity.dot(chord_in_plane)))
                  < ROUNDING,
              "the angle of attack is measured in the plane square to the bound vortex");
        check(std::abs(flow_in(panels, velocity + 2 * y)[0] - alpha) < ROUNDING,
              "a flow along the span does not change the angle of attack");
        Numbers force(3), moment(3), coefficients(5);
        vsm_section_loads loads = {&coefficients[0], &coefficients[1], &coefficients[2],
                                   &coefficients[3], &coefficients[4], force.data(),
                                   moment.data()};
        checked(vsm_make_section_loads(1, NONE, &panels.view, &polar, &alpha, &speed, &alpha,
                                       nullptr, nullptr, &rho, &viscosity, &loads));
        Vector along = vector_at(force.data(), 0).normalized();
        check(std::abs(along.dot(velocity - velocity.dot(y) * y)) < ROUNDING
                  && std::abs(along.dot(y)) < ROUNDING,
              "lift is square to the flow across the span and to the span");
    }
    check(std::abs(flow_in(panels, {1, 0, 0})[0] * 180 / PI + 20.097) < 1e-3,
          "the angle of attack of a swept, twisted panel is the one worked out by hand");
}

/* ---- Legs ---- */

/// The wind of 20 m/s at the angles of attack and sideslip [deg].
Vector wind_at(double alpha, double beta) {
    alpha *= PI / 180, beta *= PI / 180;
    return 20 * Vector(std::cos(alpha) * std::cos(beta), std::sin(beta),
                       std::sin(alpha) * std::cos(beta));
}

/// The largest difference between any arrays of two rows of panels.
double apart(const PanelArrays &one, const PanelArrays &other) {
    double largest = 0;
    for (int k = 0; k < 11; k++) largest = std::max(largest, gap(one.arrays[k], other.arrays[k]));
    return largest;
}

void check_legs_that_are_ribs() {
    for (const Edges &edges : {straight_wing(16), thesis::curved_wing(1, 55 * PI / 180, 4, 17,
                                                                      Spacing::linear)})
        check(apart(turned_panels_of(edges), panels_of(edges)) < 1e-10,
              "square legs are the ribs where those are square to the bound vortex");
    Edges swept = kinked_wing(40, PI / 6);
    Vector wind = wind_at(5, 0);
    check(apart(turned_panels_of(swept, &wind), panels_of(swept)) < 1e-10,
          "legs along the wind are the ribs where those are drawn along it");
    Edges uniform; // square ribs of a line of constant sweep
    Vector along(-std::sin(PI / 6), -std::cos(PI / 6), 0), square(std::cos(PI / 6), -0.5, 0);
    for (int k = 0; k <= 10; k++) uniform.add(0.5 * k * along, 0.5 * k * along + square);
    check(apart(turned_panels_of(uniform), panels_of(uniform)) < 1e-10,
          "square legs of an evenly swept line are its perpendiculars");
}

void check_square_legs_of_skewed_ribs() {
    PanelArrays panels = turned_panels_of(straight_wing(20, 0.4));
    double off = 0;
    for (const Vector &leg : legs_of(panels))
        off = std::max(off, (leg - Vector(0.75, 0, 0)).norm());
    check(off < 1e-10, "square legs do not follow the ribs but reach the trailing edge");
}

void check_square_legs_at_a_kink() {
    PanelArrays panels = turned_panels_of(kinked_wing(40, PI / 6));
    std::vector<Vector> legs = legs_of(panels);
    for (int k = 0; k < 40; k++)
        check(panels.view.te_1[3 * k + 1] > panels.view.te_2[3 * k + 1],
              "legs beside a kink do not cross");
    check(std::abs(panels.view.te_1[3 * 20 + 1]) < 1e-10 && std::abs(legs[20].y()) < 1e-10,
          "the leg at the kink stays in the plane of symmetry");
    // six panels off, beyond where the direction of the bound vortex is averaged
    check(std::abs(-legs[14].y() / legs[14].norm() - 0.5) < 1e-6,
          "away from the kink the legs are square to the bound vortex");
    Edges sharp = kinked_wing(40, PI / 3);
    PanelArrays crossing = panels_of(sharp);
    check(vsm_turn_legs(40, NONE, sharp.te.data(), 0.25, 0.75, nullptr, &crossing.view) == -1,
          "legs that cross are refused");
}

/// A leg of a wing swept by 75 degrees runs on over the other half's trailing edge.
void check_legs_that_meet_the_trailing_edge_twice() {
    Edges edges = kinked_wing(40, 75 * PI / 180);
    PanelArrays first = turned_panels_of(edges);
    for (int k = 0; k < 40; k++)
        check(first.view.te_1[3 * k + 1] > first.view.te_2[3 * k + 1],
              "legs that end where they first meet the trailing edge do not cross");
    for (int shift = 1; shift <= 20; shift++) {
        Edges moved = edges;
        for (Numbers *edge : {&moved.le, &moved.te})
            for (double &number : *edge) number += 3e-15 * std::sin(1000 * number + shift);
        check(apart(turned_panels_of(moved), first) < 1e-9, "whatever the rounding");
    }
}

void check_legs_along_the_wind() {
    Edges edges = straight_wing(16, 0.4);
    Vector wind = wind_at(5, 0), aside = wind_at(5, 15);
    PanelArrays before = turned_panels_of(edges, &wind), after = turned_panels_of(edges, &aside);
    check(gap(before.arrays[9], after.arrays[9]) > 0.01, "legs turn with the wind");
    double expected = std::atan2(aside.y(), aside.x()) * 180 / PI, off_plane = 0, off_yaw = 0;
    for (const Vector &leg : legs_of(after)) {
        off_plane = std::max(off_plane, std::abs(leg.z()));
        off_yaw = std::max(off_yaw,
                           std::abs(std::atan2(leg.y(), leg.x()) * 180 / PI - expected));
    }
    check(off_plane < ROUNDING && off_yaw < 1e-9,
          "legs along the wind lie in the surface under it");
}

void check_legs_of_a_swept_wing() {
    Edges edges = thesis::swept_wing(12);
    Vector wind(15 * std::cos(8 * PI / 180), 1, 15 * std::sin(8 * PI / 180));
    PanelArrays ribs = panels_of(edges), square = turned_panels_of(edges);
    PanelArrays streamwise = turned_panels_of(edges, &wind);
    for (const PanelArrays *panels : {&ribs, &square, &streamwise}) {
        double off = 0;
        for (int k = 0; k < 11; k++)
            off = std::max(off, (vector_at(panels->view.te_2, k)
                                 - vector_at(panels->view.te_1, k + 1)).norm());
        check(off < ROUNDING, "neighbouring panels share a leg");
        bool are_ribs = gap(Numbers(edges.te.begin() + 3, edges.te.end()), panels->arrays[10])
                        < ROUNDING;
        check(are_ribs == (panels == &ribs), "turned legs of a swept wing are not its ribs");
    }
    // half a wing away from kink and tips
    Vector y = vector_at(ribs.view.y, 2), z = vector_at(ribs.view.z, 2);
    check(std::abs(legs_of(square)[3].normalized().dot(y)) < 1e-3,
          "square legs of a swept wing are square to its bound vortex");
    check(near(legs_of(streamwise)[3].normalized(), (wind - wind.dot(z) * z).normalized(), 0.01),
          "legs along the wind follow its part in the surface");
}

} // namespace

int main() {
    return run({check_a_flat_panel, check_against_the_thesis,
                check_the_frame_of_a_swept_twisted_panel, check_the_flow_in_a_flat_section,
                check_the_flow_across_a_swept_twisted_panel, check_legs_that_are_ribs,
                check_square_legs_of_skewed_ribs, check_square_legs_at_a_kink,
                check_legs_that_meet_the_trailing_edge_twice, check_legs_along_the_wind,
                check_legs_of_a_swept_wing});
}
