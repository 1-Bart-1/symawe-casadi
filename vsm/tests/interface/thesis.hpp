/// The equations of the thesis of O. Cayon (TU Delft, 2022), written out apart from the library:
/// what it lays its panels by and the velocity its vortices induce outside their cores. With them
/// the wings that it and the tests fly. Sections and panels are in the library's order, from the
/// tip at +y on.
#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <vector>

namespace thesis {

using Vector = Eigen::Vector3d;

constexpr double PI = 3.14159265358979323846;

inline Vector vector_at(const double *numbers, int k) {
    return Eigen::Map<const Vector>(numbers + 3 * k);
}

/* ---- Wings ---- */

/// The edges (3, sections) of a wing.
struct Edges {
    std::vector<double> le, te;

    int n_panels() const { return int(le.size() / 3) - 1; }

    void add(const Vector &front, const Vector &rear) {
        le.insert(le.end(), front.begin(), front.end());
        te.insert(te.end(), rear.begin(), rear.end());
    }
};

enum class Spacing { linear, cosine };

/// `count` numbers from `last` to -`last`, which cosine spacing crowds towards both.
inline std::vector<double> spread(double last, int count, Spacing spacing) {
    std::vector<double> places;
    for (int k = 0; k < count; k++) {
        double share = double(k) / (count - 1);
        places.push_back(last * (spacing == Spacing::cosine ? std::cos(PI * share)
                                                            : 1 - 2 * share));
    }
    return places;
}

/// A wing of `n` sections of one `chord` whose twist and dihedral [rad] grow along the span from
/// -`twist` and -`dihedral` at -y.
inline Edges rectangular_wing(double chord, double span, double twist, double dihedral, int n,
                              Spacing spacing) {
    Edges edges;
    std::vector<double> places = spread(span / 2, n, spacing);
    for (int k = 0; k < n; k++) {
        double share = 1 - 2.0 * k / (n - 1), y = places[k];
        Vector le(0, y, -std::abs(y * std::sin(dihedral * share)));
        edges.add(le, le + chord * Vector(std::cos(twist * share), 0, -std::sin(twist * share)));
    }
    return edges;
}

/// A wing of `n` sections around an arc of `radius` between the angles -`angle` and `angle` [rad].
inline Edges curved_wing(double chord, double angle, double radius, int n, Spacing spacing) {
    Edges edges;
    for (double place : spread(angle, n, spacing)) {
        Vector le(0, radius * std::sin(place), radius * std::cos(place));
        edges.add(le, le + Vector(chord, 0, 0));
    }
    return edges;
}

/// A wing of `n` sections with a straight quarter-chord line and elliptic chords.
inline Edges elliptical_wing(double max_chord, double span, int n, Spacing spacing) {
    Edges edges;
    for (double y : spread(span / 2 - span * 1e-5, n, spacing)) {
        double chord = max_chord * std::sqrt(1 - std::pow(2 * y / span, 2));
        edges.add({-0.25 * chord, y, 0}, {0.75 * chord, y, 0});
    }
    return edges;
}

/// A flat wing of `n` panels and the chord 1 over y from 4 to -4, its ribs drawn `skew` [m] askew.
inline Edges straight_wing(int n, double skew = 0) {
    Edges edges;
    for (double y : spread(4, n + 1, Spacing::linear)) edges.add({0, y, 0}, {1, y + skew, 0});
    return edges;
}

/// As above, both halves swept back by `sweep` [rad] and the ribs along x.
inline Edges kinked_wing(int n, double sweep) {
    Edges edges;
    for (double y : spread(4, n + 1, Spacing::linear)) {
        double x = std::abs(y) * std::tan(sweep);
        edges.add({x, y, 0}, {x + 1, y, 0});
    }
    return edges;
}

/// `n` panels of a swept, tapered, twisted wing with anhedral, moved by `step` [m].
inline Edges swept_wing(int n, const Vector &step = {0, 0, 0}) {
    Edges edges;
    for (double y : spread(5, n + 1, Spacing::linear)) {
        Vector le = step + Vector(0.3 * std::abs(y), y, -0.015 * y * y);
        edges.add(le, le + Vector(1.5 - 0.1 * std::abs(y), 0, 0.02 * std::abs(y)));
    }
    return edges;
}

/* ---- Panels ---- */

struct Panel {
    Vector bound_1, bound_2, te_1, te_2; ///< corners of its horseshoe
    Vector aero_centre, control_point;
    Vector tangential, along_span, normal; ///< of unit length, the first two not quite square
    double chord;
};

/// The panels of a wing, the points of each nearer to the section beyond which its neighbour is
/// wider.
inline std::vector<Panel> lay_panels(const Edges &edges) {
    int n = edges.n_panels();
    auto on_chord = [&](int k, double share) -> Vector {
        return (1 - share) * vector_at(edges.le.data(), k) + share * vector_at(edges.te.data(), k);
    };
    auto width = [&](int k) { return (on_chord(k, 0.25) - on_chord(k + 1, 0.25)).norm(); };
    std::vector<Panel> panels;
    for (int k = 0; k < n; k++) {
        double before = k == 0 ? 0 : width(k) / (width(k) + width(k - 1));
        double after = k == n - 1 ? 0 : width(k + 1) / (width(k + 1) + width(k));
        double weight = k == 0 ? after : k == n - 1 ? before : 0.25 * (before + after + 1);
        auto between = [&](double share) -> Vector {
            return weight * on_chord(k, share) + (1 - weight) * on_chord(k + 1, share);
        };
        Panel panel = {on_chord(k, 0.25), on_chord(k + 1, 0.25), on_chord(k, 1),
                       on_chord(k + 1, 1), between(0.25), between(0.75), {}, {}, {}, 0};
        panel.tangential = (panel.control_point - panel.aero_centre).normalized();
        panel.along_span = (panel.bound_1 - panel.bound_2).normalized();
        panel.normal = panel.tangential.cross(panel.along_span).normalized();
        panel.chord = (on_chord(k, 1) + on_chord(k + 1, 1) - on_chord(k, 0) - on_chord(k + 1, 0))
                          .norm() / 2;
        panels.push_back(panel);
    }
    return panels;
}

/* ---- Induced velocity, of unit circulation by the right-hand rule ---- */

/// That of a straight vortex `from` one point `to` another.
inline Vector segment_velocity(const Vector &point, const Vector &from, const Vector &to) {
    Vector r1 = point - from, r2 = point - to, across = r1.cross(r2);
    return across / (4 * PI * across.squaredNorm())
           * (to - from).dot(r1.normalized() - r2.normalized());
}

/// That of a vortex from `start` to infinity along the unit vector `direction`.
inline Vector wake_velocity(const Vector &point, const Vector &start, const Vector &direction) {
    Vector r1 = point - start, across = direction.cross(r1);
    return across / (4 * PI * across.squaredNorm()) * (1 + r1.dot(direction) / r1.norm());
}

/// That of an endless vortex along the bound one of `panel`.
inline Vector line_velocity(const Vector &point, const Panel &panel) {
    Vector across = panel.along_span.cross(point - (panel.bound_1 + panel.bound_2) / 2);
    return across / (2 * PI * across.squaredNorm());
}

/// That of the horseshoe of `panel` with its wake along the unit vector `wake`.
inline Vector ring_velocity(const Vector &point, const Panel &panel, const Vector &wake,
                            bool with_bound) {
    Vector velocity = segment_velocity(point, panel.bound_1, panel.te_1)
                      + segment_velocity(point, panel.te_2, panel.bound_2)
                      + wake_velocity(point, panel.te_1, wake)
                      - wake_velocity(point, panel.te_2, wake);
    if (with_bound) velocity += segment_velocity(point, panel.bound_2, panel.bound_1);
    return velocity;
}

} // namespace thesis
