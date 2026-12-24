#include "shrink_wrap.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace vsm {

namespace {

using Point = Eigen::Vector2d;
using Polyline = std::vector<Point>;
using Cell = std::pair<int, int>;

constexpr double INFINITE = std::numeric_limits<double>::infinity();
constexpr double CLOSED_GAP = 0.02; ///< ends of a closed loop lie this close over its chord
constexpr double MIN_PANEL_FRACTION = 0.25; ///< of the shortest panel in the mean one
constexpr double SAME_SQUARED = 1e-24; ///< squared distance of points that coincide

double cross(const Point &a, const Point &b) { return a.x() * b.y() - a.y() * b.x(); }

/// Twice the area of the triangle `a`, `b`, `p`, positive with `p` left of the line `a` to `b`.
double side_of_line(const Point &a, const Point &b, const Point &p) {
    return cross(b - a, p - a);
}

/// Whether the segments `p` to `q` and `r` to `s` cross other than by touching.
bool segments_cross(const Point &p, const Point &q, const Point &r, const Point &s) {
    bool boxes_meet = (p.cwiseMin(q).cwiseMax(r.cwiseMin(s)).array() <=
                       p.cwiseMax(q).cwiseMin(r.cwiseMax(s)).array())
                          .all();
    return boxes_meet && side_of_line(p, q, r) * side_of_line(p, q, s) < 0 &&
           side_of_line(r, s, p) * side_of_line(r, s, q) < 0;
}

Polyline points_of(const Contour &contour) {
    Polyline points(contour.size());
    for (int i = 0; i < contour.size(); i++) points[i] = {contour.x(i), contour.y(i)};
    return points;
}

Contour contour_through(const Polyline &points) {
    Contour contour{VectorXd(points.size()), VectorXd(points.size())};
    for (std::size_t i = 0; i < points.size(); i++) {
        contour.x(i) = points[i].x();
        contour.y(i) = points[i].y();
    }
    return contour;
}

/// The points of a polyline with its edges split into pieces of at most `max_edge`, 100 each.
Polyline split_edges(const Polyline &points, double max_edge) {
    Polyline split;
    for (std::size_t i = 0; i + 1 < points.size(); i++) {
        Point edge = points[i + 1] - points[i];
        int pieces = std::clamp(std::ceil(edge.norm() / max_edge), 1.0, 100.0);
        for (int k = 0; k < pieces; k++) split.push_back(points[i] + edge * k / pieces);
    }
    split.push_back(points.back());
    return split;
}

/// The longest hop a tree connecting all `points` cannot do without.
double largest_linking_gap(const Polyline &points) {
    std::vector<double> to_tree(points.size(), INFINITE);
    std::vector<bool> in_tree(points.size(), false);
    double largest = 0;
    std::size_t joined = 0;
    for (std::size_t step = 1; step < points.size(); step++) {
        in_tree[joined] = true;
        std::size_t nearest = 0;
        double closest = INFINITE;
        for (std::size_t k = 0; k < points.size(); k++) {
            if (in_tree[k]) continue;
            to_tree[k] = std::min(to_tree[k], (points[k] - points[joined]).squaredNorm());
            if (to_tree[k] < closest) {
                closest = to_tree[k];
                nearest = k;
            }
        }
        largest = std::max(largest, closest);
        joined = nearest;
    }
    return std::sqrt(largest);
}

/// Rises from 0 to 4 with the counterclockwise angle of a direction whose cross and dot product
/// with a reference are given.
double turn_measure(double cross, double dot) {
    if (cross >= 0) return dot >= 0 ? cross / (cross + dot) : 1 - dot / (cross - dot);
    return dot <= 0 ? 2 + cross / (cross + dot) : 3 + dot / (dot - cross);
}

/// A ball in contact with a point of a cloud.
struct Contact {
    int point;
    Point centre;
};

/// A ball rolled around the outside of a cloud of points.
class RollingBall {
public:
    RollingBall(const Polyline &points, double radius) : points(points), radius(radius) {
        for (std::size_t k = 0; k < points.size(); k++)
            buckets[cell_of(points[k])].push_back(k);
    }

    /// The points touched in order, counterclockwise from the foremost, each with the ball as it
    /// reaches the point.
    std::vector<int> contacts() const {
        auto foremost = std::ranges::min_element(points, {}, [](const Point &p) { return p.x(); });
        Contact at{int(foremost - points.begin()), *foremost - Point(radius, 0)};
        std::vector<int> touched;
        Point first_centre = at.centre;
        for (std::size_t step = 0; step < 4 * points.size() + 100; step++) {
            std::optional<Contact> next = pivot(at);
            if (!next) break;
            // a single membrane is touched from both sides, so the ball has to be back as well
            if (!touched.empty() && at.point == touched[0] &&
                (next->centre - first_centre).norm() < 1e-12)
                break;
            if (touched.empty()) first_centre = next->centre;
            touched.push_back(at.point);
            at = *next;
        }
        return touched;
    }

private:
    Cell cell_of(const Point &point) const {
        return {std::floor(point.x() / (2 * radius)), std::floor(point.y() / (2 * radius))};
    }

    /// The ball turned counterclockwise about the point it touches until it touches another.
    std::optional<Contact> pivot(const Contact &from) const {
        const Point &about = points[from.point];
        Point arm = from.centre - about;
        auto [column, row] = cell_of(about);
        double least_turn = INFINITE;
        std::optional<Contact> reached;
        for (int i = column - 1; i <= column + 1; i++)
            for (int j = row - 1; j <= row + 1; j++) {
                auto bucket = buckets.find({i, j});
                if (bucket == buckets.end()) continue;
                for (int other : bucket->second) {
                    Point apart = points[other] - about;
                    double span = apart.squaredNorm();
                    if (other == from.point || span < SAME_SQUARED ||
                        span > 4 * radius * radius)
                        continue;
                    double out = std::sqrt(std::max(radius * radius / span - 0.25, 0.0));
                    for (double side : {out, -out}) {
                        Point turned =
                            apart / 2 + side * Point(-apart.y(), apart.x());
                        if ((turned - arm).squaredNorm() < SAME_SQUARED) continue;
                        double turn = turn_measure(cross(arm, turned), arm.dot(turned));
                        if (turn < 1e-9 || turn >= least_turn) continue;
                        least_turn = turn;
                        reached = Contact{other, about + turned};
                    }
                }
            }
        return reached;
    }

    const Polyline &points;
    const double radius;
    std::map<Cell, std::vector<int>> buckets; ///< points in each square of the ball's diameter
};

/// Add the arc about `centre` from the angle `from` through `sweep`, within 1e-6 of a circle; one
/// point where it has no length.
void add_arc(Polyline &points, const Point &centre, double radius, double from, double sweep) {
    int steps = radius * std::abs(sweep) < 1e-12
                    ? 0
                    : std::clamp(std::ceil(std::abs(sweep) / std::sqrt(8e-6 / radius)), 1.0, 400.0);
    for (int k = 0; k <= steps; k++) {
        double angle = from + sweep * k / std::max(steps, 1);
        points.push_back(centre + radius * Point(std::cos(angle), std::sin(angle)));
    }
}

/// A closed polyline without the loops it makes by crossing itself, the crossing in their place.
Polyline without_loops(const Polyline &closed) {
    Polyline simple{closed[0]};
    for (std::size_t k = 1; k <= closed.size(); k++) {
        bool closing = k == closed.size();
        const Point &to = closed[closing ? 0 : k];
        Point from = simple.back();
        for (std::size_t j = closing ? 1 : 0; j + 2 < simple.size(); j++) {
            Point start = simple[j], end = simple[j + 1];
            if (!segments_cross(start, end, from, to)) continue;
            double before = side_of_line(start, end, from);
            double share = before / (before - side_of_line(start, end, to));
            simple.resize(j + 1);
            simple.push_back(from + share * (to - from));
            break;
        }
        if (!closing) simple.push_back(to);
    }
    return simple;
}

/// The closed polygon through what a ball of `radius` touches of `points`, moved out by
/// `clearance`; empty where it touches fewer than three.
Polyline offset_hull(const Polyline &points, double radius, double clearance) {
    std::vector<int> touched = RollingBall(points, radius).contacts();
    if (touched.size() < 3) return {};
    auto outward = [&](int from, int to) {
        Point edge = points[to] - points[from];
        return std::atan2(-edge.x(), edge.y());
    };
    Polyline outline;
    double from = outward(touched.back(), touched.front());
    for (std::size_t k = 0; k < touched.size(); k++) {
        const Point &corner = points[touched[k]];
        double to = outward(touched[k], touched[(k + 1) % touched.size()]);
        double turn = std::remainder(to - from, 2 * std::numbers::pi);
        if (turn >= 0) {
            add_arc(outline, corner, clearance, from, turn);
        } else {
            double middle = from + turn / 2;
            outline.push_back(corner + clearance * Point(std::cos(middle), std::sin(middle)));
        }
        from = to;
    }
    return without_loops(outline);
}

/// Turning per length at each node, averaged over the window `band` about it.
VectorXd smoothed_curvature(const VectorXd &length, const VectorXd &turn, double band) {
    int last = turn.size() - 1, low = 0, high = 0;
    VectorXd total(turn.size()), density(turn.size());
    double sum = 0;
    for (int k = 0; k <= last; k++) total(k) = sum += turn(k);
    for (int k = 0; k <= last; k++) {
        while (low < last && length(low) < length(k) - band / 2) low++;
        while (high < last && length(high + 1) <= length(k) + band / 2) high++;
        double span = length(high) - length(low);
        density(k) = span > 0 ? (total(high) - total(low) + turn(low)) / span : 0;
    }
    return density;
}

/// Ascending `stations` pushed apart to gaps of at least `least`, or the mean gap where that is
/// shorter, the first and the last in place.
VectorXd spaced_out(const VectorXd &stations, double least) {
    int n_gaps = stations.size() - 1;
    if (n_gaps < 2) return stations;
    Eigen::ArrayXd gap = stations.tail(n_gaps) - stations.head(n_gaps);
    double total = gap.sum();
    least = std::min(least, total / n_gaps);
    for (int round = 0; round < 20; round++) {
        double missing = (least - gap).max(0).sum(), spare = (gap - least).max(0).sum();
        if (missing <= 1e-15 * total || spare <= 0) break;
        double kept = 1 - std::min(missing / spare, 1.0);
        gap = least + (gap - least).max(0) * kept;
    }
    gap *= total / gap.sum();
    VectorXd spaced = stations;
    for (int k = 1; k < n_gaps; k++) spaced(k) = spaced(k - 1) + gap(k - 1);
    return spaced;
}

/// `n_points` along a polyline, closer at both ends and where it turns.
Polyline resampled(const Polyline &line, int n_points, double curvature_weight) {
    int last = line.size() - 1;
    int n_panels = std::max(n_points - 1, 1);
    VectorXd turn = VectorXd::Zero(last + 1), length = turn, measure = turn;
    for (int k = 1; k <= last; k++) length(k) = length(k - 1) + (line[k] - line[k - 1]).norm();
    for (int k = 1; k < last; k++) {
        Point before = line[k] - line[k - 1], after = line[k + 1] - line[k];
        turn(k) = std::abs(std::remainder(std::atan2(after.y(), after.x()) -
                                              std::atan2(before.y(), before.x()),
                                          2 * std::numbers::pi));
    }
    VectorXd curvature = smoothed_curvature(length, turn, 3 * length(last) / n_panels);
    for (int k = 1; k <= last; k++)
        measure(k) = measure(k - 1) +
                     (length(k) - length(k - 1)) *
                         (1 + curvature_weight * (curvature(k - 1) + curvature(k)) / 2);

    VectorXd angles = VectorXd::LinSpaced(n_points, 0, std::numbers::pi);
    VectorXd stations = spaced_out(measure(last) * (1 - angles.array().cos()) / 2,
                                   MIN_PANEL_FRACTION * measure(last) / n_panels);
    Polyline points;
    for (double station : stations) {
        int k = std::upper_bound(measure.begin(), measure.end(), station) - measure.begin() - 1;
        k = std::clamp(k, 0, last - 1);
        double panel = std::max(measure(k + 1) - measure(k),
                                std::numeric_limits<double>::epsilon());
        double share = std::clamp((station - measure(k)) / panel, 0.0, 1.0);
        points.push_back((1 - share) * line[k] + share * line[k + 1]);
    }
    return points;
}

/// The node of a closed outline furthest from its first.
int opposite(const Polyline &outline) {
    auto distance = [&](const Point &point) { return (point - outline[0]).squaredNorm(); };
    return std::ranges::max_element(outline, {}, distance) - outline.begin();
}

} // namespace

Contour shrink_wrap(const Contour &cloud, const ShrinkWrap &method) {
    if (method.n_points < 2 || !(method.min_concave_radius > 0) || !(method.clearance >= 0) ||
        !(method.min_clearance >= 0))
        throw std::invalid_argument("a shrink wrap needs two points per surface, a ball and no "
                                    "negative clearance");
    check_contour(cloud, 3);
    Polyline points = points_of(normalized(cloud));
    double clearance = std::max(method.clearance, method.min_clearance);
    if ((points.back() - points.front()).norm() < CLOSED_GAP) {
        points = split_edges(points, std::min(0.01, method.min_concave_radius / 2));
        clearance = method.clearance;
    }
    double radius = std::max(method.min_concave_radius, 1.01 * largest_linking_gap(points) / 2);
    Polyline outline = offset_hull(points, radius, clearance);
    if (outline.size() < 3)
        throw std::runtime_error("a ball of " + std::to_string(radius) +
                                 " chord finds no contour; the points are too few or too thin");

    auto rearmost = std::ranges::max_element(outline, {}, [](const Point &p) { return p.x(); });
    std::ranges::rotate(outline, rearmost);
    int nose = opposite(outline);
    auto mean_height = [&](int first, int last) {
        double sum = 0;
        for (int k = first; k <= last; k++) sum += outline[k].y();
        return sum / (last - first + 1);
    };
    if (mean_height(0, nose) < mean_height(nose, outline.size() - 1)) {
        std::reverse(outline.begin() + 1, outline.end());
        nose = opposite(outline);
    }
    outline.push_back(outline[0]);
    Polyline wrapped = resampled({outline.begin(), outline.begin() + nose + 1}, method.n_points,
                                 method.curvature_weight);
    Polyline lower = resampled({outline.begin() + nose, outline.end()}, method.n_points,
                               method.curvature_weight);
    wrapped.insert(wrapped.end(), lower.begin() + 1, lower.end());
    return contour_through(wrapped);
}

std::optional<std::pair<int, int>> crossing_panels(const Contour &contour) {
    check_contour(contour, 1);
    Polyline nodes = points_of(contour);
    if (nodes.back() != nodes.front()) nodes.push_back(nodes.front());
    int n_panels = nodes.size() - 1;
    for (int i = 0; i < n_panels; i++)
        for (int j = i + 2; j < n_panels; j++)
            if (segments_cross(nodes[i], nodes[i + 1], nodes[j], nodes[j + 1])) return {{i, j}};
    return {};
}

std::pair<double, double> surface_heights(const Contour &contour, double x) {
    check_contour(contour, 2);
    double lower = INFINITE, upper = -INFINITE;
    int n_crossings = 0;
    for (int i = 0; i + 1 < contour.size(); i++) {
        auto [least, most] = std::minmax({contour.x(i), contour.x(i + 1)});
        if (x < least || x >= most) continue;
        double share = (x - contour.x(i)) / (contour.x(i + 1) - contour.x(i));
        double height = contour.y(i) + share * (contour.y(i + 1) - contour.y(i));
        lower = std::min(lower, height);
        upper = std::max(upper, height);
        n_crossings++;
    }
    if (n_crossings < 2)
        throw std::invalid_argument("a contour with " + std::to_string(n_crossings) +
                                    " surfaces at x = " + std::to_string(x) +
                                    ", where a closed one has two");
    return {lower, upper};
}

Contour turn_trailing_edge(Contour contour, double angle, double hinge_x, double hinge_y) {
    double cosine = std::cos(angle), sine = std::sin(angle);
    for (int i = 0; i < contour.size(); i++) {
        double along = contour.x(i) - hinge_x, up = contour.y(i) - hinge_y;
        if (along <= 0) continue;
        contour.x(i) = hinge_x + along * cosine + up * sine;
        contour.y(i) = hinge_y - along * sine + up * cosine;
    }
    return contour;
}

DeformedSection deform_section(const Contour &contour, double delta,
                               const Deflection &deflection, const ShrinkWrap &wrap) {
    ShrinkWrap tight = wrap;
    tight.clearance = 0;
    Contour turned = contour;
    if (delta != 0) {
        double height = deflection.thickness_frac;
        if (deflection.flip_thickness_neg && delta < 0) height = 1 - height;
        auto [lower, upper] = surface_heights(contour, deflection.crease_frac);
        turned = turn_trailing_edge(contour, delta, deflection.crease_frac,
                                    lower + height * (upper - lower));
    }
    Contour wrapped = shrink_wrap(turned, tight);
    KulfanFit fit = fit_kulfan(wrapped);
    return {std::move(wrapped), std::move(fit)};
}

} // namespace vsm
