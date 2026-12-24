#include "place_tethers.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace symawe {
namespace {

/// Groups of indices that are joined pair by pair.
class Groups {
public:
    explicit Groups(int count) : parents(count) { std::iota(parents.begin(), parents.end(), 0); }
    int of(int k) const { return parents[k] == k ? k : of(parents[k]); }
    void join(int a, int b) { parents[of(a)] = of(b); }

private:
    std::vector<int> parents;
};

[[noreturn]] void refuse(const Tether &tether, const std::string &problem) {
    throw std::invalid_argument("the tether " + tether.name + " " + problem);
}

/// The points along a tether, from its start.
std::vector<int> points_along(const KiteSystem &system, const Tether &tether) {
    std::vector<int> points = {tether.start};
    for (int k : tether.segments) {
        const Segment &segment = system.segments[k];
        if (segment.src != points.back() && segment.dst != points.back())
            refuse(tether, "is no chain of segments from its start_point");
        points.push_back(segment.src == points.back() ? segment.dst : segment.src);
    }
    if (points.back() != tether.end) refuse(tether, "does not lead to its end_point");
    return points;
}

double placed_length(const KiteSystem &system, const std::vector<int> &along) {
    double length = 0;
    for (size_t k = 1; k < along.size(); k++)
        length += (system.points[along[k]].pos - system.points[along[k - 1]].pos).norm();
    return length;
}

/// A tether that is placed at a length.
struct Placed {
    const Tether *tether;
    double length;
    std::vector<int> along;  ///< its points, from the held one
    std::set<int> hanging;   ///< the points that move with its other end, but those inside it
};

/// The move [m] along the mean of `spans` that gives them the mean length `length`.
Vector3d standoff(const std::vector<Vector3d> &spans, double length) {
    Vector3d direction = Vector3d::Zero();
    for (const Vector3d &span : spans) direction += span;
    direction.normalize();
    double along = 0;
    for (int step = 0; step < 50; step++) {
        double mean = 0, slope = 0;
        for (const Vector3d &span : spans) {
            Vector3d moved = span + along * direction;
            mean += moved.norm() / spans.size();
            slope += moved.dot(direction) / moved.norm() / spans.size();
        }
        if (std::abs(mean - length) < 1e-12 * length) break;
        along -= (mean - length) / slope;
    }
    return along * direction;
}

/// Moves the ends of a system's tethers.
class Placing {
public:
    explicit Placing(KiteSystem &system)
        : system(system), joined(system.bodies.size()), carried(system.bodies.size()) {
        for (const Tube &tube : system.tubes) {
            joined.join(tube.body_a, tube.body_b);
            if (!is_fixed(tube.body_a) && !is_fixed(tube.body_b))
                carried.join(tube.body_a, tube.body_b);
        }
        for (const Winch &winch : system.winches) held.insert(winch.point);
        for (size_t k = 0; k < system.points.size(); k++) {
            std::vector<int> bodies = carriers(k);
            bool on_fixed = !bodies.empty() && std::ranges::all_of(bodies, [&](int body) {
                return is_fixed(body);
            });
            if (system.points[k].fixed || on_fixed) held.insert(k);
            for (int body : bodies) riders[joined.of(body)].insert(k);
        }
        if (system.wing)
            for (const std::vector<int> &chord : system.wing->chords)
                wing_points.insert(chord.begin(), chord.end());
    }

    void place(const std::vector<TetherStart> &starts) {
        std::vector<Placed> placed;
        for (size_t k = 0; k < starts.size(); k++)
            if (starts[k].stretched_length)
                if (Placed one = reach_of(system.tethers[k], *starts[k].stretched_length);
                    !one.along.empty())
                    placed.push_back(one);
        Groups together(placed.size());
        for (size_t a = 0; a < placed.size(); a++)
            for (size_t b = 0; b < a; b++)
                if (meet(placed[a], placed[b])) together.join(a, b);
        std::map<int, std::vector<const Placed *>> clusters;
        for (size_t k = 0; k < placed.size(); k++) clusters[together.of(k)].push_back(&placed[k]);
        for (const auto &[root, cluster] : clusters) move(cluster);
    }

private:
    bool is_fixed(int body) const { return system.bodies[body].fixed; }

    std::vector<int> carriers(int point) const {
        const Point &one = system.points[point];
        if (one.body >= 0) return {one.body};
        if (one.tube >= 0) return {system.tubes[one.tube].body_a, system.tubes[one.tube].body_b};
        return {};
    }

    /// What of the tether moves; nothing along it where both ends are held at its length.
    Placed reach_of(const Tether &tether, double length) const {
        Placed one{&tether, length, points_along(system, tether), {}};
        if (!(placed_length(system, one.along) > 0)) refuse(tether, "has no length to scale");
        bool at_start = held.contains(tether.start), at_end = held.contains(tether.end);
        if (at_start && at_end) {
            if (std::abs(placed_length(system, one.along) - length) > 1e-6 * length)
                refuse(tether, "has both ends held, so it cannot be placed at a length");
            return {};
        }
        if (!at_start && !at_end)
            refuse(tether, "has neither end on a fixed or winch point, so it cannot be placed at "
                           "a length");
        if (at_end) std::ranges::reverse(one.along);
        one.hanging = hanging_from(tether, one.along);
        return one;
    }

    std::set<int> hanging_from(const Tether &tether, const std::vector<int> &along) const {
        std::set<int> own(tether.segments.begin(), tether.segments.end()), hanging;
        std::set<int> met(along.begin(), along.end());
        std::vector<int> queue = {along.back()};
        auto reach = [&](int point) {
            if (point == along.front())
                refuse(tether, "cannot be placed at a length: what hangs from it leads back to "
                               "its held end");
            if (!met.insert(point).second || held.contains(point)) return;
            hanging.insert(point);
            queue.push_back(point);
        };
        while (!queue.empty()) {
            int current = queue.back();
            queue.pop_back();
            for (size_t k = 0; k < system.segments.size(); k++) {
                const Segment &segment = system.segments[k];
                if (own.contains(k)) continue;
                if (segment.src == current) reach(segment.dst);
                if (segment.dst == current) reach(segment.src);
            }
            for (int body : carriers(current))
                for (int sibling : riders.at(joined.of(body)))
                    if (sibling != current) reach(sibling);
            if (wing_points.contains(current))
                for (int sibling : wing_points)
                    if (sibling != current) reach(sibling);
        }
        return hanging;
    }

    bool meet(const Placed &a, const Placed &b) const {
        auto touched = [&](const Placed &one) {
            std::set<int> points = one.hanging;
            for (int point : one.along)
                if (!held.contains(point)) points.insert(point);
            return points;
        };
        std::set<int> of_b = touched(b);
        return std::ranges::any_of(touched(a), [&](int point) { return of_b.contains(point); });
    }

    void move(const std::vector<const Placed *> &cluster) {
        auto pos = [&](int point) -> Vector3d & { return system.points[point].pos; };
        std::vector<Vector3d> spans;
        double length = 0;
        for (const Placed *one : cluster) {
            spans.push_back(pos(one->along.back()) - pos(one->along.front()));
            length += one->length / cluster.size();
        }
        Vector3d by = standoff(spans, length);
        if (by.isZero(1e-12 * length)) return;
        std::set<int> moved, bodies;
        for (const Placed *one : cluster) {
            moved.insert(one->hanging.begin(), one->hanging.end());
            moved.insert(one->along.back());
        }
        for (int point : moved)
            for (int body : carriers(point))
                if (!is_fixed(body)) bodies.insert(carried.of(body));
        std::vector<std::vector<double>> shares;
        for (const Placed *one : cluster) {
            std::vector<double> share = {0};
            for (size_t k = 1; k < one->along.size(); k++)
                share.push_back(share.back()
                                + (pos(one->along[k]) - pos(one->along[k - 1])).norm());
            shares.push_back(share);
        }
        for (int point : moved) pos(point) += by;
        for (size_t k = 0; k < system.bodies.size(); k++)
            if (bodies.contains(carried.of(k)) && !is_fixed(k)) system.bodies[k].pos += by;
        for (size_t k = 0; k < cluster.size(); k++) {
            const std::vector<int> &along = cluster[k]->along;
            Vector3d from = pos(along.front()), span = pos(along.back()) - from;
            for (size_t i = 1; i + 1 < along.size(); i++)
                pos(along[i]) = from + shares[k][i] / shares[k].back() * span;
        }
    }

    KiteSystem &system;
    Groups joined, carried; ///< bodies by all tubes, and by those between free bodies
    std::set<int> held;     ///< points that stay
    std::map<int, std::set<int>> riders; ///< points on each group of joined bodies
    std::set<int> wing_points;           ///< of a wing of points, which stays as it is
};

double rest_length_of(const KiteSystem &system, const Tether &tether, const TetherStart &start) {
    if (start.force && start.stretch_frac)
        refuse(tether, "has both an init_tether_force and an init_stretch_frac");
    if (!start.stretched_length && !start.force && !start.stretch_frac)
        return rest_length(system, tether.segments);
    double stretched = placed_length(system, points_along(system, tether));
    if (!(stretched > 0)) refuse(tether, "has no placed length");
    if (start.stretch_frac) {
        if (!(*start.stretch_frac > 0)) refuse(tether, "needs an init_stretch_frac above 0");
        return stretched * *start.stretch_frac;
    }
    if (!start.force || *start.force == 0) return stretched;
    const Segment &first = system.segments[tether.segments.at(0)];
    for (int k : tether.segments)
        if (!system.segments[k].law.name.empty()
            || std::abs(system.segments[k].unit_stiffness - first.unit_stiffness)
                   > 1e-8 * first.unit_stiffness)
            refuse(tether, "needs segments of one linear stiffness for an init_tether_force");
    return stretched / (1 + *start.force / first.unit_stiffness);
}

} // namespace

void place_tethers(KiteSystem &system, const std::vector<TetherStart> &starts) {
    Placing(system).place(starts);
    for (size_t k = 0; k < starts.size(); k++) {
        Tether &tether = system.tethers[k];
        tether.length = rest_length_of(system, tether, starts[k]);
        double scale = tether.length / rest_length(system, tether.segments);
        for (int segment : tether.segments) system.segments[segment].rest_length *= scale;
    }
}

} // namespace symawe
