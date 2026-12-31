#include "system.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace symawe {
namespace {

void require_parts(int n_parts) {
    if (n_parts < 1) throw std::invalid_argument("a line or tube splits into one part or more");
}

/// The points at the other ends of the segments at each point.
std::vector<std::vector<int>> neighbours_of(const KiteSystem &system) {
    std::vector<std::vector<int>> neighbours(system.points.size());
    for (const Segment &segment : system.segments) {
        neighbours[segment.src].push_back(segment.dst);
        neighbours[segment.dst].push_back(segment.src);
    }
    return neighbours;
}

} // namespace

Eigen::Quaterniond quaternion_of(const Vector4d &quat) {
    return Eigen::Quaterniond(quat[0], quat[1], quat[2], quat[3]).normalized();
}

Vector4d scalar_first(const Eigen::Quaterniond &quat) {
    return {quat.w(), quat.x(), quat.y(), quat.z()};
}

Vector3d rotated(const Vector4d &quat, const Vector3d &vector) {
    return quaternion_of(quat) * vector;
}

void require_profile_law(double law) {
    if (law != 0 && law != 1 && law != 2 && law != 3)
        throw std::invalid_argument("the wind has no profile law " + std::to_string(law));
}

double rest_length(const KiteSystem &system, const std::vector<int> &segments) {
    double length = 0;
    for (int k : segments) length += system.segments[k].rest_length;
    return length;
}

void settle_rest_lengths(KiteSystem &system) {
    for (const Tether &tether : system.tethers) {
        double stretch = tether.length / rest_length(system, tether.segments);
        for (int k : tether.segments) system.segments[k].rest_length *= stretch;
    }
    for (const Pulley &pulley : system.pulleys)
        system.segments[pulley.second].rest_length +=
            pulley.length - rest_length(system, {pulley.first, pulley.second});
}

void split_lines(KiteSystem &system, int n_parts) {
    require_parts(n_parts);
    if (n_parts == 1) return;
    settle_rest_lengths(system);
    std::set<int> in_pulley;
    for (const Pulley &pulley : system.pulleys) in_pulley.insert({pulley.first, pulley.second});
    std::vector<Segment> kept, parts;
    std::vector<std::vector<int>> became(system.segments.size()); // in `kept`, then in `parts`
    for (size_t k = 0; k < system.segments.size(); k++) {
        const Segment &line = system.segments[k];
        if (line.has_drag && !in_pulley.contains(k)) continue;
        became[k] = {static_cast<int>(kept.size())};
        kept.push_back(line);
    }
    for (size_t k = 0; k < system.segments.size(); k++) {
        if (!became[k].empty()) continue;
        const Segment &line = system.segments[k];
        const Point start = system.points[line.src], end = system.points[line.dst];
        for (int i = 1; i <= n_parts; i++) {
            became[k].push_back(kept.size() + parts.size());
            Segment part = line;
            part.name = line.name + "_" + std::to_string(i);
            if (part.part_of.empty()) part.part_of = line.name;
            part.rest_length = line.rest_length / n_parts;
            if (part.depower_lengths) *part.depower_lengths /= n_parts;
            if (i > 1) part.src = system.points.size() - 1;
            if (i < n_parts) {
                part.dst = system.points.size();
                double share = double(i) / n_parts;
                system.points.push_back({.name = line.name + "_point_" + std::to_string(i),
                                         .pos = start.pos + share * (end.pos - start.pos),
                                         .vel = start.vel + share * (end.vel - start.vel)});
            }
            parts.push_back(part);
        }
    }
    kept.insert(kept.end(), parts.begin(), parts.end());
    system.segments = std::move(kept);
    for (Pulley &pulley : system.pulleys) {
        pulley.first = became[pulley.first][0];
        pulley.second = became[pulley.second][0];
    }
    for (Tether &tether : system.tethers) {
        std::vector<int> chain;
        for (int k : tether.segments)
            chain.insert(chain.end(), became[k].begin(), became[k].end());
        tether.segments = std::move(chain);
    }
}

void split_tubes(KiteSystem &system, int n_parts) {
    require_parts(n_parts);
    if (n_parts == 1) return;
    std::vector<Vector3d> starts, chords;
    std::vector<Tube> elements;
    for (const Tube &tube : system.tubes) {
        const Body a = system.bodies[tube.body_a], b = system.bodies[tube.body_b];
        bool springs = tube.is_of_springs();
        Vector3d start = a.pos + rotated(a.quat, tube.anchor_a);
        Vector3d chord = b.pos + rotated(b.quat, tube.anchor_b) - start;
        auto velocity = [](const Body &body, const Vector3d &anchor) -> Vector3d {
            return body.vel + rotated(body.quat, body.omega_b.cross(anchor));
        };
        Vector3d vel_a = velocity(a, tube.anchor_a), vel_b = velocity(b, tube.anchor_b);
        starts.push_back(start), chords.push_back(chord);
        double mass = 0.5 * (a.mass + b.mass) / n_parts, length = chord.norm() / n_parts;
        for (int i = 1; i <= n_parts; i++) {
            Tube element = tube;
            element.name = tube.name + "_" + std::to_string(i);
            if (element.part_of.empty()) element.part_of = tube.name;
            if (springs) // in a row, each as many times stiffer, as a beam of their rigidity is
                for (double Tube::*stiffness :
                     {&Tube::axial_stiffness, &Tube::shear_stiffness, &Tube::torsion_stiffness,
                      &Tube::bending_stiffness_y, &Tube::bending_stiffness_z})
                    element.*stiffness *= n_parts;
            else element.damping = tube.damping / (n_parts * n_parts);
            element.rest_length = tube.rest_length / n_parts;
            if (i > 1) {
                element.body_a = system.bodies.size() - 1;
                element.anchor_a.setZero();
            }
            if (i < n_parts) {
                element.body_b = system.bodies.size();
                element.anchor_b.setZero();
                system.bodies.push_back(
                    {.name = tube.name + "_body_" + std::to_string(i),
                     .pos = start + double(i) / n_parts * chord,
                     .quat = a.quat,
                     .mass = mass,
                     .inertia = mass * length * length / 12
                                * Symmetric{1, 1, 1, 0, 0, 0},
                     .vel = vel_a + double(i) / n_parts * (vel_b - vel_a),
                     .omega_b = a.omega_b});
            }
            elements.push_back(element);
        }
    }
    system.tubes = std::move(elements);
    for (Point &point : system.points) {
        if (point.tube < 0) continue;
        const Vector3d &chord = chords[point.tube];
        double along = (point.pos - starts[point.tube]).dot(chord) / chord.squaredNorm();
        point.tube = point.tube * n_parts
                     + std::clamp(static_cast<int>(along * n_parts), 0, n_parts - 1);
    }
}

double ForceLaw::at(double x) const {
    int cell = std::ranges::upper_bound(strain, x) - strain.begin() - 1;
    cell = std::clamp(cell, 0, static_cast<int>(strain.size()) - 2);
    double slope = (force[cell + 1] - force[cell]) / (strain[cell + 1] - strain[cell]);
    return force[cell] + slope * (x - strain[cell]);
}

std::vector<int> wing_points(const KiteSystem &system, int index) {
    const Wing &wing = system.wings[index];
    std::set<int> points;
    for (const WeightedPoints *group :
         {&wing.origin, &wing.z_from, &wing.z_to, &wing.y_from, &wing.y_to})
        for (auto [point, weight] : *group) points.insert(point);
    for (const std::vector<int> &chord : wing.chords) points.insert(chord.begin(), chord.end());
    if (wing.mesh)
        for (const std::vector<int> *edge : {&wing.mesh->strut_le, &wing.mesh->strut_te})
            points.insert(edge->begin(), edge->end());
    for (const Station &station : system.stations)
        if (station.wing == index) points.insert(station.points.begin(), station.points.end());
    for (size_t k = 0; k < system.points.size(); k++) {
        const Point &point = system.points[k];
        if (point.wing == index || (wing.body >= 0 && point.body == wing.body)) points.insert(k);
    }
    return {points.begin(), points.end()};
}

std::vector<int> damping_wings(const KiteSystem &system) {
    int n = system.points.size();
    std::vector<int> wing_of(n, -1);
    for (size_t wing = 0; wing < system.wings.size(); wing++)
        for (int point : wing_points(system, wing)) wing_of[point] = wing;
    std::vector<char> held(n, 0);
    for (const Winch &winch : system.winches) held[winch.point] = 1;
    for (int k = 0; k < n; k++) {
        const Point &point = system.points[k];
        if (point.fixed || (point.body >= 0 && system.bodies[point.body].fixed)) held[k] = 1;
    }
    auto loose = [&](int k) { return wing_of[k] < 0 && !held[k] && system.points[k].free(); };
    auto counts_for = [&](int k) {
        int body = system.points[k].body;
        return wing_of[k] >= 0 || body < 0 ? wing_of[k] : system.bodies[body].wing;
    };
    std::vector<std::vector<int>> neighbours = neighbours_of(system);
    std::vector<int> damping = wing_of;
    std::vector<char> seen(n, 0);
    for (int start = 0; start < n; start++) {
        if (seen[start] || !loose(start)) continue;
        std::vector<int> chain = {start};
        std::set<int> touched;
        seen[start] = 1;
        for (size_t at = 0; at < chain.size(); at++)
            for (int next : neighbours[chain[at]]) {
                if (loose(next)) {
                    if (!std::exchange(seen[next], 1)) chain.push_back(next);
                } else if (int wing = counts_for(next); !held[next] && wing >= 0) {
                    touched.insert(wing);
                }
            }
        if (touched.size() != 1) continue;
        for (int k : chain) damping[k] = *touched.begin();
    }
    for (int k = 0; k < n; k++)
        if (loose(k) && damping[k] < 0 && !system.points[k].damping_b.isZero(0))
            throw std::invalid_argument("the point " + system.points[k].name + " is damped against "
                                        "the frame of a wing, but hangs from none or several");
    return damping;
}

std::vector<int> damping_wings_of_bodies(const KiteSystem &system) {
    std::vector<int> damping = column(system.bodies, &Body::wing);
    for (size_t wing = 0; wing < system.wings.size(); wing++)
        if (int body = system.wings[wing].body; body >= 0 && damping[body] < 0)
            damping[body] = wing;
    if (system.wings.size() == 1) std::ranges::replace(damping, -1, 0);
    return damping;
}

std::vector<int> kites_of(const KiteSystem &system) {
    int n = system.points.size(), n_wings = system.wings.size();
    std::vector<int> kite(n + system.bodies.size(), n_wings > 1 ? -1 : 0);
    if (n_wings <= 1) return kite;
    std::vector<std::vector<int>> joined(kite.size());
    auto join = [&](int a, int b) { joined[a].push_back(b), joined[b].push_back(a); };
    for (const Segment &segment : system.segments) join(segment.src, segment.dst);
    for (const Face &face : system.faces)
        for (int corner : {1, 2}) join(face.points[0], face.points[corner]);
    for (const Tube &tube : system.tubes) join(n + tube.body_a, n + tube.body_b);
    std::vector<char> held(kite.size(), 0);
    for (const Winch &winch : system.winches) held[winch.point] = 1;
    for (int k = 0; k < n; k++) {
        const Point &point = system.points[k];
        if (point.body >= 0) join(k, n + point.body);
        if (point.tube >= 0) join(k, n + system.tubes[point.tube].body_a);
        if (point.fixed) held[k] = 1;
    }
    for (size_t k = 0; k < system.bodies.size(); k++) held[n + k] = system.bodies[k].fixed;
    std::vector<int> reached;
    auto take = [&](int k, int wing) {
        if (kite[k] < 0) kite[k] = wing, reached.push_back(k);
    };
    for (int wing = 0; wing < n_wings; wing++) {
        for (int point : wing_points(system, wing)) take(point, wing);
        if (int body = system.wings[wing].body; body >= 0) take(n + body, wing);
    }
    for (size_t at = 0; at < reached.size(); at++)
        if (int from = reached[at]; !held[from])
            for (int to : joined[from]) take(to, kite[from]);
    std::ranges::replace(kite, -1, 0);
    return kite;
}

int base_point_of(const KiteSystem &system, const std::vector<int> &members) {
    int n = system.points.size(), n_bodies = system.bodies.size();
    if (members.empty()) return -1;
    Groups joined(n + n_bodies);
    for (const Segment &segment : system.segments) joined.join(segment.src, segment.dst);
    for (const Face &face : system.faces)
        for (int corner : {1, 2}) joined.join(face.points[0], face.points[corner]);
    for (const Tube &tube : system.tubes) joined.join(n + tube.body_a, n + tube.body_b);
    for (int k = 0; k < n; k++) {
        const Point &point = system.points[k];
        if (point.body >= 0) joined.join(k, n + point.body);
        if (point.tube >= 0) joined.join(k, n + system.tubes[point.tube].body_a);
    }
    for (int member : members) joined.join(member, members.front());
    int own = joined.of(members.front());
    for (const Winch &winch : system.winches)
        if (joined.of(winch.point) == own) return winch.point;
    for (int k = 0; k < n; k++)
        if (system.points[k].fixed && joined.of(k) == own) return k;
    return -1;
}

void remove_wing(KiteSystem &system) {
    system.wings.clear();
    system.stations.clear();
    system.flaps.clear();
    for (Point &point : system.points) point.station = -1;
    for (Segment &segment : system.segments) segment.has_drag = segment.has_spring = true;
}

} // namespace symawe
