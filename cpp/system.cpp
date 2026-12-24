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
        if (tube.model == TubeModel::ELASTIC || tube.model == TubeModel::ELASTIC_ENERGY)
            throw std::invalid_argument("the tube " + tube.name
                                        + " is of springs, which do not split");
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
            element.damping = tube.damping / (n_parts * n_parts);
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

void remove_wing(KiteSystem &system) {
    system.wing.reset();
    system.stations.clear();
    system.flaps.clear();
    for (Point &point : system.points) point.station = -1;
    for (Segment &segment : system.segments) segment.has_drag = true;
}

} // namespace symawe
