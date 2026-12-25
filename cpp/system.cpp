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

void split_lines(KiteSystem &system, int n_parts) {
    require_parts(n_parts);
    if (n_parts == 1) return;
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
        Vector3d start = system.points[line.src].pos, end = system.points[line.dst].pos;
        for (int i = 1; i <= n_parts; i++) {
            became[k].push_back(kept.size() + parts.size());
            Segment part = line;
            part.name = line.name + "_" + std::to_string(i);
            part.rest_length = line.rest_length / n_parts;
            if (i > 1) part.src = system.points.size() - 1;
            if (i < n_parts) {
                part.dst = system.points.size();
                system.points.push_back({.name = line.name + "_point_" + std::to_string(i),
                                         .pos = start + double(i) / n_parts * (end - start)});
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
        Vector3d chord = b.pos - a.pos;
        starts.push_back(a.pos), chords.push_back(chord);
        double mass = 0.5 * (a.mass + b.mass) / n_parts, length = chord.norm() / n_parts;
        for (int i = 1; i <= n_parts; i++) {
            Tube element = tube;
            element.name = tube.name + "_" + std::to_string(i);
            element.damping = tube.damping / (n_parts * n_parts);
            if (i > 1) element.body_a = system.bodies.size() - 1;
            if (i < n_parts) {
                element.body_b = system.bodies.size();
                system.bodies.push_back(
                    {.name = tube.name + "_body_" + std::to_string(i),
                     .pos = a.pos + double(i) / n_parts * chord,
                     .quat = a.quat,
                     .mass = mass,
                     .inertia = Vector3d::Constant(mass * length * length / 12)});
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

void remove_wing(KiteSystem &system) {
    system.wing.reset();
    for (Segment &segment : system.segments) segment.has_drag = true;
}

} // namespace symawe
