#include <charconv>
#include <map>
#include <stdexcept>

#include "sha256.hpp"
#include "structure.hpp"

namespace symawe {
namespace {

/// A number that reads back as it is, and as a float in YAML 1.1 and 1.2 alike.
std::string yaml(double number) {
    char buffer[32];
    std::string text(buffer, std::to_chars(buffer, buffer + sizeof buffer, number).ptr);
    if (text.find_first_of(".n") == std::string::npos)
        text.insert(std::min(text.find('e'), text.size()), ".0");
    return text;
}

std::string yaml(bool truth) { return truth ? "true" : "false"; }

std::string yaml(const std::string &text) {
    std::string quoted = "\"";
    for (char character : text) {
        if (character == '"' || character == '\\') quoted += '\\';
        quoted += character;
    }
    return quoted + "\"";
}

std::string yaml(const char *text) { return yaml(std::string(text)); }

std::string list(const std::vector<std::string> &items) {
    std::string text = "[";
    for (const std::string &item : items) text += (text.size() > 1 ? ", " : "") + item;
    return text + "]";
}

template <typename Derived>
std::string yaml(const Eigen::MatrixBase<Derived> &vector) {
    std::vector<std::string> numbers;
    for (double number : vector) numbers.push_back(yaml(number));
    return list(numbers);
}

struct Column {
    const char *header, *unit;
};

using Rows = std::vector<std::vector<std::string>>;

std::string table(const char *block, const std::vector<Column> &columns, const Rows &rows) {
    std::vector<std::string> headers, units;
    for (const Column &column : columns) {
        headers.push_back(yaml(column.header));
        units.push_back(yaml(column.unit));
    }
    std::string text = std::string(block) + ":\n  headers: " + list(headers) + "\n  units: "
                       + list(units) + (rows.empty() ? "\n  data: []\n" : "\n  data:\n");
    for (const std::vector<std::string> &row : rows) text += "    - " + list(row) + "\n";
    return text;
}

/// KiteGeometry's hash of a document's connectivity: for points, bodies and canopy faces in
/// turn, their count and the one-based rows each segment, tube or face joins.
std::string connectivity_sha(const KiteSystem &system) {
    auto joined = [](int a, int b) {
        return std::to_string(a + 1) + "," + std::to_string(b + 1) + ";";
    };
    std::string connectivity = std::to_string(system.points.size()) + ";";
    for (const Segment &segment : system.segments)
        connectivity += joined(segment.src, segment.dst);
    connectivity += std::to_string(system.bodies.size()) + ";";
    for (const Tube &tube : system.tubes) connectivity += joined(tube.body_a, tube.body_b);
    return sha256(connectivity + "0;");
}

/// The points at the start and the end of a chain of segments.
std::pair<int, int> ends_of(const KiteSystem &system, const Tether &tether) {
    std::map<int, int> times_met;
    std::vector<int> met;
    for (int Segment::*end : {&Segment::src, &Segment::dst})
        for (int k : tether.segments) {
            met.push_back(system.segments[k].*end);
            times_met[met.back()]++;
        }
    std::erase_if(met, [&](int point) { return times_met[point] > 1; });
    if (met.empty()) throw std::invalid_argument("the tether " + tether.name + " has no ends");
    return {met.front(), met.back()};
}

} // namespace

std::string write_system(const KiteSystem &system, const std::string &name) {
    using Law = std::pair<double, double>;
    std::map<Law, std::string> materials;
    auto law_of = [](const Segment &segment) {
        return Law(segment.density, segment.unit_stiffness / segment.cross_section());
    };
    for (const Segment &segment : system.segments) {
        if (!segment.has_drag)
            throw std::invalid_argument(
                "a structure document without a wing gives every segment line drag");
        materials[law_of(segment)];
    }
    if (system.wing) throw std::invalid_argument("a wing is not written; remove it first");
    Rows material_rows, points, bodies, tubes, segments, pulleys, tethers, winches;
    for (auto &[law, material] : materials) {
        material = "line_" + std::to_string(material_rows.size() + 1);
        material_rows.push_back({yaml(material), yaml("linear"),
                                 "{\"density\": " + yaml(law.first) + ", \"youngs_modulus\": "
                                     + yaml(law.second) + "}"});
    }
    auto point_name = [&](int k) { return yaml(system.points[k].name); };
    auto body_name = [&](int k) { return k < 0 ? "null" : yaml(system.bodies[k].name); };
    auto segment_name = [&](int k) { return yaml(system.segments[k].name); };
    for (const Point &point : system.points)
        points.push_back({yaml(point.name), yaml(point.fixed), body_name(point.body),
                          yaml(point.pos), point.tube < 0 ? "null"
                                                          : yaml(system.tubes[point.tube].name),
                          yaml(point.extra_mass), yaml(point.area), yaml(point.drag_coeff)});
    for (const Body &body : system.bodies) {
        Eigen::Matrix3d inertia = body.inertia.asDiagonal();
        bodies.push_back({yaml(body.name), yaml(body.pos), yaml(body.quat), yaml(body.mass),
                          list({yaml(inertia.col(0)), yaml(inertia.col(1)),
                                yaml(inertia.col(2))}),
                          yaml(body.fixed)});
    }
    for (const Tube &tube : system.tubes)
        tubes.push_back({yaml(tube.name), list({body_name(tube.body_a), body_name(tube.body_b)}),
                         yaml(tube.axial_stiffness), yaml(tube.shear_stiffness),
                         yaml(tube.torsion_stiffness), yaml(tube.bending_stiffness),
                         yaml(tube.bending_stiffness), yaml(tube.shear_coeff),
                         yaml(tube.damping)});
    for (const Segment &segment : system.segments)
        segments.push_back({yaml(segment.name),
                            list({point_name(segment.src), point_name(segment.dst)}),
                            yaml(segment.rest_length), yaml(segment.diameter),
                            yaml(materials.at(law_of(segment))), yaml(segment.unit_damping),
                            yaml(segment.compression_frac),
                            yaml(segment.compression_damping_frac)});
    for (const Pulley &pulley : system.pulleys)
        pulleys.push_back({yaml(pulley.name),
                           list({segment_name(pulley.first), segment_name(pulley.second)}),
                           yaml("DYNAMIC"), yaml(pulley.efficiency), yaml(pulley.damping),
                           yaml(pulley.friction_epsilon)});
    for (const Tether &tether : system.tethers) {
        std::vector<std::string> members;
        for (int k : tether.segments) members.push_back(segment_name(k));
        auto [start, end] = ends_of(system, tether);
        tethers.push_back({yaml(tether.name), point_name(start), point_name(end),
                           list(members)});
    }
    for (const Winch &winch : system.winches)
        winches.push_back({yaml(winch.name), list({yaml(system.tethers[winch.tether].name)}),
                           point_name(winch.point), yaml(winch.drum_radius),
                           yaml(winch.gear_ratio), yaml(winch.inertia),
                           yaml(winch.coulomb_friction), yaml(winch.viscous_friction),
                           "{\"model\": \"TorqueWinch\", \"friction_epsilon\": "
                               + yaml(winch.friction_epsilon) + "}",
                           yaml(winch.brake)});
    return "metadata:\n  name: " + yaml(name)
           + "\n  description: \"\"\n  note: \"\"\n  awesIO_version: \"0.1.0\"\n"
             "  schema: \"structure_schema.yml\"\n  n_points: "
           + std::to_string(system.points.size()) + "\n  connectivity_sha: "
           + yaml(connectivity_sha(system)) + "\n"
           + table("materials", {{"name", "-"}, {"law", "-"}, {"parameters", "-"}},
                   material_rows)
           + table("points",
                   {{"name", "-"}, {"fixed", "-"}, {"body", "-"}, {"pos_ENU", "m"},
                    {"tube", "-"}, {"extra_mass", "kg"}, {"area", "m^2"}, {"drag_coeff", "-"}},
                   points)
           + table("bodies",
                   {{"name", "-"}, {"pos_ENU", "m"}, {"Q_KA2ENU", "-"}, {"extra_mass", "kg"},
                    {"extra_inertia_KA", "kg*m^2"}, {"fixed", "-"}},
                   bodies)
           + table("tubes",
                   {{"name", "-"}, {"bodies", "-"}, {"EA", "N"}, {"GA", "N"}, {"GJ", "N*m^2"},
                    {"EIy", "N*m^2"}, {"EIz", "N*m^2"}, {"shear_coeff", "-"}, {"damping", "s"}},
                   tubes)
           + table("segments",
                   {{"name", "-"}, {"points", "-"}, {"rest_length", "m"}, {"diameter", "m"},
                    {"material", "-"}, {"unit_damping", "N*s"}, {"compression_frac", "-"},
                    {"compression_damping_frac", "-"}},
                   segments)
           + table("pulleys",
                   {{"name", "-"}, {"segments", "-"}, {"type", "-"}, {"efficiency", "-"},
                    {"damping", "N*s/m"}, {"friction_epsilon", "m/s"}},
                   pulleys)
           + table("tethers",
                   {{"name", "-"}, {"start_point", "-"}, {"end_point", "-"}, {"segments", "-"}},
                   tethers)
           + table("winches",
                   {{"name", "-"}, {"tethers", "-"}, {"winch_point", "-"}, {"drum_radius", "m"},
                    {"gear_ratio", "-"}, {"inertia_total", "kg*m^2"}, {"coulomb_friction", "N"},
                    {"viscous_coefficient", "N*s/m"}, {"dynamics", "-"}, {"brake", "-"}},
                   winches);
}

} // namespace symawe
