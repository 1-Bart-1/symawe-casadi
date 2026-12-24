#include <charconv>
#include <map>
#include <tuple>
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

std::string yaml(const std::vector<double> &numbers) {
    return yaml(Eigen::Map<const Eigen::VectorXd>(numbers.data(), numbers.size()));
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

std::string yaml(const SofteningLaw &law) {
    static const std::map<Softening, const char *> NAMES = {
        {Softening::NONE, "none"}, {Softening::ARCTANGENT, "arctangent"},
        {Softening::EXPONENTIAL, "exponential"}, {Softening::POWER, "power"}};
    return "{\"softening\": " + yaml(NAMES.at(law.softening)) + ", \"limit\": " + yaml(law.limit)
           + ", \"knee\": " + yaml(law.knee) + ", \"exponent\": " + yaml(law.exponent)
           + ", \"knee_slope\": " + yaml(law.knee_slope) + "}";
}

/// The row of a `tube` between the bodies of the names `bodies`: a Timoshenko tube's own columns
/// and those of a tube of springs come one after the other, the others' left unset.
std::vector<std::string> tube_row(const Tube &tube, const std::vector<std::string> &bodies) {
    static const std::map<TubeModel, const char *> NAMES = {
        {TubeModel::TIMOSHENKO, "timoshenko"},
        {TubeModel::TIMOSHENKO_ENERGY, "timoshenko_energy"},
        {TubeModel::ELASTIC, "elastic"},
        {TubeModel::ELASTIC_ENERGY, "elastic_energy"}};
    bool of_springs = tube.model == TubeModel::ELASTIC || tube.model == TubeModel::ELASTIC_ENERGY;
    std::vector<std::string> row = {yaml(tube.name), list(bodies), yaml(NAMES.at(tube.model)),
                                    yaml(tube.anchor_a), yaml(tube.anchor_b), yaml(tube.damping)};
    std::vector<std::string> stiffness = {yaml(tube.axial_stiffness), yaml(tube.shear_stiffness),
                                          yaml(tube.torsion_stiffness),
                                          yaml(tube.bending_stiffness_y)};
    std::vector<std::string> timoshenko(8, "null"), springs(4, "null");
    if (of_springs) springs = stiffness;
    if (!of_springs) {
        timoshenko = stiffness;
        for (const std::string &more : {yaml(tube.bending_stiffness_z), yaml(tube.shear_coeff),
                                        yaml(tube.torsion_law), yaml(tube.bending_law)})
            timoshenko.push_back(more);
    }
    row.insert(row.end(), timoshenko.begin(), timoshenko.end());
    row.insert(row.end(), springs.begin(), springs.end());
    return row;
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

std::string write_system(const KiteSystem &given, const std::string &name) {
    KiteSystem system = given;
    settle_rest_lengths(system);
    using Law = std::tuple<double, double, ForceLaw>; // density, Young's modulus or force law
    std::map<Law, std::string> materials;
    auto law_of = [](const Segment &segment) {
        return Law(segment.density,
                   segment.law ? 0 : segment.unit_stiffness / segment.cross_section(),
                   segment.law.value_or(ForceLaw()));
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
        const auto &[density, youngs_modulus, by_strain] = law;
        std::string numbers = by_strain.strain.empty()
                                  ? "\"youngs_modulus\": " + yaml(youngs_modulus)
                                  : "\"strain\": " + yaml(by_strain.strain)
                                        + ", \"force\": " + yaml(by_strain.force);
        material_rows.push_back({yaml(material),
                                 yaml(by_strain.strain.empty() ? "linear" : "force_over_strain"),
                                 "{\"density\": " + yaml(density) + ", " + numbers + "}"});
    }
    auto point_name = [&](int k) { return yaml(system.points[k].name); };
    auto body_name = [&](int k) { return k < 0 ? "null" : yaml(system.bodies[k].name); };
    auto segment_name = [&](int k) { return yaml(system.segments[k].name); };
    for (const Point &point : system.points)
        points.push_back({yaml(point.name), yaml(point.fixed), body_name(point.body),
                          yaml(point.pos), point.tube < 0 ? "null"
                                                          : yaml(system.tubes[point.tube].name),
                          yaml(point.extra_mass), yaml(point.apparent_mass), yaml(point.area),
                          yaml(point.drag_coeff), yaml(point.damping_b), yaml(point.damping_w),
                          yaml(point.fix_static), yaml(point.fix_sphere)});
    for (const Body &body : system.bodies) {
        const Symmetric &inertia = body.inertia;
        bodies.push_back(
            {yaml(body.name), yaml(body.pos + rotated(body.quat, body.com_offset)),
             yaml(body.quat), yaml(body.mass),
             list({yaml(Vector3d(inertia[0], inertia[3], inertia[4])),
                   yaml(Vector3d(inertia[3], inertia[1], inertia[5])),
                   yaml(Vector3d(inertia[4], inertia[5], inertia[2]))}),
             yaml(body.com_offset), yaml(body.fixed), yaml(body.apparent_mass),
             yaml(body.external_force), yaml(body.external_force_b),
             yaml(body.external_moment_b), yaml(body.angular_damping), yaml(body.damping_b),
             yaml(body.damping_w), yaml(body.fix_static), yaml(body.fix_sphere)});
    }
    for (const Tube &tube : system.tubes)
        tubes.push_back(tube_row(tube, {body_name(tube.body_a), body_name(tube.body_b)}));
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
                           yaml(pulley.friction_epsilon), yaml(pulley.brake)});
    for (const Tether &tether : system.tethers) {
        std::vector<std::string> members;
        for (int k : tether.segments) members.push_back(segment_name(k));
        auto [start, end] = ends_of(system, tether);
        tethers.push_back({yaml(tether.name), point_name(start), point_name(end),
                           list(members)});
    }
    for (const Winch &winch : system.winches) {
        std::vector<std::string> reeled;
        for (int tether : winch.tethers) reeled.push_back(yaml(system.tethers[tether].name));
        std::string dynamics = "{\"model\": \"TorqueWinch\"";
        if (winch.model == WinchModel::CASCADED_LENGTH)
            dynamics = "{\"model\": \"CascadedLengthWinch\", \"v_max\": " + yaml(winch.max_vel)
                       + ", \"position_gain\": " + yaml(winch.position_gain)
                       + ", \"velocity_gain\": " + yaml(winch.velocity_gain);
        winches.push_back({yaml(winch.name), list(reeled), point_name(winch.point),
                           yaml(winch.drum_radius), yaml(winch.gear_ratio), yaml(winch.inertia),
                           yaml(winch.coulomb_friction), yaml(winch.viscous_friction),
                           dynamics + ", \"friction_epsilon\": " + yaml(winch.friction_epsilon)
                               + "}",
                           yaml(winch.initial_vel), yaml(winch.brake),
                           yaml(winch.speed_controlled)});
    }
    return "metadata:\n  name: " + yaml(name)
           + "\n  description: \"\"\n  note: \"\"\n  awesIO_version: \"0.1.0\"\n"
             "  schema: \"structure_schema.yml\"\n  n_points: "
           + std::to_string(system.points.size()) + "\n  connectivity_sha: "
           + yaml(connectivity_sha(system)) + "\n"
           + table("materials", {{"name", "-"}, {"law", "-"}, {"parameters", "-"}},
                   material_rows)
           + table("points",
                   {{"name", "-"}, {"fixed", "-"}, {"body", "-"}, {"pos_ENU", "m"},
                    {"tube", "-"}, {"extra_mass", "kg"}, {"apparent_mass", "kg"}, {"area", "m^2"},
                    {"drag_coeff", "-"}, {"body_frame_damping", "1/s"},
                    {"world_frame_damping", "1/s"}, {"fix_static", "-"}, {"fix_sphere", "-"}},
                   points)
           + table("bodies",
                   {{"name", "-"}, {"pos_ENU", "m"}, {"Q_KA2ENU", "-"}, {"extra_mass", "kg"},
                    {"extra_inertia_KA", "kg*m^2"}, {"com_offset_b", "m"}, {"fixed", "-"},
                    {"apparent_mass", "kg"}, {"ext_force_w", "N"}, {"ext_force_b", "N"},
                    {"ext_moment_b", "N*m"}, {"angular_damping", "1/s"},
                    {"body_frame_damping", "1/s"}, {"world_frame_damping", "1/s"},
                    {"fix_static", "-"}, {"fix_sphere", "-"}},
                   bodies)
           + table("tubes",
                   {{"name", "-"}, {"bodies", "-"}, {"model", "-"}, {"anchor_a", "m"},
                    {"anchor_b", "m"}, {"damping", "s"}, {"EA", "N"}, {"GA", "N"},
                    {"GJ", "N*m^2"}, {"EIy", "N*m^2"}, {"EIz", "N*m^2"}, {"shear_coeff", "-"},
                    {"torsion_law", "-"}, {"bending_law", "-"}, {"stiffness_axial", "N/m"},
                    {"stiffness_shear", "N/m"}, {"stiffness_torsion", "N*m/rad"},
                    {"stiffness_bending", "N*m/rad"}},
                   tubes)
           + table("segments",
                   {{"name", "-"}, {"points", "-"}, {"rest_length", "m"}, {"diameter", "m"},
                    {"material", "-"}, {"unit_damping", "N*s"}, {"compression_frac", "-"},
                    {"compression_damping_frac", "-"}},
                   segments)
           + table("pulleys",
                   {{"name", "-"}, {"segments", "-"}, {"type", "-"}, {"efficiency", "-"},
                    {"damping", "N*s/m"}, {"friction_epsilon", "m/s"}, {"brake", "-"}},
                   pulleys)
           + table("tethers",
                   {{"name", "-"}, {"start_point", "-"}, {"end_point", "-"}, {"segments", "-"}},
                   tethers)
           + table("winches",
                   {{"name", "-"}, {"tethers", "-"}, {"winch_point", "-"}, {"drum_radius", "m"},
                    {"gear_ratio", "-"}, {"inertia_total", "kg*m^2"}, {"coulomb_friction", "N"},
                    {"viscous_coefficient", "N*s/m"}, {"dynamics", "-"}, {"init_vel", "m/s"},
                    {"brake", "-"}, {"speed_controlled", "-"}},
                   winches);
}

} // namespace symawe
