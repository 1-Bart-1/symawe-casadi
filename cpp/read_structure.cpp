#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#include "bodies.h"
#include "document.hpp"
#include "network.hpp"
#include "structure.hpp"

namespace symawe {

using namespace vsm;
namespace {

constexpr double PULLEY_EFFICIENCY = 0.95;
constexpr double PULLEY_FRICTION_EPSILON = 0.1;
constexpr double WINCH_FRICTION_EPSILON = 6.0;
constexpr double COMPRESSION_FRAC = 0.1;
constexpr double COMPRESSION_DAMPING_FRAC = 1.0;
constexpr double TUBE_SHEAR_COEFF = 5.0 / 6;

using Index = std::map<std::string, int>;

template <int N>
Eigen::Vector<double, N> vector_of(const Value &value) {
    std::vector<double> numbers = value.numbers();
    if (numbers.size() != N) value.refuse("must have " + std::to_string(N) + " numbers");
    return Eigen::Map<Eigen::Vector<double, N>>(numbers.data());
}

/// A list of numbers, as `count` columns or rows of a matrix.
Eigen::MatrixXd rows_of(const Value &value, int n_columns) {
    std::vector<Value> rows = value.items();
    Eigen::MatrixXd matrix(rows.size(), n_columns);
    for (size_t k = 0; k < rows.size(); k++) {
        std::vector<double> numbers = rows[k].numbers();
        if (static_cast<int>(numbers.size()) != n_columns)
            rows[k].refuse("must have " + std::to_string(n_columns) + " numbers");
        matrix.row(k) = Eigen::Map<Eigen::RowVectorXd>(numbers.data(), n_columns);
    }
    return matrix;
}

std::vector<int> find_all(const Index &index, const Value &names) {
    std::vector<int> found;
    for (const Value &name : names.items()) found.push_back(find(index, name));
    return found;
}

std::pair<int, int> find_pair(const Index &index, const Value &names) {
    std::vector<int> found = find_all(index, names);
    if (found.size() != 2) names.refuse("must name two");
    return {found[0], found[1]};
}

/// A damping given as one value or one per axis.
Vector3d per_axis(const Value &value) {
    return value.is_list() ? vector_of<3>(value) : Vector3d::Constant(value.number(0));
}

Environment read_environment(const Document &settings) {
    Value environment = settings["environment"];
    return {.g = settings["system"]["g_earth"].number(),
            .wind_ground = vector_of<3>(environment["wind_vec"]),
            .profile_law = environment["profile_law"].integer(),
            .h_ref = environment["h_ref"].number(),
            .alpha = environment["alpha"].number(),
            .z0 = environment["z0"].number(),
            .rho_0 = environment["rho_0"].number(),
            .temp_ref = environment["temp_ref"].number(),
            .height_ground = environment["height_gnd"].number(),
            .cd_tether = settings["tether"]["cd_tether"].number()};
}

/// Reads one structure document, block by block.
class Reader {
public:
    Reader(const Document &structure, const Document &settings)
        : structure(structure), settings(settings), points(structure, "points"),
          segments(structure, "segments"),
          stations(structure, "spanwise_stations"), wings(structure, "wings"),
          materials(structure, "materials"),
          material_index(materials.index()), point_index(points.index()),
          segment_index(segments.index()) {}

    KiteSystem read() {
        system.environment = read_environment(settings);
        for (int row = 0; row < stations.size(); row++)
            for (int point : find_all(point_index, stations.at(row, "points")))
                wing_points.push_back(point);
        read_segments();
        read_pulleys();
        read_tethers();
        read_bodies();
        read_tubes();
        read_points();
        read_winches();
        if (wings.size()) read_wing();
        return std::move(system);
    }

private:
    void read_segments() {
        std::set<int> on_wing(wing_points.begin(), wing_points.end());
        for (int row = 0; row < segments.size(); row++) {
            auto at = [&](const char *header) { return segments.at(row, header); };
            auto [src, dst] = find_pair(point_index, at("points"));
            Value material = materials.at(find(material_index, at("material")), "parameters");
            Segment segment{.name = at("name").text(),
                            .src = src,
                            .dst = dst,
                            .rest_length = at("rest_length").number(),
                            .diameter = at("diameter").number(),
                            .density = material["density"].number(),
                            .unit_stiffness = 0,
                            .unit_damping = 0,
                            .compression_frac = at("compression_frac").number(COMPRESSION_FRAC),
                            .compression_damping_frac =
                                at("compression_damping_frac").number(COMPRESSION_DAMPING_FRAC),
                            .has_drag = !(on_wing.contains(src) && on_wing.contains(dst))};
            segment.unit_stiffness =
                material["youngs_modulus"].number() * segment.cross_section();
            double relative = at("damping_per_stiffness")
                                  .number(settings["tether"]["rel_damping"].number(0));
            segment.unit_damping =
                at("unit_damping").number(relative * segment.unit_stiffness);
            system.segments.push_back(segment);
        }
    }

    void read_pulleys() {
        Table pulleys = table("pulleys");
        for (int row = 0; row < pulleys.size(); row++) {
            auto at = [&](const char *header) { return pulleys.at(row, header); };
            auto [first, second] = find_pair(segment_index, at("segments"));
            system.pulleys.push_back(
                {.name = at("name").text(),
                 .first = first,
                 .second = second,
                 .efficiency = at("efficiency").number(PULLEY_EFFICIENCY),
                 .damping = at("damping").number(0),
                 .friction_epsilon = at("friction_epsilon").number(PULLEY_FRICTION_EPSILON)});
        }
    }

    void read_tethers() {
        Table tethers = table("tethers");
        for (int row = 0; row < tethers.size(); row++) {
            Tether tether{.name = tethers.at(row, "name").text(),
                          .segments = find_all(segment_index, tethers.at(row, "segments")),
                          .length = 0};
            std::set<int> starts, ends;
            for (int k : tether.segments) {
                tether.length += system.segments[k].rest_length;
                starts.insert(system.segments[k].src), ends.insert(system.segments[k].dst);
            }
            Value damping = tethers.at(row, "body_frame_damping");
            for (int point : starts)
                if (damping.given() && ends.contains(point))
                    tether_damping[point] = per_axis(damping);
            system.tethers.push_back(tether);
        }
    }

    /// Rigid bodies, but for the wings' own, whose pose follows their points.
    void read_bodies() {
        Table bodies = table("bodies");
        for (int row = 0; row < wings.size(); row++)
            if (Value body = wings.at(row, "body"); body.given()) of_wings.insert(body.text());
        for (int row = 0; row < bodies.size(); row++) {
            auto at = [&](const char *header) { return bodies.at(row, header); };
            if (of_wings.contains(at("name").text())) continue;
            Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
            if (Value tensor = at("extra_inertia_KA"); tensor.given()) {
                inertia = rows_of(tensor, 3);
                if (!inertia.isDiagonal(0))
                    tensor.refuse("must have its principal axes along the body's frame");
            }
            body_index[at("name").text()] = system.bodies.size();
            system.bodies.push_back({.name = at("name").text(),
                                     .pos = vector_of<3>(at("pos_ENU")),
                                     .quat = vector_of<4>(at("Q_KA2ENU")),
                                     .mass = at("extra_mass").number(0),
                                     .inertia = inertia.diagonal(),
                                     .fixed = at("fixed").truth(false)});
        }
    }

    /// Tubes, with the rigidities a row leaves unset from its material's law.
    void read_tubes() {
        Table tubes = table("tubes");
        tube_index = tubes.index();
        for (int row = 0; row < tubes.size(); row++) {
            auto at = [&](const char *header) { return tubes.at(row, header); };
            auto [body_a, body_b] = find_pair(body_index, at("bodies"));
            Vector4d law = Vector4d::Constant(NAN);
            if (at("material").given())
                law = tube_law(materials.at(find(material_index, at("material")), "parameters"),
                               at("diameter").number(), at("pressure").number());
            Tube tube{.name = at("name").text(),
                      .body_a = body_a,
                      .body_b = body_b,
                      .axial_stiffness = at("EA").number(law[0]),
                      .shear_stiffness = at("GA").number(law[1]),
                      .torsion_stiffness = at("GJ").number(law[2]),
                      .bending_stiffness = at("EIy").number(law[3]),
                      .shear_coeff = at("shear_coeff").number(TUBE_SHEAR_COEFF),
                      .damping = at("damping").number(0)};
            for (double rigidity : {tube.axial_stiffness, tube.shear_stiffness,
                                    tube.torsion_stiffness, tube.bending_stiffness})
                if (!(rigidity > 0) || !std::isfinite(rigidity))
                    at("name").refuse("has rigidities unset or outside its law's fitted range");
            double other = at("EIz").number(law[3]);
            if (std::fabs(other - tube.bending_stiffness) > 1e-5 * std::fabs(other))
                at("name").refuse("must bend alike about both axes");
            system.tubes.push_back(tube);
        }
    }

    static Vector4d tube_law(const Value &parameters, double diameter, double pressure) {
        Eigen::Vector<double, 11> constants;
        int k = 0;
        for (const char *name : {"C5", "C6", "C7", "C8", "C13", "C14", "C15", "C16", "C17",
                                 "C18", "C19"})
            constants[k++] = parameters[name].number();
        return evaluate(kernel_tube_law, {MatrixXd::Constant(1, 1, diameter),
                                          MatrixXd::Constant(1, 1, pressure), constants});
    }

    /// Points; a wing of points without mass of its own spreads the kite's mass over them.
    void read_points() {
        for (int row = 0; row < points.size(); row++) {
            auto at = [&](const char *header) { return points.at(row, header); };
            Point point{.name = at("name").text(),
                        .pos = vector_of<3>(at("pos_ENU")),
                        .fixed = at("fixed").truth(false),
                        .extra_mass = at("extra_mass").number(0),
                        .area = at("area").number(0),
                        .drag_coeff = at("drag_coeff").number(0),
                        .damping_b = per_axis(at("body_frame_damping"))};
            if (auto damping = tether_damping.find(row);
                damping != tether_damping.end() && point.damping_b.isZero(0))
                point.damping_b = damping->second;
            if (Value body = at("body"); body.given() && !of_wings.contains(body.text()))
                point.body = find(body_index, body);
            if (Value tube = at("tube"); tube.given()) point.tube = find(tube_index, tube);
            system.points.push_back(point);
        }
        bool has_mass = std::ranges::any_of(
            wing_points, [&](int k) { return system.points[k].extra_mass != 0; });
        if (!system.bodies.empty() || wing_points.empty() || has_mass) return;
        double share = settings["kite"]["mass"].number() / wing_points.size();
        for (int k : wing_points) system.points[k].extra_mass = share;
    }

    /// Winches, each reeling one tether, with the settings' drum and drive.
    void read_winches() {
        Table winches = table("winches");
        Index tether_index = table("tethers").index();
        Value defaults = settings["winch"];
        for (int row = 0; row < winches.size(); row++) {
            auto at = [&](const char *header) { return winches.at(row, header); };
            auto setting = [&](const char *header, const char *key) {
                return at(header).given() ? at(header).number() : defaults[key].number();
            };
            Value dynamics = at("dynamics");
            if (dynamics["model"].given() && dynamics["model"].text() != "TorqueWinch")
                dynamics.refuse("asks for the winch model " + dynamics["model"].text()
                                + "; only TorqueWinch is here");
            std::vector<Value> tethers = at("tethers").items();
            if (tethers.size() != 1) at("tethers").refuse("must name one tether");
            system.winches.push_back(
                {.name = at("name").text(),
                 .tether = find(tether_index, tethers[0]),
                 .point = find(point_index, at("winch_point")),
                 .drum_radius = setting("drum_radius", "drum_radius"),
                 .gear_ratio = setting("gear_ratio", "gear_ratio"),
                 .inertia = setting("inertia_total", "inertia_total"),
                 .coulomb_friction = setting("coulomb_friction", "f_coulomb"),
                 .viscous_friction = setting("viscous_coefficient", "c_vf"),
                 .friction_epsilon =
                     at("friction_epsilon")
                         .number(dynamics["friction_epsilon"].number(WINCH_FRICTION_EPSILON)),
                 .brake = at("brake").truth(false)});
        }
    }

    /// The first wing: the reference points of its frame.
    void read_wing() {
        auto at = [&](const char *header) { return wings.at(0, header); };
        auto two = [&](const char *header) {
            std::vector<Value> ends = at(header).items();
            if (ends.size() != 2) at(header).refuse("must name two references");
            return std::pair(weighted(ends[0]), weighted(ends[1]));
        };
        if (system.winches.empty()) at("name").refuse("needs a winch, whose point it flies about");
        auto [z_from, z_to] = two("z_ref_points");
        auto [y_from, y_to] = two("y_ref_points");
        system.wing = Wing{.origin = weighted(at("origin_idx")),
                           .z_from = z_from,
                           .z_to = z_to,
                           .y_from = y_from,
                           .y_to = y_to,
                           .base_point = system.winches[0].point,
                           .mesh = {}};
    }

    /// A reference: a point, a list of them, or of [point, weight] pairs.
    WeightedPoints weighted(const Value &reference) const {
        if (!reference.is_list()) return {{find(point_index, reference), 1.0}};
        WeightedPoints points;
        double total = 0;
        for (const Value &entry : reference.items()) {
            if (entry.is_list()) {
                std::vector<Value> pair = entry.items();
                if (pair.size() != 2) entry.refuse("must be a point and its weight");
                points.emplace_back(find(point_index, pair[0]), pair[1].number());
            } else {
                points.emplace_back(find(point_index, entry), 1.0);
            }
            total += points.back().second;
        }
        for (auto &[point, weight] : points) weight /= total;
        return points;
    }

    Table table(const char *block) const { return Table(structure, block); }

    const Document &structure, &settings;
    Table points, segments, stations, wings, materials;
    Index material_index, point_index, segment_index, body_index, tube_index;
    std::set<std::string> of_wings; ///< bodies that follow their wing's points
    std::vector<int> wing_points;
    std::map<int, Vector3d> tether_damping; ///< of the points between a tether's segments
    KiteSystem system;
};

AeroMesh read_mesh(const Value &mesh, const std::vector<Point> &points) {
    Index index;
    for (const Point &point : points) index.emplace(point.name, index.size());
    AeroMesh read{.strut_le = find_all(index, mesh["strut_le"]),
                  .strut_te = find_all(index, mesh["strut_te"]),
                  .strut_left = {},
                  .strut_weight = mesh["strut_weight"].numbers(),
                  .le_offset_b = rows_of(mesh["le_offset_b"], 3).transpose(),
                  .te_offset_b = rows_of(mesh["te_offset_b"], 3).transpose(),
                  .inflow_le_frac = mesh["inflow_le_frac"].number(),
                  .chord_weight = mesh["chord_weight"].numbers(),
                  .alpha_grid = mesh["alpha"].numbers(),
                  .cl = {}, .cd = {}, .cm = {},
                  .spanwise_b = vector_of<3>(mesh["spanwise_b"]),
                  .force_scale = mesh["force_scale"].number()};
    for (const Value &strut : mesh["strut_left"].items())
        read.strut_left.push_back(strut.integer());
    read.cl = rows_of(mesh["cl"], read.alpha_grid.size());
    read.cd = rows_of(mesh["cd"], read.alpha_grid.size());
    read.cm = rows_of(mesh["cm"], read.alpha_grid.size());
    size_t n_sections = read.n_panels() + 1;
    bool fits = read.strut_le.size() == read.strut_te.size()
                && read.strut_left.size() == n_sections && read.strut_weight.size() == n_sections
                && size_t(read.le_offset_b.cols()) == n_sections
                && size_t(read.te_offset_b.cols()) == n_sections
                && read.cl.rows() == read.n_panels() && read.cd.rows() == read.n_panels()
                && read.cm.rows() == read.n_panels()
                && std::ranges::all_of(read.strut_left, [&](int strut) {
                       return strut >= 0 && strut + 1 < static_cast<int>(read.strut_le.size());
                   });
    if (!fits) mesh.refuse("has lists that do not fit each other");
    return read;
}

void apply_conditions(KiteSystem &system, const Document &conditions) {
    Environment &environment = system.environment;
    for (auto [name, value] : {std::pair("h_ref", &environment.h_ref),
                               std::pair("alpha", &environment.alpha),
                               std::pair("z0", &environment.z0),
                               std::pair("rho_0", &environment.rho_0),
                               std::pair("g", &environment.g)})
        *value = conditions[name].number(*value);
    if (Value wind = conditions["wind_ground"]; wind.given())
        environment.wind_ground = vector_of<3>(wind);
    if (Value law = conditions["profile_law"]; law.given())
        environment.profile_law = law.integer();
    if (Value brakes = conditions["winch_brake"]; brakes.given()) {
        std::vector<Value> each = brakes.items();
        if (each.size() != system.winches.size()) brakes.refuse("must have one value per winch");
        for (size_t k = 0; k < each.size(); k++) system.winches[k].brake = each[k].truth();
    }
    if (Value mesh = conditions["mesh"]; mesh.given()) {
        if (!system.wing) mesh.refuse("is given for a structure without a wing");
        system.wing->mesh = read_mesh(mesh, system.points);
    }
}

} // namespace

KiteSystem read_system(std::string_view structure, std::string_view settings,
                       std::string_view conditions) {
    Document document(structure, "the structure"), defaults(settings, "the settings");
    KiteSystem system = Reader(document, defaults).read();
    if (!conditions.empty()) apply_conditions(system, Document(conditions, "the conditions"));
    return system;
}

} // namespace symawe
