#include <algorithm>
#include <cmath>
#include <functional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <tuple>

#include "laws.hpp"
#include "mesh.hpp"
#include "place_tethers.hpp"
#include "schema.hpp"
#include "settings.hpp"
#include "structure.hpp"
#include "transforms.hpp"
#include "tube_laws.hpp"

namespace symawe {

namespace {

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
    return value.is_list() ? vector_of<3>(value) : Vector3d::Constant(value.number());
}

std::optional<double> number_if_given(const Value &value) {
    if (!value.given()) return {};
    return value.number();
}

/// A symmetric matrix given by its three rows.
Symmetric symmetric_of(const Value &value) {
    Eigen::Matrix3d rows = rows_of(value, 3);
    if (!rows.isApprox(rows.transpose())) value.refuse("must be symmetric");
    return symmetric(rows);
}

/// A symmetric matrix given by its three rows or by its xx, yy, zz, xy, xz and yz.
Symmetric symmetric_or_numbers(const Value &value) {
    std::vector<Value> entries = value.items();
    return !entries.empty() && entries.front().is_list() ? symmetric_of(value)
                                                         : Symmetric(vector_of<6>(value));
}

/// The entry of `choices` under `key`, what `name` names; refuses one that is not there.
template <typename Choice>
Choice choose(const std::map<std::string, Choice> &choices, const Value &name,
              const std::string &key) {
    auto found = choices.find(key);
    if (found != choices.end()) return found->second;
    std::string known;
    for (const auto &[one, choice] : choices) known += (known.empty() ? "" : ", ") + one;
    name.refuse("is " + name.text() + ", none of " + known);
}

template <typename Choice>
Choice choose(const std::map<std::string, Choice> &choices, const Value &name) {
    return choose(choices, name, name.text());
}

/// The law of a `kind` that `name` names, with the numbers of its own from the map `numbers`
/// and its states as that starts them, at zero where it does not. The map may hold nothing
/// else but what is `known` besides.
LawChoice chosen_law(const std::string &kind, const Value &name, const Value &numbers,
                     std::set<std::string> known) {
    const compiled_kernel *kernel = nullptr;
    try {
        kernel = &law(kind, name.text());
    } catch (const std::invalid_argument &missing) {
        name.refuse(std::string("is ") + missing.what());
    }
    LawChoice choice{name.text()};
    auto read = [&](const kernel_quantity &own) {
        Value value = numbers[own.name];
        std::vector<double> given = value.is_list() ? value.numbers() : std::vector{value.number()};
        if (int(given.size()) != own.size)
            value.refuse("must be " + std::to_string(own.size) + " numbers, as the law "
                         + choice.name + " reads it");
        known.insert(own.name);
        return given;
    };
    for (bool constant : {false, true})
        for (const kernel_quantity &own : own_numbers(law_kind(kind), *kernel, constant))
            (constant ? choice.constants : choice.numbers)[own.name] = read(own);
    for (const kernel_quantity &state : own_states(law_kind(kind), *kernel))
        choice.states[state.name] = numbers.is_map() && numbers[state.name].given()
                                        ? read(state)
                                        : std::vector<double>(state.size, 0.0);
    if (numbers.is_map())
        for (Node given : numbers.raw().children())
            if (!known.contains(key_of(given)))
                numbers[key_of(given)].refuse("is no number of the law " + choice.name);
    return choice;
}

const std::map<std::string, Softening> SOFTENINGS = {{"none", Softening::NONE},
                                                     {"arctangent", Softening::ARCTANGENT},
                                                     {"exponential", Softening::EXPONENTIAL},
                                                     {"power", Softening::POWER}};
const std::map<std::string, AeroMode> AERO_MODES = {
    {"none", AeroMode::NONE}, {"continuous", AeroMode::CONTINUOUS}, {"direct", AeroMode::DIRECT},
    {"pressure", AeroMode::PRESSURE}, {"linearized", AeroMode::LINEARIZED},
    {"plate", AeroMode::PLATE}};
const std::map<std::string, bool> WING_DYNAMICS = {{"PARTICLE_DYNAMICS", false},
                                                   {"RIGID_DYNAMICS", true}};
const std::map<std::string, bool> TWISTS = {{"STATIC", false}, {"DYNAMIC", true}};
const char *const FLAP_TYPE = "KINEMATIC"; ///< of a station that is a flap

/// Give a `wing` the aero mode that `mode` names, SymbolicAWEModels.jl's own names for it
/// included, or the aero law of that name, alone or in a map under `mode` with its numbers. In a
/// map with a mode of panels, `panel_law` may name the law of the panels' loads, with its
/// numbers.
void read_aero_mode(const Value &mode, Wing &wing) {
    Value name = mode.is_map() ? mode["mode"] : mode;
    std::string short_name;
    for (char letter : name.text())
        if (letter != '_') short_name += std::tolower(letter);
    if (size_t at = short_name.find("aero"); at != std::string::npos) short_name.erase(at, 4);
    std::map<std::string, AeroMode> modes = AERO_MODES;
    for (const std::string &own : law_names("aero")) modes.insert({own, AeroMode::LAW});
    wing.aero_mode = choose(modes, name, modes.contains(name.text()) ? name.text() : short_name);
    wing.law = {};
    if (wing.aero_mode == AeroMode::LAW) wing.law = chosen_law("aero", name, mode, {"mode"});
    if (wing.aero_mode == AeroMode::LAW || !mode.is_map() || !mode["panel_law"].given()) return;
    static const std::set<AeroMode> of_polars = {AeroMode::CONTINUOUS, AeroMode::DIRECT,
                                                 AeroMode::LINEARIZED};
    if (!of_polars.contains(wing.aero_mode))
        mode["panel_law"].refuse("is given for the mode " + name.text() + ", and loads the "
                                 "panels of the modes continuous, direct and linearized");
    wing.law = chosen_law("panel", mode["panel_law"], mode, {"mode", "panel_law"});
}

/// The natural cubic spline through `values` at the rising `knots`, at every one of `at`.
std::vector<double> spline(const std::vector<double> &knots, const std::vector<double> &values,
                           const std::vector<double> &at) {
    int n = knots.size();
    Eigen::MatrixXd equations = Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd right = Eigen::VectorXd::Zero(n);
    auto width = [&](int k) { return knots[k + 1] - knots[k]; };
    auto slope = [&](int k) { return (values[k + 1] - values[k]) / width(k); };
    for (int k = 1; k + 1 < n; k++) {
        equations.row(k).segment<3>(k - 1) << width(k - 1), 2 * (width(k - 1) + width(k)),
            width(k);
        right[k] = 6 * (slope(k) - slope(k - 1));
    }
    Eigen::VectorXd bend = equations.partialPivLu().solve(right); // second derivatives
    std::vector<double> found;
    for (double x : at) {
        int k = std::ranges::upper_bound(knots, x) - knots.begin() - 1;
        k = std::clamp(k, 0, n - 2);
        double h = width(k), after = (x - knots[k]) / h, before = 1 - after;
        found.push_back(before * values[k] + after * values[k + 1]
                        + h * h / 6
                              * ((before * before * before - before) * bend[k]
                                 + (after * after * after - after) * bend[k + 1]));
    }
    return found;
}

/// The coefficients of a flat plate, splines through lists over angles in degrees, tabulated.
PlatePolar read_plate_polar(const Value &polar_of) {
    constexpr int N_ANGLES = 1441;
    auto curve = [&](const char *angles, const char *coefficients) {
        std::pair found(polar_of[angles].numbers(), polar_of[coefficients].numbers());
        bool rises = std::ranges::is_sorted(found.first, std::ranges::less_equal())
                     && found.first.size() > 2;
        if (!rises || found.first.size() != found.second.size())
            polar_of[coefficients].refuse(std::string("must have a number for each of the rising ")
                                      + angles);
        return found;
    };
    auto [alpha_cl, cl] = curve("alpha_cl", "cl");
    auto [alpha_cd, cd] = curve("alpha_cd", "cd");
    double low = std::max(alpha_cl.front(), alpha_cd.front());
    double high = std::min(alpha_cl.back(), alpha_cd.back());
    std::vector<double> degrees(N_ANGLES);
    for (int k = 0; k < N_ANGLES; k++) degrees[k] = low + (high - low) * k / (N_ANGLES - 1);
    PlatePolar polar{degrees, spline(alpha_cl, cl, degrees), spline(alpha_cd, cd, degrees)};
    for (double &angle : polar.alpha) angle *= M_PI / 180;
    return polar;
}

/// Reads one structure document, block by block.
class Reader {
public:
    Reader(const Document &structure, const Settings &settings)
        : structure(structure), start(settings.start), points(structure, "points"),
          segments(structure, "segments"),
          stations(structure, "spanwise_stations"), wings(structure, "wings"),
          materials(structure, "materials"),
          material_index(materials.index()), point_index(points.index()),
          segment_index(segments.index()) {}

    KiteSystem read(const Settings &settings) {
        system.environment = settings.environment;
        system.run = settings.run;
        for (int row = 0; row < stations.size(); row++)
            for (int point : find_all(point_index, stations.at(row, "points"))) {
                station_points.push_back(point);
                if (rigid(wing_of_station(row))) held_points.insert(point);
            }
        read_segments(settings.lines.sag);
        read_pulleys();
        read_tethers();
        read_bodies();
        read_tubes();
        read_points();
        read_winches();
        read_wings();
        read_faces();
        place_tethers(system, tether_starts);
        for (Pulley &pulley : system.pulleys) {
            pulley.first_length = rest_length(system, pulley.first);
            pulley.length = pulley.first_length + rest_length(system, pulley.second);
        }
        if (start.elevation) raise(system, *start.elevation);
        split_lines(system, settings.lines);
        return std::move(system);
    }

private:
    /// The rest length of the segment of a `row`, its placed length where it has none.
    double length_of(int row, int src, int dst) const {
        Value given = segments.at(row, "rest_length"), depower = depower_lengths(row);
        if (start.depower && depower.given()) {
            Vector2d ends = vector_of<2>(depower);
            return ends[0] + *start.depower * (ends[1] - ends[0]);
        }
        if (given.given() && given.number() > 0) return given.number();
        return (vector_of<3>(points.at(src, "pos_ENU")) - vector_of<3>(points.at(dst, "pos_ENU")))
            .norm();
    }
    Value depower_lengths(int row) const { return segments.at(row, "depower_lengths"); }

    void read_segments(bool sag) {
        std::set<int> on_wing(station_points.begin(), station_points.end());
        for (int row = 0; row < segments.size(); row++) {
            auto at = [&](const char *header) { return segments.at(row, header); };
            auto [src, dst] = find_pair(point_index, at("points"));
            int material_row = find(material_index, at("material"));
            Value material = materials.at(material_row, "parameters");
            Value law = materials.at(material_row, "law");
            Segment segment{.name = at("name").text(),
                            .part_of = "",
                            .src = src,
                            .dst = dst,
                            .rest_length = length_of(row, src, dst),
                            .diameter = at("diameter").number(),
                            .density = material["density"].number(),
                            .unit_stiffness = 0,
                            .unit_damping = 0,
                            .compression_frac = at("compression_frac").number(),
                            .compression_damping_frac =
                                at("compression_damping_frac").number(),
                            .cd_tether = at("drag_coeff").number(),
                            .friction_coeff = at("friction_coeff").number(),
                            .depower_lengths = {},
                            .has_drag = !(on_wing.contains(src) && on_wing.contains(dst)),
                            .has_spring =
                                !(held_points.contains(src) && held_points.contains(dst))};
            if (law.text() == "linear") {
                segment.unit_stiffness =
                    material["youngs_modulus"].number() * segment.cross_section();
            } else {
                segment.law = chosen_law("line", law, material, {"density", "strain", "force"});
            }
            if (law.text() == "force_over_strain") {
                segment.table = {material["strain"].numbers(), material["force"].numbers()};
                bool rises = std::ranges::is_sorted(segment.table->strain, std::less_equal());
                if (!rises || segment.table->strain.size() < 2
                    || segment.table->strain.size() != segment.table->force.size())
                    material["force"].refuse("must have a number for each of two or more rising "
                                             "strains");
            }
            segment.sags = sag && segment.is_line() && segment.law.name.empty();
            segment.unit_damping = at("unit_damping")
                                       .number(at("damping_per_stiffness").number()
                                               * segment.unit_stiffness);
            if (Value ends = depower_lengths(row); ends.given())
                segment.depower_lengths = vector_of<2>(ends);
            system.segments.push_back(segment);
        }
        if (start.depower && std::ranges::none_of(system.segments, [](const Segment &one) {
                return one.depower_lengths.has_value();
            }))
            throw std::invalid_argument("the settings initial depowers need a segment with "
                                        "depower_lengths in the structure");
    }

    /// The numbers of the material of the canopy of the wing of a `row`, where it is a membrane.
    std::optional<Value> fabric_of(int row) const {
        if (wings.at(row, "canopy_model").text() == "none") return {};
        Value material = wings.at(row, "canopy_material");
        if (!material.given()) material.refuse("must name the fabric of a canopy that is a membrane");
        int material_row = find(material_index, material);
        if (materials.at(material_row, "law").text() != "membrane")
            material.refuse("must be a material of the law membrane");
        return materials.at(material_row, "parameters");
    }

    /// The faces of the canopies that are membranes, as triangles of their fabric.
    void read_faces() {
        std::vector<std::optional<Value>> fabrics;
        for (int row = 0; row < wings.size(); row++) fabrics.push_back(fabric_of(row));
        Table faces = table("canopy_faces");
        for (int row = 0; row < faces.size(); row++) {
            auto at = [&](const char *header) { return faces.at(row, header); };
            const std::optional<Value> &fabric = fabrics[find(wing_index, at("wing"))];
            if (!fabric) continue;
            std::vector<int> corners = find_all(point_index, at("points"));
            if (corners.size() != 3)
                at("points").refuse("must be three, a face of fabric being a triangle");
            auto side = [&](int from, int to) {
                return (system.points[corners[to]].pos - system.points[corners[from]].pos).norm();
            };
            Value cut = at("rest_lengths");
            Face face{.name = at("name").text(),
                      .points = {corners[0], corners[1], corners[2]},
                      .rest_lengths = cut.given() ? vector_of<3>(cut)
                                                  : Vector3d(side(0, 1), side(1, 2), side(2, 0)),
                      .stiffness = (*fabric)["membrane_stiffness"].number(),
                      .poisson_ratio = at("poisson_ratio").number(),
                      .damping = at("damping").number(),
                      .areal_density = (*fabric)["areal_density"].number()};
            if (!closes_triangle(face.rest_lengths))
                (cut.given() ? cut : at("points")).refuse("must be the sides of a triangle");
            system.faces.push_back(face);
        }
    }

    void read_pulleys() {
        Table pulleys = table("pulleys");
        for (int row = 0; row < pulleys.size(); row++) {
            auto at = [&](const char *header) { return pulleys.at(row, header); };
            auto [first, second] = find_pair(segment_index, at("segments"));
            std::vector<std::vector<int>> sides = {{first}, {second}};
            if (Value given = at("sides"); given.given())
                for (int side : {0, 1}) {
                    sides[side] = find_all(segment_index, given.items()[side]);
                    if (sides[side].front() != (side == 0 ? first : second))
                        given.refuse("must start each with one of the pulley's segments");
                    double length = system.segments[sides[side].front()].rest_length;
                    for (int k : sides[side])
                        if (std::abs(system.segments[k].rest_length - length) > 1e-6 * length)
                            given.refuse("must each be of segments of one rest length");
                }
            system.pulleys.push_back(
                {.name = at("name").text(),
                 .first = sides[0],
                 .second = sides[1],
                 .length = 0,
                 .first_length = 0,
                 .efficiency = at("efficiency").number(),
                 .damping = at("damping").number(),
                 .friction_epsilon = at("friction_epsilon").number(),
                 .brake = at("brake").truth()});
        }
    }

    void read_tethers() {
        Table tethers = table("tethers");
        for (int row = 0; row < tethers.size(); row++) {
            Tether tether{.name = tethers.at(row, "name").text(),
                          .start = find(point_index, tethers.at(row, "start_point")),
                          .end = find(point_index, tethers.at(row, "end_point")),
                          .segments = find_all(segment_index, tethers.at(row, "segments")),
                          .length = 0,
                          .damping_b = per_axis(tethers.at(row, "body_frame_damping"))};
            if (tether.segments.empty()) tethers.at(row, "segments").refuse("must name a segment");
            tether_starts.push_back(
                {.stretched_length = number_if_given(tethers.at(row, "init_stretched_length")),
                 .force = number_if_given(tethers.at(row, "init_tether_force")),
                 .stretch_frac = number_if_given(tethers.at(row, "init_stretch_frac"))});
            system.tethers.push_back(tether);
        }
    }

    /// Whether the wing of a `row` is a rigid body instead of points.
    bool rigid(int row) const { return choose(WING_DYNAMICS, wings.at(row, "dynamics_type")); }

    /// Rigid bodies, but for the wings' own, whose pose follows their points.
    void read_bodies() {
        Table bodies = table("bodies");
        for (int row = 0; row < wings.size(); row++)
            if (Value body = wings.at(row, "body"); body.given() && !rigid(row))
                of_wings.insert(body.text());
        for (int row = 0; row < bodies.size(); row++) {
            auto at = [&](const char *header) { return bodies.at(row, header); };
            if (of_wings.contains(at("name").text())) continue;
            body_index[at("name").text()] = system.bodies.size();
            Vector4d quat = vector_of<4>(at("Q_KA2ENU"));
            Vector3d com_offset = vector_of<3>(at("com_offset_b"));
            system.bodies.push_back(
                {.name = at("name").text(),
                 .pos = vector_of<3>(at("pos_ENU")) - rotated(quat, com_offset),
                 .quat = quat,
                 .mass = at("extra_mass").number(),
                 .inertia = symmetric_of(at("extra_inertia_KA")),
                 .com_offset = com_offset,
                 .fixed = at("fixed").truth(),
                 .apparent_mass = at("apparent_mass").number(),
                 .external_force = vector_of<3>(at("ext_force_w")),
                 .external_force_b = vector_of<3>(at("ext_force_b")),
                 .external_moment_b = vector_of<3>(at("ext_moment_b")),
                 .damping_b = per_axis(at("body_frame_damping")),
                 .damping_w = per_axis(at("world_frame_damping")),
                 .fix_static = at("fix_static").truth(),
                 .fix_sphere = at("fix_sphere").truth()});
            if (Value wing = at("wing"); wing.given())
                system.bodies.back().wing = find(wing_index, wing);
            if (Value damping = at("angular_damping"); damping.given()) {
                system.bodies.back().angular_damping = per_axis(damping);
                damped_bodies.insert(system.bodies.size() - 1);
            }
        }
    }

    /// Tubes; what a row of a Timoshenko tube leaves unset of its rigidities and names of its
    /// laws follows from its size, pressure and material.
    void read_tubes() {
        Table tubes = table("tubes");
        tube_index = tubes.index();
        for (int row = 0; row < tubes.size(); row++) {
            auto at = [&](const char *header) { return tubes.at(row, header); };
            auto [body_a, body_b] = find_pair(body_index, at("bodies"));
            Tube tube{.name = at("name").text(),
                      .part_of = "",
                      .body_a = body_a,
                      .body_b = body_b,
                      .shear_coeff = at("shear_coeff").number(),
                      .damping = at("damping").number(),
                      .anchor_a = vector_of<3>(at("anchor_a")),
                      .anchor_b = vector_of<3>(at("anchor_b"))};
            Value model = at("model");
            tube.law =
                chosen_law("tube", model.is_map() ? model["model"] : model, model, {"model"});
            if (tube.is_of_springs()) {
                tube.axial_stiffness = at("stiffness_axial").number();
                tube.shear_stiffness = at("stiffness_shear").number();
                tube.torsion_stiffness = at("stiffness_torsion").number();
                tube.bending_stiffness_y = tube.bending_stiffness_z =
                    at("stiffness_bending").number();
                // springs soften by a map of numbers only
                const std::map<std::string, LawOf> named = {
                    {"linear", torsion_laws().at("linear")}};
                tube.torsion_law = read_law(at("torsion_law"), named, {});
                tube.bending_law = read_law(at("bending_law"), named, {});
            } else {
                read_rigidities(tubes, row, tube);
            }
            system.tubes.push_back(tube);
        }
    }

    void read_rigidities(const Table &tubes, int row, Tube &tube) {
        auto at = [&](const char *header) { return tubes.at(row, header); };
        TubeStiffness first{NAN, NAN, NAN, NAN};
        InflatedTube inflated{};
        if (at("material").given()) {
            Value constants = materials.at(find(material_index, at("material")), "parameters");
            inflated = {at("diameter").number() / 2, at("pressure").number(), {}};
            for (int k = 1; k <= 19; k++)
                inflated.constants.push_back(constants["C" + std::to_string(k)].number());
            first = at("membrane_stiffness").given()
                        ? membrane_stiffness(inflated, at("membrane_stiffness").number())
                        : breukels_stiffness(inflated);
        }
        tube.axial_stiffness = at("EA").number(first.axial);
        tube.shear_stiffness = at("GA").number(first.shear);
        tube.torsion_stiffness = at("GJ").number(first.torsion);
        tube.bending_stiffness_y = at("EIy").number(first.bending);
        tube.bending_stiffness_z = at("EIz").number(first.bending);
        for (double rigidity : {tube.axial_stiffness, tube.shear_stiffness, tube.torsion_stiffness,
                                tube.bending_stiffness_y, tube.bending_stiffness_z})
            if (!(rigidity > 0) || !std::isfinite(rigidity))
                at("name").refuse("has rigidities unset or outside its law's fitted range");
        tube.torsion_law = read_law(at("torsion_law"), torsion_laws(), inflated);
        tube.bending_law =
            read_law(at("bending_law"), bending_laws(tube.bending_stiffness_y), inflated);
    }

    /// A softening law: one of those `by_name`, or a map of its numbers.
    static SofteningLaw read_law(const Value &law, const std::map<std::string, LawOf> &by_name,
                                 const InflatedTube &tube) {
        if (law.is_map())
            return {choose(SOFTENINGS, law["softening"]), law["limit"].number(),
                    law["knee"].number(), law["exponent"].number(), law["knee_slope"].number()};
        const LawOf &law_of = choose(by_name, law);
        if (law.text() != "linear" && tube.constants.empty())
            law.refuse("needs the material, diameter and pressure of the tube");
        return law_of(tube);
    }

    void read_points() {
        for (int row = 0; row < points.size(); row++) {
            auto at = [&](const char *header) { return points.at(row, header); };
            Point point{.name = at("name").text(),
                        .pos = vector_of<3>(at("pos_ENU")),
                        .fixed = at("fixed").truth(),
                        .extra_mass = at("extra_mass").number(),
                        .apparent_mass = at("apparent_mass").number(),
                        .area = at("area").number(),
                        .drag_coeff = at("drag_coeff").number(),
                        .damping_b = per_axis(at("body_frame_damping")),
                        .damping_w = per_axis(at("world_frame_damping")),
                        .wind = system.environment.wind_ground,
                        .fix_static = at("fix_static").truth(),
                        .fix_sphere = at("fix_sphere").truth()};
            if (Value body = at("body"); body.given() && !of_wings.contains(body.text()))
                point.body = find(body_index, body);
            if (Value tube = at("tube"); tube.given()) point.tube = find(tube_index, tube);
            if (Value wing = at("wing_idx"); wing.given()) point.wing = find(wing_index, wing);
            system.points.push_back(point);
        }
        for (const Tether &tether : system.tethers)
            for (int k : inner_points(system, tether))
                if (Vector3d &damping = system.points[k].damping_b; damping.isZero(0))
                    damping = tether.damping_b;
    }

    /// Winches; a tether is on one at most.
    void read_winches() {
        Table winches = table("winches");
        Index tether_index = table("tethers").index();
        auto fits = [&](const char *key, const std::vector<double> &numbers) {
            if (!numbers.empty() && static_cast<int>(numbers.size()) != winches.size())
                throw std::invalid_argument(std::string("the settings initial ") + key + " must "
                                            "have one number per winch");
        };
        fits("l_tethers", start.tether_lengths);
        fits("v_reel_outs", start.reel_out_speeds);
        std::set<int> reeled;
        for (int row = 0; row < winches.size(); row++) {
            auto at = [&](const char *header) { return winches.at(row, header); };
            Value dynamics = at("dynamics");
            Winch winch{
                .name = at("name").text(),
                .tethers = find_all(tether_index, at("tethers")),
                .point = find(point_index, at("winch_point")),
                .drum_radius = at("drum_radius").number(),
                .gear_ratio = at("gear_ratio").number(),
                .inertia = at("inertia_total").number(),
                .coulomb_friction = at("coulomb_friction").number(),
                .viscous_friction = at("viscous_coefficient").number(),
                .friction_epsilon =
                    at("friction_epsilon").number(dynamics["friction_epsilon"].number()),
                .initial_vel = at("init_vel").number(),
                .brake = at("brake").truth(),
                .speed_controlled = at("speed_controlled").truth()};
            winch.law = chosen_law("winch", dynamics["model"], dynamics,
                                   {"model", "friction_epsilon"});
            if (winch.tethers.empty()) at("tethers").refuse("must name a tether");
            for (int tether : winch.tethers)
                if (!reeled.insert(tether).second)
                    at("tethers").refuse("name one that another winch reels, or twice");
            if (!start.reel_out_speeds.empty()) winch.initial_vel = start.reel_out_speeds[row];
            if (!start.tether_lengths.empty())
                for (int tether : winch.tethers)
                    tether_starts[tether].stretched_length = start.tether_lengths[row];
            system.winches.push_back(winch);
        }
    }

    /// The wing that the station of a `row` is a section of: the one it names, else the first.
    int wing_of_station(int row) const {
        Value wing = stations.at(row, "wing");
        return wing.given() ? find(wing_index, wing) : 0;
    }

    /// A station of a rigid wing, whose points ride its body, or of a wing of plates; of another
    /// wing of points only its chord and flap.
    void read_station(int row) {
        auto at = [&](const char *header) { return stations.at(row, header); };
        int index = wing_of_station(row);
        const Wing &wing = system.wings[index];
        bool plates = wing.aero_mode == AeroMode::PLATE;
        if (wing.body < 0 && !plates) return read_chord(row, index);
        Station station{.name = at("name").text(),
                        .points = find_all(point_index, at("points")),
                        .twist = at("twist").number(),
                        .moment_frac = at("moment_frac").number(),
                        .damping = at("damping").number(),
                        .stiffness = at("stiffness").number(),
                        .area = at("area").number(),
                        .wing = index};
        station.turns = choose(TWISTS, at("type"));
        if (station.points.empty()) at("points").refuse("must name a point");
        if (station.turns && (wing.body < 0 || station.points.size() < 2))
            at("type").refuse("is DYNAMIC, which needs a rigid wing and two points or more");
        if (plates && (station.points.size() != 1 || !at("chord").given() || !(station.area > 0)))
            at("name").refuse("is a plate, which has one point, a chord and an area");
        place_station(station, wing.body, at("chord"), at("y_airf"));
        system.stations.push_back(station);
    }

    void read_chord(int row, int wing) {
        auto at = [&](const char *header) { return stations.at(row, header); };
        system.wings[wing].chords.push_back(find_all(point_index, at("points")));
        bool is_flap = at("type").text() == FLAP_TYPE;
        Value points = at("flap_points"), bodies = at("flap_bodies");
        if (!is_flap || !(points.given() || bodies.given())) return;
        Flap flap{.name = at("name").text(), .wing = wing};
        if (points.given()) {
            flap.points = find_all(point_index, points);
        } else {
            std::tie(flap.body_a, flap.body_b) = find_pair(body_index, bodies);
        }
        flap.axis = vector_of<3>(at("flap_axis")).normalized();
        Eigen::MatrixXd chords = rows_of(at("flap_chord_refs"), 3);
        flap.chord_a = chords.row(0), flap.chord_b = chords.row(1);
        system.flaps.push_back(flap);
    }

    /// Give a station on `body` its chord, or that from the first of its points to the last, and
    /// its span.
    void place_station(Station &station, int body, const Value &chord, const Value &spanwise) {
        std::vector<Vector3d> places;
        for (int k : station.points) {
            Point &point = system.points[k];
            if (body < 0) {
                places.push_back(Vector3d::Zero());
                continue;
            }
            if (point.station >= 0 || point.tube >= 0 || (point.body >= 0 && point.body != body))
                chord.refuse("belongs to a station whose point " + point.name
                             + " rides something else");
            point.body = body, point.station = system.stations.size();
            Eigen::Quaterniond turned = quaternion_of(system.bodies[body].quat);
            places.push_back(turned.conjugate() * (point.pos - system.bodies[body].pos));
        }
        station.leading_edge = places.front();
        station.chord = chord.given() ? vector_of<3>(chord) : places.back() - places.front();
        if (!(station.chord.norm() > 0)) chord.refuse("must be given for a station of one point");
        station.spanwise = vector_of<3>(spanwise).normalized();
    }

    /// The wings with their stations, each about the point it hangs from.
    void read_wings() {
        for (int row = 0; row < wings.size(); row++) read_wing(row);
        for (int row = 0; row < stations.size(); row++) read_station(row);
        for (size_t wing = 0; wing < system.wings.size(); wing++)
            system.wings[wing].base_point = base_point_of(system, wing_points(system, wing));
    }

    /// The wing of a `row`: its frame and how the air loads it.
    void read_wing(int row) {
        auto at = [&](const char *header) { return wings.at(row, header); };
        Wing wing{.name = at("name").text()};
        if (rigid(row)) {
            wing.body = find(body_index, at("body"));
            if (!damped_bodies.contains(wing.body))
                system.bodies[wing.body].angular_damping = per_axis(at("angular_damping"));
            wing.turned_by_stations = at("group_points_moment").truth();
            complete_body(wing, row);
        } else {
            read_frame(wing, row);
        }
        read_aero_mode(at("aero_mode"), wing);
        if (wing.aero_mode == AeroMode::PLATE) wing.plate = read_plate_polar(at("plate_polar"));
        wing.drag_corr = at("drag_corr").number();
        wing.force_scale = 1 + at("aero_scale_chord").number();
        wing.aero_z_offset = at("aero_z_offset").number();
        if (wing.aero_z_offset && wing.body < 0)
            at("aero_z_offset").refuse("moves the panels of a rigid wing, not of one of points");
        system.wings.push_back(std::move(wing));
    }

    /// The reference points of the frame of the wing of a `row`.
    void read_frame(Wing &wing, int row) const {
        auto two = [&](const char *header) {
            Value given = wings.at(row, header);
            std::vector<Value> ends = given.items();
            if (ends.size() != 2) given.refuse("must name two references");
            return std::pair(weighted(ends[0]), weighted(ends[1]));
        };
        wing.origin = weighted(wings.at(row, "origin_idx"));
        std::tie(wing.z_from, wing.z_to) = two("z_ref_points");
        std::tie(wing.y_from, wing.y_to) = two("y_ref_points");
    }

    /// Give the body of a rigid wing the frame of the reference points in the wing's `row`, where
    /// it has them, and the centre and inertia of mass given there, else those of the body's row,
    /// else the inertia of the masses of its points.
    void complete_body(Wing &wing, int row) {
        auto at = [&](const char *header) { return wings.at(row, header); };
        Body &body = system.bodies[wing.body];
        Eigen::Matrix3d axes = quaternion_of(body.quat).toRotationMatrix();
        Vector3d centre = body.pos + axes * body.com_offset;
        Eigen::Matrix3d inertia = axes * matrix_of(body.inertia) * axes.transpose();

        Vector3d geometry_pos = body.pos;
        Eigen::Matrix3d geometry_axes = axes;
        if (Value pos = at("pos_ENU"); pos.given()) geometry_pos = vector_of<3>(pos);
        if (Value quat = at("Q_KA2ENU"); quat.given())
            geometry_axes = quaternion_of(vector_of<4>(quat)).toRotationMatrix();
        if (Value given = at("com"); given.given())
            centre = geometry_pos + geometry_axes * vector_of<3>(given);
        wing.has_inertia = at("unit_inertia").given() || !matrix_of(body.inertia).isZero();
        wing.has_centre = at("com").given() || wing.has_inertia;
        if (Value unit = at("unit_inertia"); unit.given())
            inertia = body.mass * geometry_axes * matrix_of(symmetric_or_numbers(unit))
                      * geometry_axes.transpose();
        else if (!wing.has_inertia)
            inertia = body.mass * unit_inertia_of_points(wing.body, row, centre);

        if (at("origin_idx").given() && at("z_ref_points").given() && at("y_ref_points").given()) {
            std::vector<Vector3d> pos = column(system.points, &Point::pos);
            Wing framed;
            read_frame(framed, row);
            Vector3d origin = Vector3d::Zero();
            for (auto [point, weight] : framed.origin) origin += weight * pos[point];
            Eigen::Matrix3d before = axes;
            axes = fitted_axes(framed, pos);
            auto seen = [&](const Vector3d &anchor) -> Vector3d {
                return axes.transpose() * (body.pos + before * anchor - origin);
            };
            for (Tube &tube : system.tubes) {
                if (tube.body_a == wing.body) tube.anchor_a = seen(tube.anchor_a);
                if (tube.body_b == wing.body) tube.anchor_b = seen(tube.anchor_b);
            }
            body.pos = origin;
            body.quat = scalar_first(Eigen::Quaterniond(axes));
        }
        body.com_offset = axes.transpose() * (centre - body.pos);
        body.inertia = symmetric(axes.transpose() * inertia * axes);
        wing.geometry_axes_b = axes.transpose() * geometry_axes;
        wing.geometry_pos_b = axes.transpose() * (geometry_pos - body.pos);
    }

    /// The inertia [m^2] about `centre`, for each kilogram, of the masses of the points on the
    /// `body` and stations of the wing of a `row`, in the world's axes.
    Eigen::Matrix3d unit_inertia_of_points(int body, int row, const Vector3d &centre) const {
        std::set<int> members;
        for (int station = 0; station < stations.size(); station++)
            if (wing_of_station(station) == row)
                for (int point : find_all(point_index, stations.at(station, "points")))
                    members.insert(point);
        for (size_t k = 0; k < system.points.size(); k++)
            if (system.points[k].body == body) members.insert(k);
        Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
        double total = 0;
        for (int k : members) {
            double mass = system.points[k].extra_mass;
            Vector3d arm = system.points[k].pos - centre;
            inertia += mass * (arm.squaredNorm() * Eigen::Matrix3d::Identity()
                               - arm * arm.transpose());
            total += mass;
        }
        return total > 0 ? Eigen::Matrix3d(inertia / total) : inertia;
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

    const Document &structure;
    const Start &start;
    Table points, segments, stations, wings, materials;
    Index material_index, point_index, segment_index, wing_index = wings.index();
    Index body_index, tube_index;
    std::set<std::string> of_wings; ///< bodies that follow their wing's points
    std::vector<int> station_points;
    std::set<int> held_points; ///< on the stations of rigid wings
    std::set<int> damped_bodies; ///< whose rows give their angular damping
    std::vector<TetherStart> tether_starts;
    KiteSystem system;
};

/// A table with a row of `n_angles` per panel; with `n_deflections`, every angle has a list over
/// them, and the table all angles for each in turn.
Eigen::MatrixXd read_polar(const Value &value, int n_angles, int n_deflections) {
    if (!n_deflections) return rows_of(value, n_angles);
    std::vector<Value> panels = value.items();
    Eigen::MatrixXd table(panels.size(), n_angles * n_deflections);
    for (size_t k = 0; k < panels.size(); k++) {
        Eigen::MatrixXd of_panel = rows_of(panels[k], n_deflections);
        if (of_panel.rows() != n_angles)
            panels[k].refuse("must have " + std::to_string(n_angles) + " angles of attack");
        table.row(k) = of_panel.reshaped().transpose();
    }
    return table;
}

/// The contour of every strut's section with its pressure and friction: `x` and `y` of each node
/// and `cp` and `cf`, a row of the angles `alpha` per node; with `delta`, every number a list
/// over the deflections.
std::vector<std::shared_ptr<const vsm::SectionAero>> read_surfaces(const Value &surface) {
    auto grid = [&](const char *name) -> Eigen::VectorXd {
        std::vector<double> numbers = surface[name].numbers();
        return Eigen::Map<Eigen::VectorXd>(numbers.data(), numbers.size());
    };
    Eigen::VectorXd alpha = grid("alpha"), delta = Eigen::VectorXd::Zero(1);
    int n_deflections = 0;
    if (surface["delta"].given()) delta = grid("delta"), n_deflections = delta.size();
    auto contour = [&](const Value &nodes) -> Eigen::MatrixXd {
        if (n_deflections) return rows_of(nodes, n_deflections);
        std::vector<double> numbers = nodes.numbers();
        return Eigen::Map<Eigen::VectorXd>(numbers.data(), numbers.size());
    };
    std::map<std::string, std::vector<Value>> tables;
    for (const char *name : {"x", "y", "cp", "cf"}) tables[name] = surface[name].items();
    std::vector<std::shared_ptr<const vsm::SectionAero>> surfaces;
    for (size_t k = 0; k < tables["x"].size(); k++) {
        for (const auto &[name, of_struts] : tables)
            if (of_struts.size() != tables["x"].size())
                surface[name].refuse("must have a table per strut");
        surfaces.push_back(std::make_shared<vsm::SectionAero>(
            alpha, delta, contour(tables["x"][k]), contour(tables["y"][k]),
            read_polar(tables["cp"][k], alpha.size(), n_deflections),
            read_polar(tables["cf"][k], alpha.size(), n_deflections)));
    }
    return surfaces;
}

/// The mesh that the conditions give a wing, which lays its sections again by the law the mesh
/// names if it is `of_points`.
AeroMesh read_mesh(const Value &mesh, const std::vector<Point> &points, bool of_points) {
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
                  .deflections = {},
                  .cl = {}, .cd = {}, .cm = {},
                  .spanwise_b = vector_of<3>(mesh["spanwise_b"]),
                  .force_scale = mesh["force_scale"].number()};
    for (const Value &strut : mesh["strut_left"].items())
        read.strut_left.push_back(strut.integer());
    if (Value delta = mesh["delta"]; delta.given()) read.deflections = delta.numbers();
    for (auto [name, table] : {std::pair("cl", &read.cl), std::pair("cd", &read.cd),
                               std::pair("cm", &read.cm)})
        *table = read_polar(mesh[name], read.alpha_grid.size(), read.deflections.size());
    if (Value surface = mesh["surface"]; surface.given()) read.surfaces = read_surfaces(surface);
    if (of_points) read.law = section_law(mesh);
    size_t n_struts = read.strut_le.size(), n_sections = read.n_panels() + 1;
    bool fits = n_struts == read.strut_te.size()
                && (read.surfaces.empty() || read.surfaces.size() == n_struts)
                && read.strut_left.size() == n_sections && read.strut_weight.size() == n_sections
                && size_t(read.le_offset_b.cols()) == n_sections
                && size_t(read.te_offset_b.cols()) == n_sections
                && read.cl.rows() == read.n_panels() && read.cd.rows() == read.n_panels()
                && read.cm.rows() == read.n_panels()
                && std::ranges::all_of(read.strut_left, [&](int strut) {
                       return strut >= 0 && strut + 1 < static_cast<int>(n_struts);
                   });
    if (!fits) mesh.refuse("has lists that do not fit each other");
    return read;
}

/// What the document gives of the corrections for a wing's unsteady motion.
void read_unsteady(const Value &unsteady, Wing &wing) {
    wing.wagner = unsteady["wagner"].truth(false);
    if (Value gains = unsteady["wagner_gains"]; gains.given())
        wing.wagner_gains = vector_of<2>(gains);
    if (Value rates = unsteady["wagner_rates"]; rates.given())
        wing.wagner_rates = vector_of<2>(rates);
    wing.apparent_mass_share = unsteady["apparent_mass"].number(0);
    if (wing.apparent_mass_share && wing.body >= 0)
        unsteady.refuse("adds the air to the points of a wing, which a rigid one does not move");
    wing.flow_curvature = unsteady["flow_curvature"].truth(false);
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
    if (Value field = conditions["wind_field"]; field.given())
        environment.wind_field = wind_field_of(field);
    for (Point &point : system.points) point.wind = environment.wind_ground;
    for (Wing &wing : system.wings) wing.wind = environment.wind_ground;
    if (Value law = conditions["profile_law"]; law.given())
        environment.profile_law = law.integer();
    if (Value brakes = conditions["winch_brake"]; brakes.given()) {
        std::vector<Value> each = brakes.items();
        if (each.size() != system.winches.size()) brakes.refuse("must have one value per winch");
        for (size_t k = 0; k < each.size(); k++) system.winches[k].brake = each[k].truth();
    }
    std::vector<Wing> &wings = system.wings;
    for (const char *key : {"aero_mode", "unsteady", "mesh"})
        if (Value given = conditions[key]; given.given() && wings.empty())
            given.refuse("is given for a structure without a wing");
    for (Wing &wing : wings) {
        if (Value mode = conditions["aero_mode"]; mode.given()) {
            read_aero_mode(mode, wing);
            if (wing.aero_mode == AeroMode::PLATE && !wing.plate)
                mode.refuse("is plate, which a wing's row must say for its stations to be read so");
        }
        if (wing.aero_mode == AeroMode::LINEARIZED && wing.body < 0)
            throw std::invalid_argument("the aero mode linearized needs a rigid wing");
        if (wing.aero_mode == AeroMode::LAW && wing.body < 0)
            throw std::invalid_argument("the aero law " + wing.law.name + " loads a wing as a "
                                        "whole, which needs a rigid wing");
        if (Value unsteady = conditions["unsteady"]; unsteady.given())
            read_unsteady(unsteady, wing);
    }
    if (Value mesh = conditions["mesh"]; mesh.given()) {
        std::vector<Value> meshes = mesh.is_list() ? mesh.items() : std::vector<Value>{mesh};
        if (meshes.size() != wings.size()) mesh.refuse("must be a list of one mesh per wing");
        for (size_t wing = 0; wing < wings.size(); wing++)
            wings[wing].mesh = read_mesh(meshes[wing], system.points, wings[wing].body < 0);
    }
    for (const Wing &wing : wings) check_mesh(wing);
}

} // namespace

PlatePolar plate_polar(std::string_view text) {
    return read_plate_polar(Document(text, "the plate polar").root());
}

KiteSystem read_system(std::string_view structure, std::string_view settings,
                       std::string_view conditions, bool strict) {
    auto document = std::make_shared<const Document>(read_structure_document(structure, strict));
    Settings given = read_settings(settings);
    KiteSystem system = Reader(*document, given).read(given);
    system.document = document;
    if (!conditions.empty()) apply_conditions(system, Document(conditions, "the conditions"));
    return system;
}

} // namespace symawe
