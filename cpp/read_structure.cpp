#include <algorithm>
#include <cmath>
#include <functional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <tuple>

#include "document.hpp"
#include "mesh.hpp"
#include "structure.hpp"
#include "transforms.hpp"
#include "tube_laws.hpp"

namespace symawe {

namespace {

constexpr double PULLEY_EFFICIENCY = 0.95;
constexpr double PULLEY_FRICTION_EPSILON = 0.1;
constexpr double WINCH_FRICTION_EPSILON = 6.0;
constexpr double COMPRESSION_FRAC = 0.1;
constexpr double COMPRESSION_DAMPING_FRAC = 1.0;
constexpr double PLATE_DRAG_CORR = 0.93; ///< on the drag of plates, where none is given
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

Vector3d vector_or_zero(const Value &value) {
    return value.given() ? vector_of<3>(value) : Vector3d::Zero();
}

/// A symmetric matrix given by its three rows, zero where it is not given.
Symmetric symmetric_of(const Value &value) {
    if (!value.given()) return Symmetric::Zero();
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

const std::map<std::string, WinchModel> WINCH_MODELS = {
    {"TorqueWinch", WinchModel::TORQUE},
    {"CascadedLengthWinch", WinchModel::CASCADED_LENGTH}};
const std::map<std::string, TubeModel> TUBE_MODELS = {
    {"timoshenko", TubeModel::TIMOSHENKO},
    {"timoshenko_energy", TubeModel::TIMOSHENKO_ENERGY},
    {"elastic", TubeModel::ELASTIC},
    {"elastic_energy", TubeModel::ELASTIC_ENERGY}};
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
/// How a program finds principal axes, which the equations here do without.
const std::map<std::string, int> PRINCIPAL_FRAMES = {{"EIGEN_DECOMP", 0}, {"Y_ROTATION", 1}};
const std::map<std::string, bool> TWISTS = {{"STATIC", false}, {"DYNAMIC", true}};
const char *const FLAP_TYPE = "KINEMATIC"; ///< of a station that is a flap
const Vector3d RIGID_WING_DAMPING(0, 150, 0); ///< [1/s] per body axis, where none is given
const std::map<std::string, WindField> WIND_FIELDS = {{"profile", WindField::PROFILE},
                                                      {"per_point", WindField::PER_POINT}};

/// The aero mode `name` names, SymbolicAWEModels.jl's own names for it included.
AeroMode aero_mode(const Value &name) {
    std::string short_name;
    for (char letter : name.text())
        if (letter != '_') short_name += std::tolower(letter);
    if (size_t at = short_name.find("aero"); at != std::string::npos) short_name.erase(at, 4);
    return choose(AERO_MODES, name, short_name);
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

/// The settings' coefficients of a flat plate, splines through lists over angles in degrees,
/// tabulated.
PlatePolar read_plate_polar(const Document &settings) {
    constexpr int N_ANGLES = 1441;
    Value kite = settings["kite"];
    auto curve = [&](const char *angles, const char *coefficients) {
        std::pair found(kite[angles].numbers(), kite[coefficients].numbers());
        bool rises = std::ranges::is_sorted(found.first, std::ranges::less_equal())
                     && found.first.size() > 2;
        if (!rises || found.first.size() != found.second.size())
            kite[coefficients].refuse(std::string("must have a number for each of the rising ")
                                      + angles);
        return found;
    };
    auto [alpha_cl, cl] = curve("alpha_cl", "cl_list");
    auto [alpha_cd, cd] = curve("alpha_cd", "cd_list");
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
            if (material["strain"].given()) {
                segment.law = {material["strain"].numbers(), material["force"].numbers()};
                bool rises = std::ranges::is_sorted(segment.law->strain, std::less_equal());
                if (!rises || segment.law->strain.size() < 2
                    || segment.law->strain.size() != segment.law->force.size())
                    material["force"].refuse("must have a number for each of two or more rising "
                                             "strains");
            } else {
                segment.unit_stiffness =
                    material["youngs_modulus"].number() * segment.cross_section();
            }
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
                 .length = rest_length(system, {first, second}),
                 .efficiency = at("efficiency").number(PULLEY_EFFICIENCY),
                 .damping = at("damping").number(0),
                 .friction_epsilon = at("friction_epsilon").number(PULLEY_FRICTION_EPSILON),
                 .brake = at("brake").truth(false)});
        }
    }

    void read_tethers() {
        Table tethers = table("tethers");
        for (int row = 0; row < tethers.size(); row++) {
            Tether tether{.name = tethers.at(row, "name").text(),
                          .segments = find_all(segment_index, tethers.at(row, "segments")),
                          .length = 0};
            tether.length = rest_length(system, tether.segments);
            std::set<int> starts, ends;
            for (int k : tether.segments) {
                starts.insert(system.segments[k].src), ends.insert(system.segments[k].dst);
            }
            Value damping = tethers.at(row, "body_frame_damping");
            for (int point : starts)
                if (damping.given() && ends.contains(point))
                    tether_damping[point] = per_axis(damping);
            system.tethers.push_back(tether);
        }
    }

    /// Whether the wing of a `row` is a rigid body, as where it is not said, instead of points.
    bool rigid(int row) const {
        Value dynamics = wings.at(row, "dynamics_type");
        return !dynamics.given() || choose(WING_DYNAMICS, dynamics);
    }

    /// Rigid bodies, but for the wings' own, whose pose follows their points.
    void read_bodies() {
        Table bodies = table("bodies");
        for (int row = 0; row < wings.size(); row++)
            if (Value body = wings.at(row, "body"); body.given() && !rigid(row))
                of_wings.insert(body.text());
        for (int row = 0; row < bodies.size(); row++) {
            auto at = [&](const char *header) { return bodies.at(row, header); };
            if (Value wing = at("wing"); wing.given()) find(wings.index(), wing);
            if (of_wings.contains(at("name").text())) continue;
            body_index[at("name").text()] = system.bodies.size();
            Vector4d quat = vector_of<4>(at("Q_KA2ENU"));
            Vector3d com_offset = vector_or_zero(at("com_offset_b"));
            system.bodies.push_back(
                {.name = at("name").text(),
                 .pos = vector_of<3>(at("pos_ENU")) - rotated(quat, com_offset),
                 .quat = quat,
                 .mass = at("extra_mass").number(0),
                 .inertia = symmetric_of(at("extra_inertia_KA")),
                 .com_offset = com_offset,
                 .fixed = at("fixed").truth(false),
                 .apparent_mass = at("apparent_mass").number(0),
                 .external_force = vector_or_zero(at("ext_force_w")),
                 .external_force_b = vector_or_zero(at("ext_force_b")),
                 .external_moment_b = vector_or_zero(at("ext_moment_b")),
                 .angular_damping = per_axis(at("angular_damping")),
                 .damping_b = per_axis(at("body_frame_damping")),
                 .damping_w = per_axis(at("world_frame_damping")),
                 .fix_static = at("fix_static").truth(false),
                 .fix_sphere = at("fix_sphere").truth(false)});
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
                      .body_a = body_a,
                      .body_b = body_b,
                      .shear_coeff = at("shear_coeff").number(TUBE_SHEAR_COEFF),
                      .damping = at("damping").number(0),
                      .anchor_a = vector_or_zero(at("anchor_a")),
                      .anchor_b = vector_or_zero(at("anchor_b"))};
            if (at("model").given()) tube.model = choose(TUBE_MODELS, at("model"));
            if (tube.model == TubeModel::ELASTIC || tube.model == TubeModel::ELASTIC_ENERGY) {
                tube.axial_stiffness = at("stiffness_axial").number();
                tube.shear_stiffness = at("stiffness_shear").number();
                tube.torsion_stiffness = at("stiffness_torsion").number();
                tube.bending_stiffness_y = tube.bending_stiffness_z =
                    at("stiffness_bending").number();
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
        const std::map<std::string, LawOf> torsion = {{"breukels", breukels_torsion_law}};
        const std::map<std::string, LawOf> bending = {
            {"breukels", breukels_bending_law},
            {"saturating", saturating_bending_law},
            {"comer_levy", [&](const InflatedTube &of) {
                 return comer_levy_bending_law(of, tube.bending_stiffness_y);
             }}};
        tube.torsion_law = read_law(at("torsion_law"), torsion, inflated);
        tube.bending_law = read_law(at("bending_law"), bending, inflated);
    }

    using LawOf = std::function<SofteningLaw(const InflatedTube &)>;

    /// A softening law: one of those `by_name`, or `linear`, or a map of its numbers.
    static SofteningLaw read_law(const Value &law, std::map<std::string, LawOf> by_name,
                                 const InflatedTube &tube) {
        if (!law.given()) return {};
        if (law.is_map())
            return {choose(SOFTENINGS, law["softening"]), law["limit"].number(),
                    law["knee"].number(1), law["exponent"].number(1), law["knee_slope"].number(1)};
        by_name["linear"] = [](const InflatedTube &) { return SofteningLaw{}; };
        const LawOf &law_of = choose(by_name, law);
        if (law.text() != "linear" && tube.constants.empty())
            law.refuse("needs the material, diameter and pressure of the tube");
        return law_of(tube);
    }

    /// Points; a wing of points without mass of its own spreads the kite's mass over them.
    void read_points() {
        for (int row = 0; row < points.size(); row++) {
            auto at = [&](const char *header) { return points.at(row, header); };
            Point point{.name = at("name").text(),
                        .pos = vector_of<3>(at("pos_ENU")),
                        .fixed = at("fixed").truth(false),
                        .extra_mass = at("extra_mass").number(0),
                        .apparent_mass = at("apparent_mass").number(0),
                        .area = at("area").number(0),
                        .drag_coeff = at("drag_coeff").number(0),
                        .damping_b = per_axis(at("body_frame_damping")),
                        .damping_w = per_axis(at("world_frame_damping")),
                        .wind = system.environment.wind_ground,
                        .fix_static = at("fix_static").truth(false),
                        .fix_sphere = at("fix_sphere").truth(false)};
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

    /// Winches, with the settings' drum and drive; a tether is on one winch at most.
    void read_winches() {
        Table winches = table("winches");
        Index tether_index = table("tethers").index();
        Value defaults = settings["winch"];
        std::set<int> reeled;
        for (int row = 0; row < winches.size(); row++) {
            auto at = [&](const char *header) { return winches.at(row, header); };
            auto setting = [&](const char *header, const char *key) {
                return at(header).given() ? at(header).number() : defaults[key].number();
            };
            Value dynamics = at("dynamics");
            Winch winch{
                .name = at("name").text(),
                .tethers = find_all(tether_index, at("tethers")),
                .point = find(point_index, at("winch_point")),
                .drum_radius = setting("drum_radius", "drum_radius"),
                .gear_ratio = setting("gear_ratio", "gear_ratio"),
                .inertia = setting("inertia_total", "inertia_total"),
                .coulomb_friction = setting("coulomb_friction", "f_coulomb"),
                .viscous_friction = setting("viscous_coefficient", "c_vf"),
                .friction_epsilon =
                    at("friction_epsilon")
                        .number(dynamics["friction_epsilon"].number(WINCH_FRICTION_EPSILON)),
                .initial_vel = at("init_vel").number(0),
                .brake = at("brake").truth(false),
                .speed_controlled = at("speed_controlled").truth(false)};
            if (dynamics["model"].given()) winch.model = choose(WINCH_MODELS, dynamics["model"]);
            if (winch.model == WinchModel::CASCADED_LENGTH) {
                winch.max_vel = dynamics["v_max"].number();
                winch.position_gain = dynamics["position_gain"].number();
                winch.velocity_gain = dynamics["velocity_gain"].number();
            }
            if (winch.tethers.empty()) at("tethers").refuse("must name a tether");
            for (int tether : winch.tethers)
                if (!reeled.insert(tether).second)
                    at("tethers").refuse("name one that another winch reels, or twice");
            system.winches.push_back(winch);
        }
    }

    /// The stations of a rigid wing, whose points ride its body, or of a wing of plates; of
    /// another wing of points only the chords and flaps.
    void read_stations() {
        Wing &wing = *system.wing;
        for (int row = 0; row < stations.size(); row++)
            for (const Value &body : of_station(row, "bodies"))
                if (!of_wings.contains(body.text())) find(body_index, body);
        bool plates = wing.aero_mode == AeroMode::PLATE;
        if (plates) wing.plate = read_plate_polar(settings);
        if (wing.body < 0 && !plates) return read_chords();
        for (int row = 0; row < stations.size(); row++) {
            auto at = [&](const char *header) { return stations.at(row, header); };
            Station station{.name = at("name").text(),
                            .points = find_all(point_index, at("points")),
                            .twist = at("twist").number(0),
                            .moment_frac = at("moment_frac").number(0),
                            .damping = at("damping").number(Station().damping),
                            .stiffness = at("stiffness").number(0),
                            .area = at("area").number(0)};
            if (at("type").given()) station.turns = choose(TWISTS, at("type"));
            if (station.points.empty()) at("points").refuse("must name a point");
            if (station.turns && (wing.body < 0 || station.points.size() < 2))
                at("type").refuse("is DYNAMIC, which needs a rigid wing and two points or more");
            if (plates && (station.points.size() != 1 || !at("chord").given()
                           || !(station.area > 0)))
                at("name").refuse("is a plate, which has one point, a chord and an area");
            place_station(station, at("chord"), at("y_airf"));
            system.stations.push_back(station);
        }
    }

    /// The entries under `header` of a station, none where it has none.
    std::vector<Value> of_station(int row, const char *header) const {
        Value list = stations.at(row, header);
        return list.given() ? list.items() : std::vector<Value>();
    }

    void read_chords() {
        for (int row = 0; row < stations.size(); row++) {
            auto at = [&](const char *header) { return stations.at(row, header); };
            system.wing->chords.push_back(find_all(point_index, at("points")));
            bool is_flap = at("type").given() && at("type").text() == FLAP_TYPE;
            Value points = at("flap_points"), bodies = at("flap_bodies");
            if (!is_flap || !(points.given() || bodies.given())) continue;
            Flap flap{.name = at("name").text()};
            if (points.given()) {
                flap.points = find_all(point_index, points);
                if (flap.points.size() != 3) points.refuse("must name three");
            } else {
                std::tie(flap.body_a, flap.body_b) = find_pair(body_index, bodies);
            }
            if (Value axis = at("flap_axis"); axis.given())
                flap.axis = vector_of<3>(axis).normalized();
            if (Value chords = at("flap_chord_refs"); chords.given()) {
                Eigen::MatrixXd rows = rows_of(chords, 3);
                if (rows.rows() != 2) chords.refuse("must be two directions");
                flap.chord_a = rows.row(0), flap.chord_b = rows.row(1);
            }
            system.flaps.push_back(flap);
        }
    }

    /// Give a station its chord, or that from the first of its points to the last, and its span.
    void place_station(Station &station, const Value &chord, const Value &spanwise) {
        int body = system.wing->body;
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
        station.spanwise =
            (spanwise.given() ? vector_of<3>(spanwise) : Vector3d::UnitY()).normalized();
    }

    /// The one wing of a model.
    void read_wing() {
        auto at = [&](const char *header) { return wings.at(0, header); };
        if (wings.size() > 1) wings.at(1, "name").refuse("is a second wing, where a model has one");
        if (system.winches.empty()) at("name").refuse("needs a winch, whose point it flies about");
        Wing wing{.name = at("name").text(), .base_point = system.winches[0].point};
        if (rigid(0)) {
            wing.body = find(body_index, at("body"));
            Value damping = at("angular_damping");
            system.bodies[wing.body].angular_damping =
                damping.given() ? per_axis(damping) : RIGID_WING_DAMPING;
            wing.turned_by_stations = at("group_points_moment").truth(true);
            complete_body(wing);
        } else {
            read_frame(wing);
        }
        if (Value mode = at("aero_mode"); mode.given()) wing.aero_mode = aero_mode(mode);
        if (Value method = at("principal_frame_method"); method.given())
            choose(PRINCIPAL_FRAMES, method);
        wing.drag_corr = at("drag_corr").number(PLATE_DRAG_CORR);
        wing.force_scale = 1 + at("aero_scale_chord").number(0);
        wing.aero_z_offset = at("aero_z_offset").number(0);
        if (wing.aero_z_offset && wing.body < 0)
            at("aero_z_offset").refuse("moves the panels of a rigid wing, not of one of points");
        system.wing = std::move(wing);
        read_stations();
    }

    /// The reference points of the wing's frame.
    void read_frame(Wing &wing) const {
        auto two = [&](const char *header) {
            Value given = wings.at(0, header);
            std::vector<Value> ends = given.items();
            if (ends.size() != 2) given.refuse("must name two references");
            return std::pair(weighted(ends[0]), weighted(ends[1]));
        };
        wing.origin = weighted(wings.at(0, "origin_idx"));
        std::tie(wing.z_from, wing.z_to) = two("z_ref_points");
        std::tie(wing.y_from, wing.y_to) = two("y_ref_points");
    }

    /// Give the body of a rigid wing the frame of the reference points in the wing's row, where it
    /// has them, and the centre and inertia of mass given there, else those of the body's row,
    /// else the inertia of the masses of its points.
    void complete_body(Wing &wing) {
        auto at = [&](const char *header) { return wings.at(0, header); };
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
        Table bodies = table("bodies");
        int row = bodies.index().at(body.name);
        wing.has_inertia = at("unit_inertia").given() || bodies.at(row, "extra_inertia_KA").given();
        wing.has_centre = at("com").given() || wing.has_inertia;
        if (Value unit = at("unit_inertia"); unit.given())
            inertia = body.mass * geometry_axes * matrix_of(symmetric_or_numbers(unit))
                      * geometry_axes.transpose();
        else if (!wing.has_inertia)
            inertia = body.mass * unit_inertia_of_points(wing.body, centre);

        if (at("origin_idx").given() && at("z_ref_points").given() && at("y_ref_points").given()) {
            std::vector<Vector3d> pos = column(system.points, &Point::pos);
            Wing framed;
            read_frame(framed);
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

    /// The inertia [m^2] about `centre`, for each kilogram, of the masses of the points on a wing's
    /// `body` and stations, in the world's axes.
    Eigen::Matrix3d unit_inertia_of_points(int body, const Vector3d &centre) const {
        std::set<int> members(wing_points.begin(), wing_points.end());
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

    const Document &structure, &settings;
    Table points, segments, stations, wings, materials;
    Index material_index, point_index, segment_index, body_index, tube_index;
    std::set<std::string> of_wings; ///< bodies that follow their wing's points
    std::vector<int> wing_points;
    std::map<int, Vector3d> tether_damping; ///< of the points between a tether's segments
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
        environment.wind_field = choose(WIND_FIELDS, field);
    for (Point &point : system.points) point.wind = environment.wind_ground;
    if (system.wing) system.wing->wind = environment.wind_ground;
    if (Value law = conditions["profile_law"]; law.given())
        environment.profile_law = law.integer();
    if (Value brakes = conditions["winch_brake"]; brakes.given()) {
        std::vector<Value> each = brakes.items();
        if (each.size() != system.winches.size()) brakes.refuse("must have one value per winch");
        for (size_t k = 0; k < each.size(); k++) system.winches[k].brake = each[k].truth();
    }
    if (Value mode = conditions["aero_mode"]; mode.given()) {
        if (!system.wing) mode.refuse("is given for a structure without a wing");
        system.wing->aero_mode = aero_mode(mode);
        if (system.wing->aero_mode == AeroMode::PLATE && !system.wing->plate)
            mode.refuse("is plate, which the wing's row must say for its stations to be read so");
    }
    if (system.wing && system.wing->aero_mode == AeroMode::LINEARIZED && system.wing->body < 0)
        throw std::invalid_argument("the aero mode linearized needs a rigid wing");
    if (Value unsteady = conditions["unsteady"]; unsteady.given()) {
        if (!system.wing) unsteady.refuse("is given for a structure without a wing");
        read_unsteady(unsteady, *system.wing);
    }
    if (Value mesh = conditions["mesh"]; mesh.given()) {
        if (!system.wing) mesh.refuse("is given for a structure without a wing");
        system.wing->mesh = read_mesh(mesh, system.points);
    }
    if (system.wing) check_mesh(*system.wing);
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
