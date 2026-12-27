/// What the tests through the C++ package share: checks, matrices of the model's fields, and small
/// kites written as structure documents.
#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <ryml.hpp>
#include <ryml_std.hpp>
#include <string>
#include <vector>

#include "symawe_casadi.hpp"

namespace sc = symawe_casadi;

using Json = nlohmann::ordered_json;
using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Quaterniond;
using Eigen::Vector3d;
using Eigen::VectorXd;

constexpr double PI = 3.14159265358979323846;

// ---- checks ----

inline int n_failed = 0;

inline void check(bool holds, const std::string &what) {
    if (holds) return;
    n_failed++;
    std::cout << "FAILED: " << what << std::endl;
}

/// Check that two matrices differ nowhere by more than `atol` and `rtol` times the expected.
template <typename Found, typename Expected>
void check_close(const Eigen::MatrixBase<Found> &found, const Eigen::MatrixBase<Expected> &expected,
                 double rtol, double atol, const std::string &what) {
    if (found.rows() != expected.rows() || found.cols() != expected.cols())
        return check(false, what + ": the shapes differ");
    MatrixXd gap = (found - expected).cwiseAbs(), room = rtol * expected.cwiseAbs();
    bool holds = (gap.array() <= room.array() + atol).all();
    check(holds, what + ": off by " + std::to_string(gap.size() ? gap.maxCoeff() : 0));
}
inline void check_close(double found, double expected, double rtol, double atol,
                        const std::string &what) {
    check(std::abs(found - expected) <= rtol * std::abs(expected) + atol,
          what + ": " + std::to_string(found) + " and not " + std::to_string(expected));
}

/// Check that `action` is refused for a reason with `message` in it.
inline void check_refused(const std::function<void()> &action, const std::string &message,
                          const std::string &what) {
    try {
        action();
    } catch (const sc::Error &error) {
        return check(std::string(error.what()).find(message) != std::string::npos,
                     what + " is refused for another reason: " + error.what());
    }
    check(false, what + " is not refused");
}

/// Run `tests` one after the other; how many checks failed.
inline int run(std::initializer_list<std::function<void()>> tests) {
    for (const auto &test : tests) {
        try {
            test();
        } catch (const std::exception &error) {
            check(false, error.what());
        }
    }
    return n_failed;
}

// ---- fields as matrices ----

/// A table as a matrix with a column per component.
inline MatrixXd matrix(const sc::Table &table) {
    return Eigen::Map<const MatrixXd>(table.numbers.data(), table.size, table.count);
}
inline VectorXd vector(const sc::Numbers &numbers) {
    return Eigen::Map<const VectorXd>(numbers.data(), numbers.size());
}
inline sc::Numbers numbers(const VectorXd &vector) {
    return {vector.data(), vector.data() + vector.size()};
}
inline MatrixXd matrix(const sc::SparseMatrix &sparse) {
    MatrixXd full = MatrixXd::Zero(sparse.n_rows, sparse.n_columns);
    for (int j = 0; j < sparse.n_columns; j++)
        for (int k = sparse.column_start[j]; k < sparse.column_start[j + 1]; k++)
            full(sparse.row[k], j) += sparse.value[k];
    return full;
}

/// Values to set parts of a state or of parameters to, by the name of the field without `x.` or
/// `p.`: of one number it fills the part, else it is of the part's size, column by column.
using Parts = std::map<std::string, sc::Numbers>;

inline void set_part(const sc::Model &model, sc::Numbers &vector, const std::string &field,
                     const sc::Numbers &value) {
    sc::Shape shape = model.shape(field);
    size_t size = size_t(shape.size) * shape.count;
    if (value.size() != 1 && value.size() != size) throw sc::Error(field + " is of another size");
    double *part = model.part(vector, field);
    for (size_t k = 0; k < size; k++) part[k] = value[value.size() == 1 ? 0 : k];
}
/// The state of the system as given but for these parts.
inline sc::Numbers state(const sc::Model &model, const Parts &parts = {}) {
    sc::Numbers x = model.initial_state();
    for (const auto &[name, value] : parts) set_part(model, x, "x." + name, value);
    return x;
}
/// The model's parameters but for these parts.
inline sc::Numbers parameters(const sc::Model &model, const Parts &parts = {}) {
    sc::Numbers p = model.parameters();
    for (const auto &[name, value] : parts) set_part(model, p, "p." + name, value);
    return p;
}

/// The names of the components that the columns of a field belong to.
inline std::vector<std::string> names_of(const sc::Model &model, const std::string &field) {
    std::vector<std::string> names;
    for (int k = 0; k < model.shape(field).count; k++) names.push_back(model.column_name(field, k));
    return names;
}
/// The number of the column of the component `name` in a field.
inline int column_of(const sc::Model &model, const std::string &field, const std::string &name) {
    std::vector<std::string> names = names_of(model, field);
    auto at = std::find(names.begin(), names.end(), name);
    if (at == names.end()) throw sc::Error("no " + name + " in " + field);
    return int(at - names.begin());
}

/// Set the numbers of the component `name` in a part of a state or of parameters, or fill them.
inline void set_column(const sc::Model &model, sc::Numbers &vector, const std::string &field,
                       const std::string &name, const sc::Numbers &value) {
    size_t size = model.shape(field).size;
    if (value.size() != 1 && value.size() != size) throw sc::Error(field + " is of another size");
    double *column = model.part(vector, field) + size * column_of(model, field, name);
    for (size_t k = 0; k < size; k++) column[k] = value[value.size() == 1 ? 0 : k];
}
/// A part of a state or of parameters as a matrix with a column per component.
inline MatrixXd part_of(const sc::Model &model, sc::Numbers vector, const std::string &field) {
    sc::Shape shape = model.shape(field);
    return Eigen::Map<const MatrixXd>(model.part(vector, field), shape.size, shape.count);
}

/// The fields of a model at a state and parameters, by name, each a matrix.
struct Fields {
    std::map<std::string, MatrixXd> found;
    const MatrixXd &operator[](const std::string &name) const { return found.at(name); }
};
inline Fields evaluate(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p,
                       const std::vector<std::string> &names) {
    model.evaluate(x, p);
    Fields fields;
    for (const std::string &name : names) fields.found[name] = matrix(model.field(name));
    return fields;
}
/// The fields of a system's model at its initial state but for the parts of `x` and `p`.
inline Fields evaluate(const sc::System &system, const std::vector<std::string> &names,
                       const Parts &x = {}, const Parts &p = {}) {
    sc::Model model(system);
    return evaluate(model, state(model, x), parameters(model, p), names);
}
/// The rate of the whole state.
inline VectorXd rate(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p) {
    model.evaluate(x, p);
    sc::Numbers rates;
    for (const std::string &name : model.fields()) {
        if (!name.starts_with("d.")) continue;
        sc::Numbers part = model.field(name).numbers;
        rates.insert(rates.end(), part.begin(), part.end());
    }
    return vector(rates);
}

/// The states after each of `n_steps` of `duration` from `x` with parameters `p`, a column each.
inline sc::Table flight(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p, int n_steps,
                        double duration) {
    sc::Table held(model.n_parameters(), n_steps);
    for (int k = 0; k < n_steps; k++)
        std::copy(p.begin(), p.end(), held.numbers.begin() + p.size() * k);
    model.start(x);
    return model.fly(held, duration);
}

/// The state near the given one where everything is in balance, and parameters `p`.
inline sc::Numbers at_rest(sc::Model &model, const sc::Numbers &p) {
    symawe_equilibrium_settings settings = symawe_default_equilibrium_settings();
    settings.hold_pose = 0, settings.rtol = 1e-9;
    sc::Balance found = model.find_equilibrium(state(model), p, settings);
    check(found.converged(), "everything comes to rest");
    return found.x;
}

/// A state or parameters `from` and `step` times a `change` of them.
inline sc::Numbers moved(const sc::Numbers &from, const sc::Numbers &change, double step) {
    return numbers(vector(from) + step * vector(change));
}
/// Check that a slope is that of the numbers `ahead` and `behind` by a `step`, to a `share` of its
/// largest.
inline void check_slope(const VectorXd &found, const VectorXd &ahead, const VectorXd &behind,
                        double step, double share, const std::string &what) {
    VectorXd expected = (ahead - behind) / (2 * step);
    double largest = expected.cwiseAbs().maxCoeff();
    check(largest > 0, what + ": nothing changes");
    check_close(found, expected, 0, share * largest, what);
}
/// Check the derivatives of the rate against its differences along a change `dx` of the state and,
/// unless that is empty, along one `dp` of the parameters.
inline void check_linearized(sc::Model &model, const sc::Numbers &x, const sc::Numbers &p,
                             const sc::Numbers &dx, const sc::Numbers &dp,
                             const std::string &what) {
    auto [by_state, by_parameters] = model.linearize(x, p);
    double step = 1e-6, share = 1e-5;
    check_slope(matrix(by_state) * vector(dx), rate(model, moved(x, dx, step), p),
                rate(model, moved(x, dx, -step), p), step, share, what + " by its state");
    if (dp.empty()) return;
    check_slope(matrix(by_parameters) * vector(dp), rate(model, x, moved(p, dp, step)),
                rate(model, x, moved(p, dp, -step)), step, share, what + " by its parameters");
}

/// The settings of a circulation relaxed until it changes by less than `rtol`.
inline symawe_vortex_settings relaxed(double relaxation, double rtol = 1e-12) {
    symawe_vortex_settings settings = symawe_default_vortex_settings();
    settings.relaxation = relaxation, settings.rtol = rtol, settings.max_iterations = 20000;
    return settings;
}

// ---- rotations, noise and curves ----

/// The rotation of a quaternion, scalar first.
inline Quaterniond rotation(const Eigen::Vector4d &quat) {
    return {quat[0], quat[1], quat[2], quat[3]};
}
/// The turn by a rotation vector.
inline Quaterniond turn_by(const Vector3d &turn) {
    return Quaterniond(Eigen::AngleAxisd(turn.norm(), turn.stableNormalized()));
}
/// The turns about the fixed axes x, y and z, one after the other.
inline Quaterniond euler(double x, double y, double z) {
    return turn_by({0, 0, z}) * turn_by({0, y, 0}) * turn_by({x, 0, 0});
}

/// Numbers between -2 and 2, always the same of a `seed`.
inline MatrixXd noise(int rows, int columns, unsigned seed) {
    std::mt19937 draw(seed);
    MatrixXd found(rows, columns);
    for (double &number : found.reshaped()) number = 4 * (draw() / 4294967295.0) - 2;
    return found;
}

/// Linear between the points of a curve whose `x` rise, level beyond them.
inline double interpolate(double at, const sc::Numbers &x, const sc::Numbers &y) {
    if (at <= x.front()) return y.front();
    if (at >= x.back()) return y.back();
    size_t k = std::upper_bound(x.begin(), x.end(), at) - x.begin();
    return y[k - 1] + (y[k] - y[k - 1]) * (at - x[k - 1]) / (x[k] - x[k - 1]);
}

/// The distance between every two of the `points`, a column each.
inline MatrixXd distances(const MatrixXd &points) {
    MatrixXd found(points.cols(), points.cols());
    for (int i = 0; i < points.cols(); i++)
        for (int j = 0; j < points.cols(); j++)
            found(i, j) = (points.col(i) - points.col(j)).norm();
    return found;
}

// ---- documents ----

inline Json of_yaml(const std::string &text) {
    ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(text));
    return Json::parse(ryml::emitrs_json<std::string>(tree));
}

inline Json json(const Vector3d &vector) { return {vector.x(), vector.y(), vector.z()}; }
/// The quaternion of a rotation, scalar first.
inline Json json(const Quaterniond &turned) {
    return {turned.w(), turned.x(), turned.y(), turned.z()};
}

inline Json json(const Matrix3d &tensor) {
    Json rows = Json::array();
    for (int k = 0; k < 3; k++) rows.push_back(json(Vector3d(tensor.row(k))));
    return rows;
}

inline const Json SETTINGS = {
    {"system", {{"g_earth", 9.81}}},
    {"environment", {{"wind_vec", {0, 0, 0}}, {"alpha", 0.08}, {"rho_0", 1.225}}}};

/// The units of the columns of a `block`, those it must start with first, and how many these are.
inline std::pair<Json, size_t> columns(const std::string &block) {
    static const Json schema = of_yaml(symawe_definition("structure_schema"));
    static const Json more = of_yaml(symawe_definition("structure_columns"));
    const Json &rule = schema.at("properties").at(block);
    Json units;
    for (const Json &part : rule.at("allOf")) {
        if (!part.contains("properties")) continue;
        const Json &headers = part["properties"]["headers"]["items"];
        for (size_t k = 0; k < headers.size(); k++)
            units[headers[k]["const"].get<std::string>()] =
                part["properties"]["units"]["items"][k]["const"];
        break;
    }
    size_t n_leading = units.size();
    for (const Json &others : {rule.value("optionalColumns", Json::object()),
                               more["columns"].value(block, Json::object())})
        for (const auto &[header, column] : others.items()) units[header] = column["unit"];
    return {units, n_leading};
}

/// The table of a `block` with these `rows`, each a map by header.
inline Json table(const std::string &block, const Json &rows) {
    auto [units, n_leading] = columns(block);
    Json headers = Json::array(), told = Json::array(), data = Json::array();
    for (const auto &[header, unit] : units.items())
        if (headers.size() < n_leading) headers.push_back(header);
    for (const Json &row : rows)
        for (const auto &[header, value] : row.items())
            if (std::find(headers.begin(), headers.end(), header) == headers.end())
                headers.push_back(header);
    for (const Json &header : headers) told.push_back(units.value(header.get<std::string>(), "-"));
    for (const Json &row : rows) {
        Json cells = Json::array();
        for (const Json &header : headers)
            cells.push_back(row.value(header.get<std::string>(), Json()));
        data.push_back(cells);
    }
    return {{"headers", headers}, {"units", told}, {"data", data}};
}

/// A structure document from its `blocks`, each a list of rows by header, of a point that is held
/// where none is given.
inline std::string structure_of(Json blocks) {
    static const Json given = {
        {"points", {{"fixed", false}, {"body", nullptr}}},
        {"segments", {{"drag_coeff", 0.958}}},
        {"winches", {{"drum_radius", 0.1}, {"gear_ratio", 1.0}, {"inertia_total", 0.05},
                     {"coulomb_friction", 0.0}, {"viscous_coefficient", 0.0}}},
        {"wings", {{"pos_ENU", {0, 0, 0}}, {"Q_KA2ENU", {1, 0, 0, 0}}}}};
    if (!blocks.contains("points"))
        blocks["points"] = {{{"name", "origin"}, {"fixed", true}, {"pos_ENU", {0, 0, 0}}}};
    for (const char *block : {"segments", "tethers"})
        if (!blocks.contains(block)) blocks[block] = Json::array();
    for (Json &tether : blocks["tethers"]) { // its ends, of segments that follow each other
        std::vector<Json> points;
        for (const Json &segment : blocks["segments"]) {
            const Json &own = tether["segments"];
            if (std::find(own.begin(), own.end(), segment["name"]) != own.end())
                points.insert(points.end(), segment["points"].begin(), segment["points"].end());
        }
        Json ends = Json::array();
        for (const Json &point : points)
            if (std::count(points.begin(), points.end(), point) == 1) ends.push_back(point);
        Json row = {{"start_point", ends.empty() ? Json() : ends.front()},
                    {"end_point", ends.empty() ? Json() : ends.back()}};
        row.update(tether);
        tether = row;
    }
    Json document;
    for (const auto &[block, rows] : blocks.items()) {
        Json filled = Json::array();
        for (const Json &row : rows) {
            filled.push_back(given.value(block, Json::object()));
            filled.back().update(row);
        }
        document[block] = table(block, filled);
    }
    char *settings, *structure, *told; // which writes the document's metadata
    double lengths[2] = {0, 0};
    sc::check(symawe_convert_settings("{system: {}, environment: {}}", document.dump().c_str(),
                                      nullptr, lengths, &settings, &structure, &told));
    sc::taken(settings), sc::taken(told);
    return sc::taken(structure);
}

/// The system of a `structure_of` the `blocks` in a `wind` and the run's `conditions`.
inline sc::System system_of(const Json &blocks, const Vector3d &wind = Vector3d::Zero(),
                            const Json &conditions = {}, Json settings = SETTINGS) {
    settings["environment"]["wind_vec"] = json(wind);
    return sc::System(structure_of(blocks), settings.dump(),
                      conditions.is_null() ? "" : conditions.dump());
}

/// `one` with the blocks and columns of `other` over its own.
inline Json with(Json one, const Json &other) {
    one.update(other);
    return one;
}

/// The blocks of a line of `n_segments` 1 m segments hanging from a fixed top, a mass at its end.
inline Json hanging_line(int n_segments, double end_mass = 10, double stretch = 1.01) {
    double diameter = 0.004;
    Json blocks = {{"materials", {{{"name", "line"}, {"law", "linear"},
                                   {"parameters", {{"density", 724.0},
                                                   {"youngs_modulus", 1e5 / (PI / 4 * diameter
                                                                             * diameter)}}}}}}};
    for (int k = 0; k <= n_segments; k++)
        blocks["points"].push_back({{"name", std::to_string(k)}, {"fixed", k == 0},
                                    {"pos_ENU", {0, 0, -stretch * k}},
                                    {"extra_mass", k == n_segments ? end_mass : 0.0}});
    for (int k = 0; k < n_segments; k++)
        blocks["segments"].push_back({{"name", std::to_string(k)},
                                      {"points", {std::to_string(k), std::to_string(k + 1)}},
                                      {"rest_length", 1.0}, {"diameter", diameter},
                                      {"material", "line"}, {"unit_damping", 1e3}});
    return blocks;
}

// ---- wings ----

inline const Vector3d HIGH(3, 4, 100);
/// Places [m] along the span of the ribs of a `ribbed_kite`.
inline const std::vector<double> RIBS = {1, 0, -1};

/// Lift, drag and moment of a thin section with a flap, roughly.
inline Vector3d section_coefficients(double alpha, double delta = 0) {
    return {5.5 * std::sin(alpha) + 3 * delta, 0.02 + 0.6 * alpha * alpha + 0.3 * delta * delta,
            -0.05 - 0.5 * delta + 0.1 * std::sin(2 * alpha)};
}

/// The angles of attack [rad] of the polars of a `ribbed_mesh`, -30 to 30 degrees by 2.
inline sc::Numbers mesh_angles() {
    sc::Numbers alpha;
    for (int k = -15; k <= 15; k++) alpha.push_back(2 * k * PI / 180);
    return alpha;
}

/// The mesh of a `ribbed_kite`, its polars over `alpha` and any `delta`.
inline Json ribbed_mesh(
    int n_panels = 6, const sc::Numbers &alpha = mesh_angles(), const sc::Numbers &delta = {},
    const std::function<Vector3d(double, double)> &coefficients = section_coefficients) {
    int n_gaps = int(RIBS.size()) - 1;
    Json mesh = {{"alpha", alpha}, {"spanwise_b", {0, 1, 0}}, {"force_scale", 1.0},
                 {"spanwise_panel_distribution", "UNCHANGED"}, {"inflow_le_frac", 0.25},
                 {"chord_weight", sc::Numbers(n_panels, 0.5)}};
    for (int k = 0; k <= n_panels; k++) {
        double place = double(n_gaps) * k / n_panels;
        int left = std::min(int(place), n_gaps - 1);
        mesh["strut_left"].push_back(left);
        mesh["strut_weight"].push_back(left + 1 - place);
        for (const char *edge : {"le_offset_b", "te_offset_b"}) mesh[edge].push_back({0, 0, 0});
    }
    for (int k = 0; k <= n_gaps; k++) {
        mesh["strut_le"].push_back("rib" + std::to_string(k) + "_0");
        mesh["strut_te"].push_back("rib" + std::to_string(k) + "_te");
    }
    if (!delta.empty()) mesh["delta"] = delta;
    const char *names[] = {"cl", "cd", "cm"};
    for (int which = 0; which < 3; which++) {
        Json polar = Json::array();
        for (double angle : alpha) {
            if (delta.empty()) {
                polar.push_back(coefficients(angle, 0)[which]);
                continue;
            }
            Json row = Json::array();
            for (double flap : delta) row.push_back(coefficients(angle, flap)[which]);
            polar.push_back(row);
        }
        for (int k = 0; k < n_panels; k++) mesh[names[which]].push_back(polar);
    }
    return mesh;
}

/// The shape of a `ribbed_kite`: the places of the ribs' points over the chord, but for the
/// trailing edge, and their heights off it [chords].
struct Ribs {
    std::vector<double> fractions = {0, 0.6}, heights = {0, 0};
    double chord = 1.2;
};

/// The blocks of a rectangular wing of free points: ribs with a point at each of the fractions of
/// the chord and one at the trailing edge, and a mast for the frame's z; `wing` are more columns
/// of the wing's row.
inline Json ribbed_kite(const Quaterniond &turned, const Json &wing = Json::object(),
                        const Ribs &shape = {}) {
    auto point = [&](const std::string &name, const Vector3d &place) -> Json {
        return {{"name", name}, {"fixed", false}, {"extra_mass", 1.0},
                {"pos_ENU", json(Vector3d(HIGH + turned * place))}};
    };
    Json points = {{{"name", "ground"}, {"pos_ENU", {0, 0, 0}}, {"fixed", true},
                    {"extra_mass", 0.0}},
                   {{"name", "tied"}, {"pos_ENU", {0, 0, 1.0}}, {"fixed", false},
                    {"extra_mass", 1.0}}};
    for (size_t k = 0; k < RIBS.size(); k++) {
        std::string rib = "rib" + std::to_string(k) + "_";
        for (size_t j = 0; j < shape.fractions.size(); j++)
            points.push_back(point(rib + std::to_string(j),
                                   {shape.fractions[j] * shape.chord, RIBS[k],
                                    shape.heights[j] * shape.chord}));
        points.push_back(point(rib + "te", {shape.chord, RIBS[k], 0}));
    }
    points.push_back(point("mast", {0, 0, 0.5}));
    Json row = {{"name", "wing"}, {"dynamics_type", "PARTICLE_DYNAMICS"}, {"origin_idx", "rib1_0"},
                {"z_ref_points", {"rib1_0", "mast"}}, {"y_ref_points", {"rib2_0", "rib0_0"}}};
    return {{"points", points},
            {"materials", {{{"name", "line"}, {"law", "linear"},
                            {"parameters", {{"density", 0.0}, {"youngs_modulus", 1e9}}}}}},
            {"segments", {{{"name", "line"}, {"points", {"ground", "tied"}}, {"rest_length", 1.0},
                           {"diameter", 0.001}, {"material", "line"}}}},
            {"tethers", {{{"name", "line"}, {"segments", {"line"}}}}},
            {"winches", {{{"name", "winch"}, {"tethers", {"line"}}, {"winch_point", "ground"},
                          {"brake", true}}}},
            {"wings", {with(row, wing)}}};
}

/// The system of a `ribbed_kite` with a `mesh`, in a `wind` that is in the wing's frame.
inline sc::System ribbed_wing(const Quaterniond &turned, const Json &mesh,
                              const Vector3d &wind = {12, 1, 2},
                              const Json &conditions = Json::object(),
                              const Json &wing = Json::object(), const Ribs &shape = {}) {
    return system_of(ribbed_kite(turned, wing, shape), turned * wind,
                     with({{"mesh", mesh}}, conditions));
}

/// A wing whose frame is that of the body its points ride, on a winched line.
inline sc::System wing_on_a_body(const Quaterniond &turned = Quaterniond::Identity(),
                                 const Vector3d &pos = {30, 10, 40}) {
    Json points = {{{"name", "ground"}, {"pos_ENU", {0, 0, 0}}, {"fixed", true},
                    {"extra_mass", 0.0}}};
    std::vector<std::pair<const char *, Vector3d>> places = {
        {"nose", {1, 0, 0}}, {"tail", {0, 0, 0}}, {"left", {0, 1, 0}}, {"right", {0, -1, 0}},
        {"top", {0, 0, 1}}};
    for (const auto &[name, offset] : places)
        points.push_back({{"name", name}, {"pos_ENU", json(Vector3d(pos + turned * offset))},
                          {"fixed", false}, {"body", "body"}, {"extra_mass", 0.0}});
    Json material = {{"name", "line"}, {"law", "linear"},
                     {"parameters", {{"density", 1.0}, {"youngs_modulus", 1e9}}}};
    Json segment = {{"name", "tether"}, {"points", {"ground", "tail"}}, {"diameter", 0.001},
                    {"rest_length", pos.norm()}, {"material", "line"}};
    Json body = {{"name", "body"}, {"pos_ENU", json(pos)}, {"Q_KA2ENU", json(turned)},
                 {"extra_mass", 2.0},
                 {"extra_inertia_KA", {{1.0, 0, 0}, {0, 2.0, 0}, {0, 0, 3.0}}}};
    Json wing = {{"name", "kite"}, {"dynamics_type", "PARTICLE_DYNAMICS"}, {"origin_idx", "tail"},
                 {"z_ref_points", {"tail", "top"}}, {"y_ref_points", {"right", "left"}}};
    return system_of({{"materials", {material}}, {"points", points}, {"segments", {segment}},
                      {"tethers", {{{"name", "tether"}, {"segments", {"tether"}}}}},
                      {"winches", {{{"name", "drum"}, {"tethers", {"tether"}},
                                    {"winch_point", "ground"}}}},
                      {"bodies", {body}}, {"wings", {wing}}},
                     {8, 0, 0});
}

// ---- the V3 kite ----

/// The V3 kite as it was logged in flight, in the directory `folder` of a structure, settings,
/// conditions and flight.
struct V3 {
    sc::System system;
    Json conditions, flight;

    explicit V3(const std::string &folder = V3_FOLDER, const std::string &unpacked = UNPACKED)
        : system(sc::System::read_files(folder + "/v3_structure.yml", folder + "/v3_settings.yml",
                                        unpacked + "/v3_conditions.json")),
          conditions(Json::parse(sc::read_text(unpacked + "/v3_conditions.json"))),
          flight(Json::parse(sc::read_text(unpacked + "/v3_flight.json"))) {}

    /// The numbers of a `key` of the flight's log at a `step`, one after the other.
    sc::Numbers logged(const std::string &key, int step) const {
        sc::Numbers found;
        std::function<void(const Json &)> take = [&](const Json &value) {
            if (value.is_array())
                for (const Json &item : value) take(item);
            else found.push_back(value.get<double>());
        };
        take(flight[step][key]);
        return found;
    }

    sc::Numbers state(const sc::Model &model, int step) const {
        Parts parts;
        for (const char *key : {"pos", "vel", "pulley_len", "pulley_vel", "tether_len",
                                "winch_vel"})
            parts[key] = logged(key, step);
        for (const char *key : {"pos", "vel"}) { // of the points that move
            sc::Numbers free;
            for (int point : model.free_points())
                free.insert(free.end(), &parts[key][3 * point], &parts[key][3 * point] + 3);
            parts[key] = free;
        }
        return ::state(model, parts);
    }

    /// With `wake`, on the induced velocities and chord weights logged.
    sc::Numbers parameters(const sc::Model &model, int step, bool wake = false) const {
        Parts parts = {{"rest_length", logged("rest_length", step)}};
        if (wake)
            for (const char *key : {"induced_vel", "chord_weight"}) parts[key] = logged(key, step);
        return ::parameters(model, parts);
    }
};

/// The model of the V3 kite, its aerodynamics in the mode `aero_mode`, with `more` conditions.
inline sc::Model v3_with(const V3 &v3, const std::string &aero_mode,
                         const std::vector<symawe_vortex_settings> &vortex = {},
                         const Json &more = Json::object()) {
    Json conditions = with(with(v3.conditions, {{"aero_mode", aero_mode}}), more);
    std::string folder = V3_FOLDER;
    return sc::Model(sc::System(sc::read_text(folder + "/v3_structure.yml"),
                                sc::read_text(folder + "/v3_settings.yml"), conditions.dump()),
                     vortex);
}
