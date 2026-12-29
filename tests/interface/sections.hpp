/// What the tests of the sections of a wing share: a ribbed wing whose ribs have flaps, the
/// pressure on a surface, or polars and airfoils in files.
#pragma once

#include <filesystem>

#include "kites.hpp"

inline const Quaterniond TURNED = euler(0.3, -0.2, 0.8);
inline const symawe_vortex_settings CIRCULATION = relaxed(0.1);
inline const std::string NETWORKS = ROOT "/vsm/data/neuralfoil";
/// The chord [m] of a `ribbed_kite`.
constexpr double CHORD = 1.2;

/// A station for each rib, of `columns` that take the name of the rib, "rib0" and so on.
inline Json on_ribs(const std::function<Json(const std::string &)> &columns) {
    Json stations = Json::array();
    for (size_t k = 0; k < RIBS.size(); k++) {
        std::string rib = "rib" + std::to_string(k);
        stations.push_back(with({{"name", rib}, {"wing", "wing"}}, columns(rib)));
    }
    return stations;
}
/// The points of a `rib` at `places` along its chord.
inline Json points_of(const std::string &rib, const std::vector<std::string> &places) {
    Json points = Json::array();
    for (const std::string &place : places) points.push_back(rib + "_" + place);
    return points;
}

/// A `ribbed_kite` that is `TURNED`, with `stations`, `bodies` and more columns of the `row` of its
/// wing.
struct Wing {
    Json mesh = nullptr, stations = Json::array();
    Ribs shape = {};
    Json conditions = Json::object(), row = Json::object();
    Vector3d wind = {12, 1, 2};
    Json bodies = Json::array();
};
inline sc::System system_of(const Wing &wing) {
    Json blocks = ribbed_kite(TURNED, wing.row, wing.shape);
    if (!wing.stations.empty()) blocks["spanwise_stations"] = wing.stations;
    if (!wing.bodies.empty()) blocks["bodies"] = wing.bodies;
    return system_of(blocks, TURNED * wing.wind, with({{"mesh", wing.mesh}}, wing.conditions));
}

// ---- flaps ----

/// The deflections [rad] of the polars of a flapped wing.
inline const sc::Numbers DELTAS = {-0.4, -0.1, 0, 0.3};

/// The flaps of the ribs, hinged at the point at the place `hinge` of each.
inline Json flaps(const std::string &hinge = "1") {
    Json stations = on_ribs([&](const std::string &rib) -> Json {
        return {{"type", "KINEMATIC"}, {"points", points_of(rib, {"0"})},
                {"flap_points", points_of(rib, {"0", hinge, "te"})}};
    });
    for (Json &station : stations) station["name"] = "flap" + station["name"].get<std::string>();
    return stations;
}

/// The initial state with the trailing edge of each rib turned down about its point at the place
/// `hinge`.
inline sc::Numbers with_flaps_at(const sc::Model &model, const std::vector<double> &angles,
                                 const std::string &hinge = "1") {
    sc::Numbers x = state(model);
    MatrixXd pos = part_of(model, x, "x.pos");
    Vector3d span = TURNED * Vector3d::UnitY();
    for (size_t k = 0; k < angles.size(); k++) {
        std::string rib = "rib" + std::to_string(k) + "_";
        Vector3d pivot = pos.col(column_of(model, "x.pos", rib + hinge));
        Vector3d behind = pos.col(column_of(model, "x.pos", rib + "te"));
        Vector3d deflected = pivot + turn_by(angles[k] * span) * (behind - pivot);
        set_column(model, x, "x.pos", rib + "te", numbers(deflected));
    }
    return x;
}

/// A change of the state that moves every point of the wing its own way in each of the `parts`.
inline sc::Numbers moving_points(const sc::Model &model, unsigned seed,
                                 const std::vector<std::string> &parts = {"x.pos"}) {
    sc::Numbers dx(model.n_states());
    for (const std::string &part : parts) {
        MatrixXd change = noise(3, model.shape(part).count, seed++);
        change.col(0).setZero(); // of the line on the ground
        set_part(model, dx, part, numbers(change.reshaped()));
    }
    return dx;
}

// ---- the pressure on a surface ----

/// The points of each rib of a wing flown by pressure, at these places and the trailing edge.
inline const Ribs PRESSED = {.fractions = {0, 0.3, 0.6}, .heights = {0, 0, 0}};
/// The angles of attack and the deflections [rad] of the tables of a surface.
inline const VectorXd ALPHA = (PI / 180) * VectorXd{{-40, -10, 0, 8, 20, 40}};
inline const VectorXd DELTA{{-0.3, 0, 0.2}};

/// The stations of the ribs of such a wing.
inline Json chords() {
    return on_ribs([](const std::string &rib) -> Json {
        return {{"type", "STATIC"}, {"points", points_of(rib, {"0", "1", "2", "te"})}};
    });
}

/// A contour from its trailing edge over the top to the nose and back: `x` of every node and `y`
/// with a column for each deflection.
struct Contour {
    VectorXd x;
    MatrixXd y;
};

/// `n` angles around a contour from its trailing edge on.
inline VectorXd around(int n) {
    return VectorXd::NullaryExpr(n, [&](Eigen::Index k) { return 2 * PI * k / n; });
}
/// A cambered section with a flap at 0.6 chords, deflected by `DELTA`.
inline Contour thick_contour(int n = 24) {
    Eigen::ArrayXd angle = around(n).array(), x = 0.5 * (1 + angle.cos());
    Eigen::ArrayXd y = 0.09 * angle.sin() * x.sqrt() + 0.06 * x * (1 - x);
    MatrixXd bent = y.matrix().replicate(1, DELTA.size());
    for (int k = 0; k < DELTA.size(); k++)
        bent.col(k) -= (x - 0.6).max(0).matrix() * std::tan(DELTA[k]);
    return {x, bent};
}

/// The half thickness of a NACA airfoil with a closed trailing edge at `x`.
inline double naca_height(double x, double thickness = 0.12) {
    return 5 * thickness * (0.2969 * std::sqrt(x) - 0.126 * x - 0.3516 * x * x
                            + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
}

/// A made-up pressure and friction, smooth in both angles, on a contour, the same on every rib but
/// for a factor.
inline Json surface_of(const Contour &contour, const VectorXd &deltas = DELTA) {
    Json x, y, cp, cf;
    for (int node = 0; node < contour.x.size(); node++) {
        double place = contour.x[node];
        double above = contour.y(node, deltas.size() / 2) - 0.06 * place * (1 - place);
        double upper = (above > 0) - (above < 0);
        x.push_back(sc::Numbers(deltas.size(), place));
        y.push_back(numbers(contour.y.row(node)));
        Json pressures, frictions;
        for (double alpha : ALPHA) {
            sc::Numbers pressure;
            for (double delta : deltas)
                pressure.push_back(-upper * std::sin(alpha + 0.1) * 4
                                       * std::sqrt((1.05 - place) / (place + 0.05))
                                   + 2 * delta);
            pressures.push_back(pressure);
            frictions.push_back(sc::Numbers(deltas.size(), 0.004 / std::sqrt(place + 0.02)
                                                               + 0.01 * alpha * alpha));
        }
        cp.push_back(pressures);
        cf.push_back(frictions);
    }
    Json surface = {{"alpha", numbers(ALPHA)}, {"delta", numbers(deltas)}};
    for (double factor : {1.0, 1.2, 0.9}) {
        surface["x"].push_back(x);
        surface["y"].push_back(y);
        for (const auto &[name, table] : {std::pair("cp", &cp), {"cf", &cf}}) {
            Json scaled = *table;
            for (Json &node : scaled)
                for (Json &row : node)
                    for (Json &value : row) value = factor * value.get<double>();
            surface[name].push_back(scaled);
        }
    }
    return surface;
}

// ---- files ----

/// An empty directory for the files of the test `name`.
inline std::string empty_folder(const std::string &name) {
    std::string folder = std::string(UNPACKED) + "/files_of_" + name;
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    return folder;
}

/// Write `document` where `path` says, which is returned.
inline std::string write_json(const std::string &path, const Json &document) {
    sc::write_text(path, document.dump());
    return path;
}

/// Write an aerodynamic geometry of rectangular sections at `ys`, with the [type, info] of an
/// airfoil for each or one for all, and `more` of these; its path.
inline std::string write_geometry(const std::string &folder, const Json &airfoils,
                                  const Json &more = Json::object(),
                                  const std::vector<double> &ys = RIBS) {
    Json sections = Json::array(), rows = Json::array();
    for (size_t k = 0; k < ys.size(); k++)
        sections.push_back(Json::array({k % airfoils.size() + 1, 0, ys[k], 0, CHORD, ys[k], 0}));
    for (size_t k = 0; k < airfoils.size(); k++)
        rows.push_back(Json::array({k + 1, airfoils[k][0], airfoils[k][1]}));
    Json described = {{"headers", {"airfoil_id", "type", "info_dict"}}, {"data", rows}};
    return write_json(folder + "/aero_geometry.yaml",
                      {{"wing_sections", {{"headers", {"airfoil_id", "LE_x", "LE_y", "LE_z",
                                                       "TE_x", "TE_y", "TE_z"}},
                                          {"data", sections}}},
                       {"wing_airfoils", with(described, more)}});
}
/// One airfoil of a `type` for all sections.
inline Json airfoil(const std::string &type, const Json &info = Json::object()) {
    return Json::array({Json::array({type, info})});
}

/// Write VortexStepMethod settings of a wing of six panels with these entries; their path.
inline std::string write_settings(const std::string &folder, const Json &wing = Json::object()) {
    Json all = with({{"n_panels", 6}, {"spanwise_panel_distribution", "LINEAR"}}, wing);
    return write_json(folder + "/vsm_settings.yaml", {{"wings", Json::array({all})}});
}

/// The contour of a symmetric NACA airfoil of 0.12 chords, a row per node, `n` on each side.
inline MatrixXd naca(int n = 60) {
    MatrixXd nodes(2 * n - 1, 2);
    for (int k = 0; k < n; k++) {
        double x = 0.5 * (1 + std::cos(PI * k / (n - 1))), y = naca_height(x);
        nodes.row(2 * n - 2 - k) << x, -y;
        nodes.row(k) << x, y;
    }
    return nodes;
}
/// Write the nodes of a contour, a row each, after the line `name`; the name of the file.
inline std::string write_contour(const std::string &folder, const std::string &file,
                                 const MatrixXd &nodes, const std::string &name = "") {
    std::ostringstream text;
    text.precision(17);
    if (!name.empty()) text << name << "\n";
    for (const auto &node : nodes.rowwise()) text << node[0] << " " << node[1] << "\n";
    sc::write_text(folder + "/" + file, text.str());
    return file;
}
