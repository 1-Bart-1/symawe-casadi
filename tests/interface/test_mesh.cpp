/// The aerodynamic mesh and the mass of a wing from the files that describe them.
#include "sections.hpp"

namespace {

constexpr double DEGREE = PI / 180;
const VectorXd ANGLES = VectorXd::LinSpaced(31, -30, 30);  // [deg]
const VectorXd FLAPPED{{-10, 0, 15}};                      // [deg]

/// Write a table of `rows` of numbers or texts under a `header`; the name of the file.
std::string write_table(const std::string &folder, const std::string &file,
                        const std::vector<std::string> &header, const Json &rows) {
    std::string text;
    for (const std::string &name : header) text += (&name == &header[0] ? "" : ",") + name;
    for (const Json &row : rows)
        for (size_t k = 0; k < row.size(); k++)
            text += (k ? "," : "\n") + (row[k].is_string() ? row[k].get<std::string>()
                                                           : row[k].dump());
    sc::write_text(folder + "/" + file, text);
    return file;
}

/// A wing of points on a mesh, or on none, with a station for each rib.
Wing of_points(const Json &mesh = nullptr) {
    return {.mesh = mesh, .stations = on_ribs([](const std::string &rib) -> Json {
                return {{"points", points_of(rib, {"0", "1", "te"})}};
            })};
}
sc::System with_files(sc::System system, const std::string &geometry,
                      const std::string &settings) {
    system.add_mesh(NETWORKS, geometry, settings);
    return system;
}

const std::vector<std::string> LOADS = {"aero_force_b", "aero_moment_b", "force"};
/// The wing's force and moment and those on all points, at rest in the wind.
MatrixXd loads(const sc::System &system) {
    Fields out = evaluate(system, LOADS);
    MatrixXd all(3, 2 + out["force"].cols());
    all << out["aero_force_b"], out["aero_moment_b"], out["force"];
    return all;
}
/// Check that numbers are those given to a `share` of the largest of these.
void check_alike(const MatrixXd &found, const MatrixXd &given, double share,
                 const std::string &what) {
    check_close(found, given, 0, share * given.cwiseAbs().maxCoeff(), what);
}

/// Write the coefficients of a section in files of a `kind`; the info of its airfoil.
Json polar_file(const std::string &kind, const std::string &folder) {
    Json rows = Json::array();
    if (kind == "csv") {
        for (double angle : ANGLES) {
            Vector3d at = section_coefficients(angle * DEGREE);
            rows.push_back({at[1], angle, at[2], at[0]});
        }
        return {{"csv_file_path",
                 write_table(folder, "polar.csv", {"Cd", "alpha", "Cm", "Cl"}, rows)}};
    }
    if (kind == "arrow") {
        std::filesystem::copy_file(ROOT "/tests/data/section_polar.arrow",
                                   folder + "/polar.arrow");
        return {{"polar_file_path", "polar.arrow"}};
    }
    if (kind == "csv over deflections") {
        for (double flap : FLAPPED)
            for (double angle : ANGLES) {
                Vector3d at = section_coefficients(angle * DEGREE, flap * DEGREE);
                rows.push_back({angle, flap, at[0], at[1], at[2]});
            }
        return {{"polar_file_path", write_table(folder, "polar.csv",
                                                {"alpha", "delta", "cl", "cd", "cm"}, rows)}};
    }
    std::vector<std::string> header = {""};
    for (double flap : FLAPPED) header.push_back("δ=" + Json(flap).dump() + "°");
    Json info;
    int which = 0;
    for (const char *name : {"cl", "cd", "cm"}) {
        rows = Json::array();
        for (double angle : ANGLES) {
            rows.push_back(Json::array({"α=" + Json(angle).dump() + "°"}));
            for (double flap : FLAPPED)
                rows.back().push_back(
                    section_coefficients(angle * DEGREE, flap * DEGREE)[which]);
        }
        which++;
        info[std::string(name) + "_file_path"] =
            write_table(folder, std::string(name) + ".csv", header, rows);
    }
    return info;
}

void check_polar_files() {
    for (const char *kind : {"csv", "arrow", "csv over deflections", "matrices"}) {
        std::string folder = empty_folder("mesh");
        std::string geometry = write_geometry(folder, airfoil("polars", polar_file(kind, folder)));
        bool flat = kind == std::string("csv") || kind == std::string("arrow");
        sc::Numbers deltas = flat ? sc::Numbers{} : numbers(FLAPPED * DEGREE);
        MatrixXd given = loads(system_of(
            of_points(ribbed_mesh(6, numbers(ANGLES * DEGREE), deltas))));
        check(given.col(0).cwiseAbs().maxCoeff() > 100, "the wing has lift");
        check_alike(loads(with_files(system_of(of_points()), geometry, write_settings(folder))),
                    given, 1e-10,
                    std::string("a polar file gives the forces of its numbers: ") + kind);
    }
}

void check_a_given_mesh_wins() {
    std::string folder = empty_folder("mesh");
    sc::System given = system_of(of_points(ribbed_mesh()));
    MatrixXd before = loads(given);
    check(loads(with_files(given, write_geometry(folder, airfoil("inviscid")),
                           write_settings(folder))) == before, "a given mesh wins");
}

double polynomial(double at, const std::vector<double> &coefficients) {
    double sum = 0;
    for (size_t k = coefficients.size(); k-- > 0;) sum = sum * at + coefficients[k];
    return sum;
}

void check_the_formulas_of_airfoils() {
    using Columns = std::vector<std::vector<double>>; // of lift, drag and moment over degrees
    const Columns given = {{0.2, 0.09}, {0.02, 0, 3e-4}, {-0.05, 1e-3}};
    const Columns tube = {{0.129497416, 0.1936939, -0.0006343596, -0.0003351768},
                          {0.04037327, 0.0, 0.00035732496},
                          {0.067893516, 0.0, -0.006221264}}; // of VSM 2.3.0
    const Columns flat = {{0, 2 * PI * DEGREE}, {0}, {0}};
    const Json polynomials = {{"cl_coeffs", given[0]}, {"cd_coeffs", given[1]},
                              {"cm_coeffs", given[2]}};
    for (const auto &[kind, info, columns] :
         {std::tuple("inviscid", Json::object(), flat), {"polynomials", polynomials, given},
          {"breukels_regression", Json{{"t", 0.1}, {"kappa", 0.08}}, tube}}) {
        std::string folder = empty_folder("mesh");
        const Columns &powers = columns;
        Json mesh = ribbed_mesh(6, numbers(DEGREE * VectorXd::LinSpaced(153, -19, 19)), {},
                                [&](double alpha, double) -> Vector3d {
                                    double angle = alpha / DEGREE;
                                    return {polynomial(angle, powers[0]),
                                            polynomial(angle, powers[1]),
                                            polynomial(angle, powers[2])};
                                });
        check_alike(loads(with_files(system_of(of_points()),
                                     write_geometry(folder, airfoil(kind, info)),
                                     write_settings(folder))),
                    loads(system_of(of_points(mesh))), 1e-10,
                    std::string("an airfoil has the coefficients of its formula: ") + kind);
    }
}

/// The wind [m/s] of a speed of 20 at 5 degrees angle of attack, and the way of the lift in it.
const Vector3d STEADY(20 * std::cos(5 * DEGREE), 0, 20 * std::sin(5 * DEGREE));
const Vector3d UP(-std::sin(5 * DEGREE), 0, std::cos(5 * DEGREE));

/// Check the lift coefficient over a `span` [m] with XFOIL's at a Reynolds number of 1e6.
void check_naca_lift(const Fields &out, double span, const std::string &what) {
    double q_area = 0.5 * out["panel_rho"](0) * STEADY.squaredNorm() * span * CHORD;
    check_close(Vector3d(out["aero_force_b"].col(0)).dot(UP) / q_area, 0.55, 0, 0.03, what);
}

void check_a_neuralfoil_airfoil() {
    std::string folder = empty_folder("mesh");
    Json info = {{"dat_file_path", write_contour(folder, "naca0012.dat", naca(), "NACA 0012")}};
    std::string geometry = write_geometry(folder, airfoil("neuralfoil", info),
                                          {{"alpha_range", {-20, 20, 1}}, {"reynolds", 1e6}});
    Wing wing = of_points();
    wing.wind = STEADY;
    check_naca_lift(evaluate(with_files(system_of(wing), geometry, write_settings(folder)),
                             {"aero_force_b", "panel_rho"}),
                    2, "a neuralfoil airfoil has the lift of its contour");
}

void check_an_airfoil_with_an_inflated_leading_edge() {
    Json mesh = ribbed_mesh(6, numbers(DEGREE * Vector3d(-5, 5, 15)), {},
                            [](double alpha, double) -> Vector3d { // of LeadingFoil.jl
                                if (alpha < 0) return {-0.10242865, 0.0593004, 0.03607905};
                                if (alpha < 0.2) return {1.071059, 0.01684575, -0.09063102};
                                return {1.96585613, 0.05074344, -0.08730754};
                            });
    std::string folder = empty_folder("mesh");
    Json info = {{"t", 0.1}, {"eta", 0.2}, {"kappa", 0.1}, {"delta", -2}, {"lambda", 0.2},
                 {"phi", 0.65}};
    std::string geometry = write_geometry(folder, airfoil("masure_regression", info),
                                          {{"alpha_range", {-5, 15, 10}}, {"reynolds", 5e6}});
    check_alike(loads(with_files(system_of(of_points()), geometry, write_settings(folder))),
                loads(system_of(of_points(mesh))), 1e-5,
                "an airfoil by Masure's parameters has LeadingFoil's coefficients");
    auto warnings = [&] {
        return sc::Model(with_files(system_of(of_points()), geometry, write_settings(folder)))
            .check_run();
    };
    check(warnings().find("LeadingFoil") == std::string::npos, "one like the trained is no news");
    info["phi"] = 0.25;
    geometry = write_geometry(folder, airfoil("masure_regression", info), {{"reynolds", 5e6}});
    check(warnings().find("unlike those LeadingFoil was trained on") != std::string::npos,
          "a run warns of a wing with an airfoil unlike those of the training");
}

void check_the_pressure_on_an_inflated_leading_edge() {
    std::string folder = empty_folder("mesh");
    Json info = {{"t", 0.1}, {"eta", 0.2}, {"kappa", 0.1}, {"delta", -2}, {"lambda", 0.2}};
    std::string geometry = write_geometry(folder, airfoil("masure_regression", info),
                                          {{"alpha_range", {-10, 22, 1}}, {"reynolds", 5e6}});
    auto loads_by = [&](const char *mode) {
        Wing wing = {.stations = chords(), .shape = PRESSED, .row = {{"aero_mode", mode}}};
        return loads(with_files(system_of(wing), geometry, write_settings(folder)));
    };
    MatrixXd pressed = loads_by("pressure"), whole = loads_by("continuous");
    check_alike(pressed.col(0), whole.col(0), 1e-9,
                "LeadingFoil's pressure keeps the force of its coefficients");
    double inside = 0;
    for (int rib = 0; rib < int(RIBS.size()); rib++)
        for (int point : {1, 2}) {
            int column = 4 + 4 * rib + point; // behind the wing's own two and two other points
            inside += pressed(2, column) - whole(2, column);
        }
    check(inside > 0.5 * whole(2, 0) && inside < 0.7 * whole(2, 0),
          "and spreads the lift between the edges of the wing");
}

void check_the_pressure_in_files() {
    std::string folder = empty_folder("mesh");
    Contour contour = thick_contour();
    const VectorXd flapped{{-17.25, 0, 11.5}}; // [deg]
    Json surface = surface_of(contour);
    surface["delta"] = numbers(flapped * DEGREE);
    int column = 0;
    for (const char *file : {"foil_dm17p25.dat", "foil.dat", "foil_d11p5.dat"}) {
        MatrixXd nodes(contour.x.size(), 2);
        nodes << contour.x, contour.y.col(column++);
        write_contour(folder, file, nodes);
    }
    /// The rows of a table over both angles, with what `values` gives at number i and j of them.
    auto rows_of = [&](const std::function<sc::Numbers(int, int)> &values) {
        Json rows = Json::array();
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < ALPHA.size(); i++) {
                rows.push_back(Json::array({ALPHA[i] / DEGREE, flapped[j]}));
                for (double value : values(i, j)) rows.back().push_back(value);
            }
        return rows;
    };
    write_table(folder, "polar.csv", {"alpha", "delta", "cl", "cd", "cm"},
                rows_of([&](int i, int j) {
                    return numbers(section_coefficients(ALPHA[i], flapped[j] * DEGREE));
                }));
    Json airfoils = Json::array();
    for (int rib = 0; rib < 3; rib++) {
        Json info = {{"csv_file_path", "polar.csv"}, {"dat_file", "foil.dat"}};
        for (std::string name : {"cp", "cf"}) {
            std::vector<std::string> header = {"alpha", "delta"};
            for (int k = 0; k < contour.x.size(); k++)
                header.push_back(name + "_" + std::to_string(k));
            info[name + "_file"] = write_table(
                folder, name + std::to_string(rib) + ".csv", header, rows_of([&](int i, int j) {
                    sc::Numbers of_nodes;
                    for (const Json &node : surface[name][rib]) of_nodes.push_back(node[i][j]);
                    return of_nodes;
                }));
        }
        airfoils.push_back(Json::array({"polars", info}));
    }
    Wing wing = {.stations = chords(), .shape = PRESSED, .row = {{"aero_mode", "pressure"}}};
    Wing given = wing;
    given.mesh = ribbed_mesh(6, numbers(ALPHA), numbers(flapped * DEGREE));
    given.mesh["surface"] = surface;
    check_alike(loads(with_files(system_of(wing), write_geometry(folder, airfoils),
                                 write_settings(folder))),
                loads(system_of(given)), 1e-9, "a wing flies by the pressure in its files");
}

// ---- the V3 kite ----

/// The V3 kite on the mesh recorded, on that with its sections following the struts as
/// VortexStepMethod.jl 6.3.1 has them, and on the mesh from its files.
struct Meshes {
    V3 recorded;
    sc::System refollowed, from_files;
};

/// The recorded mesh with every section on the bay of struts where its quarter-chord point is
/// nearest to the line through the struts', and there by its weight on the first of the two.
Json refollowed(const V3 &v3) {
    Fields design = evaluate(v3.system, {"le_b", "te_b", "strut_le", "strut_te"});
    MatrixXd given = 0.75 * design["strut_le"] + 0.25 * design["strut_te"];
    MatrixXd wanted = 0.75 * design["le_b"] + 0.25 * design["te_b"];
    int n_bays = int(given.cols()) - 1, last = int(wanted.cols()) - 1;
    Json mesh = v3.conditions["mesh"];
    for (int section = 0; section <= last; section++) {
        double nearest = INFINITY, weight = 0;
        int left = 0;
        for (int bay = 0; bay < n_bays; bay++) {
            Vector3d along = given.col(bay + 1) - given.col(bay);
            Vector3d off = wanted.col(section) - given.col(bay);
            double share = std::clamp(off.dot(along) / along.squaredNorm(), 0.0, 1.0);
            double gap = (off - share * along).norm();
            if (gap < nearest) nearest = gap, left = bay, weight = 1 - share;
        }
        if (section == 0) left = 0, weight = 1;
        if (section == last) left = n_bays - 1, weight = 0;
        mesh["strut_left"][section] = left;
        mesh["strut_weight"][section] = weight;
        for (std::string edge : {"le", "te"}) {
            const MatrixXd &struts = design["strut_" + edge];
            mesh[edge + "_offset_b"][section] =
                json(Vector3d(design[edge + "_b"].col(section) - weight * struts.col(left)
                              - (1 - weight) * struts.col(left + 1)));
        }
    }
    return mesh;
}

const Meshes &v3() {
    static const Meshes meshes = [] {
        V3 recorded;
        std::string folder = V3_FOLDER, own = empty_folder("mesh_v3");
        Json bare = recorded.conditions;
        bare.erase("mesh");
        Json followed = with(bare, {{"mesh", refollowed(recorded)}});
        return Meshes{recorded,
                      sc::System::read_files(folder + "/v3_structure.yml",
                                             folder + "/v3_settings.yml",
                                             write_json(own + "/refollowed.json", followed)),
                      sc::System::read_project(folder + "/system.yaml", NETWORKS,
                                               write_json(own + "/conditions.json", bare))};
    }();
    return meshes;
}

void check_the_mesh_of_the_v3_kite() {
    const V3 &log = v3().recorded;
    std::vector<std::string> fields = {"le_b", "te_b", "alpha", "aero_force_b", "aero_moment_b"};
    sc::Model models[] = {sc::Model(log.system), sc::Model(v3().refollowed),
                          sc::Model(v3().from_files)};
    const sc::Numbers weights = log.conditions["mesh"]["chord_weight"].get<sc::Numbers>();
    for (int step : {-1, 0, 100}) { // the first as designed
        Fields out[3];
        for (int k = 0; k < 3; k++) {
            sc::Model &model = models[k];
            out[k] = step < 0 ? evaluate(model, state(model),
                                         parameters(model, {{"chord_weight", weights}}), fields)
                              : evaluate(model, log.state(model, step),
                                         log.parameters(model, step, true), fields);
        }
        for (const std::string &field : fields)
            check_alike(out[2][field], out[1][field], 1e-9,
                        "the mesh of the V3 kite from its files is that recorded: " + field);
        // the recording's sections follow the struts as VortexStepMethod.jl had them before 6.3.1
        for (const char *edge : {"le_b", "te_b"})
            check_close(out[2][edge], out[0][edge], 0, step < 0 ? 1e-12 : 0.02,
                        std::string("its edges are near those of SymbolicAWEModels.jl: ") + edge);
        check_alike(out[2]["aero_force_b"], out[0]["aero_force_b"], 0.01, "and so is its force");
    }
}

/// The places of all points and the tensions of all segments after each step, a column each, of
/// the kite flown from one step of the log to another on the wake and rest lengths logged.
struct Replay {
    MatrixXd pos, tension;

    Replay(const sc::System &system, const V3 &log, int first, int last) {
        sc::Model model(system);
        sc::Table held(model.n_parameters(), last - first);
        for (int step = first; step < last; step++) {
            sc::Numbers p = log.parameters(model, step, true);
            set_part(model, p, "p.rest_length", log.logged("rest_length", step + 1));
            std::copy(p.begin(), p.end(), &held(0, step - first));
        }
        model.run().abs_tol = model.run().rel_tol = log.conditions["tolerance"].get<double>();
        sc::Numbers x = log.state(model, first);
        model.start(x);
        sc::Table states = model.fly(held, log.conditions["dt"].get<double>());
        for (int step = first; step <= last; step++) {
            if (step > first) x = states.column(step - first - 1);
            Fields out = evaluate(model, x, log.parameters(model, step), {"pos", "tension"});
            if (step == first) {
                pos.resize(out["pos"].size(), last - first + 1);
                tension.resize(out["tension"].size(), last - first + 1);
            }
            pos.col(step - first) = out["pos"].reshaped();
            tension.col(step - first) = out["tension"].reshaped();
        }
    }
};
/// The largest distance between places of the same point.
double farthest(const Replay &one, const Replay &other) {
    return (one.pos - other.pos).reshaped(3, one.pos.size() / 3).colwise().norm().maxCoeff();
}

void check_the_flight_of_the_v3_kite() {
    const V3 &log = v3().recorded;
    Replay recorded(log.system, log, 60, 100), followed(v3().refollowed, log, 60, 100),
        read(v3().from_files, log, 60, 100);
    check(farthest(followed, read) < 1e-5,
          "the V3 kite flies the same on the mesh from its files");
    check_alike(read.tension, followed.tension, 1e-5, "with the same tensions");
    check(farthest(recorded, read) < 0.25, "and near the one recorded");
    check_alike(read.tension, recorded.tension, 0.025, "with tensions near its");
}

// ---- rigid wings ----

constexpr double MASS = 5;
struct Node {
    std::string name;
    Vector3d at;
    double mass = 1;
};
std::vector<Node> corners() {
    std::vector<Node> nodes;
    for (size_t k = 0; k < RIBS.size(); k++) {
        std::string rib = "rib" + std::to_string(k);
        nodes.push_back({rib + "_0", {0, RIBS[k], 0}});
        nodes.push_back({rib + "_te", {CHORD, RIBS[k], 0}});
    }
    return nodes;
}
Json edge_stations() {
    return on_ribs([](const std::string &rib) -> Json {
        return {{"type", "STATIC"}, {"points", points_of(rib, {"0", "te"})}};
    });
}

/// A rigid wing with its points at `nodes` in the frame of its body, and more columns of the rows
/// of both.
struct Rigid {
    Json wing = Json::object(), body = Json::object();
    std::vector<Node> nodes = corners();
    Vector3d wind = {12, 1, 2};
    Json stations = edge_stations();
};
using ::system_of;
sc::System system_of(const Rigid &rigid) {
    Json blocks = ribbed_kite(TURNED); // for the line on the ground
    Json points = {blocks["points"][0], blocks["points"][1]};
    for (const Node &node : rigid.nodes)
        points.push_back({{"name", node.name}, {"fixed", false}, {"extra_mass", node.mass},
                          {"pos_ENU", json(Vector3d(HIGH + TURNED * node.at))}});
    blocks["points"] = points;
    Json placed = {{"pos_ENU", json(HIGH)}, {"Q_KA2ENU", json(TURNED)}};
    blocks["bodies"] = Json::array(
        {with(with({{"name", "kite"}, {"extra_mass", MASS}}, placed), rigid.body)});
    blocks["wings"] = Json::array(
        {with(with({{"name", "wing"}, {"body", "kite"}}, placed), rigid.wing)});
    blocks["spanwise_stations"] = rigid.stations;
    return system_of(blocks, TURNED * rigid.wind);
}

/// The centre of mass and inertia of the wing's body, world axes.
struct Mass {
    Vector3d centre;
    Matrix3d inertia;

    explicit Mass(const sc::System &system) {
        sc::Model model(system);
        Fields out = evaluate(model, {}, {}, {"x.body_quat", "x.body_pos"});
        Matrix3d axes = rotation(out["x.body_quat"].col(0)).toRotationMatrix();
        sc::Numbers p = model.parameters();
        VectorXd held = part_of(model, p, "p.body_inertia").col(0);
        Matrix3d own{{held[0], held[3], held[4]}, {held[3], held[1], held[5]},
                     {held[4], held[5], held[2]}};
        centre = out["x.body_pos"].col(0)
                 + axes * Vector3d(part_of(model, p, "p.body_com_offset").col(0));
        inertia = axes * own * axes.transpose();
    }
};

void check_same_loads(const sc::System &found, const sc::System &given, const std::string &what) {
    std::vector<std::string> fields = {"alpha", "aero_force_b", "aero_moment_b"};
    Fields out = evaluate(found, fields), expected = evaluate(given, fields);
    for (const std::string &field : fields)
        check_alike(out[field], expected[field], 1e-9, what + ": " + field);
}

void check_the_loads_of_a_rigid_wing() {
    std::string folder = empty_folder("mesh"), settings = write_settings(folder);
    std::string polars = write_geometry(folder, airfoil("polars", polar_file("csv", folder)));
    check_same_loads(with_files(system_of(Rigid{}), polars, settings),
                     with_files(system_of(of_points()), polars, settings),
                     "a rigid wing has the loads of one of points on the same files");
    std::string plain = write_geometry(folder, airfoil("inviscid"));
    check_same_loads(with_files(system_of(Rigid{.stations = Json::array({edge_stations()[1]})}),
                                plain, settings),
                     with_files(system_of(Rigid{}), plain, settings),
                     "one of one station has its panels where the geometry has them");
}

void check_the_scale_and_offset_of_panels() {
    std::string folder = empty_folder("mesh"), settings = write_settings(folder);
    std::string geometry = write_geometry(folder, airfoil("inviscid"));
    Json row = {{"aero_scale_chord", 0.25}, {"aero_z_offset", 0.3}};
    MatrixXd given = loads(with_files(system_of(Rigid{}), geometry, settings));
    MatrixXd found = loads(with_files(system_of(Rigid{.wing = row}), geometry, settings));
    Vector3d force = 1.25 * given.col(0), moment = 1.25 * given.col(1);
    double higher = 1e-4; // share of the loads that the wind 0.3 m further up changes
    check_alike(found.col(0), force, higher, "the aerodynamic scale acts on the panels");
    check_alike(found.col(1), moment + Vector3d(0, 0, 0.3).cross(force), higher,
                "and so does the offset");
}

const Json HEAVY = {{"com", {0.4, 0.1, -0.2}}, {"unit_inertia", {2.0, 1.0, 2.5, 0.1, 0.3, -0.2}}};

void check_the_mass_in_the_row_of_a_wing() {
    const Matrix3d unit{{2, 0.1, 0.3}, {0.1, 1, -0.2}, {0.3, -0.2, 2.5}};
    Matrix3d axes = TURNED.toRotationMatrix(), expected = MASS * axes * unit * axes.transpose();
    for (const Json &row : {HEAVY, with(HEAVY, {{"unit_inertia", json(unit)}})}) {
        Mass found(system_of(Rigid{.wing = row}));
        check_close(found.centre, HIGH + TURNED * Vector3d(0.4, 0.1, -0.2), 1e-7, 0,
                    "the centre in the wing's row is that of its body");
        check_close(found.inertia, expected, 1e-7, 1e-12, "and so is the inertia");
    }
}

void check_the_inertia_of_the_points() {
    Rigid rigid;
    const double masses[] = {1, 2, 0.5, 3, 1.5, 1};
    Matrix3d expected = Matrix3d::Zero();
    for (int k = 0; k < 6; k++) {
        rigid.nodes[k].mass = masses[k];
        Vector3d arm = TURNED * rigid.nodes[k].at;
        expected += MASS * masses[k] / 9
                    * (arm.squaredNorm() * Matrix3d::Identity() - arm * arm.transpose());
    }
    Mass found(system_of(rigid));
    check_close(found.centre, HIGH, 1e-7, 0, "a wing without a centre has that of its frame");
    check_close(found.inertia, expected, 1e-7, 1e-12,
                "one of no given inertia has that of the masses of its points");
}

void check_reference_points() {
    Rigid plain = {.wing = HEAVY};
    plain.nodes.push_back({"mast", {0.5, 0, 2}});
    Rigid framed = plain;
    framed.wing.update({{"origin_idx", "rib1_te"}, {"z_ref_points", {"rib1_0", "mast"}},
                        {"y_ref_points", {"rib2_0", "rib0_0"}}});
    sc::System before = system_of(plain), after = system_of(framed);
    Fields out = evaluate(after, {"pos", "x.body_pos", "x.body_quat"});
    check_close(evaluate(before, {"pos"})["pos"], out["pos"], 1e-7, 1e-11,
                "reference points leave the points where they are");
    Vector3d up = Vector3d(0.5, 0, 2).normalized();
    Matrix3d axes;
    axes << Vector3d::UnitY().cross(up), Vector3d::UnitY(), up;
    check_close(out["x.body_pos"].col(0), HIGH + TURNED * Vector3d(CHORD, 0, 0), 1e-7, 0,
                "they give a rigid wing its origin");
    check_close(rotation(out["x.body_quat"].col(0)).toRotationMatrix(),
                TURNED.toRotationMatrix() * axes, 1e-7, 1e-12, "and its axes");
    Mass found(after), given(before);
    check_close(found.centre, given.centre, 1e-7, 1e-11, "its centre of mass stays");
    check_close(found.inertia, given.inertia, 1e-7, 1e-11, "and so does its inertia");
}

/// Write a rectangular wing of NACA 0012 sections, 4 m wide and open at its tips; its path.
std::string write_obj(const std::string &path, double chord = CHORD) {
    MatrixXd outline = chord * naca();
    int count = int(outline.rows()) - 1;
    std::ostringstream text;
    text.precision(17);
    for (double y : {-2, 2})
        for (int k = 0; k < count; k++)
            text << "v " << outline(k, 0) << " " << y << " " << outline(k, 1) << "\n";
    for (int k = 1; k <= count; k++) {
        int after = k % count + 1;
        text << "f " << k << " " << after << " " << after + count << "\n"
             << "f " << k << " " << after + count << " " << k + count << "\n";
    }
    sc::write_text(path, text.str());
    return path;
}

void check_the_mass_of_an_obj_file() {
    sc::System system = system_of(Rigid{.wing = {{"aero_mode", "none"}}});
    system.add_mesh(NETWORKS, write_obj(empty_folder("mesh") + "/rod.obj", 1e-6));
    Mass found(system);
    check_close(found.centre, HIGH, 1e-7, 1e-6, "an obj file gives a rigid wing its centre");
    Matrix3d axes = TURNED.toRotationMatrix();
    Vector3d rod = MASS * 4 / 3 * Vector3d(1, 0, 1);
    check_close(found.inertia, axes * rod.asDiagonal() * axes.transpose(), 1e-7, 1e-9,
                "and the inertia of its surface");
}

void check_the_slices_of_an_obj_file() {
    std::string folder = empty_folder("mesh");
    sc::System system = with_files(system_of(Rigid{.wind = STEADY}),
                                   write_obj(folder + "/wing.obj"), write_settings(folder));
    Fields out = evaluate(system, {"aero_force_b", "panel_rho", "le_b", "te_b"});
    const MatrixXd &le = out["le_b"];
    int last = int(le.cols()) - 1;
    check(le.row(0).cwiseAbs().maxCoeff() <= 1e-6 && le.row(2).cwiseAbs().maxCoeff() <= 1e-6,
          "the slices of an obj file have their noses on its leading edge");
    check_close(out["te_b"].row(0), MatrixXd::Constant(1, last + 1, CHORD), 1e-7, 1e-6,
                "and their tails on its trailing edge");
    check_close(le.row(1).tail(last) - le.row(1).head(last),
                MatrixXd::Constant(1, last, -4.0 / 6), 1e-7, 0.08, "evenly along the span");
    check_naca_lift(out, le(1, 0) - le(1, last), "with the polars of their contours");
}

// ---- what is refused, and defaults ----

void check_what_a_rigid_wing_refuses() {
    std::vector<std::string> fields = sc::Model(system_of(Rigid{})).fields();
    check(std::find(fields.begin(), fields.end(), "x.body_pos") != fields.end(),
          "a wing is rigid unless its row says otherwise");
    Json of_points = {{"dynamics_type", "PARTICLE_DYNAMICS"}, {"origin_idx", "rib1_0"},
                      {"z_ref_points", {"rib1_0", "tied"}}, {"y_ref_points", {"rib2_0", "rib0_0"}},
                      {"aero_z_offset", 0.1}};
    Json lost = with(edge_stations()[1], {{"bodies", {"other"}}});
    for (const auto &[rigid, message] :
         {std::pair(Rigid{.wing = {{"body", nullptr}}}, "body"),
          {Rigid{.wing = of_points}, "aero_z_offset"},
          {Rigid{.wing = {{"principal_frame_method", "GUESS"}}}, "principal_frame_method"},
          {Rigid{.wing = {{"unit_inertia", {1.0, 2.0}}}}, "unit_inertia"},
          {Rigid{.body = {{"wing", "other"}}}, "other"},
          {Rigid{.stations = Json::array({lost})}, "other"}}) {
        const Rigid &wrong = rigid;
        check_refused([&] { sc::Model(system_of(wrong)); }, message,
                      std::string("a rigid wing with a wrong ") + message);
    }
}

void check_files_that_cannot_be_flown() {
    std::string folder = empty_folder("mesh");
    for (const auto &[foil, settings, message] :
         {std::tuple(airfoil("masure_regression", {{"t", 0.08}}), Json::object(), "eta"),
          {airfoil("polars", {{"csv_file_path", "missing.csv"}}), Json::object(), "missing.csv"},
          {airfoil("inviscid"), {{"spanwise_panel_distribution", "GUESS"}}, "GUESS"},
          {airfoil("inviscid"), {{"spanwise_direction", {1, 0, 0}}}, "spanwise_direction"},
          {airfoil("inviscid"), {{"remove_nan", false}}, "remove_nan"}}) {
        std::string geometry = write_geometry(folder, foil);
        std::string vsm = write_settings(folder, settings);
        check_refused([&] { with_files(system_of(of_points()), geometry, vsm); }, message,
                      std::string("a file with ") + message);
    }
}

void check_the_law_of_a_mesh_in_the_conditions() {
    Json unnamed = ribbed_mesh();
    unnamed.erase("spanwise_panel_distribution");
    check_refused([&] { system_of(of_points(unnamed)); }, "spanwise_panel_distribution",
                  "a mesh that does not say how its sections are laid");
    Json guessed = with(unnamed, {{"spanwise_panel_distribution", "GUESS"}});
    check_refused([&] { system_of(of_points(guessed)); }, "GUESS", "one that says it wrong");
}

void check_a_geometry_of_other_sections() {
    std::string folder = empty_folder("mesh"), settings = write_settings(folder);
    MatrixXd given = loads(with_files(system_of(of_points()),
                                      write_geometry(folder, airfoil("inviscid")), settings));
    std::string geometry = write_geometry(folder, airfoil("inviscid"), Json::object(),
                                          {1, 0.5, 0, -0.5, -1});
    check_refused([&] { with_files(system_of(of_points()), geometry, settings); },
                  "use_prior_polar", "a geometry of other sections than the ribs");
    settings = write_settings(folder, {{"use_prior_polar", true}});
    check_close(loads(with_files(system_of(of_points()), geometry, settings)), given, 1e-12, 0,
                "the settings can lay its airfoils on them");
}

} // namespace

int main() {
    return run({check_polar_files, check_a_given_mesh_wins, check_the_formulas_of_airfoils,
                check_a_neuralfoil_airfoil,
                check_an_airfoil_with_an_inflated_leading_edge,
                check_the_pressure_on_an_inflated_leading_edge, check_the_pressure_in_files,
                check_the_mesh_of_the_v3_kite, check_the_flight_of_the_v3_kite,
                check_the_loads_of_a_rigid_wing, check_the_scale_and_offset_of_panels,
                check_the_mass_in_the_row_of_a_wing, check_the_inertia_of_the_points,
                check_reference_points, check_the_mass_of_an_obj_file,
                check_the_slices_of_an_obj_file, check_what_a_rigid_wing_refuses,
                check_files_that_cannot_be_flown, check_the_law_of_a_mesh_in_the_conditions,
                check_a_geometry_of_other_sections});
}
