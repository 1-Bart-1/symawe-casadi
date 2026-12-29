/// The rate and the Jacobian that a solver of others integrates, of kites of every kind.
#include "sections.hpp"

namespace {

/// A mass between a pulley's rope and a slack line that a winch reels, all with drag.
sc::System lines(const char *wind_field = "profile", int profile_law = 3,
                 const Json &winch = Json::object()) {
    Json points, segments;
    std::vector<std::pair<const char *, Vector3d>> places = {
        {"left", {-1, 0, 20}}, {"right", {1, 0, 20}}, {"mass", {0.1, 0.2, 19}}};
    for (const auto &[name, place] : places)
        points.push_back({{"name", name}, {"fixed", name != std::string("mass")},
                          {"pos_ENU", json(place)}, {"extra_mass", 2.0}, {"area", 0.3},
                          {"drag_coeff", 1.1}, {"body_frame_damping", 0.2},
                          {"world_frame_damping", 0.1}});
    for (auto [name, end, length] : {std::tuple("left", "left", 1.4), {"right", "right", 1.4},
                                     {"slack", "left", 1.6}, {"spare", "right", 1.3}})
        segments.push_back({{"name", name}, {"points", {end, "mass"}}, {"rest_length", length},
                            {"diameter", 0.01}, {"material", "line"}, {"unit_damping", 50.0},
                            {"compression_frac", 0.1}, {"compression_damping_frac", 0.7}});
    Json drum = {{"name", "drum"}, {"tethers", {"tether"}}, {"winch_point", "left"},
                 {"drum_radius", 0.1}, {"gear_ratio", 1.5}, {"inertia_total", 0.05},
                 {"coulomb_friction", 5.0}, {"viscous_coefficient", 2.0}};
    return system_of({{"materials", {{{"name", "line"}, {"law", "linear"},
                                      {"parameters", {{"density", 724.0},
                                                      {"youngs_modulus", 1e7}}}}}},
                      {"points", points}, {"segments", segments},
                      {"pulleys", {{{"name", "block"}, {"segments", {"left", "right"}},
                                    {"efficiency", 0.9}, {"damping", 1.0}}}},
                      {"tethers", {{{"name", "tether"}, {"segments", {"slack"}}}}},
                      {"winches", {with(drum, winch)}}},
                     {8, 2, 0.5}, {{"wind_field", wind_field}, {"profile_law", profile_law}});
}

/// Such lines whose winch reels to a length it is not at.
sc::System controlled(double set_length) {
    sc::System system =
        lines("profile", 3, {{"dynamics", {{"model", "CascadedLengthWinch"}, {"v_max", 0.5},
                                           {"position_gain", 2.0}, {"velocity_gain", 10.0}}}});
    system.component("winches", 0).set("set_length", set_length);
    return system;
}

/// A tube along x between bodies, points riding it and the first of them.
sc::System tube(const Json &stiffnesses) {
    Json rider = {{"extra_mass", 1.0}, {"area", 0.2}, {"drag_coeff", 1.0},
                  {"apparent_mass", 0.1}};
    Json bodies;
    for (auto [name, x] : {std::pair("a", 0.0), {"b", 2.0}})
        bodies.push_back({{"name", name}, {"pos_ENU", {x, 0, 5.0}}, {"Q_KA2ENU", {1, 0, 0, 0}},
                          {"extra_mass", 2.0},
                          {"extra_inertia_KA", {{0.1, 0, 0}, {0, 0.2, 0}, {0, 0, 0.3}}}});
    Json row = {{"name", "tube"}, {"bodies", {"a", "b"}}, {"damping", 0.01},
                {"anchor_a", {0.1, 0, 0}}, {"anchor_b", {-0.2, 0, 0}}};
    return system_of({{"points", {with(rider, {{"name", "on_body"}, {"body", "a"},
                                               {"pos_ENU", {0.1, 0.2, 5.1}}}),
                                  with(rider, {{"name", "on_tube"}, {"tube", "tube"},
                                               {"pos_ENU", {0.8, 0.1, 5.2}}})}},
                      {"bodies", bodies}, {"tubes", {with(row, stiffnesses)}}},
                     {5, 1, 0});
}
const Json BEAM = {{"model", "timoshenko"}, {"EA", 1e5}, {"GA", 2e4}, {"GJ", 300.0},
                   {"EIy", 800.0}, {"EIz", 500.0}, {"shear_coeff", 0.9}};
const Json SPRINGS = {{"model", "elastic"}, {"stiffness_axial", 3e4}, {"stiffness_shear", 2e4},
                      {"stiffness_torsion", 300.0}, {"stiffness_bending", 800.0}};

sc::System wing(const Json &conditions = Json::object()) {
    return system_of(Wing{.mesh = ribbed_mesh(), .conditions = conditions});
}

/// A body of a wing that is `TURNED`, at a `place` in its frame.
Json body_at(const char *name, const Vector3d &place) {
    return {{"name", name}, {"pos_ENU", json(Vector3d(HIGH + TURNED * place))},
            {"Q_KA2ENU", json(TURNED)}, {"extra_mass", 5.0},
            {"extra_inertia_KA", {{4.0, 0, 0}, {0, 2.0, 0}, {0, 0, 5.0}}}};
}

/// A wing of points whose flap is the angle between two bodies.
sc::System flapped_bodies() {
    Json flap = {{"name", "flap"}, {"wing", "wing"}, {"type", "KINEMATIC"},
                 {"points", {"rib0_0"}}, {"flap_bodies", {"fore", "aft"}}, {"flap_axis", {0, 1, 0}},
                 {"flap_chord_refs", {{1, 0, 0}, {1, 0, 0}}}};
    return system_of(Wing{.mesh = ribbed_mesh(6, mesh_angles(), DELTAS),
                          .stations = Json::array({flap}),
                          .bodies = Json::array({body_at("fore", {0, 0, 0}),
                                                 body_at("aft", {0.8, 0, 0})})});
}

/// A wing that is a body, its middle rib a station of a given twist and the others turning.
sc::System rigid(const char *mode) {
    Json stations = on_ribs([](const std::string &rib) -> Json {
        return {{"type", rib == "rib1" ? "STATIC" : "DYNAMIC"}, {"moment_frac", 0.3},
                {"stiffness", 40.0}, {"points", points_of(rib, {"0", "1", "te"})},
                {"twist", 0.02}};
    });
    return system_of(Wing{.mesh = ribbed_mesh(), .stations = stations,
                          .conditions = {{"aero_mode", mode}},
                          .row = {{"body", "kite"}, {"dynamics_type", "RIGID_DYNAMICS"}},
                          .bodies = Json::array({body_at("kite", {0.3, 0, -0.2})})});
}

/// A wing whose first rib is twisted against the others.
sc::System twisted() {
    sc::System system = wing();
    sc::Component point = system.component("points", "rib0_te");
    Vector3d place = vector(point.numbers("pos")) + TURNED * Vector3d(0.1, 0, 0.2);
    point.set("pos", numbers(place));
    return system;
}

/// A rigid wing of one flat plate.
sc::System plates() {
    Json kite = ribbed_kite(TURNED);
    Json points = {kite["points"][0], kite["points"][1]};
    for (auto [name, x] : {std::pair("le", -0.4), {"te", 1.1}})
        points.push_back({{"name", name}, {"extra_mass", 1.0},
                          {"pos_ENU", json(Vector3d(HIGH + TURNED * Vector3d(x, 0.3, 0.1)))}});
    sc::Numbers alpha = {-180, -90, -20, 0, 10, 20, 90, 180};
    Json polar = {{"alpha_cl", alpha}, {"cl", {0.0, 0.0, -0.8, 0.2, 1.0, 1.1, 0.0, 0.0}},
                  {"alpha_cd", alpha}, {"cd", {0.5, 1.8, 0.2, 0.05, 0.08, 0.2, 1.8, 0.5}}};
    return system_of(
        with(kite, {{"points", points}, {"bodies", {body_at("kite", {0, 0, 0})}},
                    {"wings", {{{"name", "wing"}, {"body", "kite"},
                                {"dynamics_type", "RIGID_DYNAMICS"}, {"aero_mode", "AeroPlate"},
                                {"drag_corr", 0.9}, {"plate_polar", polar}}}},
                    {"spanwise_stations", {{{"name", "rib"}, {"wing", "wing"}, {"points", {"le"}},
                                            {"type", "STATIC"}, {"moment_frac", 0.25},
                                            {"twist", 0.1}, {"chord", {2.0, 0, 0}},
                                            {"y_airf", {0, 1.0, 0}}, {"area", 3.0}}}}}),
        {11, 2, 1});
}

/// The state of the system as given, everything in some motion.
sc::Numbers in_motion(const sc::Model &model) {
    sc::Numbers x = model.initial_state();
    std::vector<std::string> fields = model.fields();
    unsigned seed = 3;
    for (std::string field : {"x.vel", "x.pulley_vel", "x.winch_vel", "x.station_twist_vel",
                              "x.body_vel", "x.body_omega"}) {
        if (std::find(fields.begin(), fields.end(), field) == fields.end()) continue;
        sc::Shape shape = model.shape(field);
        MatrixXd motion = 0.2 * noise(shape.size, shape.count, seed++);
        set_part(model, x, field, numbers(motion.reshaped()));
    }
    return x;
}

/// Start the model's flight in motion, off the kink of a line at its rest length and off the node
/// of the polars at no deflection.
void start_in_motion(sc::Model &model) {
    sc::Numbers x = in_motion(model);
    for (std::string field : {"x.pos", "x.body_quat"}) {
        if (model.shape(field).count == 0) continue;
        std::vector<std::string> names = names_of(model, field);
        auto has = [&](const char *name) {
            return std::find(names.begin(), names.end(), name) != names.end();
        };
        if (field == "x.pos" && has("tied"))
            model.part(x, field)[3 * column_of(model, field, "tied") + 2] += 1e-3;
        if (field == "x.body_quat" && has("aft")) {
            VectorXd quat = part_of(model, x, field).col(column_of(model, field, "aft"));
            Quaterniond turned = rotation(quat) * turn_by({0, 0.03, 0});
            set_column(model, x, field, "aft", {turned.w(), turned.x(), turned.y(), turned.z()});
        }
    }
    model.start(x);
}

void check_a_right_hand_side(sc::Model &model, bool solved, const std::string &what) {
    sc::Numbers x = model.state();
    model.refresh(x);
    VectorXd found = vector(model.rate(x, solved));
    check_close(found, rate(model, x, {}), 1e-6, 1e-6, "the rate is that of the model: " + what);
    VectorXd direction = 1e-6 * noise(int(x.size()), 1, 1);
    VectorXd change = vector(model.rate(numbers(vector(x) + direction), solved))
                      - vector(model.rate(numbers(vector(x) - direction), solved));
    sc::SparseMatrix jacobian = model.jacobian(x, solved);
    check_close(2 * matrix(jacobian) * direction, change, 1e-3,
                1e-4 * change.cwiseAbs().maxCoeff(), "the Jacobian is that of the rate: " + what);
    sc::SparseMatrix elsewhere =
        model.jacobian(numbers(vector(x).array() + 0.01), solved);
    check(jacobian.row == elsewhere.row && jacobian.column_start == elsewhere.column_start,
          "the Jacobian has its entries at the same places everywhere: " + what);
    if (!solved) return;
    MatrixXd expected = matrix(model.linearize(x).first);
    check_close(matrix(jacobian), expected, 1e-6, 1e-8 * expected.cwiseAbs().maxCoeff(),
                "the Jacobian is that of the model linearized: " + what);
}

void check_right_hand_sides() {
    const Json unsteady = {{"unsteady", {{"wagner", true}, {"flow_curvature", true}}}};
    const std::vector<std::pair<std::string, std::function<sc::System()>>> systems = {
        {"lines", [] { return lines(); }},
        {"lines in a wind per point", [] { return lines("per_point"); }},
        {"lines of a length controller", [] { return controlled(1.7); }},
        {"lines of a length controller at its speed", [] { return controlled(2.2); }},
        {"tube", [] { return tube(BEAM); }},
        {"springs", [] { return tube(SPRINGS); }},
        {"wing", [] { return wing({{"aero_mode", "continuous"}}); }},
        {"twisted wing", twisted},
        {"wing of held forces", [] { return wing({{"aero_mode", "direct"}}); }},
        {"wing in a wind per point", [] { return wing({{"wind_field", "per_point"}}); }},
        {"wing in unsteady flow", [&] { return wing(unsteady); }},
        {"wing with a flap of bodies", flapped_bodies},
        {"rigid wing", [] { return rigid("continuous"); }},
        {"linearized wing", [] { return rigid("linearized"); }},
        {"plates", plates}};
    for (const auto &[name, make] : systems)
        for (bool solved : {false, true}) {
            bool winged = name.find("wing") != std::string::npos;
            sc::Model model(make(), winged ? std::vector{CIRCULATION}
                                           : std::vector<symawe_vortex_settings>{});
            start_in_motion(model);
            check_a_right_hand_side(model, solved, name + (solved ? ", solved" : ", held"));
        }
}

void check_a_wind_profile_changed_in_place() {
    for (auto [built, changed] : {std::pair(0, 3), {3, 0}, {0, 1}, {2, 0}}) {
        sc::Model model(lines("profile", built)), reference(lines("profile", changed));
        for (sc::Model *one : {&model, &reference}) one->start(in_motion(*one));
        model.system().environment().set("profile_law", changed);
        sc::Numbers x = model.state();
        std::string what = "a wind profile changed in place flies as the system built with it: ";
        check_close(vector(model.rate(x)), vector(reference.rate(x)), 1e-12, 1e-12, what + "rate");
        check_close(matrix(model.jacobian(x)), matrix(reference.jacobian(x)), 1e-12, 1e-12,
                    what + "Jacobian");
        check_close(vector(model.step(0.05)), vector(reference.step(0.05)), 1e-9, 1e-12,
                    what + "step");
    }
}

} // namespace

int main() {
    return run({check_right_hand_sides, check_a_wind_profile_changed_in_place});
}
