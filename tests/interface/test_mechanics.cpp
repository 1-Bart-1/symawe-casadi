/// Bodies, lines and winches: how they move and pull by the laws of mechanics.
#include "kites.hpp"

namespace {

const double G = SETTINGS["system"]["g_earth"];

// ---- bodies ----

const Matrix3d TENSOR{{2.0, 0.3, -0.2}, {0.3, 3.0, 0.1}, {-0.2, 0.1, 4.0}};

/// A body, by its `row`, and the points riding it at places of the world, of a mass each.
sc::System body_of(const Json &row,
                   const std::vector<std::pair<Vector3d, double>> &riders = {}) {
    Json points = {{{"name", "ground"}, {"pos_ENU", {0, 0, 0}}, {"fixed", true},
                    {"extra_mass", 0.0}}};
    for (const auto &[place, mass] : riders)
        points.push_back({{"name", "rider_" + std::to_string(points.size() - 1)},
                          {"pos_ENU", json(place)}, {"body", "body"}, {"extra_mass", mass}});
    Json body = {{"name", "body"}, {"pos_ENU", {0, 0, 0}}, {"Q_KA2ENU", {1, 0, 0, 0}}};
    return system_of({{"points", points}, {"bodies", {with(body, row)}}});
}

/// The parts of the state of the system's body after each of the steps of its flight from its
/// place with the parts `x` of its motion, a column each.
Fields flown(const sc::System &system, const Parts &x, double duration = 1, int n_steps = 20,
             const Parts &p = {{"g", {0}}}, double tolerance = 1e-10) {
    sc::Model model(system);
    model.run().abs_tol = model.run().rel_tol = tolerance;
    sc::Table states = flight(model, state(model, x), parameters(model, p), n_steps,
                              duration / n_steps);
    Fields fields;
    for (const char *name : {"body_pos", "body_vel", "body_quat", "body_omega"}) {
        std::string field = std::string("x.") + name;
        MatrixXd &found = fields.found[name];
        found.resize(model.shape(field).size, n_steps);
        for (int k = 0; k < n_steps; k++)
            found.col(k) = part_of(model, states.column(k), field);
    }
    return fields;
}

const VectorXd TIMES = VectorXd::LinSpaced(20, 0.05, 1);

void check_a_tumbling_body() {
    Vector3d omega(1, 5, 0.5);
    Fields flight = flown(body_of({{"extra_mass", 2.0}, {"extra_inertia_KA", json(TENSOR)}}),
                          {{"body_omega", numbers(omega)}}, 3);
    const MatrixXd &spin = flight["body_omega"];
    for (int k = 0; k < spin.cols(); k++) {
        Vector3d momentum = TENSOR * spin.col(k);
        check_close(rotation(flight["body_quat"].col(k)) * momentum, TENSOR * omega, 0, 1e-6,
                    "a tumbling body keeps its angular momentum");
        check_close(spin.col(k).dot(momentum), omega.dot(TENSOR * omega), 1e-7, 0,
                    "and its energy");
    }
    check((spin.rowwise().maxCoeff() - spin.rowwise().minCoeff()).maxCoeff() > 1,
          "and turns about another axis all the time");
}

void check_a_body_made_of_points() {
    std::vector<std::pair<Vector3d, double>> riders = {
        {{1.0, 0, 0}, 1.0}, {{0, 0.8, 0.1}, 2.0}, {{-0.5, 0.2, 1.0}, 0.5},
        {{0.3, -1.0, -0.4}, 1.5}};
    double mass = 0;
    Vector3d centre(0, 0, 0);
    for (const auto &[place, own] : riders) mass += own, centre += own * place;
    centre /= mass;
    Matrix3d inertia = Matrix3d::Zero();
    for (const auto &[place, own] : riders) {
        Vector3d arm = place - centre;
        inertia += own * (arm.dot(arm) * Matrix3d::Identity() - arm * arm.transpose());
    }
    Json lumped = {{"pos_ENU", json(centre)}, {"extra_mass", mass},
                   {"extra_inertia_KA", json(inertia)}, {"com_offset_b", json(centre)}};
    Parts motion = {{"body_vel", {0.1, 0.2, 0.3}}, {"body_omega", {1, -2, 0.7}}};
    Fields found = flown(body_of({{"extra_mass", 0.0}}, riders), motion);
    for (const auto &[name, expected] : flown(body_of(lumped), motion).found)
        check_close(found[name], expected, 1e-7, 1e-7,
                    "a body made of points moves as one given their mass, centre and inertia: "
                        + name);
}

void check_the_centre_of_mass_of_a_spinning_body() {
    Vector3d offset(0.5, 0.2, -0.3), omega(0, 3, 1), velocity = omega.cross(offset);
    Fields flight = flown(body_of({{"pos_ENU", json(offset)}, {"extra_mass", 2.0},
                                   {"extra_inertia_KA", json(TENSOR)},
                                   {"com_offset_b", json(offset)}}),
                          {{"body_omega", numbers(omega)}});
    MatrixXd path = velocity * TIMES.transpose(), centres = flight["body_pos"];
    for (int k = 0; k < centres.cols(); k++)
        centres.col(k) += rotation(flight["body_quat"].col(k)) * offset;
    check_close(centres, path.colwise() + offset, 1e-7, 1e-7,
                "the centre of mass of a spinning body flies straight");
    check((flight["body_pos"] - path).cwiseAbs().maxCoeff() > 0.1, "and its origin does not");
}

void check_the_axes_of_a_body() {
    Quaterniond turn = euler(0.4, -0.8, 1.1);
    Matrix3d about = turn.toRotationMatrix();
    Vector3d force(1, 2, 3), moment(0.3, -0.2, 0.5);
    auto described = [&](const Matrix3d &axes) {
        return flown(body_of({{"Q_KA2ENU", json(Quaterniond(axes))}, {"extra_mass", 2.0},
                              {"extra_inertia_KA", json(Matrix3d(axes.transpose() * TENSOR
                                                                 * axes))},
                              {"ext_force_b", json(Vector3d(axes.transpose() * force))},
                              {"ext_moment_b", json(Vector3d(axes.transpose() * moment))}}),
                     {});
    };
    Fields plain = described(Matrix3d::Identity()), turned = described(about);
    check_close(plain["body_pos"], turned["body_pos"], 1e-7, 1e-8,
                "the axes a body is described in do not change its path");
    check_close(plain["body_omega"], about * turned["body_omega"], 1e-7, 1e-8, "nor its spin");
}

void check_a_body_hung_off_its_centre_of_mass() {
    sc::System system = body_of({{"extra_mass", 1.0}, {"extra_inertia_KA", json(TENSOR)}},
                                {{{1, 0, 0}, 3}});
    Fields out = evaluate(system, {"d.body_vel", "d.body_omega"});
    check_close(out["d.body_vel"], Vector3d(0, 0, -G), 1e-6, 1e-12,
                "a body hung off its centre of mass falls");
    check(out["d.body_omega"].cwiseAbs().maxCoeff() < 1e-12, "without turning");
}

void check_angular_damping() {
    sc::System system = body_of({{"extra_mass", 1.0},
                                 {"extra_inertia_KA", json(Matrix3d(Matrix3d::Identity()))},
                                 {"angular_damping", {2.0, 0.0, 0.0}}});
    check_close(flown(system, {{"body_omega", {3, 0, 0}}})["body_omega"].row(0).transpose(),
                3 * (-2 * TIMES).array().exp().matrix(), 1e-7, 0,
                "angular damping stops a body spinning at its rate");
}

void check_a_body_on_its_sphere() {
    Vector3d radial(0.6, 0, 0.8);
    sc::System system = body_of({{"pos_ENU", json(Vector3d(5 * radial))}, {"extra_mass", 1.0},
                                 {"extra_inertia_KA", json(Matrix3d(Matrix3d::Identity()))}});
    Fields flight = flown(system, {{"body_vel", {1, 2, 1}}}, 1, 10,
                          {{"body_fix_sphere", {1}},
                           {"body_external_moment_b", numbers(2 * radial)}}, 1e-9);
    for (int k = 0; k < 10; k++)
        check(Vector3d(flight["body_pos"].col(k)).cross(radial).cwiseAbs().maxCoeff() <= 1e-7,
              "a body on its sphere does not drift sideways");
    check(std::abs(flight["body_pos"].col(9).norm() - 5) > 1, "but moves along its radial");
    check_close(flight["body_quat"].col(9), Eigen::Vector4d(1, 0, 0, 0), 1e-7, 1e-9,
                "about which it does not turn");
}

// ---- lines ----

constexpr double MASS = 3, REST_LENGTH = 2, DAMPING = 500;
const sc::Numbers STRAIN = {-0.05, 0, 0.01, 0.03}, FORCE = {-20, 0, 20, 100};

/// A mass on a line whose force follows a law of its strain.
sc::System hung(double stretch = 1, const sc::Numbers &strain = STRAIN,
                const sc::Numbers &force = FORCE) {
    Json parameters = {{"density", 0.0}, {"strain", strain}, {"force", force}};
    return system_of(
        {{"materials", {{{"name", "soft"}, {"law", "force_over_strain"},
                         {"parameters", parameters}}}},
         {"points", {{{"name", "0"}, {"fixed", true}, {"extra_mass", 0.01},
                      {"pos_ENU", {0, 0, 0}}},
                     {{"name", "1"}, {"extra_mass", MASS},
                      {"pos_ENU", {0, 0, -stretch * REST_LENGTH}}}}},
         {"segments", {{{"name", "0"}, {"points", {"0", "1"}}, {"rest_length", REST_LENGTH},
                        {"diameter", 0.001}, {"material", "soft"},
                        {"unit_damping", DAMPING}}}}});
}

void check_the_law_of_a_line() {
    for (double strain : {-0.08, -0.02, 0.005, 0.02, 0.05}) {
        int cell = strain < STRAIN[1] ? 0 : strain < STRAIN[2] ? 1 : 2;
        double slope = (FORCE[cell + 1] - FORCE[cell]) / (STRAIN[cell + 1] - STRAIN[cell]);
        double elastic = FORCE[cell] + slope * (strain - STRAIN[cell]);
        for (double rate : {0.0, 0.7})
            check_close(evaluate(hung(1 + strain), {"tension"},
                                 {{"vel", {0, 0, -rate}}})["tension"](0),
                        elastic + DAMPING / REST_LENGTH * rate, 1e-6, 1e-12,
                        "a line pulls by its law of strain and damps per rest length");
    }
}

void check_a_mass_at_rest_on_a_line() {
    sc::Model model(hung(1.02));
    double height = part_of(model, at_rest(model, model.parameters()), "x.pos")(2);
    check_close(height, -REST_LENGTH * (1 + interpolate(MASS * G, FORCE, STRAIN)), 1e-6, 1e-12,
                "a mass hangs where the law gives its weight");
}

void check_a_line_split_and_written() {
    sc::System system = hung(1.02), split = hung(1.02);
    split.split_lines(3);
    for (const sc::System &one : {sc::System(system.document("line"), SETTINGS.dump()), split}) {
        MatrixXd tension = evaluate(one, {"tension"})["tension"];
        check_close(tension,
                    MatrixXd::Constant(1, tension.cols(), interpolate(0.02, STRAIN, FORCE)), 1e-7,
                    0, "a line of a law is split and written with it");
    }
    check(split.count("segments") == 3, "a line is split into the parts asked for");
}

void check_a_law_that_does_not_rise() {
    check_refused([] { hung(1, {0, 0, 0.1}, {0, 1, 2}); }, "rising strains",
                  "a law whose strains do not rise");
}

// ---- winches ----

constexpr double RADIUS = 0.1, INERTIA = 0.05;
const Json UPPER = {{"tethers", {"upper"}}, {"winch_point", "0"}};

/// A line of four segments, the lower two a tether and the upper two another, that the `winches`
/// reel.
sc::System reeled_line(const std::vector<Json> &winches) {
    Json blocks = hanging_line(4);
    for (auto [name, start, end, first, second] :
         {std::array{"lower", "2", "4", "2", "3"}, {"upper", "0", "2", "0", "1"}})
        blocks["tethers"].push_back({{"name", name}, {"start_point", start}, {"end_point", end},
                                     {"segments", {first, second}}});
    for (const Json &winch : winches)
        blocks["winches"].push_back(with({{"name", std::to_string(blocks["winches"].size())},
                                          {"drum_radius", RADIUS}, {"gear_ratio", 1.0},
                                          {"inertia_total", INERTIA}},
                                         winch));
    return system_of(blocks);
}

void check_the_tether_of_a_winch() {
    sc::System system = reeled_line({UPPER, {{"tethers", {"lower"}}, {"winch_point", "4"}}});
    MatrixXd rates = evaluate(system, {"d.tether_len"}, {{"winch_vel", {1, 2}}})["d.tether_len"];
    check(rates == MatrixXd{{2.0, 1.0}}, "a winch reels the tether its document names");
}

void check_the_friction_of_a_winch() {
    double friction = 100, epsilon = 3, speed = 4; // speeds in rad/s of the motor
    auto acceleration = [&](double coulomb_friction) {
        Json winch = {{"coulomb_friction", coulomb_friction},
                      {"dynamics", {{"model", "TorqueWinch"}, {"friction_epsilon", epsilon}}}};
        return evaluate(reeled_line({with(UPPER, winch)}), {"d.winch_vel"},
                        {{"winch_vel", {speed * RADIUS}}})["d.winch_vel"](0);
    };
    check_close(acceleration(0) - acceleration(friction),
                RADIUS * RADIUS * friction / INERTIA * speed / std::hypot(speed, epsilon), 1e-6,
                1e-12, "a winch brakes with the friction its dynamics give");
}

void check_a_winch_of_several_tethers() {
    sc::System system = reeled_line({{{"tethers", {"upper", "lower"}}, {"winch_point", "2"}}});
    sc::Numbers pos = {0, 0, -1.01, 0, 0, -2.02, 0.3, 0, -3.04, 0.3, 0, -4.05};
    Fields out = evaluate(system, {"d.tether_len", "winch_force", "spring", "d.winch_vel"},
                          {{"winch_vel", {1.5}}, {"pos", pos}});
    check(out["d.tether_len"] == MatrixXd{{1.5, 1.5}}, "a winch reels all its tethers");
    double pull = (out["spring"].col(2) - out["spring"].col(1)).norm();
    check(pull > 100, "tethers that pull unlike each other do not balance");
    check_close(out["winch_force"](0), pull, 1e-6, 1e-12, "and feels the sum of their pulls");
    check_close(out["d.winch_vel"](0), RADIUS * RADIUS * pull / INERTIA, 1e-6, 1e-12,
                "which speeds it up");
}

void check_a_held_winch() {
    for (auto [held, speed] : {std::pair("winch_brake", 0.0), {"winch_speed_controlled", 1.5}}) {
        Fields out = evaluate(reeled_line({UPPER}), {"d.winch_vel", "d.tether_len"},
                              {{"winch_vel", {1.5}}}, {{held, {1}}});
        check(out["d.winch_vel"](0) == 0 && out["d.tether_len"](1) == speed,
              std::string("a winch that is held keeps its speed whatever pulls: ") + held);
    }
}

void check_the_holding_torque() {
    sc::Model model(reeled_line({UPPER}));
    sc::Numbers x = model.initial_state();
    double torque = evaluate(model, x, {}, {"holding_torque"})["holding_torque"](0);
    Fields out = evaluate(model, x, parameters(model, {{"torque", {torque}}}),
                          {"d.winch_vel", "winch_force"});
    double force = out["winch_force"](0);
    check(force > 1, "the line pulls at its winch");
    check_close(torque, -RADIUS * force, 1e-6, 1e-12, "the holding torque bears that pull");
    check_close(out["d.winch_vel"](0), 0, 0, 1e-9, "and keeps the winch at rest");
}

void check_a_length_controlled_winch() {
    double v_max = 0.5;
    sc::Model model(reeled_line(
        {with(UPPER, {{"dynamics", {{"model", "CascadedLengthWinch"}, {"v_max", v_max},
                                    {"position_gain", 2.0}, {"velocity_gain", 10.0}}}})}));
    sc::Table states = flight(model, model.initial_state(),
                              parameters(model, {{"winch_set_length", {4}}}), 100, 0.1);
    double fastest = 0;
    for (int k = 0; k < states.count; k++)
        fastest = std::max(fastest, part_of(model, states.column(k), "x.winch_vel")(0));
    double length = part_of(model, states.column(99),
                            "x.tether_len")(column_of(model, "x.tether_len", "upper"));
    check_close(fastest, v_max, 1e-6, 0, "a length-controlled winch reels at its speed limit");
    check_close(length, 4, 0, 1e-5, "to its set length");
}

void check_the_first_speed_of_a_winch() {
    sc::Model model(reeled_line({with(UPPER, {{"init_vel", 0.7}})}));
    check(part_of(model, model.initial_state(), "x.winch_vel")(0) == 0.7,
          "a winch starts at the speed its document gives");
}

void check_a_winch_that_cannot_be() {
    Json magic = {{"dynamics", {{"model", "MagicWinch"}}}};
    Json bare = {{"dynamics", {{"model", "CascadedLengthWinch"}}}};
    std::vector<std::pair<std::vector<Json>, const char *>> cases = {
        {{with(UPPER, magic)}, "MagicWinch, none of"},
        {{with(UPPER, bare)}, "v_max is missing"},
        {{with(UPPER, {{"tethers", Json::array()}})}, "must name a tether"},
        {{UPPER, UPPER}, "another winch reels"}};
    for (const auto &[winches, message] : cases)
        check_refused([&] { reeled_line(winches); }, message,
                      std::string("a winch that cannot be: ") + message);
}

} // namespace

int main() {
    return run({check_a_tumbling_body, check_a_body_made_of_points,
                check_the_centre_of_mass_of_a_spinning_body, check_the_axes_of_a_body,
                check_a_body_hung_off_its_centre_of_mass, check_angular_damping,
                check_a_body_on_its_sphere, check_the_law_of_a_line,
                check_a_mass_at_rest_on_a_line, check_a_line_split_and_written,
                check_a_law_that_does_not_rise, check_the_tether_of_a_winch,
                check_the_friction_of_a_winch, check_a_winch_of_several_tethers,
                check_a_held_winch, check_the_holding_torque, check_a_length_controlled_winch,
                check_the_first_speed_of_a_winch, check_a_winch_that_cannot_be});
}
