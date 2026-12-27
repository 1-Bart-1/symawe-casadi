/// Numbers of a system set in flight, against documents that give the same.
#include "kites.hpp"

namespace {

/// A mass on two lines over a pulley and a third on a winch, beside a loose body; `given` changes
/// columns of the rows of a kind: "point", the mass, "segment", "pulley", "winch", "body" or the
/// numbers of the "material".
sc::System rigged(const Json &given = Json::object(), const Vector3d &wind = {0, 0, 0}) {
    auto changed = [&](const Json &row, const char *kind) {
        return with(row, given.value(kind, Json::object()));
    };
    Json points, segments;
    for (auto [name, x] : {std::pair("left", -1), {"right", 1}})
        points.push_back({{"name", name}, {"fixed", true}, {"pos_ENU", {x, 0, 0}},
                          {"extra_mass", 2.0}});
    points.push_back(changed({{"name", "mass"}, {"pos_ENU", {0, 0, -1}}, {"extra_mass", 2.0},
                              {"apparent_mass", 0.0}, {"area", 0.0}, {"drag_coeff", 0.0},
                              {"world_frame_damping", 0.0}, {"fix_static", false},
                              {"fix_sphere", false}},
                             "point"));
    for (auto [name, end, length] :
         {std::tuple("left", "left", 1.4), {"right", "right", 1.4}, {"tether", "left", 1.43}})
        segments.push_back(changed({{"name", name}, {"points", {end, "mass"}},
                                    {"rest_length", length}, {"diameter", 0.01},
                                    {"material", "line"}, {"unit_damping", 50.0},
                                    {"compression_frac", 0.1},
                                    {"compression_damping_frac", 1.0}},
                                   "segment"));
    Json law = changed({{"density", 724.0}, {"youngs_modulus", 1e9}}, "material");
    Json pulley = {{"name", "block"}, {"segments", {"left", "right"}}, {"efficiency", 0.9},
                   {"damping", 1.0}, {"brake", false}, {"friction_epsilon", 0.1}};
    Json winch = {{"name", "drum"}, {"tethers", {"tether"}}, {"winch_point", "left"},
                  {"drum_radius", 0.1}, {"gear_ratio", 1.0}, {"inertia_total", 0.05},
                  {"coulomb_friction", 5.0}, {"viscous_coefficient", 2.0},
                  {"friction_epsilon", 6.0}, {"speed_controlled", false}, {"brake", false}};
    Json body = {{"name", "body"}, {"pos_ENU", {3, 0, 0}}, {"Q_KA2ENU", {1, 0, 0, 0}},
                 {"extra_mass", 2.0},
                 {"extra_inertia_KA", {{1.0, 0, 0}, {0, 2.0, 0}, {0, 0, 3.0}}},
                 {"angular_damping", 0.0}, {"world_frame_damping", 0.0},
                 {"body_frame_damping", 0.0}, {"apparent_mass", 0.0},
                 {"ext_force_w", {0, 0, 0}}, {"ext_force_b", {0, 0, 0}},
                 {"ext_moment_b", {0, 0, 0}}, {"fix_static", false}, {"fix_sphere", false}};
    return system_of(
        {{"materials", {{{"name", "line"}, {"law", "linear"}, {"parameters", law}}}},
         {"points", points}, {"segments", segments}, {"pulleys", {changed(pulley, "pulley")}},
         {"tethers", {{{"name", "tether"}, {"segments", {"tether"}}}}},
         {"winches", {changed(winch, "winch")}}, {"bodies", {changed(body, "body")}}},
        wind);
}

/// A parameter, a value of it, and the kind and column of the rows that give it in a document.
struct Given {
    const char *parameter;
    Json value;
    const char *kind, *column;
};

void check_parameters_set_in_flight() {
    const Json along = {1.0, 2.0, 3.0};
    const std::vector<Given> cases = {
        {"extra_mass", 3.0, "point", "extra_mass"},
        {"apparent_mass", 1.0, "point", "apparent_mass"},
        {"damping_w", 4.0, "point", "world_frame_damping"},
        {"fix_static", true, "point", "fix_static"},
        {"fix_sphere", true, "point", "fix_sphere"},
        {"unit_damping", 80.0, "segment", "unit_damping"},
        {"compression_frac", 0.5, "segment", "compression_frac"},
        {"compression_damping_frac", 0.5, "segment", "compression_damping_frac"},
        {"density", 900.0, "material", "density"},
        {"pulley_efficiency", 0.5, "pulley", "efficiency"},
        {"pulley_damping", 3.0, "pulley", "damping"},
        {"pulley_brake", true, "pulley", "brake"},
        {"pulley_friction_epsilon", 0.4, "pulley", "friction_epsilon"},
        {"winch_drum_radius", 0.2, "winch", "drum_radius"},
        {"winch_gear_ratio", 2.0, "winch", "gear_ratio"},
        {"winch_inertia", 0.1, "winch", "inertia_total"},
        {"winch_coulomb_friction", 9.0, "winch", "coulomb_friction"},
        {"winch_viscous_friction", 7.0, "winch", "viscous_coefficient"},
        {"winch_friction_epsilon", 1.0, "winch", "friction_epsilon"},
        {"winch_speed_controlled", true, "winch", "speed_controlled"},
        {"winch_brake", true, "winch", "brake"},
        {"body_apparent_mass", 1.0, "body", "apparent_mass"},
        {"body_angular_damping", along, "body", "angular_damping"},
        {"body_damping_w", along, "body", "world_frame_damping"},
        {"body_damping_b", along, "body", "body_frame_damping"},
        {"body_external_force", along, "body", "ext_force_w"},
        {"body_external_force_b", along, "body", "ext_force_b"},
        {"body_external_moment_b", along, "body", "ext_moment_b"},
        {"body_fix_static", true, "body", "fix_static"},
        {"body_fix_sphere", true, "body", "fix_sphere"}};
    const std::map<std::string, std::string> rows = {
        {"point", "mass"}, {"winch", "drum"}, {"pulley", "block"}, {"body", "body"}};
    sc::Model whole(rigged());
    sc::Numbers x = state(whole, {{"vel", {0.3, 0.2, 0.1}}, {"pulley_vel", {0.2}},
                                  {"winch_vel", {0.4}}, {"body_vel", {1, 2, 3}},
                                  {"body_omega", {0.5, -0.4, 0.3}}});
    VectorXd before = rate(whole, x, whole.parameters());
    for (const Given &one : cases) {
        std::string field = std::string("p.") + one.parameter;
        sc::Numbers p = whole.parameters();
        sc::Numbers value = one.value.is_array()     ? one.value.get<sc::Numbers>()
                            : one.value.is_boolean() ? sc::Numbers{1}
                                                     : sc::Numbers{one.value.get<double>()};
        if (rows.contains(one.kind)) set_column(whole, p, field, rows.at(one.kind), value);
        else set_part(whole, p, field, value);
        VectorXd changed = rate(whole, x, p);
        sc::Model built(rigged({{one.kind, {{one.column, one.value}}}}));
        check((changed - before).cwiseAbs().maxCoeff() > 1e-3, field + " set in flight acts");
        check_close(changed, rate(built, x, built.parameters()), 1e-12, 0,
                    field + " set in flight acts as the document that gives it");
    }
}

void check_wind_gravity_and_line_drag() {
    Vector3d wind(8, 1, 0);
    Json area = {{"point", {{"area", 1.0}, {"drag_coeff", 1.0}}}};
    sc::System calm = rigged(area), windy = rigged(area, wind);
    check_close(evaluate(calm, {"d.vel"}, {}, {{"wind_ground", numbers(wind)}})["d.vel"],
                evaluate(windy, {"d.vel"})["d.vel"], 1e-12, 0, "wind is set in flight");
    check(evaluate(calm, {"d.body_vel"}, {}, {{"g", {1}}})["d.body_vel"] == Vector3d(0, 0, -1),
          "gravity is set in flight");
    Vector3d drag;
    for (int cd = 0; cd < 3; cd++)
        drag[cd] = evaluate(windy, {"force"}, {}, {{"cd_tether", {double(cd)}}})["force"](0, 2);
    check_close(drag[2] - drag[1], drag[1] - drag[0], 1e-6, 1e-12,
                "the drag of lines goes with the coefficient set in flight");
    check(drag[1] > drag[0], "and pulls along the wind");
}

void check_the_stiffness_of_each_line() {
    sc::Model model(system_of(hanging_line(2)));
    sc::Numbers p = model.parameters();
    double stiffness = part_of(model, p, "p.unit_stiffness")(1);
    set_column(model, p, "p.unit_stiffness", "1", {2 * stiffness});
    Fields out = evaluate(model, at_rest(model, p), p, {"tension", "pos"});
    Eigen::RowVectorXd height = out["pos"].row(2);
    double first = height[0] - height[1] - 1, second = height[1] - height[2] - 1;
    check_close(first / second, 2 * out["tension"](0) / out["tension"](1), 1e-6, 1e-12,
                "stiffness is set line by line");
}

void check_the_names_of_columns() {
    using Names = std::vector<std::string>;
    sc::Model model(rigged());
    check(names_of(model, "x.pos") == Names{"mass"}
              && names_of(model, "p.unit_stiffness") == Names{"left", "right", "tether"}
              && names_of(model, "winch_force") == Names{"drum"},
          "columns are known by the components they belong to");
    check_refused([&] { model.column_name("axes", 0); }, "no named component",
                  "a name of a column of the wing");
}

void check_the_stretch_of_segments() {
    sc::Model model(rigged());
    auto check_stretch = [&](double height, double largest, double mean, int which,
                             const std::string &what) {
        double stretch[2];
        int segment;
        sc::check(symawe_segment_stretch_stats(model.get(),
                                               state(model, {{"pos", {0, 0, height}}}).data(),
                                               model.parameters().data(), stretch, &segment));
        check_close(Eigen::Vector2d(stretch[0], stretch[1]), Eigen::Vector2d(largest, mean), 1e-6,
                    1e-12, what);
        check(segment == which, what + ": which is stretched the most");
    };
    double over_pulley = 2 * std::sqrt(2) / 2.8 - 1, lower = 2 * std::sqrt(2.21) / 2.8 - 1;
    check_stretch(-1, over_pulley, over_pulley, 0,
                  "the stretch of segments counts a pulley as one line, the tether slack");
    check_stretch(-1.1, lower, (lower + std::sqrt(2.21) / 1.43 - 1) / 2, 0,
                  "the mean stretch is over the lines in tension");
    check_stretch(-0.5, 0, 0, -1, "slack segments are not stretched");
}

} // namespace

int main() {
    return run({check_parameters_set_in_flight, check_wind_gravity_and_line_drag,
                check_the_stiffness_of_each_line, check_the_names_of_columns,
                check_the_stretch_of_segments});
}
