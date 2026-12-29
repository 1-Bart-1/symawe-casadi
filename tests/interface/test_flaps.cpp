/// Wings with flaps, by the polars of their sections over deflection.
#include "sections.hpp"

namespace {

/// The vortex settings of a wing with a given circulation, and of one that solves it.
const std::vector<std::vector<symawe_vortex_settings>> BOTH = {{}, {CIRCULATION}};

Wing hinged(const Json &mesh = ribbed_mesh(6, mesh_angles(), DELTAS)) {
    return {.mesh = mesh, .stations = flaps()};
}
MatrixXd as_row(const std::vector<double> &values) { return vector(values).transpose(); }

void check_a_flap_of_points() {
    Wing wing = hinged();
    wing.shape.heights = {0, 0.05};
    sc::Model model(system_of(wing));
    std::vector<double> angles = {0.2, -0.35, 0.1};
    Fields out = evaluate(model, with_flaps_at(model, angles), {}, {"flap_deflection"});
    check_close(out["flap_deflection"], as_row(angles), 1e-7, 1e-12,
                "a flap of points deflects by the angle its trailing edge turns down");
}

void check_a_flap_of_bodies() {
    double at_rest = 0.15, turned = 0.25;
    Quaterniond main = euler(0.4, 0.1, -1.0);
    Vector3d axis(0.6, 0.8, 0);
    Json bodies;
    for (const auto &[name, turn] : {std::pair("main", main),
                                     {"flap", main * turn_by(at_rest * axis)}})
        bodies.push_back({{"name", name}, {"pos_ENU", json(Vector3d(HIGH + Vector3d(0, 0, 5)))},
                          {"extra_mass", 1.0}, {"Q_KA2ENU", json(turn)},
                          {"extra_inertia_KA", json(Matrix3d(Matrix3d::Identity()))}});
    Json station = {{"name", "flap"}, {"wing", "wing"}, {"type", "KINEMATIC"},
                    {"points", {"rib0_0"}}, {"flap_bodies", {"main", "flap"}},
                    {"flap_axis", json(axis)},
                    {"flap_chord_refs", {{0.8, -0.6, 0.1}, {0.8, -0.6, 0.1}}}};
    sc::Model model(system_of(Wing{.mesh = ribbed_mesh(6, mesh_angles(), DELTAS),
                                   .stations = Json::array({station}), .bodies = bodies}));
    sc::Numbers x = state(model);
    std::vector<std::string> fields = {"flap_deflection", "panel_deflection"};
    MatrixXd found = evaluate(model, x, {}, fields)["flap_deflection"];
    check_close(found, MatrixXd::Zero(1, 1), 0, 1e-12, "bodies as given do not deflect their flap");
    Quaterniond further = main * turn_by((at_rest + turned) * axis);
    set_column(model, x, "x.body_quat", "flap",
               {further.w(), further.x(), further.y(), further.z()});
    Fields out = evaluate(model, x, {}, fields);
    check_close(out["flap_deflection"], MatrixXd::Constant(1, 1, turned), 1e-7, 0,
                "a flap of bodies deflects by the angle between them");
    check_close(out["panel_deflection"], MatrixXd::Constant(1, 6, turned), 1e-7, 0,
                "and with it every panel");
}

void check_the_deflection_of_panels() {
    sc::Model model(system_of(hinged(ribbed_mesh(4, mesh_angles(), DELTAS))));
    Fields out = evaluate(model, with_flaps_at(model, {0.2, -0.35, 0.1}), {},
                          {"panel_deflection"});
    check_close(out["panel_deflection"], as_row({0.2, -0.35, -0.35, 0.1}), 1e-7, 1e-12,
                "every panel takes the deflection of the nearest flap");
}

/// Linear between the deflections of the table, and beyond them.
void check_the_polars_at_a_deflection() {
    for (double delta : {0.12, -0.55}) {
        int cell = delta > 0 ? 2 : 0;
        double share = (delta - DELTAS[cell]) / (DELTAS[cell + 1] - DELTAS[cell]);
        Json at_delta = ribbed_mesh(6, mesh_angles(), {}, [&](double alpha, double) -> Vector3d {
            return (1 - share) * section_coefficients(alpha, DELTAS[cell])
                   + share * section_coefficients(alpha, DELTAS[cell + 1]);
        });
        for (const auto &vortex : BOTH) {
            sc::Model model(system_of(hinged()), vortex);
            sc::Model plain(system_of(hinged(at_delta)), vortex);
            sc::Numbers x = with_flaps_at(model, {delta, delta, delta});
            std::vector<std::string> fields = {"strut_force_le", "strut_force_te",
                                               "p.induced_vel"};
            Fields found = evaluate(model, x, {}, fields);
            Fields expected = evaluate(plain, x, {}, fields);
            check(expected["strut_force_le"].cwiseAbs().maxCoeff() > 10, "a wing has lift");
            for (const std::string &field : fields)
                check_close(found[field], expected[field], 1e-8, 1e-8,
                            "a deflected wing flies by the polars at that deflection: " + field);
        }
    }
}

void check_polars_that_do_not_change_with_deflection() {
    Json plain = ribbed_mesh(), same = with(plain, {{"delta", {-0.1, 0.1}}});
    for (const char *name : {"cl", "cd", "cm"})
        for (Json &panel : same[name])
            for (Json &value : panel) value = sc::Numbers(2, value.get<double>());
    for (const auto &vortex : BOTH) {
        sc::Model without(system_of(hinged(plain)), vortex);
        sc::Model flapped(system_of(hinged(same)), vortex);
        sc::Numbers x = with_flaps_at(without, {0.2, -0.3, 0.1});
        check_close(rate(without, x, {}), rate(flapped, x, {}), 1e-9, 1e-9,
                    "a wing whose polars do not change with deflection flies as without");
    }
}

void check_a_linearized_flap() {
    for (const char *mode : {"continuous", "direct"}) {
        Wing wing = hinged();
        wing.conditions["aero_mode"] = mode;
        sc::Model model(system_of(wing), {CIRCULATION});
        check_linearized(model, with_flaps_at(model, {0.1, -0.05, 0.12}), {},
                         moving_points(model, 2), {},
                         std::string("a flapped wing linearized, aerodynamics ") + mode);
    }
}

void check_a_wing_past_stall() {
    double stall = 12 * PI / 180, steep = 28 * PI / 180;
    Wing wing = hinged(ribbed_mesh(6, mesh_angles(), DELTAS, [&](double alpha, double delta) {
        Vector3d stalling = section_coefficients(alpha, delta);
        stalling[0] -= 13.75 * std::sin(alpha) * std::max(std::abs(alpha) - stall, 0.0);
        return stalling;
    }));
    wing.wind = {12 * std::cos(steep), 1, 12 * std::sin(steep)};
    auto model_of = [&](double viscosity) {
        symawe_vortex_settings settings = CIRCULATION;
        settings.viscosity = viscosity, settings.loop = SYMAWE_LOOP_NEWTON;
        return sc::Model(system_of(wing), {settings});
    };
    sc::Model rough = model_of(0), smooth = model_of(0.035);
    sc::Numbers x = with_flaps_at(smooth, {0.1, -0.05, 0.12});
    std::vector<std::string> fields = {"alpha", "p.induced_vel"};
    Fields before = evaluate(rough, x, {}, fields), after = evaluate(smooth, x, {}, fields);
    // which sections of the rough wing stall turns on the last bits: its solution is one of many
    check((before["alpha"].array() > stall).any() && (after["alpha"].array() > stall).count() >= 3,
          "the wing is past stall");
    const MatrixXd &uneven = before["p.induced_vel"], &even = after["p.induced_vel"];
    check((even - uneven).cwiseAbs().maxCoeff() > 1e-3 * uneven.cwiseAbs().maxCoeff(),
          "the viscosity acts past stall");
    auto spread = [](const MatrixXd &induced) {
        return induced.row(2).maxCoeff() - induced.row(2).minCoeff();
    };
    check(spread(even) < spread(uneven), "and evens the induced velocity out along the span");
    check_linearized(smooth, x, {}, moving_points(smooth, 2), {},
                     "a flapped wing past stall linearized");
}

void check_what_is_refused() {
    Wing wing = hinged(ribbed_mesh());
    wing.stations[0]["flap_points"] = points_of("rib0", {"0", "te"});
    check_refused([&] { system_of(wing); }, "flap_points must have 3 items",
                  "a flap of two points");
    Json mesh = ribbed_mesh(6, mesh_angles(), DELTAS);
    mesh["cd"] = ribbed_mesh(6, mesh_angles(), {DELTAS.begin() + 1, DELTAS.end()})["cd"];
    check_refused([&] { system_of(Wing{.mesh = mesh}); }, "must have 4 numbers",
                  "polars that lack a deflection");
}

} // namespace

int main() {
    return run({check_a_flap_of_points, check_a_flap_of_bodies, check_the_deflection_of_panels,
                check_the_polars_at_a_deflection, check_polars_that_do_not_change_with_deflection,
                check_a_linearized_flap, check_a_wing_past_stall, check_what_is_refused});
}
