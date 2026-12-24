/// The kernels of a wing of points: its body frame, the damping against the frame that
/// follows it, and its panels' aerodynamics.
#include "components.hpp"
#include "kernel.hpp"

namespace symawe {

using namespace vsm;
namespace {

using namespace physics;

const Define wing_frame{{
    "wing_frame",
    {{"z_from", 3}, {"z_to", 3}, {"y_from", 3}, {"y_to", 3}, {"z_from_vel", 3},
     {"z_to_vel", 3}, {"y_from_vel", 3}, {"y_to_vel", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX axes = wing_axes(q["z_from"], q["z_to"], q["y_from"], q["y_to"]);
        SX points = vertcat(q["z_from"], q["z_to"], q["y_from"], q["y_to"]);
        SX rates = vertcat(q["z_from_vel"], q["z_to_vel"], q["y_from_vel"], q["y_to_vel"]);
        SX axes_rate = SX::jtimes(vec(axes), points, rates);
        return {{"axes", axes}, {"omega_b", body_rate(axes, reshape(axes_rate, 3, 3))}};
    }}};

const Define frame_damping_kernel{{
    "frame_damping",
    {{"pos", 3}, {"vel", 3}, {"wing_pos", 3}, {"wing_vel", 3}, {"base", 3}, {"axes", 9},
     {"omega_b", 3}},
    {{"damping_b", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        SX axes = q.square("axes");
        SX frame_vel = tether_frame_velocity(q["pos"], q["wing_pos"], q["wing_vel"], q["base"],
                                             axes, q["omega_b"]);
        return {{"deceleration", frame_damping(q["vel"], frame_vel, axes, q["damping_b"])}};
    }}};

const Define strut{{
    "strut",
    {{"pos_le", 3}, {"pos_te", 3}, {"vel_le", 3}, {"vel_te", 3}, {"wind_le", 3},
     {"wind_te", 3}, {"rho_le"}, {"rho_te"}, {"axes", 9}, {"origin", 3}},
    {{"inflow_le_frac"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX to_body = q.square("axes").T(), share = q["inflow_le_frac"];
        auto mix = [&](const SX &le, const SX &te) { return share * le + (1 - share) * te; };
        return {{"le", mtimes(to_body, q["pos_le"] - q["origin"])},
                {"te", mtimes(to_body, q["pos_te"] - q["origin"])},
                {"inflow", mtimes(to_body, mix(q["wind_le"] - q["vel_le"],
                                               q["wind_te"] - q["vel_te"]))},
                {"rho", mix(q["rho_le"], q["rho_te"])}};
    }}};

const std::vector<Quantity> PANEL_FLOW = {{"le_1", 3},   {"te_1", 3},        {"le_2", 3},
                                          {"te_2", 3},   {"chord_weight"},   {"inflow", 3},
                                          {"induced_vel", 3}};

PanelAxes axes_of(const Symbols &q) {
    return PanelAxes({q["le_1"], q["te_1"], q["le_2"], q["te_2"], q["chord_weight"]});
}

const Define panel_alpha{{
    "panel_alpha", PANEL_FLOW, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"alpha", panel_angle_of_attack(axes_of(q), q["inflow"] + q["induced_vel"])}};
    }}};

const Define panel_load{{
    "panel_load",
    [] {
        std::vector<Quantity> inputs = PANEL_FLOW;
        inputs.push_back({"rho"});
        inputs.push_back({"polar_lines", 6});
        return inputs;
    }(),
    {{"spanwise", 3}, {"force_scale"}},
    [](const Symbols &q) -> std::vector<Output> {
        PanelAxes panel = axes_of(q);
        SX inflow = q["inflow"] + q["induced_vel"], lines = q["polar_lines"];
        SX alpha = panel_angle_of_attack(panel, inflow);
        auto coefficient = [&](int k) { return lines(2 * k) + lines(2 * k + 1) * alpha; };
        auto [force_le, force_te] =
            panel_forces(panel, inflow, q["rho"], alpha, coefficient(0), coefficient(1),
                         coefficient(2), q["spanwise"], q["force_scale"]);
        return {{"force_le", force_le}, {"force_te", force_te}};
    }}};

const Define to_world{{
    "to_world",
    {{"axes", 9}, {"force_b", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", mtimes(q.square("axes"), q["force_b"])}};
    }}};

} // namespace
} // namespace symawe
