/// The kernels of a wing of points: its body frame, the damping against the frame that
/// follows it, and its panels' aerodynamics.
#include <functional>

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

/// The axes of a wing as it is placed, from its reference points.
const Define placed_wing{{
    "placed_wing", {{"z_from", 3}, {"z_to", 3}, {"y_from", 3}, {"y_to", 3}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"axes", wing_axes(q["z_from"], q["z_to"], q["y_from"], q["y_to"])}};
    },
    Derivatives::NEVER_TAKEN}};

const Define body_axes{{
    "body_axes", {{"quat", 4}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"axes", quat_rotation(q["quat"])}};
    }}};

const Define plate_wind{{
    "plate_wind",
    {{"vel", 3}, {"wind", 3}, {"axes", 9}, {"twist"}},
    {{"chord", 3}, {"spanwise", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        SX inflow = mtimes(q.square("axes").T(), q["wind"] - q["vel"]);
        SX chordwise = turned(unit(q["chord"]), q["spanwise"], q["twist"]);
        SX normal = cross(chordwise, q["spanwise"]);
        return {{"inflow", inflow}, {"chordwise", chordwise},
                {"alpha", atan2(dot(inflow, normal), dot(inflow, chordwise))}};
    }}};

const Define plate_load{{
    "plate_load",
    {{"inflow", 3}, {"chordwise", 3}, {"alpha"}, {"rho"}, {"polar_lines", 4}, {"axes", 9},
     {"area"}, {"drag_corr"}},
    {{"spanwise", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        SX lines = q["polar_lines"], alpha = q["alpha"];
        SX cl = lines(0) + lines(1) * alpha, cd = lines(2) + lines(3) * alpha;
        return {{"force", mtimes(q.square("axes"),
                                 plate_force(q["chordwise"], q["spanwise"], q["inflow"],
                                             q["rho"], q["area"], cl, q["drag_corr"] * cd))}};
    }}};

const Define heading{{
    "heading", {{"nose", 3}, {"radial", 3}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"heading", tangential_angle(q["nose"], tangential_axes(q["radial"]))}};
    },
    Derivatives::NEVER_TAKEN}};

const Define wing_spin_rate{{
    "wing_spin_rate",
    {{"z_from", 3}, {"z_to", 3}, {"y_from", 3}, {"y_to", 3}, {"z_from_vel", 3},
     {"z_to_vel", 3}, {"y_from_vel", 3}, {"y_to_vel", 3}, {"z_from_acc", 3}, {"z_to_acc", 3},
     {"y_from_acc", 3}, {"y_to_acc", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        auto all = [&](const std::string &what) {
            return vertcat(q["z_from" + what], q["z_to" + what], q["y_from" + what],
                           q["y_to" + what]);
        };
        SX axes = wing_axes(q["z_from"], q["z_to"], q["y_from"], q["y_to"]);
        SX axes_rate = SX::jtimes(vec(axes), all(""), all("_vel"));
        SX omega_b = body_rate(axes, reshape(axes_rate, 3, 3));
        return {{"omega_rate", SX::jtimes(omega_b, vertcat(all(""), all("_vel")),
                                          vertcat(all("_vel"), all("_acc")))}};
    }}};

/// Where the wing is, which way it points and how it moves, seen from its base. The rates of
/// elevation, azimuth and distance are of its velocity; the `*_acc` are its acceleration along
/// the same directions, over the same radii.
const Define wing_kinematics{{
    "wing_kinematics",
    {{"pos", 3}, {"vel", 3}, {"acc", 3}, {"base", 3}, {"axes", 9}, {"omega_b", 3},
     {"omega_rate", 3}, {"wind", 3}, {"wind_disturbance", 3}, {"mid_twist"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX radial = q["pos"] - q["base"], axes = q.square("axes"), nose = column(axes, 0);
        SX tangential = tangential_axes(radial), view = view_axes(radial, nose);
        SX distance = smooth_norm(radial), ground_distance = smooth_norm(radial(Slice(0, 2)));
        SX up = -column(tangential, 0), sideways = column(tangential, 1);
        SX apparent_wind_b =
            mtimes(axes.T(), q["wind"] + q["wind_disturbance"] - q["vel"]);
        SX forward = apparent_wind_b(0), side = apparent_wind_b(1), normal = apparent_wind_b(2);
        auto seen = [&](const char *spin_b) {
            return mtimes(view.T(), mtimes(axes, q[spin_b]));
        };
        return {{"elevation", atan2(radial(2), ground_distance)},
                {"azimuth", atan2(radial(1), radial(0))},
                {"distance", distance},
                {"elevation_vel", dot(q["vel"], up) / distance},
                {"azimuth_vel", dot(q["vel"], sideways) / ground_distance},
                {"distance_vel", dot(q["vel"], column(tangential, 2))},
                {"elevation_acc", dot(q["acc"], up) / distance},
                {"azimuth_acc", dot(q["acc"], sideways) / ground_distance},
                {"distance_acc", dot(q["acc"], column(tangential, 2))},
                {"heading", tangential_angle(nose, tangential)},
                {"course", tangential_angle(q["vel"], tangential)},
                {"turn_rate", seen("omega_b")},
                {"turn_acc", seen("omega_rate")},
                {"apparent_wind_b", apparent_wind_b},
                {"angle_of_attack", atan2(normal, forward) + q["mid_twist"]},
                {"side_slip",
                 atan2(side, smooth_norm(vertcat(forward, normal)))}};
    }}};

/// A force on a wing's point as the wing feels it at its origin.
const Define wing_load{{
    "wing_load", {{"pos_b", 3}, {"force_b", 3}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", q["force_b"]}, {"moment", cross(q["pos_b"], q["force_b"])}};
    }}};

const Define tether_frame_kernel{{
    "tether_frame",
    {{"wing_pos", 3}, {"wing_vel", 3}, {"base", 3}, {"axes", 9}, {"omega_b", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        TetherFrame frame = tether_frame(q["wing_pos"], q["wing_vel"], q["base"],
                                         q.square("axes"), q["omega_b"]);
        return {{"spin", frame.spin}, {"stretch", frame.stretch}};
    }}};

const Define frame_damping_kernel{{
    "frame_damping",
    {{"pos", 3}, {"vel", 3}, {"frame_pos", 3}, {"frame_vel", 3}, {"frame_spin", 3},
     {"frame_stretch"}, {"frame_axes", 9}, {"damping_b", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        TetherFrame frame{q["frame_pos"], q["frame_vel"], q["frame_spin"], q["frame_stretch"]};
        return {{"deceleration", frame_damping(q["vel"], frame.velocity_at(q["pos"]),
                                               q.square("frame_axes"), q["damping_b"])}};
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

const std::vector<Quantity> PANEL_WIND = [] {
    std::vector<Quantity> inputs = PANEL_FLOW;
    inputs.push_back({"rho"});
    inputs.push_back({"polar_lines", 6});
    return inputs;
}();
const std::vector<Quantity> PANEL_CONSTANTS = {{"spanwise", 3}, {"force_scale"}};

/// The panel's forces with its polars read where its angle of attack lacks `deficiency` [rad],
/// and the moment coefficient `more_cm` on top.
std::vector<Output> panel_load_of(const Symbols &q, const SX &deficiency,
                                  const std::function<SX(const PanelAxes &)> &more_cm) {
    PanelAxes panel = axes_of(q);
    SX inflow = q["inflow"] + q["induced_vel"], lines = q["polar_lines"];
    SX alpha = panel_angle_of_attack(panel, inflow);
    auto coefficient = [&](int k) {
        return lines(2 * k) + lines(2 * k + 1) * (alpha - deficiency);
    };
    auto [force_le, force_te] =
        panel_forces(panel, inflow, q["rho"], alpha, coefficient(0), coefficient(1),
                     coefficient(2) + more_cm(panel), q["spanwise"], q["force_scale"]);
    return {{"force_le", force_le}, {"force_te", force_te}};
}

const Define panel_load{{
    "panel_load", PANEL_WIND, PANEL_CONSTANTS, [](const Symbols &q) {
        return panel_load_of(q, 0, [](const PanelAxes &) { return SX(0); });
    }}};

/// With what a wing's motion adds: Wagner's lag and the curved flow of a pitching section.
const Define unsteady_panel_load{{
    "unsteady_panel_load",
    [] {
        std::vector<Quantity> inputs = PANEL_WIND;
        inputs.push_back({"deficiency"});
        inputs.push_back({"inflow_gap", 3});
        return inputs;
    }(),
    PANEL_CONSTANTS, [](const Symbols &q) {
        return panel_load_of(q, q["deficiency"], [&](const PanelAxes &panel) {
            return flow_curvature_moment(panel, q["inflow"] + q["induced_vel"],
                                         panel_pitch_rate(panel, q["inflow_gap"]));
        });
    }}};

const Define strut_inflow_gap{{
    "strut_inflow_gap",
    {{"vel_le", 3}, {"vel_te", 3}, {"wind_le", 3}, {"wind_te", 3}, {"axes", 9}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX gap = q["wind_te"] - q["vel_te"] - (q["wind_le"] - q["vel_le"]);
        return {{"inflow_gap", mtimes(q.square("axes").T(), gap)}};
    }}};

const Define wagner_lag{{
    "wagner_lag",
    {{"inflow", 3}, {"lag", 2}, {"wagner_gains", 2}, {"wagner_rates", 2}, {"chordwise", 3},
     {"normal", 3}, {"chord"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX inflow = q["inflow"];
        SX alpha = atan2(dot(inflow, q["normal"]), dot(inflow, q["chordwise"]));
        WagnerLag wagner(alpha, q["lag"], q["wagner_gains"], q["wagner_rates"]);
        return {{"rate", wagner.rate(smooth_norm(inflow), q["chord"])},
                {"steady", alpha / q["wagner_rates"]},
                {"deficiency", wagner.deficiency()}};
    }}};

const Define placed_panel{{
    "placed_panel",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}, {"chord_weight"}, {"rho"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        PanelAxes panel = axes_of(q);
        return {{"chordwise", panel.x}, {"normal", panel.z}, {"chord", panel.chord},
                {"apparent_mass", panel_apparent_mass(panel, q["rho"])}};
    },
    Derivatives::NEVER_TAKEN}};

const Define to_world{{
    "to_world",
    {{"axes", 9}, {"force_b", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", mtimes(q.square("axes"), q["force_b"])}};
    }}};

} // namespace
} // namespace symawe
