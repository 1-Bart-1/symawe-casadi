/// The kernels of a wing of points: its body frame, the damping against the frame that
/// follows it, and its panels' aerodynamics.
#include <functional>

#include "../vsm/kernels/vortex.hpp"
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
                {"alpha", flow_angle(dot(inflow, normal), dot(inflow, chordwise))}};
    }}};

const Define plate_load{{
    "plate_load",
    {{"inflow", 3}, {"chordwise", 3}, {"alpha"}, {"rho"}, {"polar_lines", 4}, {"axes", 9},
     {"area"}, {"drag_corr"}},
    {{"spanwise", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        SX lines = q["polar_lines"], alpha = q["alpha"];
        SX cl = lines(0) + lines(1) * alpha, cd = lines(2) + lines(3) * alpha;
        SX force_b = plate_force(q["chordwise"], q["spanwise"], q["inflow"], q["rho"], q["area"],
                                 cl, q["drag_corr"] * cd);
        return {{"force", mtimes(q.square("axes"), force_b)}, {"force_b", force_b}};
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
                {"course", tangential_angle(-q["vel"], tangential)},
                {"turn_rate", seen("omega_b")},
                {"turn_acc", seen("omega_rate")},
                {"apparent_wind_b", apparent_wind_b},
                {"angle_of_attack", flow_angle(normal, forward) + q["mid_twist"]},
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

const Define deflected_polars{{
    "deflected_polars",
    {{"polar_cells", 12}, {"deflection"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"polar_lines", lines_at(q["polar_cells"], q["deflection"])}};
    }}};

constexpr double MIN_COEFFICIENT_WIND = 0.5; ///< [m/s]
/// The lines of polars sampled at `n_samples` `offsets` [rad] from a `reference` angle of
/// attack, level beyond them.
Define sampled_polars(int n_samples) {
    return Define{{
        "sampled_polars_" + std::to_string(n_samples),
        {{"alpha"}, {"reference"}, {"samples", 3 * n_samples}},
        {{"offsets", n_samples}},
        [n_samples](const Symbols &q) -> std::vector<Output> {
            SX offsets = q["offsets"], beyond = q["alpha"] - q["reference"] > offsets;
            SX samples = reshape(q["samples"], n_samples, 3);
            std::vector<SX> lines;
            for (int table = 0; table < 3; table++) {
                SX slope = 0, at = samples(0, table) * (1 - beyond(0))
                                   + samples(n_samples - 1, table) * beyond(n_samples - 1);
                for (int k = 0; k + 1 < n_samples; k++) {
                    SX within = beyond(k) - beyond(k + 1);
                    SX rise = (samples(k + 1, table) - samples(k, table))
                              / (offsets(k + 1) - offsets(k));
                    slope += within * rise;
                    at += within * (samples(k, table) - rise * offsets(k));
                }
                lines.push_back(at - slope * q["reference"]);
                lines.push_back(slope);
            }
            return {{"polar_lines", vertcat(lines)}};
        }}};
}

/// One for each of `AeroMesh::LiveSampling::SIZES`.
const Define sampled_polars_9 = sampled_polars(9), sampled_polars_17 = sampled_polars(17),
             sampled_polars_33 = sampled_polars(33), sampled_polars_65 = sampled_polars(65);

/// The angle of a flap at the middle one of three points.
const Define flap_of_points{{
    "flap_of_points",
    {{"pos_ahead", 3}, {"pos_hinge", 3}, {"pos_behind", 3}, {"axes", 9}},
    {{"axis", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"angle", hinge_angle(q["pos_hinge"] - q["pos_ahead"],
                                      q["pos_behind"] - q["pos_hinge"],
                                      mtimes(q.square("axes"), q["axis"]))}};
    }}};

/// The angle of a flap between two bodies.
const Define flap_of_bodies{{
    "flap_of_bodies",
    {{"quat_a", 4}, {"quat_b", 4}},
    {{"axis", 3}, {"chord_a", 3}, {"chord_b", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        SX axes_a = quat_rotation(q["quat_a"]), axes_b = quat_rotation(q["quat_b"]);
        return {{"angle", hinge_angle(mtimes(axes_a, q["chord_a"]), mtimes(axes_b, q["chord_b"]),
                                      mtimes(axes_a, q["axis"]))}};
    }}};

const std::vector<Quantity> PANEL_WIND = [] {
    std::vector<Quantity> inputs = PANEL_FLOW;
    inputs.push_back({"induced_gap", 3});
    inputs.push_back({"rho"});
    inputs.push_back({"polar_lines", 6});
    return inputs;
}();
const std::vector<Quantity> PANEL_CONSTANTS = {{"force_scale"}};

/// The panel's forces with its polars read where its angle of attack lacks `deficiency` [rad],
/// turned by the angle of attack in the flow `induced_gap` further, and the moment coefficient
/// `more_cm` on top.
std::vector<Output> panel_load_of(const Symbols &q, const SX &deficiency,
                                  const std::function<SX(const PanelAxes &)> &more_cm) {
    PanelAxes panel = axes_of(q);
    SX inflow = q["inflow"] + q["induced_vel"], lines = q["polar_lines"];
    SX alpha = panel_angle_of_attack(panel, inflow);
    auto coefficient = [&](int k) {
        return lines(2 * k) + lines(2 * k + 1) * (alpha - deficiency);
    };
    SX direction = panel_angle_of_attack(panel, inflow + q["induced_gap"]);
    auto [force_le, force_te] =
        panel_forces(panel, inflow, q["rho"], direction, coefficient(0), coefficient(1),
                     coefficient(2) + more_cm(panel), q["force_scale"]);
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

/// What the flow along the span adds to a panel's friction in air of the dynamic `viscosity`
/// [Pa s]: drag, and a force along the span.
const Define span_friction{{
    "span_friction",
    [] {
        std::vector<Quantity> inputs = PANEL_FLOW;
        inputs.push_back({"induced_gap", 3});
        inputs.push_back({"rho"});
        return inputs;
    }(),
    {{"force_scale"}, {"viscosity"}},
    [](const Symbols &q) -> std::vector<Output> {
        PanelAxes panel = axes_of(q);
        SX inflow = q["inflow"] + q["induced_vel"];
        auto [drag, span] = vortex::spanwise_friction(
            smooth_norm(cross(inflow, panel.y)), dot(inflow, panel.y), panel.chord, q["rho"],
            q["viscosity"]);
        auto [force_le, force_te] =
            panel_forces(panel, inflow, q["rho"],
                         panel_angle_of_attack(panel, inflow + q["induced_gap"]), 0, drag, 0,
                         q["force_scale"]);
        SX along_span =
            span * panel_unit_force(panel, inflow, q["rho"], q["force_scale"]) * panel.y;
        return {{"force_le", force_le + 0.75 * along_span},
                {"force_te", force_te + 0.25 * along_span}};
    }}};

/// The force [N] on a section's leg from the bound vortex to the trailing edge, `leg_force` over
/// the air's density, as it loads the section's edges from the share `acts_at` of its chord.
const Define leg_load{{
    "leg_load", {{"leg_force", 3}, {"rho"}}, {{"force_scale"}, {"acts_at"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX force = q["force_scale"] * q["rho"] * q["leg_force"];
        return {{"force_le", (1 - q["acts_at"]) * force}, {"force_te", q["acts_at"] * force}};
    }}};

/// The numbers of tables over the angle of attack `alpha` and the `deflection` [rad], from the
/// `cells` a `Lookup` gives of them.
SX values_at(const Symbols &q) {
    SX lines = lines_at(q["cells"], q["deflection"]);
    lines = reshape(lines, 2, lines.numel() / 2);
    return (lines(0, Slice()) + lines(1, Slice()) * q["alpha"]).T();
}

const std::vector<Quantity> PANEL_EDGES(PANEL_FLOW.begin(), PANEL_FLOW.begin() + 5);

std::vector<Quantity> of_panel(std::vector<Quantity> more) {
    more.insert(more.begin(), PANEL_EDGES.begin(), PANEL_EDGES.end());
    return more;
}

/// What the pressure and friction on a panel do as one, about the middle of its leading edge, and
/// the axes they load it along times the dynamic pressure `inflow` has on its area [N].
const Define surface_pattern{{
    "surface_pattern",
    of_panel({{"rho"}, {"inflow", 3}, {"alpha"}, {"deflection"}, {"cells", 12}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        PanelAxes panel = axes_of(q);
        SX load = 0.5 * q["rho"] * sumsqr(q["inflow"]) * panel.width * panel.chord;
        SX pattern = values_at(q);
        return {{"chordwise", load * panel.x}, {"normal", load * panel.z},
                {"moment", load * panel.chord * pattern(0) * cross(panel.z, panel.x)},
                {"arm", panel.chord * (pattern(1) * panel.x + pattern(2) * panel.z)}};
    }}};

const Define surface_traction{{
    "surface_traction",
    {{"chordwise", 3}, {"normal", 3}, {"alpha"}, {"deflection"}, {"cells", 8}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX traction = values_at(q);
        return {{"traction", traction(0) * q["chordwise"] + traction(1) * q["normal"]}};
    }}};

/// What a panel's force has on top of its surface's `net` traction, and the couple, as a force
/// along its normal over its chord, that gives it the panel's moment about its span.
const Define surface_balance{{
    "surface_balance",
    of_panel({{"force_le", 3}, {"force_te", 3}, {"net", 3}, {"moment", 3}, {"arm", 3}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        PanelAxes panel = axes_of(q);
        SX force = q["force_le"] + q["force_te"], residual = force - q["net"];
        SX moment = panel.chord * cross(panel.x, q["force_te"]);
        SX lacking = moment - q["moment"] - cross(q["arm"], residual);
        SX gain = panel.chord * dot(cross(panel.z, panel.x), panel.y);
        return {{"residual", residual}, {"couple", dot(lacking, panel.y) / gain * panel.z}};
    }}};

// ---- the panels of a rigid wing ----

constexpr double AERO_CENTRE = 0.25; ///< share of the chord a panel's force acts at

/// The trailing edge of a section of a rigid wing, turned with the stations beside it about the
/// span through its leading edge, and how fast it moves in the wing's frame.
const Define twisted_section{{
    "twisted_section",
    {{"le", 3}, {"te", 3}, {"before", 3}, {"after", 3}, {"angle"}, {"rate"}},
    {{"is_first"}, {"is_last"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX te = vortex::twisted_edge(q["le"], q["te"], q["before"], q["after"], q["angle"],
                                     q["is_first"], q["is_last"]);
        return {{"te", te}, {"te_vel", SX::jtimes(te, q["angle"], q["rate"])}};
    }}};

/// The air past the control point of a panel of a rigid wing: that past the wing's origin less
/// what the wing's turning and its sections' twisting move the point by.
const Define rigid_panel_inflow{{
    "rigid_panel_inflow",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}, {"te_vel_1", 3}, {"te_vel_2", 3},
     {"inflow_b", 3}, {"omega_b", 3}, {"chord_weight"}},
    {{"inflow_le_frac"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX control_at = 1 - q["inflow_le_frac"];
        vortex::PanelGeometry panel(q["le_1"], q["te_1"], q["le_2"], q["te_2"],
                                    q["chord_weight"], AERO_CENTRE, control_at);
        SX twisting = vortex::between(q["te_vel_2"], q["te_vel_1"], q["chord_weight"]);
        return {{"inflow", q["inflow_b"] - cross(q["omega_b"], panel.control_point)
                               - control_at * twisting}};
    }}};

const std::vector<Quantity> PANEL_FORCES = {{"le_1", 3}, {"te_1", 3},     {"le_2", 3},
                                            {"te_2", 3}, {"chord_weight"}, {"force_le", 3},
                                            {"force_te", 3}};

/// What the forces on a panel's edges are to a rigid wing: one `force` on its quarter chord with
/// a `pitching` moment about its span, as the vortex step method has them. The `moment` is theirs
/// about the wing's origin, `normal` the force across the panel times its chord.
std::vector<Output> panel_wrench_of(const Symbols &q, const SX &force) {
    vortex::PanelGeometry panel(q["le_1"], q["te_1"], q["le_2"], q["te_2"], q["chord_weight"],
                                AERO_CENTRE, AERO_CENTRE);
    SX couple = AERO_CENTRE * q["force_le"] - (1 - AERO_CENTRE) * q["force_te"];
    SX pitching = panel.chord * dot(couple, panel.z);
    return {{"force", force},
            {"moment", cross(panel.aero_centre, force) + pitching * panel.y},
            {"normal", panel.chord * dot(force, panel.z)},
            {"pitching", pitching}};
}

const Define panel_wrench{{"panel_wrench", PANEL_FORCES, {}, [](const Symbols &q) {
                               return panel_wrench_of(q, q["force_le"] + q["force_te"]);
                           }}};

/// The moment of a panel's loads that turns its station: theirs about the span at `moment_frac`
/// of the chord.
const Define panel_hinge{{
    "panel_hinge", {{"normal"}, {"pitching"}, {"moment_frac"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"moment", q["normal"] * (q["moment_frac"] - AERO_CENTRE) + q["pitching"]}};
    }}};

/// A force with the share `drag_frac` of its drag, the part along the `inflow`.
SX with_drag_share(const SX &force, const SX &inflow, const SX &drag_frac) {
    SX along = unit(inflow);
    return force - (1 - drag_frac) * dot(force, along) * along;
}

/// `panel_wrench` of the panel's force with the share `drag_frac` of its drag.
const Define shared_panel_wrench{{
    "shared_panel_wrench",
    [] {
        std::vector<Quantity> inputs = PANEL_FORCES;
        inputs.push_back({"inflow", 3});
        inputs.push_back({"drag_frac"});
        return inputs;
    }(),
    {}, [](const Symbols &q) {
        return panel_wrench_of(
            q, with_drag_share(q["force_le"] + q["force_te"], q["inflow"], q["drag_frac"]));
    }}};

/// Where a point is in the frame of the wing.
const Define wing_point{{
    "wing_point", {{"pos", 3}, {"origin", 3}, {"axes", 9}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"pos_b", mtimes(q.square("axes").T(), q["pos"] - q["origin"])}};
    }}};

// ---- a wing by its coefficients ----

/// The inflow of a wing in its frame, and what its coefficients follow: the angle of attack and
/// the side slip [rad] and the turn rates [rad/s].
const Define wing_flow{{
    "wing_flow", {{"inflow", 3}, {"axes", 9}, {"omega_b", 3}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX inflow = mtimes(q.square("axes").T(), q["inflow"]), omega = q["omega_b"];
        SX forward = smooth_norm(vertcat(inflow(0), inflow(2)));
        return {{"inflow_b", inflow}, {"alpha", flow_angle(inflow(2), inflow(0))},
                {"beta", atan2(inflow(1), forward)},
                {"omega_x", omega(0)}, {"omega_y", omega(1)}, {"omega_z", omega(2)}};
    }}};

/// The directions of lift, drag and side force in an inflow, in columns.
SX wind_axes(const SX &inflow) {
    SX drag = unit(inflow), lift = unit(cross(drag, SX(std::vector<double>{0, 1, 0})));
    return horzcat(lift, drag, cross(lift, drag));
}

/// The force [N] that a coefficient of 1 stands for in an inflow.
SX unit_load(const Symbols &q) { return 0.5 * q["rho"] * sumsqr(q["inflow_b"]) * q["area"]; }

/// As `unit_load`, but never less than in `MIN_COEFFICIENT_WIND`.
SX divisor(const Symbols &q) {
    SX speed_sq = fmax(sumsqr(q["inflow_b"]), MIN_COEFFICIENT_WIND * MIN_COEFFICIENT_WIND);
    return 0.5 * q["rho"] * speed_sq * q["area"];
}

const std::vector<Quantity> REFERENCE = {{"area"}, {"chord"}};

const Define wing_coefficients{{
    "wing_coefficients", {{"force", 3}, {"moment", 3}, {"inflow_b", 3}, {"rho"}}, REFERENCE,
    [](const Symbols &q) -> std::vector<Output> {
        SX force = mtimes(wind_axes(q["inflow_b"]).T(), q["force"]) / divisor(q);
        SX moment = q["moment"] / (divisor(q) * q["chord"]);
        return {{"cl", force(0)}, {"cd", force(1)}, {"cs", force(2)},
                {"cm_x", moment(0)}, {"cm_y", moment(1)}, {"cm_z", moment(2)}};
    }}};

const Define station_coefficient{{
    "station_coefficient", {{"moment"}, {"inflow_b", 3}, {"rho"}}, REFERENCE,
    [](const Symbols &q) -> std::vector<Output> {
        return {{"cm", q["moment"] / (divisor(q) * q["chord"])}};
    }}};

/// What a coefficient changes by with one of its inputs.
const Define taylor_term{{
    "taylor_term", {{"slope"}, {"input"}, {"about"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"change", q["slope"] * (q["input"] - q["about"])}};
    }}};

const Define coefficient_load{{
    "coefficient_load",
    {{"cl"}, {"cd"}, {"cs"}, {"cm_x"}, {"cm_y"}, {"cm_z"}, {"inflow_b", 3}, {"rho"},
     {"drag_frac"}},
    REFERENCE, [](const Symbols &q) -> std::vector<Output> {
        SX along = vertcat(q["cl"], q["cd"] * q["drag_frac"], q["cs"]);
        SX about = vertcat(q["cm_x"], q["cm_y"], q["cm_z"]);
        return {{"force", unit_load(q) * mtimes(wind_axes(q["inflow_b"]), along)},
                {"moment", unit_load(q) * q["chord"] * about}};
    }}};

const Define station_load{{
    "station_load", {{"cm"}, {"inflow_b", 3}, {"rho"}}, REFERENCE,
    [](const Symbols &q) -> std::vector<Output> {
        return {{"moment", unit_load(q) * q["chord"] * q["cm"]}};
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
        SX alpha = flow_angle(dot(inflow, q["normal"]), dot(inflow, q["chordwise"]));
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
