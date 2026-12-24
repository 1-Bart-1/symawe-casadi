/// The kernels of the Vortex-Step-Method.
#include "kernel.hpp"
#include "vortex.hpp"

namespace vsm {
namespace {

using namespace vortex;

/// Defines a kernel and `<its name>_tangent`, its derivative in a direction, which reads the
/// direction of each input as `d_<its name>`. The Jacobian of the latter holds the second
/// derivatives of the kernel.
struct DefineTwice {
    explicit DefineTwice(Kernel kernel) {
        Kernel tangent = kernel;
        tangent.name += "_tangent";
        for (const Quantity &input : kernel.inputs)
            tangent.inputs.push_back({"d_" + input.name, input.size});
        tangent.equations = [kernel](const Symbols &q) {
            std::vector<SX> inputs, directions;
            for (const Quantity &input : kernel.inputs) {
                inputs.push_back(q[input.name]);
                directions.push_back(q["d_" + input.name]);
            }
            std::vector<Output> outputs = kernel.equations(q);
            for (Output &output : outputs)
                output.value = SX::jtimes(vec(output.value), SX::vertcat(inputs),
                                          SX::vertcat(directions));
            return outputs;
        };
        Define{std::move(kernel)};
        Define{std::move(tangent)};
    }
};

const std::vector<Quantity> RING = {{"point", 3}, {"bound_1", 3},  {"bound_2", 3}, {"te_1", 3},
                                    {"te_2", 3},  {"wake_dir", 3}, {"speed"}};

Corners corners_of(const Symbols &q) {
    return {q["bound_1"], q["bound_2"], q["te_1"], q["te_2"]};
}

const DefineTwice panel_width_kernel{{
    "panel_width",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}},
    {{"centre_at"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"width", panel_width(q["le_1"], q["te_1"], q["le_2"], q["te_2"],
                                      q["centre_at"])}};
    }}};

const DefineTwice chord_weight_kernel{{
    "chord_weight",
    {{"width_before"}, {"width"}, {"width_after"}},
    {{"is_first"}, {"is_last"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"chord_weight", chord_weight(q["width_before"], q["width"], q["width_after"],
                                              q["is_first"], q["is_last"])}};
    }}};

const DefineTwice vortex_panel{{
    "vortex_panel",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}, {"chord_weight"}},
    {{"centre_at"}, {"control_at"}},
    [](const Symbols &q) -> std::vector<Output> {
        PanelGeometry panel(q["le_1"], q["te_1"], q["le_2"], q["te_2"], q["chord_weight"],
                            q["centre_at"], q["control_at"]);
        return {{"x", panel.x}, {"y", panel.y}, {"z", panel.z}, {"chord", panel.chord},
                {"aero_centre", panel.aero_centre}, {"control_point", panel.control_point},
                {"bound_1", panel.bound_1}, {"bound_2", panel.bound_2}};
    }}};

const DefineTwice wake{{
    "wake",
    {{"inflow", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX speed = norm(q["inflow"]);
        return {{"wake_dir", q["inflow"] / speed}, {"speed", speed}};
    }}};

const Define ring_velocity{{
    "ring_velocity", RING, {{"core_fraction"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity", horseshoe(q["point"], corners_of(q), q["wake_dir"], q["speed"],
                                       q["core_fraction"])}};
    }}};

const DefineTwice trailed_velocity{{
    "trailed_velocity", RING, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity",
                 trailed_system(q["point"], corners_of(q), q["wake_dir"], q["speed"])}};
    }}};

/// A kernel's velocity without the cores of its filaments, to take where all of a block `is_far`.
std::vector<Output> outputs_of(const Far &far) {
    return {{"velocity", far.velocity}, {"is_far", far.is_far}};
}

const Define trailed_velocity_far{{
    "trailed_velocity_far", RING, {},
    [](const Symbols &q) {
        return outputs_of(far_trailed_system(q["point"], corners_of(q), q["wake_dir"], q["speed"]));
    },
    Derivatives::NEVER_TAKEN}};

/// The three vortices a ring is made of, each on its own.
const std::vector<Quantity> FILAMENT = {{"point", 3}, {"start", 3}, {"end", 3}, {"shape"}};

const DefineTwice bound_velocity{{
    "bound_velocity", FILAMENT, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity", bound_filament(q["point"], q["start"], q["end"], q["shape"])}};
    }}};

const Define bound_velocity_far{{
    "bound_velocity_far", FILAMENT, {},
    [](const Symbols &q) {
        return outputs_of(far_bound_filament(q["point"], q["start"], q["end"], q["shape"]));
    },
    Derivatives::NEVER_TAKEN}};

const DefineTwice leg_velocity{{
    "leg_velocity", FILAMENT, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity", trailing_filament(q["point"], q["start"], q["end"], q["shape"])}};
    }}};

const DefineTwice wake_velocity{{
    "wake_velocity", FILAMENT, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity", wake_filament(q["point"], q["start"], q["end"], q["shape"], 1)}};
    }}};

const DefineTwice self_induction{{
    "self_induction",
    {{"point", 3}, {"bound_1", 3}, {"bound_2", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity", section_self_induction(q["point"], q["bound_1"], q["bound_2"])}};
    }}};

const Define ring_share{{
    "ring_share",
    {{"velocity", 3}, {"circulation"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"induced", q["velocity"] * q["circulation"]}};
    }}};

const DefineTwice section_components{{
    "section_components",
    {{"velocity", 3}, {"x", 3}, {"z", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"chordwise", dot(q["velocity"], q["x"])}, {"normal", dot(q["velocity"], q["z"])}};
    }}};

const DefineTwice section_flow_kernel{{
    "section_flow",
    {{"chordwise"}, {"normal"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        auto [alpha, speed] = section_flow(q["chordwise"], q["normal"]);
        return {{"alpha", alpha}, {"speed", speed}};
    }}};

const Define deflected_lift{{
    "deflected_lift",
    {{"lift_cell", 4}, {"deflection"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"lift_line", lines_at(q["lift_cell"], q["deflection"])}};
    }}};

const DefineTwice section_circulation_kernel{{
    "section_circulation",
    {{"speed"}, {"chord"}, {"alpha"}, {"lift_line", 2}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX cl = q["lift_line"](0) + q["lift_line"](1) * q["alpha"];
        return {{"circulation", section_circulation(q["speed"], q["chord"], cl)}};
    }}};

/// The artificial viscosity of a panel past stall, the lift `reach` [rad] above and below its
/// angle of attack given (Li, Gaunaa, Pirrung and Lonbaek, TORQUE 2026).
const DefineTwice smoothing_weight{{
    "smoothing_weight",
    {{"factor"}, {"area"}, {"width"}, {"lift_above"}, {"lift_below"}},
    {{"reach"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX slope = (q["lift_above"] - q["lift_below"]) / (2 * q["reach"]);
        return {{"weight", fmax(-q["factor"] * q["area"] / sq(q["width"]) * slope, 0)}};
    }}};

/// What is left of the balance of a panel's circulation, `difference` its second one along the
/// span and `target` what the lift asks for.
const DefineTwice circulation_balance{{
    "circulation_balance",
    {{"circulation"}, {"weight"}, {"difference"}, {"target"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"left", q["circulation"] - q["weight"] * q["difference"] - q["target"]}};
    }}};

const DefineTwice panel_area{{
    "panel_area",
    {{"width"}, {"chord"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"area", q["width"] * q["chord"]}};
    }}};

/// The ring of a panel on the wing unrolled onto the tangent `y` of the panel at `point`.
/// `arc_*` is the arc length along the span of the ends of that panel (`own`) and the ring's.
const DefineTwice unrolled_ring{{
    "unrolled_ring",
    {{"point", 3}, {"x", 3}, {"y", 3}, {"arc_own_1"}, {"arc_own_2"}, {"arc_1"}, {"arc_2"},
     {"chord"}},
    {{"centre_at"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX middle = 0.5 * (q["arc_own_1"] + q["arc_own_2"]);
        SX leg = (1 - q["centre_at"]) * q["chord"] * q["x"];
        SX bound_1 = q["point"] - (q["arc_1"] - middle) * q["y"];
        SX bound_2 = q["point"] - (q["arc_2"] - middle) * q["y"];
        return {{"bound_1", bound_1}, {"bound_2", bound_2}, {"te_1", bound_1 + leg},
                {"te_2", bound_2 + leg}};
    }}};

/// What a ring induces with its bound vorticity at the share `chordwise` of the chord, less
/// what its legs do where they are.
const DefineTwice spread_ring{{
    "spread_ring",
    {{"point", 3}, {"bound_1", 3}, {"bound_2", 3}, {"te_1", 3}, {"te_2", 3}, {"speed"},
     {"core_fraction"}},
    {{"centre_at"}, {"chordwise"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX along = (q["chordwise"] - q["centre_at"]) / (1 - q["centre_at"]);
        SX strip_1 = between(q["bound_1"], q["te_1"], along);
        SX strip_2 = between(q["bound_2"], q["te_2"], along);
        auto leg = [&](const SX &start, const SX &end) {
            return trailing_filament(q["point"], start, end, q["speed"]);
        };
        return {{"velocity", bound_filament(q["point"], strip_2, strip_1, q["core_fraction"])
                                 + leg(strip_1, q["te_1"]) + leg(q["te_2"], strip_2)
                                 - leg(q["bound_1"], q["te_1"]) - leg(q["te_2"], q["bound_2"])}};
    }}};

const DefineTwice section_loads_kernel{{
    "section_loads",
    {{"direction"}, {"speed"}, {"cl"}, {"cd"}, {"cm"}, {"velocity", 3}, {"pitch_rate"},
     {"chord"}, {"width"}, {"x", 3}, {"y", 3}, {"z", 3}, {"rho"}, {"viscosity"}},
    {{"with_friction"}, {"with_pitching"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX speed = q["speed"], chord = q["chord"];
        auto [friction_drag, friction_span] = spanwise_friction(
            speed, dot(q["velocity"], q["y"]), chord, q["rho"], q["viscosity"]);
        SX drag = if_else(q["with_friction"], friction_drag, 0);
        SX span = if_else(q["with_friction"], friction_span, 0);
        SX cm = q["cm"] + if_else(q["with_pitching"],
                                  pitching_moment(q["pitch_rate"], chord, speed), 0);
        auto [force, moment] = section_loads(q["direction"], speed, q["cl"], q["cd"] + drag, span,
                                             cm, chord, q["width"], q["x"], q["y"], q["z"],
                                             q["rho"]);
        return {{"cm_flown", cm}, {"friction_drag", drag}, {"friction_span", span},
                {"force", force}, {"moment", moment}};
    }}};

/// A leg from bound vortex to trailing edge and the point at the share `along` of it.
const DefineTwice leg{{
    "leg",
    {{"bound", 3}, {"te", 3}},
    {{"along"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"leg", q["te"] - q["bound"]},
                {"point", between(q["bound"], q["te"], q["along"])}};
    }}};

const DefineTwice leg_force{{
    "leg_force",
    {{"net_circulation"}, {"velocity", 3}, {"leg", 3}, {"rho"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", trailed_force(q["rho"], q["net_circulation"], q["velocity"],
                                        q["leg"])}};
    }}};

/// A panel's span vector times how much of the panel lies within a leg's length of a section;
/// `arc_*` are the arc lengths of the panel's ends, `arc` that of the section and `chord_*` the
/// chords beside it.
const DefineTwice span_about_section{{
    "span_about_section",
    {{"arc_1"}, {"arc_2"}, {"arc"}, {"chord_1"}, {"chord_2"}, {"y", 3}},
    {{"centre_at"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX length = (1 - q["centre_at"]) * 0.5 * (q["chord_1"] + q["chord_2"]);
        SX overlap = fmin(q["arc_2"], q["arc"] + length) - fmax(q["arc_1"], q["arc"] - length);
        return {{"span", fmax(overlap, 0) * q["y"]}};
    }}};

/// The unit vector along the part of `along` square to `normal`, and the length of that part.
const DefineTwice leg_direction{{
    "leg_direction",
    {{"along", 3}, {"normal", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX leg = across(q["along"], q["normal"] / norm(q["normal"]));
        return {{"direction", leg / norm(leg)}, {"length", norm(leg)}};
    }}};

/// Where the ray from `start` along the unit vector `direction` comes closest to the edge between
/// two nodes, which goes on beyond the first where it `is_first` and the second where it
/// `is_last`; how far `ahead` of `start` that is, its `distance` to the ray and to the first node.
const DefineTwice edge_meeting{{
    "edge_meeting",
    {{"start", 3}, {"direction", 3}, {"node_1", 3}, {"node_2", 3}},
    {{"is_first"}, {"is_last"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX edge = q["node_2"] - q["node_1"], from = q["start"] - q["node_1"];
        SX direction = q["direction"], along = dot(edge, direction);
        SX square = sumsqr(edge) - sq(along);
        SX share = if_else(square > 1e-10 * sumsqr(edge),
                           (dot(edge, from) - along * dot(from, direction)) / square, 0);
        share = if_else(q["is_first"], share, fmax(share, 0));
        share = if_else(q["is_last"], share, fmin(share, 1));
        SX point = q["node_1"] + share * edge, ahead = dot(point - q["start"], direction);
        return {{"point", point}, {"ahead", ahead},
                {"distance", norm(q["start"] + ahead * direction - point)},
                {"from_node", share * norm(edge)}, {"length", norm(edge)}};
    }}};

/// The point at the share `along` of a panel's legs, between them as its aerodynamic centre is
/// between the ends of its bound vortex.
const DefineTwice point_between_legs{{
    "point_between_legs",
    {{"aero_centre", 3}, {"bound_1", 3}, {"bound_2", 3}, {"te_1", 3}, {"te_2", 3}},
    {{"along"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX share = norm(q["aero_centre"] - q["bound_2"]) / norm(q["bound_1"] - q["bound_2"]);
        return {{"point", between(between(q["bound_2"], q["te_2"], q["along"]),
                                  between(q["bound_1"], q["te_1"], q["along"]), share)}};
    }}};

/// Where the wake from a point of the trailing edge crosses the plane square to the inflow.
const DefineTwice wake_trace{{
    "wake_trace",
    {{"te", 3}, {"inflow", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"trace", across(q["te"], q["inflow"] / norm(q["inflow"]))}};
    }}};

/// Drag of a panel in the wake of another far downstream, from the traces of both wakes.
const DefineTwice trefftz_share{{
    "trefftz_share",
    {{"own_1", 3}, {"own_2", 3}, {"trace_1", 3}, {"trace_2", 3}, {"inflow", 3},
     {"own_circulation"}, {"circulation"}, {"rho"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX wind = q["inflow"] / norm(q["inflow"]);
        auto swirl = [&](const SX &trace) {
            SX arm = 0.5 * (q["own_1"] + q["own_2"]) - trace;
            return cross(wind, arm) / (2 * casadi::pi * fmax(sumsqr(arm), TINY));
        };
        SX velocity = q["circulation"] * (swirl(q["trace_1"]) - swirl(q["trace_2"]));
        return {{"drag", 0.5 * q["rho"] * q["own_circulation"]
                             * dot(cross(velocity, q["own_1"] - q["own_2"]), wind)}};
    }}};

const DefineTwice twisted_edge{{
    "twisted_edge",
    {{"le", 3}, {"te", 3}, {"before", 3}, {"after", 3}, {"angle"}},
    {{"is_first"}, {"is_last"}},
    [](const Symbols &q) -> std::vector<Output> {
        auto unit = [](const SX &v) { return v / norm(v); };
        SX from_before = if_else(q["is_first"], SX::zeros(3), unit(q["before"] - q["le"]));
        SX to_after = if_else(q["is_last"], SX::zeros(3), unit(q["le"] - q["after"]));
        SX axis = unit(from_before + to_after), chord = q["te"] - q["le"];
        return {{"te", q["le"] + cos(q["angle"]) * chord - sin(q["angle"]) * cross(chord, axis)
                           + (1 - cos(q["angle"])) * dot(axis, chord) * axis}};
    }}};

/// Force on a cable, its drag coefficients those of a cylinder across the flow, `cd`, and
/// along it, `cf`.
const DefineTwice cable_force{{
    "cable_force",
    {{"end_1", 3}, {"end_2", 3}, {"diameter"}, {"inflow", 3}, {"rho"}},
    {{"cd"}, {"cf"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX cable = q["end_2"] - q["end_1"], length = norm(cable), along = cable / length;
        SX speed = norm(q["inflow"]), drag_dir = q["inflow"] / speed;
        SX cosine = dot(drag_dir, along), sine = sqrt(fmax(1 - sq(cosine), 0));
        SX friction = casadi::pi * q["cf"];
        // coefficients on the cylinder's frontal area, lift away from the upwind end
        SX drag = q["cd"] * sine * sine * sine + friction * cosine * cosine * cosine;
        SX lift = q["cd"] * sq(sine) * cosine - friction * sine * sq(cosine);
        return {{"force", 0.5 * q["rho"] * sq(speed) * length * q["diameter"]
                              * (drag * drag_dir - lift * across(along, drag_dir))}};
    }}};

} // namespace
} // namespace vsm
