/// The kernels of the Vortex-Step-Method.
#include "kernel.hpp"
#include "vortex.hpp"

namespace symawe {
namespace {

using namespace vortex;

const std::vector<Quantity> RING = {{"point", 3}, {"bound_1", 3},  {"bound_2", 3}, {"te_1", 3},
                                    {"te_2", 3},  {"wake_dir", 3}, {"speed"}};

Corners corners_of(const Symbols &q) {
    return {q["bound_1"], q["bound_2"], q["te_1"], q["te_2"]};
}

const Define panel_width_kernel{{
    "panel_width",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"width", panel_width(q["le_1"], q["te_1"], q["le_2"], q["te_2"])}};
    }}};

const Define chord_weight_kernel{{
    "chord_weight",
    {{"width_before"}, {"width"}, {"width_after"}},
    {{"is_first"}, {"is_last"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"chord_weight", chord_weight(q["width_before"], q["width"], q["width_after"],
                                              q["is_first"], q["is_last"])}};
    }}};

const Define vortex_panel{{
    "vortex_panel",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}, {"chord_weight"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        PanelGeometry panel(q["le_1"], q["te_1"], q["le_2"], q["te_2"], q["chord_weight"]);
        return {{"x", panel.x}, {"y", panel.y}, {"z", panel.z}, {"chord", panel.chord},
                {"aero_centre", panel.aero_centre}, {"control_point", panel.control_point},
                {"bound_1", panel.bound_1}, {"bound_2", panel.bound_2}};
    }}};

const Define wake{{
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

const Define trailed_velocity{{
    "trailed_velocity", RING, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"velocity",
                 trailed_system(q["point"], corners_of(q), q["wake_dir"], q["speed"])}};
    },
    Derivatives::NEVER_TAKEN}};

const Define self_induction{{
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

const Define section_components{{
    "section_components",
    {{"velocity", 3}, {"x", 3}, {"z", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"chordwise", dot(q["velocity"], q["x"])}, {"normal", dot(q["velocity"], q["z"])}};
    }}};

const Define section_flow_kernel{{
    "section_flow",
    {{"chordwise"}, {"normal"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        auto [alpha, speed] = section_flow(q["chordwise"], q["normal"]);
        return {{"alpha", alpha}, {"speed", speed}};
    }}};

const Define circulation_balance{{
    "circulation_balance",
    {{"circulation"}, {"speed"}, {"chord"}, {"alpha"}, {"lift_line", 2}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX cl = q["lift_line"](0) + q["lift_line"](1) * q["alpha"];
        return {{"balance",
                 section_circulation(q["speed"], q["chord"], cl) - q["circulation"]}};
    }}};

/// What a curved or swept bound vortex adds to the quarter-chord velocity of the trailed
/// system: at the aerodynamic centre `point` of one panel, the actual horseshoe of another
/// less the one of the wing unrolled onto the first panel's tangent `y`, with the bound
/// vorticity at the share `chordwise` of the chord, `weight` of the whole. `arc_*` is the arc
/// length along the span of the ends of the panel seen from (`own`) and of the ring's.
const Define unrolled_difference{{
    "unrolled_difference",
    {{"point", 3}, {"x", 3}, {"y", 3}, {"arc_own_1"}, {"arc_own_2"}, {"arc_1"}, {"arc_2"},
     {"chord"}, {"bound_1", 3}, {"bound_2", 3}, {"te_1", 3}, {"te_2", 3}, {"speed"}},
    {{"core_fraction"}, {"chordwise"}, {"weight"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX point = q["point"], middle = 0.5 * (q["arc_own_1"] + q["arc_own_2"]);
        SX leg = (1 - AERO_CENTRE) * q["chord"] * q["x"];
        SX along = (q["chordwise"] - AERO_CENTRE) / (1 - AERO_CENTRE);
        auto velocity = [&](const Corners &ring) {
            SX strip_1 = ring.bound_1 + along * (ring.te_1 - ring.bound_1);
            SX strip_2 = ring.bound_2 + along * (ring.te_2 - ring.bound_2);
            auto leg_velocity = [&](const SX &start, const SX &end) {
                return trailing_filament(point, start, end, q["speed"]);
            };
            return bound_filament(point, strip_2, strip_1, q["core_fraction"])
                   + leg_velocity(strip_1, ring.te_1) + leg_velocity(ring.te_2, strip_2)
                   - leg_velocity(ring.bound_1, ring.te_1)
                   - leg_velocity(ring.te_2, ring.bound_2);
        };
        SX flat_1 = point - (q["arc_1"] - middle) * q["y"];
        SX flat_2 = point - (q["arc_2"] - middle) * q["y"];
        return {{"velocity", q["weight"] * (velocity(corners_of(q))
                                            - velocity({flat_1, flat_2, flat_1 + leg,
                                                        flat_2 + leg}))}};
    },
    Derivatives::NEVER_TAKEN}};

const Define section_forces_kernel{{
    "section_forces",
    {{"flow", 3}, {"speed"}, {"alpha"}, {"polar_lines", 6}, {"chord"}, {"width"}, {"x", 3},
     {"y", 3}, {"z", 3}},
    {{"rho"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX lines = q["polar_lines"];
        auto coefficient = [&](int k) { return lines(2 * k) + lines(2 * k + 1) * q["alpha"]; };
        auto [force, moment] = section_forces(q["flow"], q["speed"], coefficient(0),
                                              coefficient(1), coefficient(2), q["chord"],
                                              q["width"], q["x"], q["y"], q["z"], q["rho"]);
        return {{"force", force}, {"moment", moment}};
    },
    Derivatives::NEVER_TAKEN}};

/// Where the force on a section's leg from bound vortex to trailing edge acts.
const Define leg_point{{
    "leg_point",
    {{"le", 3}, {"te", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX bound = on_chord(q["le"], q["te"], AERO_CENTRE);
        return {{"leg", q["te"] - bound}, {"point", on_chord(q["le"], q["te"], CONTROL_POINT)}};
    },
    Derivatives::NEVER_TAKEN}};

const Define leg_force{{
    "leg_force",
    {{"net_circulation"}, {"velocity", 3}, {"leg", 3}},
    {{"rho"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", trailed_force(q["rho"], q["net_circulation"], q["velocity"],
                                        q["leg"])}};
    },
    Derivatives::NEVER_TAKEN}};

} // namespace
} // namespace symawe
