/// The kernels of air, lines, points, pulleys and winches.
#include <functional>

#include "components.hpp"
#include "kernel.hpp"

namespace symawe {

using namespace vsm;
namespace {

using namespace physics;

/// What the wind's profile adds to the ground wind at `pos`: nothing by the constant law.
const Define profile_wind{{
    "profile_wind",
    {{"pos", 3}, {"wind_ground", 3}},
    {{"profile_law"}, {"h_ref"}, {"alpha"}, {"z0"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX factor = wind_factor(q["pos"](2), q["profile_law"], q["h_ref"], q["alpha"], q["z0"]);
        return {{"excess", q["wind_ground"] * (factor - 1)}};
    }}};

const Define density{{
    "air_density",
    {{"pos", 3}},
    {{"rho_0"}, {"temp_ref"}, {"height_ground"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"rho", air_density(q["pos"](2), q["rho_0"], q["temp_ref"],
                                    q["height_ground"])}};
    }}};

/// What a segment pulls and weighs, `tension` being its own of the length and extension rate.
std::vector<Output> segment_loads(
    const Symbols &q, const std::function<SX(const SX &length, const SX &rate)> &tension_of) {
    SX delta = q["pos_dst"] - q["pos_src"], length = smooth_norm(delta);
    SX along = delta / length;
    SX tension = q["has_spring"]
                 * tension_of(length, dot(q["vel_dst"] - q["vel_src"], along) - q["rest_rate"]);
    SX rho = air_density(0.5 * (q["pos_src"](2) + q["pos_dst"](2)), q["rho_0"], q["temp_ref"],
                         q["height_ground"]);
    SX apparent_wind = q["wind"] - 0.5 * (q["vel_src"] + q["vel_dst"]);
    SX drag = segment_drag(length, along, apparent_wind, rho, q["has_drag"] * q["cd_tether"],
                           q["diameter"]);
    SX mass = rope_mass(q["rest_length"], q["density"], q["diameter"]);
    return {{"tension", tension},
            {"spring", tension * along},
            {"drag_src", 0.5 * drag},
            {"drag_dst", 0.5 * drag},
            {"end_mass", 0.5 * mass}};
}

std::vector<Quantity> segment_inputs(std::initializer_list<Quantity> of_its_law) {
    std::vector<Quantity> inputs = {{"pos_src", 3}, {"pos_dst", 3}, {"vel_src", 3},
                                    {"vel_dst", 3}, {"wind", 3},    {"rest_length"},
                                    {"rest_rate"},  {"diameter"},   {"density"},
                                    {"cd_tether"},  {"unit_damping"}};
    inputs.insert(inputs.end(), of_its_law);
    return inputs;
}
const std::vector<Quantity> SEGMENT_CONSTANTS = {
    {"has_drag"}, {"has_spring"}, {"rho_0"}, {"temp_ref"}, {"height_ground"}};

const Define segment{{
    "segment",
    segment_inputs({{"unit_stiffness"}, {"compression_frac"}, {"compression_damping_frac"}}),
    SEGMENT_CONSTANTS, [](const Symbols &q) {
        return segment_loads(q, [&](const SX &length, const SX &rate) {
            return segment_tension(length, q["rest_length"], rate, q["unit_stiffness"],
                                   q["unit_damping"], q["compression_frac"],
                                   q["compression_damping_frac"]);
        });
    }}};

/// A segment that sags under the air and its weight, without a state for it. The air's load is
/// integrated along the chord by Simpson's rule and shared by the ends as their levers are. Slack,
/// the line bows with the wind, and its mean square slope to the chord takes from that load.
const Define sagged_segment{{
    "sagged_segment",
    segment_inputs({{"wind_src", 3}, {"wind_dst", 3}, {"unit_stiffness"}, {"friction_coeff"},
                    {"g"}}),
    {{"rho_0"}, {"temp_ref"}, {"height_ground"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX delta = q["pos_dst"] - q["pos_src"], length = smooth_norm(delta);
        SX chord = delta / length;
        SX rho = air_density(0.5 * (q["pos_src"](2) + q["pos_dst"](2)), q["rho_0"],
                             q["temp_ref"], q["height_ground"]);
        auto air_load = [&](const SX &apparent_wind) {
            return line_air_load(apparent_wind, chord, rho, q["cd_tether"], q["friction_coeff"],
                                 q["diameter"]);
        };
        SX share = length / 6 * sq(fmin(1, length / q["rest_length"]));
        SX middle = 2 * air_load(q["wind"] - 0.5 * (q["vel_src"] + q["vel_dst"]));
        SX drag_src = share * (air_load(q["wind_src"] - q["vel_src"]) + middle);
        SX drag_dst = share * (air_load(q["wind_dst"] - q["vel_dst"]) + middle);
        SX mass = rope_mass(q["rest_length"], q["density"], q["diameter"]);
        SX load = drag_src + drag_dst - vertcat(0, 0, mass * q["g"]);
        SX strain = length / q["rest_length"] - 1, stiffness = q["unit_stiffness"];
        SX elastic = sagged_tension(strain, stiffness, smooth_norm(load - along(load, chord)));
        SX stretching = elastic / (3 * elastic - 2 * stiffness * strain);
        SX rate = dot(q["vel_dst"] - q["vel_src"], chord) - q["rest_rate"];
        SX damping = stretching * q["unit_damping"] / q["rest_length"] * rate;
        SX tension = fmax(elastic + damping, 0);
        return {{"tension", tension},
                {"spring", tension * chord},
                {"drag_src", drag_src},
                {"drag_dst", drag_dst},
                {"end_mass", 0.5 * mass}};
    }}};

const Define segment_strain{{
    "segment_strain", {{"pos_src", 3}, {"pos_dst", 3}, {"rest_length"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"strain", smooth_norm(q["pos_dst"] - q["pos_src"]) / q["rest_length"] - 1}};
    }}};

/// The elastic force [N] of a line at its strain, slack included, on the line that its table
/// follows there.
const Define line_of_table{{
    "line_of_table", {{"strain"}, {"force_line", 2}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force", q["force_line"](0) + q["force_line"](1) * q["strain"]}};
    }}};

/// A segment whose elastic `force` [N] a law gives.
const Define segment_of_law{{
    "segment_of_law", segment_inputs({{"force"}}), SEGMENT_CONSTANTS,
    [](const Symbols &q) {
        return segment_loads(q, [&](const SX &, const SX &rate) {
            return nonlinear_tension(q["force"], q["rest_length"], rate, q["unit_damping"]);
        });
    }}};

const Define segment_length{{
    "segment_length", {{"pos_src", 3}, {"pos_dst", 3}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"length", smooth_norm(q["pos_dst"] - q["pos_src"])}};
    }}};

const Define point_load{{
    "point_load",
    {{"vel", 3}, {"wind", 3}, {"rho"}, {"mass"}, {"drag_coeff"}, {"area"},
     {"external_force", 3}, {"g"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX drag = point_drag(q["wind"] - q["vel"], q["rho"], q["drag_coeff"], q["area"]);
        return {{"load", drag + q["external_force"] - vertcat(0, 0, q["mass"] * q["g"])},
                {"drag", drag}};
    }}};

/// The acceleration of a point that moves freely.
const Define point_acceleration{{
    "point_acceleration",
    {{"vel", 3}, {"force", 3}, {"mass"}, {"deceleration", 3}, {"apparent_mass"},
     {"damping_w", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", q["force"] / (q["mass"] + q["apparent_mass"]) - q["deceleration"]
                            - q["damping_w"] * q["vel"]}};
    }}};

/// What confining a point takes from its free velocity and acceleration: nothing of a point
/// that is not confined.
const Define point_confinement{{
    "point_confinement",
    {{"pos", 3}, {"vel", 3}, {"acc", 3}, {"fix_static"}, {"fix_sphere"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        Confinement confined{q["fix_static"], q["fix_sphere"], unit(q["pos"])};
        return {{"vel", confined.of_motion(q["vel"]) - q["vel"]},
                {"acc", confined.of_motion(q["acc"]) - q["acc"]}};
    }}};

/// The speed of a rope or drum behind its brake.
const Define brake{{
    "brake", {{"speed"}, {"brake"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"speed", if_else(is_set(q["brake"]), 0, q["speed"])}};
    }}};

const Define pulley{{
    "pulley",
    {{"tension_1"}, {"tension_2"}, {"pulley_vel"}, {"length"}, {"density"}, {"diameter"},
     {"efficiency"}, {"damping"}, {"friction_epsilon"}, {"brake"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX acc = pulley_acceleration(q["tension_1"], q["tension_2"], q["pulley_vel"],
                                     rope_mass(q["length"], q["density"], q["diameter"]),
                                     q["efficiency"], q["damping"], q["friction_epsilon"]);
        return {{"acc", if_else(is_set(q["brake"]), 0, acc)}};
    }}};

std::vector<Quantity> with_drive(std::vector<Quantity> inputs) {
    for (const char *name : {"drum_radius", "gear_ratio", "inertia", "coulomb_friction",
                             "viscous_friction", "friction_epsilon", "brake",
                             "speed_controlled"})
        inputs.push_back({name});
    return inputs;
}

Drive drive_of(const Symbols &q) {
    return {q["drum_radius"], q["gear_ratio"], q["inertia"], q["coulomb_friction"],
            q["viscous_friction"], q["friction_epsilon"]};
}

/// The acceleration under the motor's `torque` beyond the holding one, unless the winch is
/// braked or keeps its speed.
SX reeling(const Symbols &q, const SX &torque) {
    return if_else(is_set(q["brake"]) || is_set(q["speed_controlled"]), 0,
                   drive_of(q).acceleration(torque));
}

const Define torque_winch{{
    "torque_winch", with_drive({{"pull", 3}, {"reel_vel"}, {"torque"}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        SX holding = drive_of(q).holding_torque(smooth_norm(q["pull"]), q["reel_vel"]);
        return {{"acc", reeling(q, q["torque"] - holding)}};
    }}};

const Define cascaded_length_winch{{
    "cascaded_length_winch",
    with_drive({{"reel_vel"}, {"length"}, {"set_length"}, {"v_max"}, {"position_gain"},
                {"velocity_gain"}}),
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", reeling(q, length_control(q["length"], q["reel_vel"], q["set_length"],
                                                  q["v_max"], q["position_gain"],
                                                  q["velocity_gain"]))}};
    }}};

/// What a winch feels: the force [N] of its tethers, its friction [N m] at the motor and the
/// motor torque [N m] that holds its speed.
const Define winch_load{{
    "winch_load", with_drive({{"pull", 3}, {"reel_vel"}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        SX force = smooth_norm(q["pull"]);
        return {{"force", force},
                {"friction", drive_of(q).friction(q["reel_vel"])},
                {"holding_torque", drive_of(q).holding_torque(force, q["reel_vel"])}};
    }}};

} // namespace
} // namespace symawe
