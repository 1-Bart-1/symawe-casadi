/// The kernels of air, lines, points, pulleys and winches.
#include "components.hpp"
#include "kernel.hpp"

namespace symawe {

using namespace vsm;
namespace {

using namespace physics;

Kernel atmosphere(const std::string &name, ProfileLaw law) {
    return {"atmosphere_" + name,
            {{"pos", 3}},
            {{"wind_ground", 3}, {"h_ref"}, {"alpha"}, {"z0"}, {"rho_0"}, {"temp_ref"},
             {"height_ground"}},
            [law](const Symbols &q) -> std::vector<Output> {
                SX z = q["pos"](2);
                return {{"wind", q["wind_ground"]
                                     * wind_factor(z, law, q["h_ref"], q["alpha"], q["z0"])},
                        {"rho", air_density(z, q["rho_0"], q["temp_ref"], q["height_ground"])}};
            }};
}

const Define constant{atmosphere("constant", CONSTANT)};
const Define exponential{atmosphere("exponential", EXPONENTIAL)};
const Define logarithmic{atmosphere("logarithmic", LOGARITHMIC)};
const Define exponential_logarithmic{
    atmosphere("exponential_logarithmic", EXPONENTIAL_LOGARITHMIC)};

const Define segment{{
    "segment",
    {{"pos_src", 3}, {"pos_dst", 3}, {"vel_src", 3}, {"vel_dst", 3}, {"wind_src", 3},
     {"wind_dst", 3}, {"rest_length"}, {"rest_rate"}},
    {{"unit_stiffness"}, {"unit_damping"}, {"compression_frac"}, {"compression_damping_frac"},
     {"diameter"}, {"drag_coeff"}, {"density"}, {"rho_0"}, {"temp_ref"}, {"height_ground"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX delta = q["pos_dst"] - q["pos_src"], length = smooth_norm(delta);
        SX along = delta / length;
        SX extension_rate = dot(q["vel_dst"] - q["vel_src"], along) - q["rest_rate"];
        SX tension = segment_tension(length, q["rest_length"], extension_rate,
                                     q["unit_stiffness"], q["unit_damping"],
                                     q["compression_frac"], q["compression_damping_frac"]);
        SX rho = air_density(0.5 * (q["pos_src"](2) + q["pos_dst"](2)), q["rho_0"],
                             q["temp_ref"], q["height_ground"]);
        SX apparent_wind = 0.5 * (q["wind_src"] + q["wind_dst"])
                           - 0.5 * (q["vel_src"] + q["vel_dst"]);
        SX drag = segment_drag(length, along, apparent_wind, rho, q["drag_coeff"],
                               q["diameter"]);
        SX mass = q["rest_length"] * q["density"] * casadi::pi * sq(q["diameter"] / 2);
        return {{"tension", tension},
                {"spring", tension * along},
                {"end_drag", 0.5 * drag},
                {"end_mass", 0.5 * mass}};
    }}};

const Define point_load{{
    "point_load",
    {{"vel", 3}, {"wind", 3}, {"rho"}, {"mass"}},
    {{"drag_coeff"}, {"area"}, {"g"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX drag = point_drag(q["wind"] - q["vel"], q["rho"], q["drag_coeff"], q["area"]);
        return {{"load", drag - vertcat(0, 0, q["mass"] * q["g"])}};
    }}};

const Define point_acceleration{{
    "point_acceleration",
    {{"force", 3}, {"mass"}, {"deceleration", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", q["force"] / q["mass"] - q["deceleration"]}};
    }}};

const Define pulley{{
    "pulley",
    {{"tension_1"}, {"tension_2"}, {"pulley_vel"}},
    {{"rope_mass"}, {"efficiency"}, {"damping"}, {"friction_epsilon"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", pulley_acceleration(q["tension_1"], q["tension_2"], q["pulley_vel"],
                                            q["rope_mass"], q["efficiency"], q["damping"],
                                            q["friction_epsilon"])}};
    }}};

const Define winch{{
    "winch",
    {{"pull", 3}, {"reel_vel"}, {"torque"}},
    {{"drum_radius"}, {"gear_ratio"}, {"inertia"}, {"coulomb_friction"}, {"viscous_friction"},
     {"friction_epsilon"}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", winch_acceleration(smooth_norm(q["pull"]), q["reel_vel"], q["torque"],
                                           q["drum_radius"], q["gear_ratio"], q["inertia"],
                                           q["coulomb_friction"], q["viscous_friction"],
                                           q["friction_epsilon"])}};
    }}};

} // namespace
} // namespace symawe
