/// The kernels of rigid bodies, inflated tubes and the points riding them.
#include "components.hpp"
#include "kernel.hpp"

namespace symawe {

using namespace vsm;
namespace {

using namespace physics;

std::vector<Quantity> tube_ends(std::vector<Quantity> more) {
    std::vector<Quantity> ends = {{"pos_a", 3}, {"vel_a", 3}, {"quat_a", 4}, {"omega_b_a", 3},
                                  {"pos_b", 3}, {"vel_b", 3}, {"quat_b", 4}, {"omega_b_b", 3}};
    ends.insert(ends.end(), more.begin(), more.end());
    return ends;
}

/// The rotations of a tube's two bodies and its deformation between them.
struct DeformedTube {
    SX rot_a, rot_b;
    TubeDeformation shape;

    explicit DeformedTube(const Symbols &q)
        : rot_a(quat_rotation(q["quat_a"])), rot_b(quat_rotation(q["quat_b"])),
          shape(q["pos_a"], q["pos_b"], rot_a, rot_b, q.square("rest_rot_a"),
                q.square("rest_rot_b")) {}
};

const Define tube{{
    "tube", tube_ends({}),
    {{"rest_rot_a", 9}, {"rest_rot_b", 9}, {"rest_length"}, {"shear_coeff"},
     {"axial_stiffness"}, {"shear_stiffness"}, {"torsion_stiffness"}, {"bending_stiffness"},
     {"damping"}},
    [](const Symbols &q) -> std::vector<Output> {
        TubeProperties properties{q["rest_length"], q["shear_coeff"], q["axial_stiffness"],
                                  q["shear_stiffness"], q["torsion_stiffness"],
                                  q["bending_stiffness"], q["damping"]};
        DeformedTube deformed(q);
        Wrench loads = tube_loads(q["vel_a"], q["vel_b"], mtimes(deformed.rot_a, q["omega_b_a"]),
                                  mtimes(deformed.rot_b, q["omega_b_b"]), deformed.shape,
                                  properties);
        return {{"force_a", loads.force_a}, {"moment_a", loads.moment_a},
                {"force_b", loads.force_b}, {"moment_b", loads.moment_b}};
    }}};

const Define tube_point_kernel{{
    "tube_point", tube_ends({}),
    {{"rest_rot_a", 9}, {"rest_rot_b", 9}, {"frac"}, {"offset", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        DeformedTube deformed(q);
        SX frac = q["frac"], pos = tube_point(q["pos_a"], deformed.shape, frac, q["offset"]);
        SX vel_a = rigid_velocity(pos - q["pos_a"], q["vel_a"], deformed.rot_a, q["omega_b_a"]);
        SX vel_b = rigid_velocity(pos - q["pos_b"], q["vel_b"], deformed.rot_b, q["omega_b_b"]);
        return {{"pos", pos}, {"vel", (1 - frac) * vel_a + frac * vel_b}};
    }}};

const Define body_point{{
    "body_point",
    {{"body_pos", 3}, {"body_vel", 3}, {"quat", 4}, {"omega_b", 3}},
    {{"anchor", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        SX rotation = quat_rotation(q["quat"]), arm = mtimes(rotation, q["anchor"]);
        return {{"pos", q["body_pos"] + arm},
                {"vel", rigid_velocity(arm, q["body_vel"], rotation, q["omega_b"])}};
    }}};

const Define rider_load{{
    "rider_load",
    {{"pos", 3}, {"body_pos", 3}, {"force", 3}, {"mass"}},
    {{"share"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX force = q["share"] * q["force"];
        return {{"force", force},
                {"moment", cross(q["pos"] - q["body_pos"], force)},
                {"mass", q["share"] * q["mass"]}};
    }}};

const Define body_rates{{
    "body_rates",
    {{"vel", 3}, {"quat", 4}, {"omega_b", 3}, {"force", 3}, {"moment", 3}, {"carried_mass"}},
    {{"mass"}, {"inertia", 3}, {"g"}, {"moving"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX moving = q["moving"];
        SX moment_b = mtimes(quat_rotation(q["quat"]).T(), q["moment"]);
        SX net_force = q["force"] - vertcat(0, 0, q["mass"] * q["g"]);
        return {{"vel", moving * q["vel"]},
                {"acc", moving * net_force / (q["mass"] + q["carried_mass"])},
                {"quat_rate", moving * quat_rate(q["quat"], q["omega_b"])},
                {"omega_rate", moving * body_angular_acceleration(moment_b, q["omega_b"],
                                                                  q["inertia"])}};
    }}};

// ---- where things sit as they are placed ------------------------------------------------

const Define placed_tube{{
    "placed_tube",
    {{"pos_a", 3}, {"pos_b", 3}, {"quat_a", 4}, {"quat_b", 4}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX rot_a = quat_rotation(q["quat_a"]), rot_b = quat_rotation(q["quat_b"]);
        ElementFrame element(q["pos_a"], q["pos_b"], column(rot_a, 1));
        return {{"axes", element.axes},
                {"rest_length", element.length},
                {"rest_rot_a", mtimes(element.axes.T(), rot_a)},
                {"rest_rot_b", mtimes(element.axes.T(), rot_b)}};
    },
    Derivatives::NEVER_TAKEN}};

const Define placed_on_body{{
    "placed_on_body",
    {{"pos", 3}, {"body_pos", 3}, {"quat", 4}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"anchor", mtimes(quat_rotation(q["quat"]).T(), q["pos"] - q["body_pos"])}};
    },
    Derivatives::NEVER_TAKEN}};

const Define placed_on_tube{{
    "placed_on_tube",
    {{"pos", 3}, {"pos_a", 3}, {"axes", 9}, {"rest_length"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        SX arm = mtimes(q.square("axes").T(), q["pos"] - q["pos_a"]), length = q["rest_length"];
        SX frac = fmin(fmax(arm(0) / length, 0), 1);
        return {{"frac", frac}, {"offset", arm - vertcat(frac * length, 0, 0)}};
    },
    Derivatives::NEVER_TAKEN}};

const Define tube_law{{
    "tube_law",
    {{"diameter"}, {"pressure"}, {"constants", 11}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"rigidities", tube_rigidities(q["diameter"], q["pressure"], q["constants"])}};
    },
    Derivatives::NEVER_TAKEN}};

} // namespace
} // namespace symawe
