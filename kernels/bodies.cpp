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

const std::vector<Quantity> TUBE_REST = {{"anchor_a", 3}, {"anchor_b", 3}, {"rest_rot_a", 9},
                                         {"rest_rot_b", 9}, {"rest_length"}};
const std::vector<Quantity> TUBE_STIFFNESS = {
    {"axial_stiffness"}, {"shear_stiffness"}, {"torsion_stiffness"}, {"bending_stiffness_y"},
    {"bending_stiffness_z"}, {"damping"}};

/// The ends of a tube at their anchors on the two bodies, and the arms to those.
struct AnchoredTube {
    TubeEnds ends;
    SX arm_a, arm_b;

    explicit AnchoredTube(const Symbols &q) {
        SX rot_a = quat_rotation(q["quat_a"]), rot_b = quat_rotation(q["quat_b"]);
        SX spin_a = mtimes(rot_a, q["omega_b_a"]), spin_b = mtimes(rot_b, q["omega_b_b"]);
        arm_a = mtimes(rot_a, q["anchor_a"]), arm_b = mtimes(rot_b, q["anchor_b"]);
        ends = {q["pos_a"] + arm_a, rot_a, q["vel_a"] + cross(spin_a, arm_a), spin_a,
                q["pos_b"] + arm_b, rot_b, q["vel_b"] + cross(spin_b, arm_b), spin_b};
    }
    TubeDeformation shape(const Symbols &q) const {
        return {ends.pos_a, ends.pos_b, ends.rot_a, ends.rot_b, q.square("rest_rot_a"),
                q.square("rest_rot_b")};
    }
};

/// The kernel of a tube: `loads` gives the wrench on its ends, and the kernel its force on the
/// bodies and its moment about their origins.
struct DefineTube {
    DefineTube(const std::string &name, const std::vector<Quantity> &constants,
               Wrench (*loads)(const Symbols &, const AnchoredTube &)) {
        Define{{name, tube_ends(TUBE_STIFFNESS), constants,
                [loads](const Symbols &q) -> std::vector<Output> {
                    AnchoredTube tube(q);
                    Wrench at = loads(q, tube);
                    return {{"force_a", at.force_a},
                            {"moment_a", at.moment_a + cross(tube.arm_a, at.force_a)},
                            {"force_b", at.force_b},
                            {"moment_b", at.moment_b + cross(tube.arm_b, at.force_b)}};
                }}};
    }
};

/// The constants of a Timoshenko tube, `more` of its laws included.
std::vector<Quantity> with_rest(std::vector<Quantity> more) {
    more.insert(more.begin(), TUBE_REST.begin(), TUBE_REST.end());
    return more;
}

TubeProperties properties_of(const Symbols &q, const SX &torsion_law, const SX &bending_law) {
    return {q["rest_length"], q["shear_coeff"], q["axial_stiffness"], q["shear_stiffness"],
            {q["torsion_stiffness"], torsion_law},
            {q["bending_stiffness_y"], bending_law},
            {q["bending_stiffness_z"], bending_law},
            q["damping"]};
}

const DefineTube tube("tube", with_rest({{"shear_coeff"}}),
                      [](const Symbols &q, const AnchoredTube &tube) {
                          TubeProperties properties =
                              properties_of(q, SX::zeros(5), SX::zeros(5));
                          return tube_loads(tube.ends, tube.shape(q), properties,
                                            TubeRigidities(properties));
                      });
const std::vector<Quantity> SOFT_TUBE =
    with_rest({{"shear_coeff"}, {"torsion_law", 5}, {"bending_law", 5}});
const DefineTube soft_tube("soft_tube", SOFT_TUBE,
                           [](const Symbols &q, const AnchoredTube &tube) {
                               TubeDeformation shape = tube.shape(q);
                               TubeProperties properties =
                                   properties_of(q, q["torsion_law"], q["bending_law"]);
                               return tube_loads(tube.ends, shape, properties,
                                                 TubeRigidities(properties, shape));
                           });
const DefineTube energy_tube("energy_tube", SOFT_TUBE,
                             [](const Symbols &q, const AnchoredTube &tube) {
                                 return tube_energy_loads(
                                     tube.ends, q.square("rest_rot_a"), q.square("rest_rot_b"),
                                     properties_of(q, q["torsion_law"], q["bending_law"]));
                             });

const std::vector<Quantity> ELASTIC_TUBE = {{"anchor_a", 3}, {"anchor_b", 3},
                                            {"rest_origin_offset", 3}, {"rest_rotation", 9}};

/// The springs of a tube whose second body's origin is at rest at `rest_origin_offset` [m] of
/// the first's, in its axes.
ElasticTube elastic(const Symbols &q) {
    SX rest_rotation = q.square("rest_rotation");
    return {vertcat(q["axial_stiffness"], q["shear_stiffness"], q["shear_stiffness"],
                    q["torsion_stiffness"], q["bending_stiffness_y"], q["bending_stiffness_z"]),
            q["damping"],
            q["rest_origin_offset"] + mtimes(rest_rotation, q["anchor_b"]) - q["anchor_a"],
            rest_rotation};
}

/// Those whose springs about the axes soften.
ElasticTube soft_elastic(const Symbols &q) {
    ElasticTube tube = elastic(q);
    tube.laws = {q["torsion_law"], q["bending_law"]};
    return tube;
}

std::vector<Quantity> with_laws(std::vector<Quantity> constants) {
    constants.insert(constants.end(), {{"torsion_law", 5}, {"bending_law", 5}});
    return constants;
}

const DefineTube elastic_tube("elastic_tube", ELASTIC_TUBE,
                              [](const Symbols &q, const AnchoredTube &tube) {
                                  return elastic(q).loads(tube.ends);
                              });
const DefineTube elastic_energy_tube("elastic_energy_tube", ELASTIC_TUBE,
                                     [](const Symbols &q, const AnchoredTube &tube) {
                                         return elastic(q).energy_loads(tube.ends);
                                     });
const DefineTube soft_elastic_tube("soft_elastic_tube", with_laws(ELASTIC_TUBE),
                                   [](const Symbols &q, const AnchoredTube &tube) {
                                       return soft_elastic(q).loads(tube.ends);
                                   });
const DefineTube soft_elastic_energy_tube("soft_elastic_energy_tube", with_laws(ELASTIC_TUBE),
                                          [](const Symbols &q, const AnchoredTube &tube) {
                                              return soft_elastic(q).energy_loads(tube.ends);
                                          });

/// Position [m] and velocity [m/s] of a point riding a body or a tube.
struct Riding {
    SX pos, vel;
};

Riding on_tube(const Symbols &q) {
    AnchoredTube tube(q);
    const TubeEnds &ends = tube.ends;
    SX frac = q["frac"], pos = tube_point(ends.pos_a, tube.shape(q), frac, q["offset"]);
    SX vel_a = ends.vel_a + cross(ends.spin_a, pos - ends.pos_a);
    SX vel_b = ends.vel_b + cross(ends.spin_b, pos - ends.pos_b);
    return {pos, (1 - frac) * vel_a + frac * vel_b};
}

Riding on_body(const Symbols &q) {
    SX rotation = quat_rotation(q["quat"]), arm = mtimes(rotation, q["anchor"]);
    return {q["body_pos"] + arm, rigid_velocity(arm, q["body_vel"], rotation, q["omega_b"])};
}

/// The kernel of a rider's place, and the one of its acceleration, whose inputs are the state
/// `states` and, their names ending in `_rate`, its rates.
struct DefineRider {
    DefineRider(const std::string &name, const std::vector<Quantity> &states,
                const std::vector<Quantity> &constants, Riding (*riding)(const Symbols &)) {
        Define{{name, states, constants, [riding](const Symbols &q) -> std::vector<Output> {
                    Riding at = riding(q);
                    return {{"pos", at.pos}, {"vel", at.vel}};
                }}};
        std::vector<Quantity> all = states;
        for (const Quantity &state : states) all.push_back({state.name + "_rate", state.size});
        Define{{name + "_acc", all, constants,
                [riding, states](const Symbols &q) -> std::vector<Output> {
                    SX x, rate;
                    for (const Quantity &state : states) {
                        x = vertcat(x, q[state.name]);
                        rate = vertcat(rate, q[state.name + "_rate"]);
                    }
                    return {{"acc", SX::jtimes(riding(q).vel, x, rate)}};
                }}};
    }
};

const DefineRider tube_point_kernels("tube_point", tube_ends({}),
                                     {{"anchor_a", 3}, {"anchor_b", 3}, {"rest_rot_a", 9},
                                      {"rest_rot_b", 9}, {"frac"}, {"offset", 3}},
                                     on_tube);
const DefineRider body_point_kernels(
    "body_point", {{"body_pos", 3}, {"body_vel", 3}, {"quat", 4}, {"omega_b", 3}},
    {{"anchor", 3}}, on_body);

const std::vector<Quantity> SECTION = {{"leading_edge", 3}, {"chord", 3}, {"spanwise", 3}};

TwistingSection section_of(const Symbols &q) {
    return {q["leading_edge"], q["chord"], q["spanwise"], q["angle"]};
}

/// A point riding a section that turns on its body.
Riding on_section(const Symbols &q) {
    TwistingSection section = section_of(q);
    SX rotation = quat_rotation(q["quat"]), arm = mtimes(rotation, section.place(q["anchor"]));
    return {q["body_pos"] + arm,
            rigid_velocity(arm, q["body_vel"], rotation, q["omega_b"])
                + mtimes(rotation, section.velocity(q["anchor"], q["turn_rate"]))};
}

std::vector<Quantity> with_anchor(std::vector<Quantity> constants) {
    constants.push_back({"anchor", 3});
    return constants;
}

const DefineRider section_point_kernels(
    "section_point", {{"body_pos", 3}, {"body_vel", 3}, {"quat", 4}, {"omega_b", 3}, {"angle"},
                      {"turn_rate"}},
    with_anchor(SECTION), on_section);

const Define section_angle{{
    "section_angle", {{"twist"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX most = casadi::pi / 2;
        return {{"angle", fmin(fmax(q["twist"], -most), most)}};
    }}};

/// The moment on a section by the load of a point of it, less the point's weight, which the
/// whole wing falls with.
const Define section_moment{{
    "section_moment",
    {{"force", 3}, {"mass"}, {"g"}, {"quat", 4}, {"angle"}, {"moment_frac"}},
    with_anchor(SECTION),
    [](const Symbols &q) -> std::vector<Output> {
        SX load = q["force"] + vertcat(0, 0, q["mass"] * q["g"]);
        SX load_b = mtimes(quat_rotation(q["quat"]).T(), load);
        return {{"moment", section_of(q).moment(q["anchor"], load_b, q["moment_frac"])}};
    }}};

/// The moment on a section of a force on one of its points in the body frame.
const Define section_air_moment{{
    "section_air_moment", {{"force_b", 3}, {"angle"}, {"moment_frac"}}, with_anchor(SECTION),
    [](const Symbols &q) -> std::vector<Output> {
        return {{"moment", section_of(q).moment(q["anchor"], q["force_b"], q["moment_frac"])}};
    }}};

const Define section_twist{{
    "section_twist",
    {{"angle"}, {"turn_rate"}, {"moment"}, {"carried_mass"}, {"mass"}, {"damping"},
     {"stiffness"}},
    {{"chord", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", twist_acceleration(q["angle"], q["turn_rate"], q["moment"],
                                           q["carried_mass"] + q["mass"], norm_2(q["chord"]),
                                           q["damping"], q["stiffness"])}};
    }}};

/// A rider's load on its body and what it adds to the body's inertia against translation: its
/// apparent mass and, riding a tube between two bodies, its mass. Of a rider at `tube_frac` of a
/// tube the body at `tube_end` 0 or 1 takes the part it is near to, of any other all.
const Define rider_load{{
    "rider_load",
    {{"pos", 3}, {"body_pos", 3}, {"force", 3}, {"mass"}, {"apparent_mass"}},
    {{"on_tube"}, {"tube_end"}, {"tube_frac"}, {"on_station"}, {"turned_by_stations"}},
    [](const Symbols &q) -> std::vector<Output> {
        SX far = q["on_tube"] * q["tube_frac"], at_end = q["tube_end"];
        SX share = at_end * far + (1 - at_end) * (1 - far), force = share * q["force"];
        SX turns = 1 - q["on_station"] * (1 - q["turned_by_stations"]);
        return {{"force", force},
                {"moment", turns * cross(q["pos"] - q["body_pos"], force)},
                {"apparent_mass", share * (q["apparent_mass"] + q["on_tube"] * q["mass"])}};
    }}};

const Define rider_mass{{
    "rider_mass",
    {{"mass"}},
    {{"anchor", 3}},
    [](const Symbols &q) -> std::vector<Output> {
        MassMoments moments = MassMoments::of_point(q["mass"], q["anchor"]);
        return {{"mass", moments.mass}, {"first", moments.first}, {"second", moments.second}};
    }}};

/// A body with what rides it.
MassMoments whole_body(const Symbols &q) {
    MassMoments own = MassMoments::of_point(q["mass"], q["com_offset"]);
    own.second += q["inertia"];
    return own + MassMoments{q["carried_mass"], q["carried_first"], q["carried_second"]};
}

/// What moves a body: its loads about its origin, the mass it carries and its own parameters.
/// Its damping acts against a frame following the wing, given by its motion at `frame_pos`, or
/// where it follows none against its own axes standing still.
const Define body_rates{{
    "body_rates",
    {{"pos", 3}, {"vel", 3}, {"quat", 4}, {"omega_b", 3}, {"force", 3}, {"moment", 3},
     {"carried_mass"}, {"carried_first", 3}, {"carried_second", 6}, {"carried_apparent_mass"},
     {"frame_pos", 3}, {"frame_vel", 3}, {"frame_spin", 3}, {"frame_stretch"},
     {"frame_axes", 9}, {"mass"}, {"inertia", 6}, {"com_offset", 3}, {"apparent_mass"},
     {"external_force", 3}, {"external_force_b", 3}, {"external_moment_b", 3},
     {"angular_damping", 3}, {"damping_b", 3}, {"damping_w", 3}, {"fix_static"},
     {"fix_sphere"}, {"g"}},
    {{"follows_wing"}},
    [](const Symbols &q) -> std::vector<Output> {
        MassMoments whole = whole_body(q);
        SX com_offset = whole.first / whole.mass;
        SX inertia = symmetric(whole.second
                               - MassMoments::of_point(whole.mass, com_offset).second);
        MovingBody body(q["quat"], q["vel"], q["omega_b"], com_offset);

        SX own_weight = vertcat(0, 0, -q["mass"] * q["g"]);
        SX at_com = q["external_force"] + mtimes(body.rotation, q["external_force_b"]);
        SX moment = q["moment"] + mtimes(body.rotation, q["external_moment_b"])
                    + cross(mtimes(body.rotation, q["com_offset"]), own_weight)
                    - cross(body.arm, q["force"] + own_weight);
        SX force = q["force"] + own_weight + at_com;

        SX com = q["pos"] + body.arm, follows = q["follows_wing"];
        TetherFrame frame{q["frame_pos"], q["frame_vel"], q["frame_spin"], q["frame_stretch"]};
        SX axes = follows * q.square("frame_axes") + (1 - follows) * body.rotation;
        SX com_acc =
            force / (whole.mass + q["apparent_mass"] + q["carried_apparent_mass"])
            - q["damping_w"] * body.com_vel
            - frame_damping(body.com_vel, follows * frame.velocity_at(com), axes,
                            q["damping_b"]);
        SX slip_b = mtimes(body.rotation.T(), body.spin - follows * frame.spin);
        SX omega_rate = body.angular_acceleration(moment, inertia)
                        - q["angular_damping"] * slip_b;

        Confinement confined{q["fix_static"], q["fix_sphere"], unit(com)};
        SX spin = confined.of_spin(body.spin);
        SX spin_rate = confined.of_spin(mtimes(body.rotation, omega_rate));
        SX held = if_else(is_set(q["fix_static"]), 0, 1);
        return {{"vel", body.origin_velocity(confined.of_motion(body.com_vel), spin)},
                {"acc", held * body.origin_acceleration(confined.of_motion(com_acc), spin_rate)},
                {"quat_rate", held * quat_rate(q["quat"], mtimes(body.rotation.T(), spin))},
                {"omega_rate", mtimes(body.rotation.T(), spin_rate)}};
    }}};

/// The mass [kg] of a body with what rides it, its centre [m] and its inertia about that
/// [kg m^2], body frame.
const Define body_mass{{
    "body_mass",
    {{"carried_mass"}, {"carried_first", 3}, {"carried_second", 6}, {"mass"}, {"inertia", 6},
     {"com_offset", 3}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        MassMoments whole = whole_body(q);
        SX com_offset = whole.first / whole.mass;
        return {{"mass", whole.mass},
                {"com_offset", com_offset},
                {"inertia", whole.second - MassMoments::of_point(whole.mass, com_offset).second}};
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
                {"rest_rot_b", mtimes(element.axes.T(), rot_b)},
                {"rest_offset", mtimes(rot_a.T(), q["pos_b"] - q["pos_a"])},
                {"rest_rotation", mtimes(rot_a.T(), rot_b)}};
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

// ---- the laws of inflated tubes ---------------------------------------------------------

const Define breukels_tube{{
    "breukels_tube",
    {{"radius"}, {"pressure"}, {"constants", 19}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        BreukelsTube tube(q["radius"], q["pressure"], q["constants"]);
        return {{"axial_stiffness", tube.axial_stiffness},
                {"shear_stiffness", tube.shear_stiffness},
                {"torsion_stiffness", tube.torsion_stiffness},
                {"bending_stiffness", tube.bending_stiffness},
                {"torsion_limit", tube.torsion_limit},
                {"tip_limit", tube.tip_limit},
                {"collapse", tube.collapse}};
    },
    Derivatives::NEVER_TAKEN}};

const Define breukels_bending{{
    "breukels_bending",
    {{"deflection"}, {"radius"}, {"pressure"}, {"constants", 19}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        BreukelsTube tube(q["radius"], q["pressure"], q["constants"]);
        auto [curvature, moment] = tube.bent(q["deflection"]);
        return {{"curvature", curvature}, {"moment", moment}};
    },
    Derivatives::NEVER_TAKEN}};

const Define wrinkled_bending{{
    "wrinkled_bending",
    {{"slack"}, {"radius"}, {"pressure"}, {"membrane_stiffness"}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        auto [curvature, moment] = wrinkled_section(q["slack"], q["radius"], q["pressure"],
                                                    q["membrane_stiffness"]);
        return {{"curvature", curvature}, {"moment", moment}};
    },
    Derivatives::NEVER_TAKEN}};

const Define law_moment{{
    "law_moment",
    {{"strain"}, {"rigidity"}, {"law", 5}},
    {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"moment",
                 RigidityLaw(q["rigidity"], q["law"]).secant(q["strain"]) * q["strain"]}};
    },
    Derivatives::NEVER_TAKEN}};

} // namespace
} // namespace symawe
