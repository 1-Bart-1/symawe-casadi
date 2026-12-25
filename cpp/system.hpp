/// A kite system as plain data, a list per kind of component.
///
/// Indices are 0-based positions in the list they point into. Positions are in the world
/// frame (east, north, up) [m].
#pragma once

#include <Eigen/Core>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace symawe {

using Eigen::Vector3d;
using Eigen::Vector4d;

/// Gravity, atmosphere and wind.
struct Environment {
    double g = 9.81;
    Vector3d wind_ground = Vector3d::Zero(); ///< wind vector [m/s] at the reference height
    int profile_law = 0; ///< 0 constant, 1 exponential, 2 logarithmic, 3 exponential-logarithmic
    double h_ref = 6.0;         ///< reference height [m] of the wind profile
    double alpha = 0.08163;     ///< exponent of the exponential wind profile
    double z0 = 0.0002;         ///< surface roughness [m]
    double rho_0 = 1.225;       ///< air density [kg/m^3] at ground level and 15 degC
    double temp_ref = 15.0;     ///< temperature [degC] at the reference height
    double height_ground = 0.0; ///< height [m] of the ground station above sea level
    double cd_tether = 1.1;     ///< drag coefficient of every line
};

struct Point {
    std::string name;
    Vector3d pos = Vector3d::Zero();
    bool fixed = false;
    double extra_mass = 0; ///< [kg] on top of half the mass of each attached line
    double area = 0;       ///< drag area [m^2]
    double drag_coeff = 0;
    Vector3d damping_b = Vector3d::Zero(); ///< [1/s] per wing body axis against the frame
                                           ///< following the wing
    int body = -1; ///< body the point rides rigidly, where it is placed
    int tube = -1; ///< tube whose deflected centreline it rides, where it is placed

    /// Whether the point moves on its own, with a state of its own.
    bool free() const { return !fixed && body < 0 && tube < 0; }
};

/// A straight spring-damper line between two points.
struct Segment {
    std::string name;
    int src, dst;
    double rest_length; ///< [m]; replaced by the pulley or tether the segment belongs to
    double diameter;    ///< [m]
    double density;     ///< [kg/m^3]
    double unit_stiffness; ///< EA [N]
    double unit_damping;   ///< [N s]
    double compression_frac, compression_damping_frac; ///< of both, where it is slack
    bool has_drag = true;

    double cross_section() const { return 0.25 * M_PI * diameter * diameter; }
};

/// Two segments of one rope running over a pulley.
struct Pulley {
    std::string name;
    int first, second;
    double efficiency;
    double damping;          ///< [N s/m]
    double friction_epsilon; ///< [m/s]
};

/// A chain of equal segments whose total rest length is a state.
struct Tether {
    std::string name;
    std::vector<int> segments;
    double length; ///< initial rest length [m]
};

/// A torque-controlled drum reeling one tether.
struct Winch {
    std::string name;
    int tether, point;
    double drum_radius; ///< [m]
    double gear_ratio;
    double inertia;          ///< [kg m^2] seen from the motor
    double coulomb_friction; ///< [N]
    double viscous_friction; ///< [N s/m]
    double friction_epsilon; ///< [rad/s] of the motor
    bool brake = false;
};

/// The wing's aerodynamic panels, tied to the structural points of its struts.
///
/// Refined section `j` lies between struts `strut_left[j]` and `strut_left[j] + 1` at weight
/// `strut_weight[j]` on the left one, shifted by `le_offset_b[j]` and `te_offset_b[j]`. Panel
/// `i` lies between sections `i` and `i + 1`.
struct AeroMesh {
    std::vector<int> strut_le, strut_te; ///< points at the edges of each strut
    std::vector<int> strut_left;
    std::vector<double> strut_weight;
    Eigen::Matrix3Xd le_offset_b, te_offset_b; ///< [m]
    double inflow_le_frac; ///< share of the leading edge in a strut's apparent wind
    std::vector<double> chord_weight; ///< per panel
    std::vector<double> alpha_grid;   ///< angles of attack [rad] the polars are tabulated at
    Eigen::MatrixXd cl, cd, cm;       ///< (panels, angles)
    Vector3d spanwise_b;
    double force_scale;

    int n_panels() const { return chord_weight.size(); }
};

/// The mean of some points, each with its weight.
using WeightedPoints = std::vector<std::pair<int, double>>;

/// A wing of points whose body frame is fitted from weighted point groups.
struct Wing {
    WeightedPoints origin, z_from, z_to, y_from, y_to;
    int base_point; ///< point the frame following the wing turns about
    std::optional<AeroMesh> mesh;
};

/// A rigid body with its centre of mass at its origin and its principal axes along its frame.
struct Body {
    std::string name;
    Vector3d pos;
    Vector4d quat;    ///< body-to-world rotation, scalar first
    double mass;      ///< [kg], without the points riding it
    Vector3d inertia; ///< principal moments of inertia [kg m^2]
    bool fixed = false;
};

/// An inflated tube joining two bodies, a two-node Timoshenko element unstrained in the
/// bodies' initial pose.
struct Tube {
    std::string name;
    int body_a, body_b;
    double axial_stiffness, shear_stiffness;     ///< EA, GA [N]
    double torsion_stiffness, bending_stiffness; ///< GJ, EI [N m^2], the same about both axes
    double shear_coeff;
    double damping; ///< Rayleigh stiffness-proportional damping [s]
};

/// Everything a model is assembled from.
struct KiteSystem {
    Environment environment;
    std::vector<Point> points;
    std::vector<Segment> segments;
    std::vector<Pulley> pulleys;
    std::vector<Tether> tethers;
    std::vector<Winch> winches;
    std::vector<Body> bodies;
    std::vector<Tube> tubes;
    std::optional<Wing> wing;
};

/// The member `member` of every one of `list`.
template <typename Component, typename Value>
auto column(const std::vector<Component> &list, Value Component::*member) {
    using Element = std::conditional_t<std::is_same_v<Value, bool>, char, Value>;
    std::vector<Element> values;
    values.reserve(list.size());
    for (const Component &one : list) values.push_back(one.*member);
    return values;
}

/// Split every line that carries drag and runs over no pulley into `n_parts` segments.
///
/// The new points lie evenly on each line and carry only the line's own mass; each part keeps
/// the line's material, so the chain is as stiff and as heavy as the line it replaces.
void split_lines(KiteSystem &system, int n_parts);

/// Split every tube into `n_parts` elements of equal length.
///
/// The new bodies lie evenly on each tube's chord, turned as its first body. Each takes
/// 1/n_parts of the mean mass of the tube's end bodies, with the inertia of a thin rod of its
/// share of the tube; the elements keep the tube's rigidities, and their Rayleigh damping
/// shrinks with 1/n_parts^2, which keeps the damping ratio of an element's bending mode.
/// Points riding a tube ride the element they lie on.
void split_tubes(KiteSystem &system, int n_parts);

/// Take the wing's frame and aerodynamics off, as a structure document without a wing has it:
/// its points stay, and every segment has line drag.
void remove_wing(KiteSystem &system);

} // namespace symawe
