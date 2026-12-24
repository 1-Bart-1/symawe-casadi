/// The physics of a kite system: one function per kind of component.
///
/// Every function takes and returns CasADi expressions and holds nothing but the equations.
/// Vectors are 3x1 columns in the world frame (east, north, up) unless the name ends in `_b`,
/// the wing body frame. Forces are in N, lengths in m, velocities in m/s.
#pragma once

#include <array>
#include <casadi/casadi.hpp>
#include <stdexcept>

namespace symawe::physics {

using casadi::Slice;
using casadi::SX;

constexpr double SMOOTH_FLOOR = 1e-12;
constexpr double ABS_ZERO = -273.15;
constexpr double DENSITY_HEIGHT = 8550.0;
constexpr double QUAT_NORM_GAIN = 10.0;
constexpr double TUBE_SHEAR_COEFF = 8.0 / 9;

/// Euclidean norm of `v` that stays differentiable at zero.
inline SX smooth_norm(const SX &v) { return sqrt(sumsqr(v) + SMOOTH_FLOOR * SMOOTH_FLOOR); }

inline SX unit(const SX &v) { return v / smooth_norm(v); }

/// Sign of `x`, smoothed over the width `eps`.
inline SX smooth_sign(const SX &x, const SX &eps) { return x / sqrt(sq(x) + sq(eps)); }

inline SX column(const SX &matrix, int k) { return matrix(Slice(), k); }

// ---- air --------------------------------------------------------------------------------

/// Air density [kg/m^3] at height `z` [m] of the isothermal atmosphere.
inline SX air_density(const SX &z, const SX &rho_0, const SX &temp_ref, const SX &height_ground) {
    SX rho_zero_temp = (15 - ABS_ZERO) / (temp_ref - ABS_ZERO) * rho_0;
    SX x = -(fmax(z, 0) + height_ground) / DENSITY_HEIGHT;
    return rho_zero_temp * pow(1 + x / 1024, 1024);
}

enum ProfileLaw { CONSTANT, EXPONENTIAL, LOGARITHMIC, EXPONENTIAL_LOGARITHMIC, N_PROFILE_LAWS };

/// Wind speed at `height` [m] relative to the ground wind vector, by profile law.
inline SX wind_factor(const SX &height, int profile_law, const SX &h_ref, const SX &alpha,
                      const SX &z0) {
    SX z = fmax(height, 1.0);
    SX exponential = pow(z / h_ref, alpha), logarithmic = log(z / z0) / log(h_ref / z0);
    switch (profile_law) {
    case CONSTANT: return 1.0;
    case EXPONENTIAL: return exponential;
    case LOGARITHMIC: return logarithmic;
    case EXPONENTIAL_LOGARITHMIC: return 2 * logarithmic - exponential;
    }
    throw std::invalid_argument("unknown wind profile law");
}

// ---- lines, points and winches ----------------------------------------------------------

/// Tension [N] of a spring-damper line, positive when pulling its ends together.
///
/// `unit_stiffness` [N] and `unit_damping` [N s] are per unit length (EA and its damping
/// twin); in compression both are scaled by their fraction.
inline SX segment_tension(const SX &length, const SX &rest_length, const SX &extension_rate,
                          const SX &unit_stiffness, const SX &unit_damping,
                          const SX &compression_frac, const SX &compression_damping_frac) {
    SX taut = length > rest_length;
    SX stiffness = if_else(taut, 1, compression_frac) * unit_stiffness / length;
    SX damping = if_else(taut, 1, compression_damping_frac) * unit_damping / length;
    return stiffness * (length - rest_length) + damping * extension_rate;
}

/// Drag [N] of the air flowing across a straight line of `length` and `diameter`.
inline SX segment_drag(const SX &length, const SX &unit_vector, const SX &apparent_wind,
                       const SX &rho, const SX &drag_coeff, const SX &diameter) {
    SX crossflow = apparent_wind - dot(apparent_wind, unit_vector) * unit_vector;
    return 0.5 * rho * drag_coeff * smooth_norm(apparent_wind) * length * diameter * crossflow;
}

/// Drag [N] of a lumped body of `area` [m^2] in the `apparent_wind`.
inline SX point_drag(const SX &apparent_wind, const SX &rho, const SX &drag_coeff,
                     const SX &area) {
    return 0.5 * rho * drag_coeff * smooth_norm(apparent_wind) * area * apparent_wind;
}

/// Acceleration [m/s^2] of the rope through a pulley from its two line tensions.
inline SX pulley_acceleration(const SX &tension_1, const SX &tension_2, const SX &pulley_vel,
                              const SX &rope_mass, const SX &efficiency, const SX &damping,
                              const SX &friction_epsilon) {
    SX mean_tension = 0.5 * (tension_1 + tension_2);
    SX friction = smooth_sign(pulley_vel, friction_epsilon) * (1 - efficiency) * mean_tension
                  + damping * pulley_vel;
    return (tension_1 - tension_2 - friction) / rope_mass;
}

/// Reel-out acceleration [m/s^2] of a torque-controlled winch.
///
/// `force` [N] is the tether force on the drum, `torque` [N m] the motor torque and `inertia`
/// [kg m^2] is seen from the motor; `friction_epsilon` [rad/s] smooths the Coulomb friction
/// around standstill of the motor.
inline SX winch_acceleration(const SX &force, const SX &reel_vel, const SX &torque,
                             const SX &drum_radius, const SX &gear_ratio, const SX &inertia,
                             const SX &coulomb_friction, const SX &viscous_friction,
                             const SX &friction_epsilon) {
    SX ratio = drum_radius / gear_ratio, motor_speed = reel_vel / ratio;
    SX friction = smooth_sign(motor_speed, friction_epsilon) * coulomb_friction * ratio
                  + viscous_friction * motor_speed * sq(ratio);
    return ratio * (torque + ratio * force - friction) / inertia;
}

// ---- the wing ---------------------------------------------------------------------------

/// Rotation matrix from wing body to world, its columns the body axes.
///
/// z points from `z_from` to `z_to`; x is square to z and the line `y_from` -> `y_to`.
inline SX wing_axes(const SX &z_from, const SX &z_to, const SX &y_from, const SX &y_to) {
    SX z_axis = unit(z_to - z_from);
    SX x_axis = unit(cross(unit(y_to - y_from), z_axis));
    return horzcat(x_axis, cross(z_axis, x_axis), z_axis);
}

/// Angular velocity [rad/s] in the body frame of axes turning at `axes_rate`.
inline SX body_rate(const SX &axes, const SX &axes_rate) {
    SX x = column(axes, 0), y = column(axes, 1), z = column(axes, 2);
    SX dx = column(axes_rate, 0), dy = column(axes_rate, 1), dz = column(axes_rate, 2);
    return 0.5 * vertcat(dot(z, dy) - dot(y, dz), dot(x, dz) - dot(z, dx),
                         dot(y, dx) - dot(x, dy));
}

/// Velocity [m/s] at `pos` of the frame that follows the wing around its tether base.
///
/// The frame turns with the wing's radial motion and its heading rate, and stretches with its
/// distance from the base, but does not follow the wing's pitch and roll.
inline SX tether_frame_velocity(const SX &pos, const SX &wing_pos, const SX &wing_vel,
                                const SX &base_pos, const SX &axes, const SX &omega_b) {
    SX radial = wing_pos - base_pos;
    SX radius_sq = sumsqr(radial);
    SX stretch = dot(radial, wing_vel) / radius_sq;
    SX z = radial / sqrt(radius_sq);
    SX z_rate = (wing_vel - stretch * radial) / sqrt(radius_sq);
    SX span = column(axes, 1), spin = mtimes(axes, omega_b), span_z = dot(span, z);
    SX heading_rate =
        (dot(spin, z) - span_z * (dot(spin, span) - dot(cross(span, z), z_rate)))
        / (1 - sq(span_z));
    SX frame_rate = cross(radial, wing_vel) / radius_sq + heading_rate * z;
    SX arm = pos - wing_pos;
    return wing_vel + cross(frame_rate, arm) + stretch * arm;
}

/// Deceleration [m/s^2] of damping `damping_b` [1/s] per body axis against a frame.
inline SX frame_damping(const SX &vel, const SX &frame_vel, const SX &axes,
                        const SX &damping_b) {
    return mtimes(axes, damping_b * mtimes(axes.T(), vel - frame_vel));
}

/// A wing panel between two sections, each a leading and a trailing edge point, in the body
/// frame; `chord_weight` says where along the span the chord is taken.
struct PanelEdges {
    SX le_1, te_1, le_2, te_2, chord_weight;
};

/// Chordwise, spanwise and normal unit vectors, width [m] and chord [m] of a panel.
struct PanelAxes {
    SX x, y, z, width, chord;

    explicit PanelAxes(const PanelEdges &p) {
        SX chord_vec = 0.5 * (p.te_1 + p.te_2) - 0.5 * (p.le_1 + p.le_2)
                       + (p.chord_weight - 0.5) * ((p.te_1 - p.te_2) - (p.le_1 - p.le_2));
        SX span_vec = (0.75 * p.le_1 + 0.25 * p.te_1) - (0.75 * p.le_2 + 0.25 * p.te_2);
        width = smooth_norm(span_vec);
        x = unit(chord_vec);
        y = span_vec / width;
        z = unit(cross(x, span_vec));
        chord = 0.5 * (smooth_norm(p.te_1 - p.le_1) + smooth_norm(p.te_2 - p.le_2));
    }
};

/// Angle of attack [rad] of a wing panel in the `inflow` it sees, body frame.
inline SX panel_angle_of_attack(const PanelAxes &panel, const SX &inflow) {
    return atan2(dot(inflow, panel.z), dot(inflow, cross(panel.y, panel.z)));
}

/// Aerodynamic forces [N] on the leading and trailing edge of a wing panel, body frame.
///
/// The lift and drag act on the quarter chord, and the pitching moment `cm` is a couple
/// between the two edges. `spanwise` is the wing's span direction, `force_scale` scales all
/// forces.
inline std::array<SX, 2> panel_forces(const PanelAxes &panel, const SX &inflow, const SX &rho,
                                      const SX &alpha, const SX &cl, const SX &cd, const SX &cm,
                                      const SX &spanwise, const SX &force_scale) {
    SX dynamic_pressure = 0.5 * rho * sumsqr(cross(inflow, panel.y));
    SX inflow_dir = cos(alpha) * cross(panel.y, panel.z) + sin(alpha) * panel.z;
    SX lift_dir = unit(cross(inflow_dir, panel.y));
    SX drag_dir = unit(cross(spanwise, lift_dir));
    SX load = force_scale * panel.width * dynamic_pressure * panel.chord;
    SX force = load * (cl * lift_dir + cd * drag_dir), couple = load * cm * panel.z;
    return {0.75 * force + couple, 0.25 * force - couple};
}

// ---- rigid bodies and inflated tubes ----------------------------------------------------

/// Rotation matrix of the scalar-first quaternion `q`, which need not be unit.
inline SX quat_rotation(const SX &q) {
    SX w = q(0), x = q(1), y = q(2), z = q(3), s = 2 / sumsqr(q);
    return vertcat(
        horzcat(1 - s * (sq(y) + sq(z)), s * (x * y - z * w), s * (x * z + y * w)),
        horzcat(s * (x * y + z * w), 1 - s * (sq(x) + sq(z)), s * (y * z - x * w)),
        horzcat(s * (x * z - y * w), s * (y * z + x * w), 1 - s * (sq(x) + sq(y))));
}

/// The scalar-first quaternion product `p` q.
inline SX quat_product(const SX &p, const SX &q) {
    SX v = p(Slice(1, 4)), w = q(Slice(1, 4)), scalar = p(0), other = q(0);
    return vertcat(scalar * other - dot(v, w), scalar * w + other * v + cross(v, w));
}

/// Rate of the body-to-world quaternion `q` at body-frame spin `omega_b` [rad/s], drawn back
/// to unit norm.
inline SX quat_rate(const SX &q, const SX &omega_b) {
    return 0.5 * quat_product(q, vertcat(0, omega_b)) + QUAT_NORM_GAIN * (1 - sumsqr(q)) * q;
}

/// Velocity [m/s] of the point at `arm` [m] from the origin of a body moving at `vel` and
/// turning at `omega_b` [rad/s] in its own frame.
inline SX rigid_velocity(const SX &arm, const SX &vel, const SX &rotation, const SX &omega_b) {
    return vel + cross(mtimes(rotation, omega_b), arm);
}

/// Euler's equations [rad/s^2] for principal moments of inertia `inertia_b` [kg m^2].
inline SX body_angular_acceleration(const SX &moment_b, const SX &omega_b,
                                    const SX &inertia_b) {
    return (moment_b - cross(omega_b, inertia_b * omega_b)) / inertia_b;
}

/// Axes [e1 e2 e3] of a tube element and its length: e1 along the chord, e2 the part of body
/// A's y axis `y_a` across it.
struct ElementFrame {
    SX axes, length;

    ElementFrame(const SX &pos_a, const SX &pos_b, const SX &y_a) {
        length = smooth_norm(pos_b - pos_a);
        SX e1 = (pos_b - pos_a) / length, e2 = unit(y_a - dot(y_a, e1) * e1);
        axes = horzcat(e1, e2, cross(e1, e2));
    }
};

/// Small-angle rotation vector of the rotation matrix `d`.
inline SX rotation_vector(const SX &d) {
    return 0.5 * vertcat(d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1));
}

/// How a tube element between two bodies is deformed: its axes, length [m] and end rotations
/// [rad]; `rest_rot_*` is each body's rotation relative to the element at rest.
struct TubeDeformation {
    SX axes, length, theta_a, theta_b;

    TubeDeformation(const SX &pos_a, const SX &pos_b, const SX &rot_a, const SX &rot_b,
                    const SX &rest_rot_a, const SX &rest_rot_b) {
        ElementFrame frame(pos_a, pos_b, column(rot_a, 1));
        axes = frame.axes, length = frame.length;
        theta_a = rotation_vector(SX::mtimes({axes.T(), rot_a, rest_rot_a.T()}));
        theta_b = rotation_vector(SX::mtimes({axes.T(), rot_b, rest_rot_b.T()}));
    }
};

/// Rest length [m], shear coefficient, stiffnesses EA [N], GA [N], GJ [N m^2] and EI [N m^2],
/// the same about both axes, and Rayleigh stiffness-proportional damping [s] of a tube.
struct TubeProperties {
    SX rest_length, shear_coeff, axial_stiffness, shear_stiffness, torsion_stiffness,
        bending_stiffness, damping;
};

/// Force [N] and moment [N m] on the first and on the second end of a tube.
struct Wrench {
    SX force_a, moment_a, force_b, moment_b;
};

/// The wrench of a two-node Timoshenko element, element frame, for its stretch [m] and end
/// rotations [rad].
inline Wrench timoshenko_wrench(const SX &stretch, const SX &theta_a, const SX &theta_b,
                                const TubeProperties &tube) {
    SX ei = tube.bending_stiffness, rest = tube.rest_length;
    SX phi = 12 * ei / (tube.shear_coeff * tube.shear_stiffness * sq(rest));
    SX bend = ei / (rest * (1 + phi)), shear = 6 * ei / (sq(rest) * (1 + phi));
    SX twist = tube.torsion_stiffness / rest * (theta_a(0) - theta_b(0));
    SX force_a = vertcat(tube.axial_stiffness * stretch / rest,
                         -shear * (theta_a(2) + theta_b(2)), shear * (theta_a(1) + theta_b(1)));
    auto near = [&](const SX &own, const SX &other) {
        return -bend * ((4 + phi) * own + (2 - phi) * other);
    };
    return {force_a, vertcat(-twist, near(theta_a(1), theta_b(1)), near(theta_a(2), theta_b(2))),
            -force_a, vertcat(twist, near(theta_b(1), theta_a(1)), near(theta_b(2), theta_a(2)))};
}

/// World wrench a tube puts on its two bodies, moving at `vel_*` and turning at `spin_*`
/// [rad/s]: the element's stiffness acting on its deformation plus the damping times its
/// deformation rate.
inline Wrench tube_loads(const SX &vel_a, const SX &vel_b, const SX &spin_a, const SX &spin_b,
                         const TubeDeformation &shape, const TubeProperties &tube) {
    SX rel_vel = vel_b - vel_a, e1 = column(shape.axes, 0), to_element = shape.axes.T();
    SX frame_spin = dot(e1, spin_a) * e1 + cross(e1, rel_vel) / shape.length;
    Wrench elastic = timoshenko_wrench(shape.length - tube.rest_length, shape.theta_a,
                                       shape.theta_b, tube);
    Wrench viscous = timoshenko_wrench(tube.damping * dot(rel_vel, e1),
                                       tube.damping * mtimes(to_element, spin_a - frame_spin),
                                       tube.damping * mtimes(to_element, spin_b - frame_spin),
                                       tube);
    auto to_world = [&](const SX &e, const SX &v) { return mtimes(shape.axes, e + v); };
    return {to_world(elastic.force_a, viscous.force_a),
            to_world(elastic.moment_a, viscous.moment_a),
            to_world(elastic.force_b, viscous.force_b),
            to_world(elastic.moment_b, viscous.moment_b)};
}

/// Position of a point riding the deflected centreline of a tube at chord fraction `frac`,
/// with `offset` [m] from it in the element frame (cubic Hermite shape).
inline SX tube_point(const SX &pos_a, const TubeDeformation &shape, const SX &frac,
                     const SX &offset) {
    SX n2 = shape.length * (frac - 2 * sq(frac) + pow(frac, 3));
    SX n4 = shape.length * (pow(frac, 3) - sq(frac));
    SX deflection = vertcat(frac * shape.length, n2 * shape.theta_a(2) + n4 * shape.theta_b(2),
                            -(n2 * shape.theta_a(1) + n4 * shape.theta_b(1)));
    return pos_a + mtimes(shape.axes, deflection + offset);
}

/// Axial, shear, torsion and bending stiffness [N, N, N m^2, N m^2] of an inflated tube of
/// `diameter` [m] at `pressure` [Pa], by Breukels' 2011 fit with its constants C5 to C8 and
/// C13 to C19 in `c`.
inline SX tube_rigidities(const SX &diameter, const SX &pressure, const SX &c) {
    SX r = diameter / 2, p = pressure / 1e5;
    SX c5 = c(0), c6 = c(1), c7 = c(2), c8 = c(3), c13 = c(4), c14 = c(5), c15 = c(6),
       c16 = c(7), c17 = c(8), c18 = c(9), c19 = c(10);
    SX torsion = ((c13 * r + c14) * p + c15 * r + c16)
                 * (c17 * pow(r, 4) * log(p) + c18 * pow(r, 3) + c19);
    SX area = casadi::pi * sq(r), second_moment = casadi::pi * pow(r, 4) / 4;
    SX shear = torsion / (2 * second_moment) * area;
    SX slope = (c5 * pow(r, 5) + c6) * p + c7 * r + c8;
    SX bending = slope / (3 * (1 - slope / (TUBE_SHEAR_COEFF * shear)));
    return vertcat(bending * area / second_moment, shear, torsion, bending);
}

} // namespace symawe::physics
