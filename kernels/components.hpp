/// The physics of a kite system: one function per kind of component.
///
/// Every function takes and returns CasADi expressions and holds nothing but the equations.
/// Vectors are 3x1 columns in the world frame (east, north, up) unless the name ends in `_b`,
/// the wing body frame. Forces are in N, lengths in m, velocities in m/s.
#pragma once

#include <array>
#include <optional>
#include <casadi/casadi.hpp>
#include <stdexcept>

namespace symawe::physics {

using casadi::Slice;
using casadi::SX;

constexpr double SMOOTH_FLOOR = 1e-12;
constexpr double ABS_ZERO = -273.15;
constexpr double DENSITY_HEIGHT = 8550.0;
constexpr double MIN_DISTANCE_SQ = 1e-6; ///< [m^2] a wing's frame keeps from its base
constexpr double MIN_HEADING_LEVER = 1e-3; ///< square of the span's part across the tether
constexpr double OVERHEAD = 1e-6; ///< [m] beside the base within which azimuth is undefined
constexpr double QUAT_NORM_GAIN = 10.0;
constexpr double TUBE_SHEAR_COEFF = 8.0 / 9;
constexpr double MIN_STRAIN = 1e-6; ///< [1/m] a tube's secant rigidity is taken at at least

/// Euclidean norm of `v` that stays differentiable at zero.
inline SX smooth_norm(const SX &v) { return sqrt(sumsqr(v) + SMOOTH_FLOOR * SMOOTH_FLOOR); }

inline SX unit(const SX &v) { return v / smooth_norm(v); }

/// Sign of `x`, smoothed over the width `eps`.
inline SX smooth_sign(const SX &x, const SX &eps) { return x / sqrt(sq(x) + sq(eps)); }

inline SX column(const SX &matrix, int k) { return matrix(Slice(), k); }

/// Whether the flag `flag`, a number, is set.
inline SX is_set(const SX &flag) { return flag > 0.5; }

/// The symmetric matrix of `v` = xx, yy, zz, xy, xz, yz.
inline SX symmetric(const SX &v) {
    return vertcat(horzcat(v(0), v(3), v(4)), horzcat(v(3), v(1), v(5)),
                   horzcat(v(4), v(5), v(2)));
}

/// The part of `v` along the unit vector `axis`.
inline SX along(const SX &v, const SX &axis) { return dot(v, axis) * axis; }

// ---- air --------------------------------------------------------------------------------

/// Air density [kg/m^3] at height `z` [m] of the isothermal atmosphere.
inline SX air_density(const SX &z, const SX &rho_0, const SX &temp_ref, const SX &height_ground) {
    SX rho_zero_temp = (15 - ABS_ZERO) / (temp_ref - ABS_ZERO) * rho_0;
    SX x = -(fmax(z, 0) + height_ground) / DENSITY_HEIGHT;
    return rho_zero_temp * pow(1 + x / 1024, 1024);
}

enum ProfileLaw { CONSTANT, EXPONENTIAL, LOGARITHMIC, EXPONENTIAL_LOGARITHMIC };

/// Wind speed at `height` [m] relative to the ground wind vector, by the number of its profile
/// law.
inline SX wind_factor(const SX &height, const SX &profile_law, const SX &h_ref, const SX &alpha,
                      const SX &z0) {
    SX z = fmax(height, 1.0);
    SX exponential = pow(z / h_ref, alpha), logarithmic = log(z / z0) / log(h_ref / z0);
    return if_else(profile_law == CONSTANT, 1.0, 0)
           + if_else(profile_law == EXPONENTIAL, exponential, 0)
           + if_else(profile_law == LOGARITHMIC, logarithmic, 0)
           + if_else(profile_law == EXPONENTIAL_LOGARITHMIC, 2 * logarithmic - exponential, 0);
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
    SX stiffness = if_else(taut, 1, compression_frac) * unit_stiffness / rest_length;
    SX damping = if_else(taut, 1, compression_damping_frac) * unit_damping / rest_length;
    return stiffness * (length - rest_length) + damping * extension_rate;
}

/// Tension [N] of a line whose elastic force at its strain is `force`, over its rest length.
inline SX nonlinear_tension(const SX &force, const SX &rest_length, const SX &extension_rate,
                            const SX &unit_damping) {
    return force + unit_damping / rest_length * extension_rate;
}

/// Mass [kg] of a rope of `length` and `diameter`.
inline SX rope_mass(const SX &length, const SX &density, const SX &diameter) {
    return length * density * casadi::pi * sq(diameter / 2);
}

/// Drag [N] of the air flowing across a straight line of `length` and `diameter`.
inline SX segment_drag(const SX &length, const SX &unit_vector, const SX &apparent_wind,
                       const SX &rho, const SX &drag_coeff, const SX &diameter) {
    SX crossflow = apparent_wind - dot(apparent_wind, unit_vector) * unit_vector;
    return 0.5 * rho * drag_coeff * smooth_norm(apparent_wind) * length * diameter * crossflow;
}

/// Force [N/m] of the air on a metre of line: the drag of the wind's part across it, and the
/// skin friction of its part along it, on the circumference.
inline SX line_air_load(const SX &apparent_wind, const SX &unit_vector, const SX &rho,
                        const SX &drag_coeff, const SX &friction_coeff, const SX &diameter) {
    SX axial = along(apparent_wind, unit_vector), crossflow = apparent_wind - axial;
    return 0.5 * rho * diameter
           * (drag_coeff * smooth_norm(crossflow) * crossflow
              + casadi::pi * friction_coeff * smooth_norm(axial) * axial);
}

/// Tension [N] along the chord of an elastic line that sags as a parabola under the `load` [N]
/// across it: the positive root of T^2 (T - spring_force) = EA (1 + strain) load^2 / 24, with
/// `strain` that of the chord and `spring_force` [N] what it gives a straight line.
inline SX sagged_tension(const SX &strain, const SX &unit_stiffness, const SX &load) {
    constexpr double TINY = 1e-12;
    constexpr int NEWTON_STEPS = 6; // to rounding from this start, which is never below the root
    SX spring_force = unit_stiffness * strain, taut = spring_force > 0;
    SX size = if_else(taut, spring_force, -spring_force) + TINY;
    SX pull = unit_stiffness * (1 + strain) * sq(load) / 24 + TINY * TINY * TINY;
    SX untensioned = pow(pull, 1.0 / 3);
    SX tension = if_else(taut, size + fmin(untensioned, pull / sq(size)),
                         fmin(untensioned, sqrt(pull / size)));
    for (int step = 0; step < NEWTON_STEPS; step++)
        tension -= (sq(tension) * (tension - spring_force) - pull)
                   / (tension * (3 * tension - 2 * spring_force));
    return tension;
}

/// Drag [N] of a lumped body of `area` [m^2] in the `apparent_wind`.
inline SX point_drag(const SX &apparent_wind, const SX &rho, const SX &drag_coeff,
                     const SX &area) {
    return 0.5 * rho * drag_coeff * smooth_norm(apparent_wind) * area * apparent_wind;
}

/// How a point or body may move: not at all, or only along the unit vector `radial`.
struct Confinement {
    SX fix_static, fix_sphere, radial;

    /// What is left of the velocity or acceleration `v`.
    SX of_motion(const SX &v) const {
        return if_else(is_set(fix_static), 0,
                       if_else(is_set(fix_sphere), along(v, radial), v));
    }
    /// What is left of the angular velocity or acceleration `spin`.
    SX of_spin(const SX &spin) const {
        return if_else(is_set(fix_static), 0,
                       if_else(is_set(fix_sphere), spin - along(spin, radial), spin));
    }
};

/// Acceleration [m/s^2] of the rope through a pulley from its two line tensions.
inline SX pulley_acceleration(const SX &tension_1, const SX &tension_2, const SX &pulley_vel,
                              const SX &rope_mass, const SX &efficiency, const SX &damping,
                              const SX &friction_epsilon) {
    SX mean_tension = 0.5 * (tension_1 + tension_2);
    SX friction = smooth_sign(pulley_vel, friction_epsilon) * (1 - efficiency) * mean_tension
                  + damping * pulley_vel;
    return (tension_1 - tension_2 - friction) / rope_mass;
}

/// The drive of a winch: its drum's radius [m], the gear ratio, the inertia [kg m^2] seen from
/// the motor and the friction, whose `friction_epsilon` [rad/s] smooths Coulomb's part around
/// standstill of the motor.
struct Drive {
    SX drum_radius, gear_ratio, inertia, coulomb_friction, viscous_friction, friction_epsilon;

    /// Reel-out [m] per radian of the motor.
    SX ratio() const { return drum_radius / gear_ratio; }
    /// Friction torque [N m] at the motor of a drum reeling out at `reel_vel` [m/s].
    SX friction(const SX &reel_vel) const {
        SX motor_speed = reel_vel / ratio();
        return smooth_sign(motor_speed, friction_epsilon) * coulomb_friction * ratio()
               + viscous_friction * motor_speed * sq(ratio());
    }
    /// The motor torque [N m] that holds the speed `reel_vel` against the tethers' `force` [N].
    SX holding_torque(const SX &force, const SX &reel_vel) const {
        return friction(reel_vel) - ratio() * force;
    }
    /// Reel-out acceleration [m/s^2] under a `torque` [N m] beyond the holding one.
    SX acceleration(const SX &torque) const { return ratio() * torque / inertia; }
};

/// Motor torque [N m], beyond the holding one, of a winch that steers its tethers' `length` [m]
/// to `set_length` through the speed `max_vel` [m/s] at most.
inline SX length_control(const SX &length, const SX &reel_vel, const SX &set_length,
                         const SX &max_vel, const SX &position_gain, const SX &velocity_gain) {
    SX wanted = fmin(fmax(position_gain * (set_length - length), -max_vel), max_vel);
    return velocity_gain * (wanted - reel_vel);
}

// ---- fabric -----------------------------------------------------------------------------

constexpr double FABRIC_SLACK_FRAC = 1e-4; ///< of its taut stiffness that wrinkled fabric keeps
constexpr double FABRIC_TAUT_STRAIN = -1e-11; ///< above which fabric is taut, as where it is cut

/// The lower and the higher principal value of a symmetric 2 x 2 `tensor` = 11, 22, 12.
inline std::array<SX, 2> principal_values(const SX &tensor) {
    SX mean = 0.5 * (tensor(0) + tensor(1));
    SX gap = smooth_norm(vertcat(0.5 * (tensor(0) - tensor(1)), tensor(2)));
    return {mean - gap, mean + gap};
}

/// A flat triangle of fabric that bears tension only, as a membrane of constant strain: its
/// sides at rest are `rest_lengths` [m] from the first corner to the second, from the second to
/// the third and from the third to the first, `stiffness` is Young's modulus times the thickness
/// [N/m] and `damping` the viscosity times the thickness [N s/m].
struct FabricTriangle {
    SX rest_lengths, stiffness, poisson_ratio, damping;

    /// Twice the triangle's area at rest [m^2] and how far along its first side its third
    /// corner lies [m].
    std::array<SX, 2> rest_shape() const {
        SX along = (sq(rest_lengths(0)) + sq(rest_lengths(2)) - sq(rest_lengths(1)))
                   / (2 * rest_lengths(0));
        return {rest_lengths(0) * sqrt(sq(rest_lengths(2)) - sq(along)), along};
    }
    SX rest_area() const { return 0.5 * rest_shape()[0]; }
    /// Green's strain 11, 22, 12 with corners at the columns of `pos`, on axes along the first
    /// side at rest and across it.
    SX strain(const SX &pos) const {
        auto [twice_area, along] = rest_shape();
        SX side = column(pos, 1) - column(pos, 0), to_third = column(pos, 2) - column(pos, 0);
        SX across = (to_third - along / rest_lengths(0) * side) * rest_lengths(0) / twice_area;
        side = side / rest_lengths(0);
        return 0.5 * vertcat(sumsqr(side) - 1, sumsqr(across) - 1, dot(side, across));
    }
    /// Strain energy per area at rest [J/m^2]: that of a plane stress where both principal
    /// stresses pull, of the higher principal strain alone where the fabric wrinkles across it,
    /// and none where it is slack, but for the share that keeps it from collapsing.
    SX energy(const SX &strain) const {
        auto [lower, higher] = principal_values(strain);
        SX trace = strain(0) + strain(1), det = strain(0) * strain(1) - sq(strain(2));
        SX taut = stiffness / (2 * (1 - sq(poisson_ratio)))
                  * (sq(trace) - 2 * (1 - poisson_ratio) * det);
        SX wrinkled = if_else(higher > 0, 0.5 * stiffness * sq(higher), 0);
        SX borne = if_else(lower + poisson_ratio * higher >= FABRIC_TAUT_STRAIN, taut, wrinkled);
        return (1 - FABRIC_SLACK_FRAC) * borne + FABRIC_SLACK_FRAC * taut;
    }
    /// The membrane forces 11, 22, 12 [N/m] at a `strain` that changes at `strain_rate` [1/s].
    SX tension(const SX &strain, const SX &strain_rate) const {
        SX at = SX::sym("strain", 3);
        SX elastic = SX::substitute(SX::gradient(energy(at), at), at, strain);
        return vertcat(elastic(0), elastic(1), 0.5 * elastic(2)) + damping * strain_rate;
    }
    /// How the strain changes with each coordinate of the corners at the columns of `pos`.
    SX strain_slope(const SX &pos) const {
        SX moved = SX::sym("moved", 3, 3);
        return SX::substitute(SX::jacobian(strain(moved), moved), moved, pos);
    }
    /// Forces [N] on the corners, a column each, of the membrane forces `borne` in a triangle
    /// whose strain changes with its corners by `slope`.
    SX corner_forces(const SX &slope, const SX &borne) const {
        SX work = vertcat(borne(0), borne(1), 2 * borne(2));
        return reshape(-rest_area() * mtimes(slope.T(), work), 3, 3);
    }
};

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

/// The frame that follows the wing around its tether base: where the wing is, the angular
/// velocity it turns at [rad/s] and the rate it stretches at [1/s].
struct TetherFrame {
    SX pos, vel, spin, stretch;

    /// Its velocity [m/s] at `where`.
    SX velocity_at(const SX &where) const {
        SX arm = where - pos;
        return vel + cross(spin, arm) + stretch * arm;
    }
};

/// The frame following a wing with the body `axes` turning at `omega_b` [rad/s].
///
/// It turns with the wing's radial motion and its heading rate, and stretches with its distance
/// from the base, but does not follow the wing's pitch and roll.
inline TetherFrame tether_frame(const SX &wing_pos, const SX &wing_vel, const SX &base_pos,
                                const SX &axes, const SX &omega_b) {
    SX radial = wing_pos - base_pos;
    SX radius_sq = fmax(sumsqr(radial), MIN_DISTANCE_SQ);
    SX stretch = dot(radial, wing_vel) / radius_sq;
    SX z = radial / sqrt(radius_sq);
    SX z_rate = (wing_vel - stretch * radial) / sqrt(radius_sq);
    SX span = column(axes, 1), wing_spin = mtimes(axes, omega_b), span_z = dot(span, z);
    SX heading_rate = (dot(wing_spin, z)
                       - span_z * (dot(wing_spin, span) - dot(cross(span, z), z_rate)))
                      / fmax(1 - sq(span_z), MIN_HEADING_LEVER);
    return {wing_pos, wing_vel, cross(radial, wing_vel) / radius_sq + heading_rate * z, stretch};
}

/// Deceleration [m/s^2] of damping `damping_b` [1/s] per body axis against a frame.
inline SX frame_damping(const SX &vel, const SX &frame_vel, const SX &axes,
                        const SX &damping_b) {
    return mtimes(axes, damping_b * mtimes(axes.T(), vel - frame_vel));
}

/// The tangential frame [x y z] at `radial` from the base: z along it, y level towards the
/// north of an eastern kite, x = y x z down the sphere.
inline SX tangential_axes(const SX &radial) {
    SX z = unit(radial), level = vertcat(-radial(1), radial(0), 0);
    SX overhead = fmax(fabs(radial(0)), fabs(radial(1))) < OVERHEAD;
    SX y = if_else(overhead, SX(casadi::DM({0, 1, 0})), level / smooth_norm(level));
    return horzcat(cross(y, z), y, z);
}

/// The angle [rad] of `direction` in the tangential plane, from down the sphere towards the
/// azimuthal direction.
inline SX tangential_angle(const SX &direction, const SX &tangential) {
    return atan2(dot(direction, column(tangential, 1)), dot(direction, column(tangential, 0)));
}

/// The axes [x y z] of a kite seen from its base: z along the tether, x the part of the nose
/// `x_axis` across it.
inline SX view_axes(const SX &radial, const SX &x_axis) {
    SX z = unit(radial), y = unit(cross(z, x_axis));
    return horzcat(cross(y, z), y, z);
}

/// A wing panel between two sections, each a leading and a trailing edge point, in the body
/// frame; `chord_weight` says where along the span the chord is taken.
struct PanelEdges {
    SX le_1, te_1, le_2, te_2, chord_weight;
};

/// Chordwise, spanwise and normal unit vectors, width [m] and chord [m] of a panel, as the vortex
/// step method has them: the span along the quarter chord line, the chordwise axis the part of
/// the chord square to it, the chord the mean length of its sections' chords across the span.
struct PanelAxes {
    SX x, y, z, width, chord;

    explicit PanelAxes(const PanelEdges &p) {
        SX chord_vec = 0.5 * (p.te_1 + p.te_2) - 0.5 * (p.le_1 + p.le_2)
                       + (p.chord_weight - 0.5) * ((p.te_1 - p.te_2) - (p.le_1 - p.le_2));
        SX span_vec = (0.75 * p.le_1 + 0.25 * p.te_1) - (0.75 * p.le_2 + 0.25 * p.te_2);
        width = smooth_norm(span_vec);
        y = span_vec / width;
        auto across = [&](const SX &chord_of) { return chord_of - dot(chord_of, y) * y; };
        x = unit(across(chord_vec));
        z = cross(x, y);
        chord = 0.5 * (smooth_norm(across(p.te_1 - p.le_1)) + smooth_norm(across(p.te_2 - p.le_2)));
    }
};

/// Angle [rad] of a flow with the components `across` and `along` a line, zero in no flow at
/// all, where it has finite derivatives.
inline SX flow_angle(const SX &across, const SX &along) {
    SX still = across * across + along * along < SMOOTH_FLOOR * SMOOTH_FLOOR;
    return atan2(across, along + still);
}

/// Angle of attack [rad] of a wing panel in the `inflow` it sees, body frame.
inline SX panel_angle_of_attack(const PanelAxes &panel, const SX &inflow) {
    return flow_angle(dot(inflow, panel.z), dot(inflow, cross(panel.y, panel.z)));
}

/// The force [N] that a coefficient of 1 stands for on a wing panel in the `inflow`.
inline SX panel_unit_force(const PanelAxes &panel, const SX &inflow, const SX &rho,
                           const SX &force_scale) {
    SX dynamic_pressure = 0.5 * rho * sumsqr(cross(inflow, panel.y));
    return force_scale * panel.width * dynamic_pressure * panel.chord;
}

/// Aerodynamic forces [N] on the leading and trailing edge of a wing panel, body frame.
///
/// The drag is at the angle `direction` [rad] to the chord, along the flow across the span, and
/// the lift square to it, both on the quarter chord, and the pitching moment `cm` is a couple
/// between the two edges. `force_scale` scales all forces.
inline std::array<SX, 2> panel_forces(const PanelAxes &panel, const SX &inflow, const SX &rho,
                                      const SX &direction, const SX &cl, const SX &cd,
                                      const SX &cm, const SX &force_scale) {
    SX drag_dir = cos(direction) * cross(panel.y, panel.z) + sin(direction) * panel.z;
    SX lift_dir = unit(cross(drag_dir, panel.y));
    SX load = panel_unit_force(panel, inflow, rho, force_scale);
    SX force = load * (cl * lift_dir + cd * drag_dir), couple = load * cm * panel.z;
    return {0.75 * force + couple, 0.25 * force - couple};
}

/// Rate [rad/s], positive nose-up, at which a panel turns about its span, from its trailing
/// edge's apparent wind less its leading edge's.
inline SX panel_pitch_rate(const PanelAxes &panel, const SX &inflow_gap) {
    return dot(inflow_gap, panel.z) / panel.chord;
}

/// Moment coefficient about the quarter chord of the flow curved by a panel's `pitch_rate`
/// [rad/s], by thin airfoil theory.
inline SX flow_curvature_moment(const PanelAxes &panel, const SX &inflow, const SX &pitch_rate) {
    SX speed = smooth_norm(cross(inflow, panel.y));
    return -casadi::pi / 4 * pitch_rate * panel.chord / (2 * speed);
}

/// Mass [kg] of the air a panel carries along, moving square to itself, as a flat plate.
inline SX panel_apparent_mass(const PanelAxes &panel, const SX &rho) {
    return rho * casadi::pi * sq(panel.chord / 2) * panel.width;
}

/// Wagner's lag of a wing's circulation, in two states `lag` that follow the angle of attack
/// `alpha` [rad] over the distance flown in half chords, at `rates` b_i and with `gains` A_i:
/// after a step of `alpha` its effect is 1 - sum A_i exp(-b_i s) of the steady one.
struct WagnerLag {
    SX approach; ///< of each state, alpha - b_i lag_i
    SX gains;

    WagnerLag(const SX &alpha, const SX &lag, const SX &gains, const SX &rates)
        : approach(alpha - rates * lag), gains(gains) {}
    SX rate(const SX &speed, const SX &chord) const { return 2 * speed / chord * approach; }
    /// The angle of attack [rad] the circulation still lacks.
    SX deficiency() const { return dot(gains, approach); }
};

/// Signed angle [rad] from `ahead` to `behind` about the unit `axis`.
inline SX hinge_angle(const SX &ahead, const SX &behind, const SX &axis) {
    return atan2(dot(axis, cross(ahead, behind)),
                 dot(ahead, behind) - dot(ahead, axis) * dot(behind, axis));
}

/// Force [N] on a flat plate of an `area` [m^2] in the apparent wind `inflow`, on the axes
/// `chordwise` and `spanwise`: lift by the wind across its span, drag by all of it.
inline SX plate_force(const SX &chordwise, const SX &spanwise, const SX &inflow, const SX &rho,
                      const SX &area, const SX &cl, const SX &cd) {
    SX across = inflow - dot(inflow, spanwise) * spanwise;
    SX lift_dir = unit(cross(across, spanwise)), drag_dir = unit(cross(spanwise, lift_dir));
    return 0.5 * rho * area
           * (sumsqr(across) * cl * lift_dir + sumsqr(inflow) * cd * drag_dir);
}

/// `vector` turned by `angle` [rad] about the unit `axis`.
inline SX turned(const SX &vector, const SX &axis, const SX &angle) {
    return cos(angle) * vector + sin(angle) * cross(axis, vector)
           + (1 - cos(angle)) * dot(axis, vector) * axis;
}

/// A section of a wing that turns about its leading edge along the span: its places in the
/// wing's body frame, untwisted, and how far it has turned [rad], nose up.
struct TwistingSection {
    SX leading_edge, chord, spanwise, angle;

    SX place(const SX &anchor) const {
        return leading_edge + turned(anchor - leading_edge, spanwise, angle);
    }
    /// Velocity of a place that turns with the section at `rate` [rad/s], body frame.
    SX velocity(const SX &anchor, const SX &rate) const {
        return rate * cross(spanwise, place(anchor) - leading_edge);
    }
    /// Moment [N m] that a load at `anchor`, body frame, turns the section with about the place
    /// `moment_frac` along its chord.
    SX moment(const SX &anchor, const SX &load, const SX &moment_frac) const {
        SX along = unit(chord), arm = dot(anchor - leading_edge - moment_frac * chord, along);
        SX normal = turned(cross(along, spanwise), spanwise, angle);
        return -arm * dot(load, normal);
    }
};

/// Angular acceleration [rad/s^2] of a section of a `mass` [kg] spread along its `chord` [m]
/// under a `moment` [N m]. `damping` [1/s] and `stiffness` [N m/rad] resist its turning.
inline SX twist_acceleration(const SX &angle, const SX &rate, const SX &moment, const SX &mass,
                             const SX &chord, const SX &damping, const SX &stiffness) {
    return (moment - stiffness * angle) / (mass * sq(chord) / 3) - damping * rate;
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

/// The inverse of the 3 x 3 matrix `m`, times `v`.
inline SX solved(const SX &m, const SX &v) {
    SX a = column(m, 0), b = column(m, 1), c = column(m, 2), bc = cross(b, c);
    return vertcat(dot(bc, v), dot(cross(c, a), v), dot(cross(a, b), v)) / dot(a, bc);
}

/// Mass [kg], first moment [kg m] and second moment [kg m^2] of a body about its origin, body
/// frame; those of its parts add up.
struct MassMoments {
    SX mass, first, second;

    static MassMoments of_point(const SX &mass, const SX &arm) {
        SX x = arm(0), y = arm(1), z = arm(2);
        return {mass, mass * arm,
                mass * vertcat(sq(y) + sq(z), sq(x) + sq(z), sq(x) + sq(y), -x * y, -x * z,
                               -y * z)};
    }
    MassMoments operator+(const MassMoments &other) const {
        return {mass + other.mass, first + other.first, second + other.second};
    }
};

/// A rigid body in motion: the kinematics of its frame's origin and what its centre of mass
/// makes of them.
struct MovingBody {
    SX rotation, spin, arm; ///< [rad/s] world frame, and [m] from the origin to the centre of mass
    SX com_vel;

    MovingBody(const SX &quat, const SX &vel, const SX &omega_b, const SX &com_offset_b)
        : rotation(quat_rotation(quat)), spin(mtimes(rotation, omega_b)),
          arm(mtimes(rotation, com_offset_b)), com_vel(vel + cross(spin, arm)) {}

    /// Angular acceleration [rad/s^2], body frame, by Euler's equations with the `inertia`
    /// [kg m^2] about the centre of mass.
    SX angular_acceleration(const SX &moment, const SX &inertia) const {
        SX omega_b = mtimes(rotation.T(), spin);
        return solved(inertia, mtimes(rotation.T(), moment)
                                   - cross(omega_b, mtimes(inertia, omega_b)));
    }
    /// The origin's velocity where the centre of mass has `com_vel` and the body turns at `spin`.
    SX origin_velocity(const SX &com_vel, const SX &spin) const {
        return com_vel - cross(spin, arm);
    }
    /// The origin's acceleration where the centre of mass has `com_acc`.
    SX origin_acceleration(const SX &com_acc, const SX &spin_rate) const {
        return com_acc - cross(spin_rate, arm) - cross(spin, cross(spin, arm));
    }
};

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

/// Poses and motions of the two ends of a tube, world frame: positions [m], rotations of the
/// bodies they are on, velocities [m/s] and angular velocities [rad/s].
struct TubeEnds {
    SX pos_a, rot_a, vel_a, spin_a, pos_b, rot_b, vel_b, spin_b;
};

/// Force [N] and moment [N m] on the first and on the second end of a tube.
struct Wrench {
    SX force_a, moment_a, force_b, moment_b;
};

/// How one bending or torsion mode of a tube resists its strain [1/m]: with its `rigidity`
/// [N m^2] at first and, by its softening, up to a moment of the `limit` [N m], which an
/// `ARCTANGENT` law passes by pi/2. A `POWER` law is linear up to the moment `knee`, from where
/// its lack to the limit decays with the `exponent`, at first at `knee_slope` over the
/// curvature of the knee.
struct RigidityLaw {
    enum Softening { NONE, ARCTANGENT, EXPONENTIAL, POWER };
    SX rigidity, softening, limit, knee, exponent, knee_slope;

    /// Of the numbers `s` = softening, limit, knee, exponent, knee_slope.
    RigidityLaw(const SX &rigidity, const SX &s)
        : rigidity(rigidity), softening(s(0)), limit(s(1)), knee(s(2)), exponent(s(3)),
          knee_slope(s(4)) {}

    /// Strain energy [J/m] per length at the positive strain `x`.
    SX energy(const SX &x) const {
        SX lever = rigidity / limit * x;
        SX arctangent = limit * (x * atan2(lever, 1) - log(1 + sq(lever)) / (2 * rigidity / limit));
        SX exponential = limit * (x + limit / rigidity * (exp(-lever) - 1));
        return if_else(softening == POWER, power_energy(x),
                       if_else(softening == EXPONENTIAL, exponential,
                               if_else(softening == ARCTANGENT, arctangent,
                                       rigidity * sq(x) / 2)));
    }
    /// Moment over `strain` [N m^2], positive on both sides of zero.
    SX secant(const SX &strain) const {
        SX x = SX::sym("x"), at = sqrt(sq(strain) + MIN_STRAIN * MIN_STRAIN);
        return SX::substitute(SX::gradient(energy(x), x), x, at) / at;
    }

private:
    SX power_energy(const SX &x) const {
        SX x_knee = knee / rigidity, power = 1 - exponent;
        SX excess = fmax(1 + (x / x_knee - 1) * knee_slope / exponent, 1);
        SX is_log = fabs(power) < 1e-9;
        SX integral =
            if_else(is_log, log(excess), (pow(excess, power) - 1) / if_else(is_log, 1, power));
        SX beyond = knee * x_knee / 2 + limit * (x - x_knee)
                    - (limit - knee) * x_knee * exponent / knee_slope * integral;
        return if_else(x <= x_knee, rigidity * sq(x) / 2, beyond);
    }
};

/// Rest length [m], shear coefficient, stiffnesses EA and GA [N], the laws of torsion and of
/// bending about both axes, and Rayleigh stiffness-proportional damping [s] of a tube.
struct TubeProperties {
    SX rest_length, shear_coeff, axial_stiffness, shear_stiffness;
    RigidityLaw torsion, bending_y, bending_z;
    SX damping;
};

/// The stiffnesses GJ and EI [N m^2] of a tube about both axes, at some strain.
struct TubeRigidities {
    SX torsion, bending_y, bending_z;

    /// Of the undeformed tube.
    explicit TubeRigidities(const TubeProperties &tube)
        : torsion(tube.torsion.rigidity), bending_y(tube.bending_y.rigidity),
          bending_z(tube.bending_z.rigidity) {}
    /// Of the tube with the end rotations [rad] of `shape`.
    TubeRigidities(const TubeProperties &tube, const TubeDeformation &shape) {
        SX strain = (shape.theta_b - shape.theta_a) / tube.rest_length;
        torsion = tube.torsion.secant(strain(0));
        bending_y = tube.bending_y.secant(strain(1));
        bending_z = tube.bending_z.secant(strain(2));
    }
};

/// The wrench of a two-node Timoshenko element, element frame, for its stretch [m] and end
/// rotations [rad].
inline Wrench timoshenko_wrench(const SX &stretch, const SX &theta_a, const SX &theta_b,
                                const TubeProperties &tube, const TubeRigidities &rigidity) {
    SX rest = tube.rest_length, shear = tube.shear_coeff * tube.shear_stiffness;
    /// Moments on both ends and shear force for the end rotations about one axis.
    auto bent = [&](const SX &ei, const SX &a, const SX &b) {
        SX phi = 12 * ei / (shear * sq(rest)), bend = ei / (rest * (1 + phi));
        return std::array<SX, 3>{-bend * ((4 + phi) * a + (2 - phi) * b),
                                 -bend * ((4 + phi) * b + (2 - phi) * a),
                                 6 * bend / rest * (a + b)};
    };
    auto [moment_ay, moment_by, shear_z] = bent(rigidity.bending_y, theta_a(1), theta_b(1));
    auto [moment_az, moment_bz, shear_y] = bent(rigidity.bending_z, theta_a(2), theta_b(2));
    SX twist = rigidity.torsion / rest * (theta_a(0) - theta_b(0));
    SX force_a = vertcat(tube.axial_stiffness * stretch / rest, -shear_y, shear_z);
    return {force_a, vertcat(-twist, moment_ay, moment_az), -force_a,
            vertcat(twist, moment_by, moment_bz)};
}

/// World wrench on the `ends` of a Timoshenko tube: its rigidities acting on its deformation
/// plus the damping times its deformation rate.
inline Wrench tube_loads(const TubeEnds &ends, const TubeDeformation &shape,
                         const TubeProperties &tube, const TubeRigidities &rigidity) {
    SX rel_vel = ends.vel_b - ends.vel_a, e1 = column(shape.axes, 0);
    SX to_element = shape.axes.T();
    SX frame_spin = dot(e1, ends.spin_a) * e1 + cross(e1, rel_vel) / shape.length;
    Wrench elastic = timoshenko_wrench(shape.length - tube.rest_length, shape.theta_a,
                                       shape.theta_b, tube, rigidity);
    Wrench viscous = timoshenko_wrench(tube.damping * dot(rel_vel, e1),
                                       tube.damping * mtimes(to_element, ends.spin_a - frame_spin),
                                       tube.damping * mtimes(to_element, ends.spin_b - frame_spin),
                                       tube, rigidity);
    auto to_world = [&](const SX &e, const SX &v) { return mtimes(shape.axes, e + v); };
    return {to_world(elastic.force_a, viscous.force_a),
            to_world(elastic.moment_a, viscous.moment_a),
            to_world(elastic.force_b, viscous.force_b),
            to_world(elastic.moment_b, viscous.moment_b)};
}

/// The matrix that takes w to `v` x w.
inline SX cross_matrix(const SX &v) {
    return vertcat(horzcat(0, -v(2), v(1)), horzcat(v(2), 0, -v(0)), horzcat(-v(1), v(0), 0));
}

/// World wrench on the `ends` of an element with a strain energy: minus the gradient along the
/// ends' motion. `deformation` of the ends gives the numbers that the energy depends on, which a
/// motion of both ends as one piece leaves alone, and `resistance` of those numbers and of their
/// rates times the damping its derivatives to them.
template <typename Deformation, typename Resistance>
Wrench energy_wrench(const TubeEnds &ends, const SX &damping, Deformation deformation,
                     Resistance resistance) {
    SX motion_b = SX::sym("motion_b", 6), chord = ends.pos_b - ends.pos_a;
    TubeEnds moved = ends;
    moved.pos_b += motion_b(Slice(0, 3));
    moved.rot_b += mtimes(cross_matrix(motion_b(Slice(3, 6))), ends.rot_b);
    SX along_b = SX::substitute(SX::jacobian(deformation(moved), motion_b), motion_b,
                                SX::zeros(6));
    SX by_pos = along_b(Slice(), Slice(0, 3)), by_turn = along_b(Slice(), Slice(3, 6));
    SX rates = mtimes(by_pos, ends.vel_b - ends.vel_a - cross(ends.spin_a, chord))
               + mtimes(by_turn, ends.spin_b - ends.spin_a);
    SX resisted = resistance(deformation(ends), damping * rates);
    SX force_b = -mtimes(by_pos.T(), resisted), moment_b = -mtimes(by_turn.T(), resisted);
    return {-force_b, -moment_b - cross(chord, force_b), force_b, moment_b};
}

/// World wrench on the `ends` of a Timoshenko tube at finite rotations, from its strain energy
/// per length: of its stretch, its twist, its curvatures and, with bending and shear in series,
/// the mean rotations of its ends against its chord.
inline Wrench tube_energy_loads(const TubeEnds &ends, const SX &rest_rot_a, const SX &rest_rot_b,
                                const TubeProperties &tube) {
    SX rest = tube.rest_length;
    auto deformation = [&](const TubeEnds &at) {
        TubeDeformation shape(at.pos_a, at.pos_b, at.rot_a, at.rot_b, rest_rot_a, rest_rot_b);
        return vertcat(shape.length - rest, shape.theta_a, shape.theta_b);
    };
    auto in_series = [&](const RigidityLaw &bending) {
        return 1 / (sq(rest) / (12 * bending.rigidity)
                    + 1 / (tube.shear_coeff * tube.shear_stiffness));
    };
    SX to_strain = SX::zeros(6, 7);
    to_strain(0, 0) = 1 / rest;
    for (int axis = 0; axis < 3; axis++) {
        to_strain(1 + axis, 1 + axis) = -1 / rest, to_strain(1 + axis, 4 + axis) = 1 / rest;
        if (axis) to_strain(3 + axis, 1 + axis) = to_strain(3 + axis, 4 + axis) = 0.5;
    }
    auto resistance = [&](const SX &deformed, const SX &damped) {
        SX strain = mtimes(to_strain, deformed);
        SX rigidity = vertcat(SX(tube.axial_stiffness), tube.torsion.secant(strain(1)),
                              tube.bending_y.secant(strain(2)), tube.bending_z.secant(strain(3)),
                              in_series(tube.bending_y), in_series(tube.bending_z));
        return rest * mtimes(to_strain.T(), rigidity * mtimes(to_strain, deformed + damped));
    };
    return energy_wrench(ends, tube.damping, deformation, resistance);
}

/// Six springs between the ends of a tube: along the first body's axes for the second end's
/// offset [m] from rest, and for the bodies' relative rotation [rad] from rest, `stiffness`
/// [N/m] and [N m/rad], with Rayleigh stiffness-proportional damping [s]. With `laws`, the
/// numbers of a `RigidityLaw` of torsion and of bending, those about the axes soften with their
/// angles.
struct ElasticTube {
    SX stiffness, damping, rest_offset, rest_rotation;
    std::optional<std::array<SX, 2>> laws = {};

    /// The stiffnesses of the springs at a deformation.
    SX secant(const SX &deformed) const {
        if (!laws) return stiffness;
        SX soft = stiffness;
        for (int k = 3; k < 6; k++)
            soft(k) = RigidityLaw(stiffness(k), (*laws)[k > 3]).secant(deformed(k));
        return soft;
    }

    SX deformation(const TubeEnds &ends) const {
        SX to_a = ends.rot_a.T();
        return vertcat(mtimes(to_a, ends.pos_b - ends.pos_a) - rest_offset,
                       rotation_vector(SX::mtimes({rest_rotation.T(), to_a, ends.rot_b})));
    }
    /// World wrench on the `ends`, in small rotations.
    Wrench loads(const TubeEnds &ends) const {
        SX chord = ends.pos_b - ends.pos_a, rest_axes = mtimes(ends.rot_a, rest_rotation);
        SX offset_rate = mtimes(ends.rot_a.T(),
                                ends.vel_b - ends.vel_a - cross(ends.spin_a, chord));
        SX rates = vertcat(offset_rate, mtimes(rest_axes.T(), ends.spin_b - ends.spin_a));
        SX deformed = deformation(ends);
        SX resisted = secant(deformed) * (deformed + damping * rates);
        SX force_b = -mtimes(ends.rot_a, resisted(Slice(0, 3)));
        SX moment_b = -mtimes(rest_axes, resisted(Slice(3, 6)));
        return {-force_b, -moment_b - cross(chord, force_b), force_b, moment_b};
    }
    /// World wrench on the `ends` at finite rotations, from the springs' strain energy.
    Wrench energy_loads(const TubeEnds &ends) const {
        return energy_wrench(
            ends, damping, [&](const TubeEnds &at) { return deformation(at); },
            [&](const SX &deformed, const SX &damped) {
                return secant(deformed) * (deformed + damped);
            });
    }
};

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

/// An inflated tube of a `radius` [m] at a `pressure` [bar] by Breukels' 2011 fits with their
/// constants C1 to C19 in `c`: of the tip force of a cantilever of 1 m, `tip_limit` (1 -
/// exp(-`tip_slope` / `tip_limit` deflection)) up to its `collapse`, and of the torsion moment
/// `torsion_limit` atan(`torsion_scale` twist rate).
struct BreukelsTube {
    SX tip_limit, tip_slope, collapse, torsion_limit, torsion_scale;
    SX axial_stiffness, shear_stiffness, torsion_stiffness, bending_stiffness; ///< at first

    BreukelsTube(const SX &radius, const SX &pressure, const SX &c) {
        SX r = radius, p = pressure;
        tip_limit = (c(0) * r + c(1)) * sq(p) + c(2) * pow(r, 3) + c(3);
        tip_slope = (c(4) * pow(r, 5) + c(5)) * p + c(6) * r + c(7);
        collapse = (c(8) * pow(r, 4) + c(9)) * p + c(10) * sq(r) + c(11);
        torsion_limit = (c(12) * r + c(13)) * p + c(14) * r + c(15);
        torsion_scale = c(16) * pow(r, 4) * log(p) + c(17) * pow(r, 3) + c(18);
        SX area = casadi::pi * sq(r), second_moment = casadi::pi * pow(r, 4) / 4;
        torsion_stiffness = torsion_limit * torsion_scale;
        shear_stiffness = torsion_stiffness / (2 * second_moment) * area;
        bending_stiffness =
            tip_slope / (3 * (1 - tip_slope / (TUBE_SHEAR_COEFF * shear_stiffness)));
        axial_stiffness = bending_stiffness * area / second_moment;
    }
    /// Curvature [1/m] and moment [N m] at the root of the cantilever for its tip's `deflection`,
    /// the shear's share of it taken off.
    std::array<SX, 2> bent(const SX &deflection) const {
        SX moment = tip_limit * (1 - exp(-tip_slope / tip_limit * deflection));
        return {3 * (deflection - moment / (TUBE_SHEAR_COEFF * shear_stiffness)), moment};
    }
};

/// Curvature [1/m] and moment [N m] of a tube of a `radius` [m] at a `pressure` [Pa] whose
/// fabric of `membrane_stiffness` [N/m] is slack over the angle `slack` [rad], by Comer and Levy.
inline std::array<SX, 2> wrinkled_section(const SX &slack, const SX &radius, const SX &pressure,
                                          const SX &membrane_stiffness) {
    SX taut = sin(slack) + (casadi::pi - slack) * cos(slack);
    SX stressed = 2 * casadi::pi - 2 * slack + sin(2 * slack);
    return {casadi::pi * pressure / (2 * membrane_stiffness * taut),
            pressure * pow(radius, 3) / 4 * casadi::pi * stressed / taut};
}

} // namespace symawe::physics
