"""The physics of a kite system: one function per kind of component.

Every function takes and returns CasADi expressions (or numbers) and holds nothing but the
equations. Vectors are 3x1 columns in the world frame (east, north, up) unless the name
ends in `_b`, the wing body frame. Forces are in N, lengths in m, velocities in m/s.
"""

import casadi as ca

SMOOTH_FLOOR = 1e-12
ABS_ZERO = -273.15
DENSITY_HEIGHT = 8550.0


def smooth_norm(v):
    """Euclidean norm of `v` that stays differentiable at zero."""
    return ca.sqrt(ca.sumsqr(v) + SMOOTH_FLOOR**2)


def smooth_sign(x, eps):
    """Sign of `x`, smoothed over the width `eps`."""
    return x / ca.sqrt(x**2 + eps**2)


def air_density(z, rho_0, temp_ref, height_ground):
    """Air density [kg/m^3] at height `z` [m] of the isothermal atmosphere."""
    rho_zero_temp = (15 - ABS_ZERO) / (temp_ref - ABS_ZERO) * rho_0
    x = -(ca.fmax(z, 0) + height_ground) / DENSITY_HEIGHT
    return rho_zero_temp * (1 + x / 1024) ** 1024


def wind_factor(z, profile_law, h_ref, alpha, z0):
    """Wind speed at height `z` [m] relative to the ground wind vector, by profile law.

    `profile_law`: 0 constant, 1 exponential, 2 logarithmic, 3 exponential-logarithmic.
    """
    z = ca.fmax(z, 1.0)
    exponential = (z / h_ref) ** alpha
    logarithmic = ca.log(z / z0) / ca.log(h_ref / z0)
    return {
        0: 1.0,
        1: exponential,
        2: logarithmic,
        3: 2 * logarithmic - exponential,
    }[profile_law]


def segment_tension(length, rest_length, extension_rate, unit_stiffness, unit_damping,
                    compression_frac, compression_damping_frac):
    """Tension [N] of a spring-damper line, positive when pulling its ends together.

    `unit_stiffness` [N] and `unit_damping` [N s] are per unit length (EA and its damping
    twin); in compression both are scaled by their fraction.
    """
    taut = length > rest_length
    stiffness = ca.if_else(taut, 1, compression_frac) * unit_stiffness / length
    damping = ca.if_else(taut, 1, compression_damping_frac) * unit_damping / length
    return stiffness * (length - rest_length) + damping * extension_rate


def segment_drag(length, unit_vector, apparent_wind, rho, drag_coeff, diameter):
    """Drag [N] of the air flowing across a straight line of `length` and `diameter`."""
    crossflow = apparent_wind - ca.dot(apparent_wind, unit_vector) * unit_vector
    return 0.5 * rho * drag_coeff * smooth_norm(apparent_wind) * length * diameter * crossflow


def point_drag(apparent_wind, rho, drag_coeff, area):
    """Drag [N] of a lumped body of `area` [m^2] in the `apparent_wind`."""
    return 0.5 * rho * drag_coeff * smooth_norm(apparent_wind) * area * apparent_wind


def pulley_acceleration(tension_1, tension_2, pulley_vel, rope_mass, efficiency, damping,
                        friction_epsilon):
    """Acceleration [m/s^2] of the rope through a pulley from its two line tensions."""
    mean_tension = 0.5 * (tension_1 + tension_2)
    friction = (smooth_sign(pulley_vel, friction_epsilon) * (1 - efficiency) * mean_tension
                + damping * pulley_vel)
    return (tension_1 - tension_2 - friction) / rope_mass


def winch_acceleration(force, reel_vel, torque, drum_radius, gear_ratio, inertia,
                       coulomb_friction, viscous_friction, friction_epsilon):
    """Reel-out acceleration [m/s^2] of a torque-controlled winch.

    `force` [N] is the tether force on the drum, `torque` [N m] the motor torque and
    `inertia` [kg m^2] is seen from the motor; `friction_epsilon` [rad/s] smooths the
    Coulomb friction around standstill of the motor.
    """
    ratio = drum_radius / gear_ratio
    motor_speed = reel_vel / ratio
    friction = (smooth_sign(motor_speed, friction_epsilon) * coulomb_friction * ratio
                + viscous_friction * motor_speed * ratio**2)
    return ratio * (torque + ratio * force - friction) / inertia


def wing_axes(z_from, z_to, y_from, y_to):
    """Rotation matrix from wing body to world, its columns the body axes.

    z points from `z_from` to `z_to`; x is square to z and the line `y_from` -> `y_to`.
    """
    z_axis = (z_to - z_from) / smooth_norm(z_to - z_from)
    span = (y_to - y_from) / smooth_norm(y_to - y_from)
    x_axis = ca.cross(span, z_axis)
    x_axis = x_axis / smooth_norm(x_axis)
    return ca.horzcat(x_axis, ca.cross(z_axis, x_axis), z_axis)


def body_rate(axes, axes_rate):
    """Angular velocity [rad/s] in the body frame of axes turning at `axes_rate`."""
    x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]
    dx, dy, dz = axes_rate[:, 0], axes_rate[:, 1], axes_rate[:, 2]
    return 0.5 * ca.vertcat(ca.dot(z, dy) - ca.dot(y, dz),
                            ca.dot(x, dz) - ca.dot(z, dx),
                            ca.dot(y, dx) - ca.dot(x, dy))


def tether_frame_velocity(pos, wing_pos, wing_vel, base_pos, axes, omega_b):
    """Velocity [m/s] at `pos` of the frame that follows the wing around its tether base.

    The frame turns with the wing's radial motion and its heading rate, and stretches with
    its distance from the base, but does not follow the wing's pitch and roll.
    """
    radial = wing_pos - base_pos
    radius_sq = ca.sumsqr(radial)
    stretch = ca.dot(radial, wing_vel) / radius_sq
    z = radial / ca.sqrt(radius_sq)
    z_rate = (wing_vel - stretch * radial) / ca.sqrt(radius_sq)
    span = axes[:, 1]
    spin = ca.mtimes(axes, omega_b)
    span_z = ca.dot(span, z)
    heading_rate = ((ca.dot(spin, z) - span_z * (ca.dot(spin, span)
                                                - ca.dot(ca.cross(span, z), z_rate)))
                    / (1 - span_z**2))
    frame_rate = ca.cross(radial, wing_vel) / radius_sq + heading_rate * z
    arm = pos - wing_pos
    return wing_vel + ca.cross(frame_rate, arm) + stretch * arm


def frame_damping(vel, frame_vel, axes, damping_b):
    """Deceleration [m/s^2] of damping `damping_b` [1/s] per body axis against a frame."""
    return ca.mtimes(axes, damping_b * ca.mtimes(axes.T, vel - frame_vel))


def panel_angle_of_attack(le_1, te_1, le_2, te_2, inflow_1, inflow_2, induced_vel,
                          chord_weight):
    """Angle of attack [rad] of a wing panel between two sections, all in the body frame.

    `inflow_*` is the apparent wind at each section, `induced_vel` the wake's induced
    velocity at the panel and `chord_weight` where along the span the chord is taken.
    """
    x, y, z, _, _ = panel_axes(le_1, te_1, le_2, te_2, chord_weight)
    inflow = 0.5 * (inflow_1 + inflow_2) + induced_vel
    return ca.atan2(ca.dot(inflow, z), ca.dot(inflow, ca.cross(y, z)))


def panel_axes(le_1, te_1, le_2, te_2, chord_weight):
    """Chordwise, spanwise and normal unit vectors, width [m] and chord [m] of a panel."""
    chord_vec = (0.5 * (te_1 + te_2) - 0.5 * (le_1 + le_2)
                 + (chord_weight - 0.5) * ((te_1 - te_2) - (le_1 - le_2)))
    span_vec = (0.75 * le_1 + 0.25 * te_1) - (0.75 * le_2 + 0.25 * te_2)
    width = smooth_norm(span_vec)
    x = chord_vec / smooth_norm(chord_vec)
    y = span_vec / width
    normal = ca.cross(x, span_vec)
    z = normal / smooth_norm(normal)
    chord = 0.5 * (smooth_norm(te_1 - le_1) + smooth_norm(te_2 - le_2))
    return x, y, z, width, chord


def panel_forces(le_1, te_1, le_2, te_2, inflow_1, inflow_2, rho_1, rho_2, induced_vel,
                 chord_weight, alpha, cl, cd, cm, spanwise, force_scale):
    """Aerodynamic forces [N] on the leading and trailing edge of a wing panel, body frame.

    The lift and drag act on the quarter chord, and the pitching moment `cm` is a couple
    between the two edges. `spanwise` is the wing's span direction, `force_scale` scales
    all forces.
    """
    x, y, z, width, chord = panel_axes(le_1, te_1, le_2, te_2, chord_weight)
    inflow = 0.5 * (inflow_1 + inflow_2) + induced_vel
    dynamic_pressure = 0.25 * (rho_1 + rho_2) * ca.sumsqr(ca.cross(inflow, y))
    inflow_dir = ca.cos(alpha) * ca.cross(y, z) + ca.sin(alpha) * z
    lift_dir = ca.cross(inflow_dir, y)
    lift_dir = lift_dir / smooth_norm(lift_dir)
    drag_dir = ca.cross(spanwise, lift_dir)
    drag_dir = drag_dir / smooth_norm(drag_dir)
    panel_load = force_scale * width * dynamic_pressure * chord
    force = panel_load * (cl * lift_dir + cd * drag_dir)
    couple = panel_load * cm * z
    return 0.75 * force + couple, 0.25 * force - couple
