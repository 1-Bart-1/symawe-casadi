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


# ---- rigid bodies and inflated tubes -------------------------------------------------------

QUAT_NORM_GAIN = 10.0
TUBE_SHEAR_COEFF = 8 / 9
BREUKELS_2011 = (6582.82, -272.43, 40852.38, 14.31, 271865251.42, 215.93, 14021.79, -589.05,
                 322.55, 0.0239, 5.3833, 0.0461, 1467.0, 40.908, -191.8, 47.406, -17703.0,
                 358.05, 0.0918)


def quat_rotation(q):
    """Rotation matrix of the scalar-first quaternion `q`, which need not be unit."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    s = 2 / (w**2 + x**2 + y**2 + z**2)
    return ca.vertcat(
        ca.horzcat(1 - s * (y**2 + z**2), s * (x * y - z * w), s * (x * z + y * w)),
        ca.horzcat(s * (x * y + z * w), 1 - s * (x**2 + z**2), s * (y * z - x * w)),
        ca.horzcat(s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x**2 + y**2)))


def quat_rate(q, omega_b):
    """Rate of the body-to-world quaternion `q` at body-frame spin `omega_b` [rad/s], drawn
    back to unit norm."""
    w1, w2, w3 = omega_b[0], omega_b[1], omega_b[2]
    spin = ca.vertcat(ca.horzcat(0, -w1, -w2, -w3), ca.horzcat(w1, 0, w3, -w2),
                      ca.horzcat(w2, -w3, 0, w1), ca.horzcat(w3, w2, -w1, 0))
    return 0.5 * ca.mtimes(spin, q) + QUAT_NORM_GAIN * (1 - ca.sumsqr(q)) * q


def body_angular_acceleration(moment_b, omega_b, inertia_b):
    """Euler's equations [rad/s^2] for principal moments of inertia `inertia_b` [kg m^2]."""
    return (moment_b - ca.cross(omega_b, inertia_b * omega_b)) / inertia_b


def element_frame(pos_a, pos_b, y_a):
    """Axes [e1 e2 e3] of a tube element and its length: e1 along the chord, e2 the part of
    body A's y axis `y_a` across it."""
    chord = pos_b - pos_a
    length = smooth_norm(chord)
    e1 = chord / length
    across = y_a - ca.dot(y_a, e1) * e1
    e2 = across / smooth_norm(across)
    return ca.horzcat(e1, e2, ca.cross(e1, e2)), length


def rotation_vector(d):
    """Small-angle rotation vector of the rotation matrix `d`."""
    return 0.5 * ca.vertcat(d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1])


def timoshenko_wrench(stretch, theta_a, theta_b, rest_length, shear_coeff, axial_stiffness,
                      shear_stiffness, torsion_stiffness, bending_stiffness):
    """Forces and moments [N, N m] at both ends of a two-node Timoshenko element, element
    frame, for its stretch [m] and end rotations [rad]; bending is the same about both axes."""
    phi = 12 * bending_stiffness / (shear_coeff * shear_stiffness * rest_length**2)
    bend = bending_stiffness / (rest_length * (1 + phi))
    shear = 6 * bending_stiffness / (rest_length**2 * (1 + phi))
    twist = torsion_stiffness / rest_length * (theta_a[0] - theta_b[0])
    axial = axial_stiffness * stretch / rest_length
    force_a = ca.vertcat(axial, -shear * (theta_a[2] + theta_b[2]),
                         shear * (theta_a[1] + theta_b[1]))
    near = lambda own, other: -bend * ((4 + phi) * own + (2 - phi) * other)
    moment_a = ca.vertcat(-twist, near(theta_a[1], theta_b[1]), near(theta_a[2], theta_b[2]))
    moment_b = ca.vertcat(twist, near(theta_b[1], theta_a[1]), near(theta_b[2], theta_a[2]))
    return force_a, moment_a, -force_a, moment_b


def tube_deformation(pos_a, pos_b, rot_a, rot_b, rest_rot_a, rest_rot_b):
    """Element axes, length [m] and end rotations [rad] of a tube between two bodies;
    `rest_rot_*` is each body's rotation relative to the element at rest."""
    axes, length = element_frame(pos_a, pos_b, rot_a[:, 1])
    rotation = lambda rot, rest: rotation_vector(ca.mtimes([axes.T, rot, rest.T]))
    return axes, length, rotation(rot_a, rest_rot_a), rotation(rot_b, rest_rot_b)


def tube_loads(pos_a, pos_b, vel_a, vel_b, omega_a, omega_b, axes, length, theta_a, theta_b,
               rest_length, shear_coeff, axial_stiffness, shear_stiffness, torsion_stiffness,
               bending_stiffness, damping):
    """World forces and moments [N, N m] a tube puts on its two bodies: the element's
    stiffness acting on its deformation plus `damping` [s] times its deformation rate."""
    rel_vel = vel_b - vel_a
    frame_spin = ca.dot(axes[:, 0], omega_a) * axes[:, 0] + ca.cross(axes[:, 0], rel_vel) / length
    rates = (ca.dot(rel_vel, axes[:, 0]), ca.mtimes(axes.T, omega_a - frame_spin),
             ca.mtimes(axes.T, omega_b - frame_spin))
    rigidities = (rest_length, shear_coeff, axial_stiffness, shear_stiffness, torsion_stiffness,
                  bending_stiffness)
    elastic = timoshenko_wrench(length - rest_length, theta_a, theta_b, *rigidities)
    viscous = timoshenko_wrench(*(damping * rate for rate in rates), *rigidities)
    return tuple(ca.mtimes(axes, e + v) for e, v in zip(elastic, viscous))


def tube_point(pos_a, axes, length, theta_a, theta_b, frac, offset):
    """Position of a point riding the deflected centreline of a tube at chord fraction `frac`,
    with `offset` [m] from it in the element frame (cubic Hermite shape)."""
    n2 = length * (frac - 2 * frac**2 + frac**3)
    n4 = length * (frac**3 - frac**2)
    across = n2 * theta_a[2] + n4 * theta_b[2]
    normal = -(n2 * theta_a[1] + n4 * theta_b[1])
    return (pos_a + frac * length * axes[:, 0] + across * axes[:, 1] + normal * axes[:, 2]
            + ca.mtimes(axes, offset))


def tube_rigidities(diameter, pressure):
    """Axial, shear, torsion and bending stiffness [N, N, N m^2, N m^2] of an inflated tube of
    `diameter` [m] at `pressure` [Pa], Breukels' 2011 fit."""
    c = BREUKELS_2011
    r, p = diameter / 2, pressure / 1e5
    torsion = (((c[12] * r + c[13]) * p + c[14] * r + c[15])
               * (c[16] * r**4 * ca.log(p) + c[17] * r**3 + c[18]))
    area, second_moment = ca.pi * r**2, ca.pi * r**4 / 4
    shear = torsion / (2 * second_moment) * area
    slope = (c[4] * r**5 + c[5]) * p + c[6] * r + c[7]
    bending = slope / (3 * (1 - slope / (TUBE_SHEAR_COEFF * shear)))
    return bending * area / second_moment, shear, torsion, bending
