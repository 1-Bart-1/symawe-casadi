"""The equations of the Vortex-Step-Method: vortex filaments, panel geometry, section flow
and section forces, as functions of CasADi expressions (or numbers).

Axes follow VortexStepMethod.jl: `x` chordwise, `y` spanwise, `z` normal to both. Vectors are
3x1 columns in any one frame.
"""

import casadi as ca
import numpy as np

OSEEN = 1.25643
AIR_VISCOSITY = 1.48e-5  # [m^2/s] kinematic, sets the wake's viscous core
AERO_CENTRE = 0.25  # chord fraction of the bound vortex
CONTROL_POINT = 0.75  # chord fraction where the circulation is solved


def norm(v):
    return ca.sqrt(ca.sumsqr(v))


def straight_filament(point, start, end, core):
    """Velocity [m/s] at `point` of a unit-circulation vortex from `start` to `end`.

    Inside the core radius `core` [m] the velocity falls linearly to zero on the line.
    """
    r0, r1, r2 = end - start, point - start, point - end
    dist = norm(ca.cross(r1, r0)) / norm(r0)
    axis = r0 / norm(r0)
    radial = r1 - ca.dot(r1, axis) * axis
    to_core = core * radial / ca.fmax(norm(radial), 1e-300)
    outside = biot_savart(r0, r1, r2)
    on_core = dist / core * biot_savart(r0, r1 - radial + to_core, r2 - radial + to_core)
    return ca.if_else(dist > core, outside, ca.if_else(dist < 1e-12 * core, 0, on_core))


def biot_savart(r0, r1, r2):
    """Biot-Savart velocity of a unit-circulation segment `r0`, seen from `r1` and `r2`."""
    r1xr2 = ca.cross(r1, r2)
    return r1xr2 / (4 * np.pi * ca.sumsqr(r1xr2)) * ca.dot(r0, r1 / norm(r1) - r2 / norm(r2))


def bound_filament(point, start, end, core_fraction):
    """`straight_filament` with a core radius of `core_fraction` times its length."""
    return straight_filament(point, start, end, core_fraction * norm(end - start))


def trailing_filament(point, start, end, speed):
    """`straight_filament` with the Lamb-Oseen core a wake at `speed` [m/s] has grown; zero
    on the filament's line."""
    axis = (end - start) / norm(end - start)
    dist = norm(ca.cross(point - start, axis))
    on_line = dist <= 1e-10 * ca.fmax(norm(point - start), norm(end - start))
    return ca.if_else(on_line, 0, straight_filament(point, start, end, oseen_core(dist, speed)))


def oseen_core(dist, speed):
    """Viscous core radius [m] of a wake filament `dist` [m] downstream at `speed` [m/s]."""
    return ca.sqrt(4 * OSEEN * AIR_VISCOSITY * dist / speed)


def wake_filament(point, start, direction, speed, sign):
    """Velocity at `point` of a unit-circulation vortex from `start` to infinity along the
    unit `direction`, circulating with `sign`."""
    r1 = point - start
    radial = r1 - ca.dot(r1, direction) * direction
    dist = norm(radial)
    core = oseen_core(dist, speed)
    on_core = r1 - radial + core * radial / ca.fmax(dist, 1e-300)
    seen_from = ca.if_else(dist > core, r1, on_core)
    r1xd = ca.cross(seen_from, direction)
    velocity = -sign * r1xd / (4 * np.pi * ca.sumsqr(r1xd)) \
        * (1 + ca.dot(seen_from, direction) / norm(seen_from))
    return ca.if_else(dist < 1e-16, 0, ca.if_else(dist < 1e-12 * core, 0, velocity))


def horseshoe(point, bound_1, bound_2, te_1, te_2, wake_dir, speed, core_fraction,
              with_bound):
    """Velocity at `point` of a panel's unit-circulation horseshoe; `with_bound` is 0 to
    leave out its bound filament."""
    return (with_bound * bound_filament(point, bound_2, bound_1, core_fraction)
            + trailing_filament(point, bound_1, te_1, speed)
            + trailing_filament(point, te_2, bound_2, speed)
            + wake_filament(point, te_1, wake_dir, speed, 1)
            + wake_filament(point, te_2, wake_dir, speed, -1))


def section_self_induction(point, bound_1, bound_2):
    """Velocity at `point` of an infinite 2-D vortex along the bound filament, unit
    circulation: what the control point sees of its own panel in a 2-D section."""
    r3 = point - 0.5 * (bound_1 + bound_2)
    axis_x_r3 = ca.cross((bound_1 - bound_2) / norm(bound_1 - bound_2), r3)
    return axis_x_r3 / (2 * np.pi * ca.sumsqr(axis_x_r3))


def panel_geometry(le_1, te_1, le_2, te_2, chord_weight):
    """Axes, width [m], chord [m], aerodynamic centre, control point and bound vortex ends
    of the panel between sections 1 and 2; `chord_weight` is section 1's share of the
    panel's chord line."""
    bound_1 = (1 - AERO_CENTRE) * le_1 + AERO_CENTRE * te_1
    bound_2 = (1 - AERO_CENTRE) * le_2 + AERO_CENTRE * te_2
    span = bound_1 - bound_2
    width = norm(span)
    y = span / width
    across = lambda v: v - ca.dot(v, y) * y
    chord_line = chord_weight * (te_1 - le_1) + (1 - chord_weight) * (te_2 - le_2)
    x = across(chord_line) / norm(across(chord_line))
    z = ca.cross(x, y)
    chord = 0.5 * (norm(across(te_1 - le_1)) + norm(across(te_2 - le_2)))
    le = chord_weight * le_1 + (1 - chord_weight) * le_2
    te = chord_weight * te_1 + (1 - chord_weight) * te_2
    aero_centre = (1 - AERO_CENTRE) * le + AERO_CENTRE * te
    control_point = (1 - CONTROL_POINT) * le + CONTROL_POINT * te
    return x, y, z, width, chord, aero_centre, control_point, bound_1, bound_2


def section_flow(chordwise, normal):
    """Angle of attack [rad] and speed across the span [m/s] of a flow's components along a
    panel's chord and its normal."""
    return ca.atan2(normal, chordwise), ca.sqrt(chordwise**2 + normal**2)


def circulation_update(circulation, speed, chord, cl, relaxation):
    """Circulation [m^2/s] of a section moved by `relaxation` towards what a section of `chord`
    [m] carries at `speed` [m/s] and lift `cl`."""
    return (1 - relaxation) * circulation + relaxation * 0.5 * speed * chord * cl


def chord_weight(width_before, width, width_after, is_first, is_last):
    """Share of a panel's first section in its chord line, from its own and its neighbours'
    widths [m]; a panel at an end has no neighbour there."""
    before, after = width_before / (width_before + width), width / (width + width_after)
    share = ca.if_else(is_first, ca.if_else(is_last, 0.5, after),
                       ca.if_else(is_last, before, 0.25 * (before + after + 1)))
    return 1 - share


def section_forces(alpha_dir, speed, cl, cd, cm, chord, width, x, y, z, rho):
    """Force [N] and pitching moment [Nm] of a panel: magnitudes at the polar's `cl`, `cd`,
    `cm`, drag along the section-plane flow at angle `alpha_dir`, lift across it."""
    flow = ca.cos(alpha_dir) * x + ca.sin(alpha_dir) * z
    flow = flow / norm(flow)
    lift = ca.cross(flow, y)
    lift = lift / norm(lift)
    load = 0.5 * rho * speed**2 * chord * width
    return load * (cl * lift + cd * flow), load * chord * cm * y


def trailed_force(rho, net_circulation, velocity, leg):
    """Kutta-Joukowski force [N] on a section's leg from bound vortex to trailing edge."""
    return rho * net_circulation * ca.cross(velocity, leg)
