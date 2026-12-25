"""Vortex systems as arrays, and a little geometry."""

import numpy as np

from . import library


def jit_cross(a, b):
    """Cross product of two vectors, or of the rows of two arrays."""
    return np.cross(a, b)


def jit_norm(value):
    return float(np.linalg.norm(value))


def jit_dot(a, b):
    return float(np.dot(a, b))


def rings_of(bound_point_1, bound_point_2, TE_point_1, TE_point_2, **more):
    return library.Panels(len(bound_point_1), bound_1=bound_point_1, bound_2=bound_point_2,
                          te_1=TE_point_1, te_2=TE_point_2, **more)


def assemble_AIC_matrices(eval_points, bound_point_1, bound_point_2, TE_point_1, TE_point_2,
                          wake_units, wake_speeds, core_radius_fraction,
                          evaluation_point_on_bound, subtract_bound_2D):
    """Velocity (3, points, rings) of the unit circulation of each ring, whose wake leaves along
    `wake_units` at `wake_speeds` [m/s]."""
    rings = library.WHOLE
    if evaluation_point_on_bound:
        rings = library.WITHOUT_BOUND
    elif subtract_bound_2D:
        rings = library.WITHOUT_OWN_2D
    return library.induction(
        rings, eval_points, rings_of(bound_point_1, bound_point_2, TE_point_1, TE_point_2),
        np.asarray(wake_speeds)[:, None] * wake_units, core_radius_fraction)


def assemble_curved_bound_correction_AIC(eval_points, bound_point_1, bound_point_2, TE_point_1,
                                         TE_point_2, chord_dir, chords, va_norm, ac_fraction,
                                         core_radius_fraction, strip_x, strip_w):
    """What to add to the induction (3, panels, panels) of the trailed vortices alone at the
    `eval_points` on the quarter chord for the bound vortex being curved, swept or cut by
    oblique ribs: for each panel that of the wing as it is less that of the wing unrolled onto
    the panel's tangent, the bound vorticity spread along the chord over the stations `strip_x`
    with the weights `strip_w`, which add up to 1 (Li, Gaunaa, Pirrung, Ramos-Garcia and Horcas
    2020)."""
    if not np.isclose(np.sum(strip_w), 1.0):
        raise ValueError("the weights of the strips add up to 1")
    bound_1, bound_2 = library.vectors(bound_point_1), library.vectors(bound_point_2)
    segments = bound_1 - bound_2
    widths = np.linalg.norm(segments, axis=1)
    # the library's panels run from each one's second bound point to the next one's first
    runs_back = len(widths) > 1 and (np.linalg.norm(bound_1[0] - bound_2[1])
                                     < np.linalg.norm(bound_2[0] - bound_1[1]))
    order = slice(None, None, -1) if runs_back else slice(None)
    panels = rings_of(bound_1[order], bound_2[order], library.vectors(TE_point_1)[order],
                      library.vectors(TE_point_2)[order], x=library.vectors(chord_dir)[order],
                      y=(segments / widths[:, None])[order], chord=np.ravel(chords)[order],
                      width=widths[order], aero_centre=library.vectors(eval_points)[order])
    inflow = np.outer(np.ravel(va_norm)[order], [1.0, 0.0, 0.0])
    correction = library.curved_bound_induction(panels, inflow, ac_fraction,
                                                core_radius_fraction, (strip_x, strip_w))
    return np.ascontiguousarray(correction[:, order, order])


def thin_airfoil_strips(n_strips=24):
    """Stations x/c along the chord and weights of the bound vorticity of a thin airfoil,
    sqrt((c - x) / x), at the middles of `n_strips` equal intervals of the angle whose squared
    sine x/c is; the weights add up to 1 and have their centre at the quarter chord."""
    return library.chord_strips(n_strips)


def induced_velocity_at_points(points, bound_point_1, bound_point_2, TE_point_1, TE_point_2,
                               gamma, wake_units, wake_speeds, core_radius_fraction):
    """Velocity (points, 3) of the rings of circulation `gamma`."""
    induction = assemble_AIC_matrices(points, bound_point_1, bound_point_2, TE_point_1,
                                      TE_point_2, wake_units, wake_speeds, core_radius_fraction,
                                      False, False)
    return (induction @ np.asarray(gamma, float)).T


def perpendicular_leg_end_points(bound_nodes, te_nodes, chord_dir, chords, ac_fraction,
                                 direction=None, normals=None):
    """Where legs from the `bound_nodes`, square to the bound vortex or along `direction`, reach
    the trailing edge (Gaunaa, Li and Pirrung, TORQUE 2026, Sec. 3)."""
    bound, te = library.vectors(bound_nodes), library.vectors(te_nodes)
    n = len(np.ravel(chords))
    if bound.shape != (n + 1, 3) or te.shape != (n + 1, 3) or np.shape(chord_dir) != (n, 3):
        raise ValueError("perpendicular_leg_end_points: inconsistent array shapes")
    segments = bound[:-1] - bound[1:]
    widths = np.linalg.norm(segments, axis=1)
    if np.any(widths < 1e-12):
        raise ValueError("repeated bound-vortex nodes")
    panels = rings_of(bound[:-1], bound[1:], te[:-1], te[1:], x=chord_dir,
                      y=segments / widths[:, None], chord=np.ravel(chords), width=widths,
                      z=np.zeros((n, 3)) if normals is None else normals,
                      aero_centre=0.5 * (bound[:-1] + bound[1:]))
    library.turn_legs(panels, te, ac_fraction, 0.5 * (1 + ac_fraction), direction)
    return np.vstack([panels["te_1"], panels["te_2"][-1:]])


def intersect_line_with_plane(x_cp, F_unit, plane_point, plane_normal):
    """Where the line through `x_cp` along `F_unit` meets a plane; None where it is parallel."""
    across = np.dot(plane_normal, F_unit)
    if np.abs(across) < 1e-6:
        return None
    return x_cp + np.dot(plane_normal, plane_point - x_cp) / across * F_unit


def point_in_triangle(pt, v0, v1, v2, tol=1e-8):
    """Whether `pt`, in the plane of the triangle, lies in it."""
    sides = np.column_stack([v1 - v0, v2 - v0])
    square = sides.T @ sides
    if np.abs(np.linalg.det(square)) < 1e-12:
        return False
    s, t = np.linalg.solve(square, sides.T @ (pt - v0))
    return bool(s >= -tol and t >= -tol and s + t <= 1 + tol)


def point_in_quad(pt, corners):
    return (point_in_triangle(pt, corners[0], corners[1], corners[2])
            or point_in_triangle(pt, corners[0], corners[2], corners[3]))
