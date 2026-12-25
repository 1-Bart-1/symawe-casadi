"""The artificial viscosity written out in numpy, to hold the library's against."""

import numpy as np

STEP = np.deg2rad(0.5)


def laplacian(n):
    """Second differences of the circulation along the span, which vanishes at the tips to
    second order (Li, Gaunaa, Pirrung and Lonbaek, TORQUE 2026, Eq. 15)."""
    second = np.diag(np.full(n, -2.0)) + np.eye(n, k=1) + np.eye(n, k=-1)
    second[0, :2] = second[-1, :-3:-1] = -4.0, 4.0 / 3.0
    return second


def lift_slope(solver, alpha):
    return np.array([(panel.compute_cl(angle + STEP) - panel.compute_cl(angle - STEP))
                     / (2 * STEP) for panel, angle in zip(solver.panels, alpha)])


def is_stalled(solver, alpha):
    return bool(np.any(alpha > solver._panel_stall_angles())
                or np.any(alpha < solver._panel_negative_stall_angles()))


def viscosity(solver, alpha):
    """The factor on the second difference at each panel (the same, Eq. 16)."""
    if not solver.is_with_artificial_viscosity or not is_stalled(solver, alpha):
        return np.zeros(solver.n_panels)
    area = np.sum(solver.width_array * solver.chord_array)
    return np.maximum(0.0, -solver.artificial_viscosity_factor * area
                      * lift_slope(solver, alpha) / solver.width_array**2)


def smoothing(solver, alpha):
    """The matrix that takes the smoothed circulation to what the lift asks for."""
    n = solver.n_panels
    return np.eye(n) - viscosity(solver, alpha)[:, None] * laplacian(n)
