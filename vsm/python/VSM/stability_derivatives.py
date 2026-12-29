"""How the forces and moments on a wing change with the way it flies."""

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .core import library

COEFFICIENTS = ("Cx", "Cy", "Cz", "CMx", "CMy", "CMz")
WAYS = ("alpha", "beta", "p", "q", "r")
# 180 degrees about y, from x rearward and z up to x forward and z down
TO_AIRCRAFT = dict(zip(COEFFICIENTS, (-1, 1, -1, -1, 1, -1)))
WAYS_TO_AIRCRAFT = dict(zip(WAYS, (1, -1, -1, 1, -1)))


def compute_rigid_body_stability_derivatives(
        body_aero, solver, angle_of_attack, side_slip, velocity_magnitude, roll_rate=0.0,
        pitch_rate=0.0, yaw_rate=0.0, reference_point=None, nondimensionalize_rates=True):
    """The derivatives of the coefficients of force and moment of `body_aero`, by names such as
    "dCx_dalpha" and "dCMz_dp", those of the solved flow itself.

    `angle_of_attack` and `side_slip` are in degrees, the speed `velocity_magnitude` in m/s and
    the rates about x, y and z in rad/s; the body turns and has its moments about
    `reference_point`, by default that of the `solver`. Derivatives to angles are per radian;
    those to the rates are to p b / 2V, q c / 2V and r b / 2V with the span b and the mean chord
    c, the projected area over b, or without `nondimensionalize_rates` per rad/s. Raises a
    RuntimeError where the solve does not converge.
    """
    point = solver.reference_point if reference_point is None else reference_point
    area, span, chord = body_aero.references()
    mean_chord = area / span
    _, found, report = library.wing_derivatives(
        body_aero.as_wings(area, chord), solver.wing_settings(point),
        library.Condition(velocity_magnitude, np.deg2rad(angle_of_attack), np.deg2rad(side_slip),
                          (roll_rate, pitch_rate, yaw_rate), point),
        span, mean_chord, np.zeros(body_aero.n_panels))
    if not report.converged:
        raise RuntimeError("the solve did not converge")
    if not nondimensionalize_rates:
        found[:, 2:] *= np.array([span, mean_chord, span]) / (2 * velocity_magnitude)
    return {f"d{coefficient}_d{way}": float(found[row, column])
            for column, way in enumerate(WAYS) for row, coefficient in enumerate(COEFFICIENTS)}


def map_derivatives_to_aircraft_frame(derivatives_vsm: Dict[str, float]) -> Dict[str, float]:
    """The derivatives in a frame with x forward, y right and z down, from those with x rearward,
    y right and z up: 180 degrees about y, which turns the signs of beta, p and r as well."""
    return {f"d{coefficient}_d{way}": sign * own * derivatives_vsm[f"d{coefficient}_d{way}"]
            for coefficient, sign in TO_AIRCRAFT.items() for way, own in WAYS_TO_AIRCRAFT.items()
            if f"d{coefficient}_d{way}" in derivatives_vsm}


def compute_aircraft_frame_coeffs_from_solver(
        body_aero, solver, alpha_rad: float, beta_rad: float, V: float, p: float = 0.0,
        q: float = 0.0, r: float = 0.0, reference_point: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], float, float]:
    """The coefficients of force "CX", "CY", "CZ" and moment "Cl", "Cm", "Cn" at angles [rad] and
    rates [rad/s] in the frame of `map_derivatives_to_aircraft_frame`, the dynamic pressure [Pa]
    and the projected area [m^2]."""
    body_aero.va_initialize(
        Umag=V, angle_of_attack=math.degrees(alpha_rad), side_slip=-math.degrees(beta_rad),
        body_rates=[-p, q, -r], body_axis=np.eye(3),
        reference_point=solver.reference_point if reference_point is None else reference_point)
    results = solver.solve(body_aero)
    load, area = float(results["q_ref"]), float(results["projected_area"])
    found = [results[name] / (load * area) for name in ("Fx", "Fy", "Fz")]
    found += [results[name] for name in ("cmx", "cmy", "cmz")]
    return {name: float(sign * value) for name, sign, value in zip(
        ("CX", "CY", "CZ", "Cl", "Cm", "Cn"), TO_AIRCRAFT.values(), found)}, load, area


def fit_quad_alpha(alpha_vec, y_alpha) -> Tuple[float, float, float]:
    """The factors of alpha^2, alpha and 1 that fit `y_alpha` best, alpha in radians."""
    return tuple(float(factor) for factor in np.polyfit(alpha_vec, y_alpha, 2))


def build_malz_coeff_table_from_solver(
        body_aero, solver, V: float, b: float, c: float,
        alpha_grid_deg: Sequence[float] = tuple(np.linspace(-15, 15, 13)),
        reference_point: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[float, float, float]]:
    """What `fit_quad_alpha` gives over `alpha_grid_deg` of each coefficient "CX", "CY", "CZ",
    "Cl", "Cm" and "Cn" in the frame of `map_derivatives_to_aircraft_frame`, as "CX0", and of its
    derivatives to beta, p b / 2V, q c / 2V and r b / 2V, as "CXb", "CXp", "CXq" and "CXr"
    (Eq. 19 of Malz et al. 2019)."""
    point = solver.reference_point if reference_point is None else reference_point
    area, _, chord = body_aero.references()
    wings, settings = body_aero.as_wings(area, chord), solver.wing_settings(point)
    signs = np.array(list(TO_AIRCRAFT.values()))
    ways = signs[:, None] * list(WAYS_TO_AIRCRAFT.values())
    alphas, tables = np.radians(alpha_grid_deg), []
    for alpha in alphas:
        values, derivatives, report = library.wing_derivatives(
            wings, settings, library.Condition(V, alpha, 0.0, (0, 0, 0), point), b, c,
            np.zeros(body_aero.n_panels))
        if not report.converged:
            raise RuntimeError(f"the solve at {np.rad2deg(alpha):g} degrees did not converge")
        tables.append(np.column_stack([signs * values, (ways * derivatives)[:, 1:]]))
    return {name + way: fit_quad_alpha(alphas, [table[row, column] for table in tables])
            for column, way in enumerate(("0", "b", "p", "q", "r"))
            for row, name in enumerate(("CX", "CY", "CZ", "Cl", "Cm", "Cn"))}
