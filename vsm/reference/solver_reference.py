"""Answers of the Python Vortex-Step-Method 2.3.0 on small wings.

    python vsm/reference/solver_reference.py <src of Vortex-Step-Method>

Writes tests/data/solver_reference.csv, a case, a quantity and its numbers in each line, which
holds the solves in C++ and those of the Julia package.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver
from VSM.core.WingGeometry import Wing

ALPHA = np.deg2rad(np.arange(-20.0, 31.0, 2.0))
POLAR = np.c_[
    ALPHA, 2 * np.pi * np.sin(ALPHA) * np.cos(ALPHA), 0.01 + 0.1 * ALPHA**2, -0.05 + 0.02 * ALPHA
]
INVISCID = np.c_[ALPHA, 2 * np.pi * ALPHA, 0 * ALPHA, 0 * ALPHA]
INFLOW = np.array([15 * np.cos(np.deg2rad(8)), 1.0, 15 * np.sin(np.deg2rad(8))])
RATES = np.array([0.1, 0.2, 0.3])
POINT = np.array([0.3, 0.0, -0.1])
BRIDLE_LINES = [
    [np.array([0.5, 1.0, -0.2]), np.array([0.3, 0.1, -4.0]), 0.004],
    [np.array([0.5, -1.0, -0.2]), np.array([0.3, -0.1, -4.0]), 0.006],
]


def swept_wing():
    wing = Wing(n_panels=12, spanwise_panel_distribution="uniform")
    for y in [5.0, 2.0, 0.0, -2.0, -5.0]:
        le = np.array([0.3 * abs(y), y, -0.015 * y**2])
        wing.add_section(le, le + [1.5 - 0.1 * abs(y), 0.0, 0.02 * abs(y)], POLAR)
    return wing


def stalling_plate():
    """A plate of aspect ratio 4 with an inflatable leading edge."""
    section = AirfoilAerodynamics.from_yaml_entry(
        "breukels_regression", {"t": 0.1, "kappa": 0.0}, alpha_range=[-180, 180, 0.1]
    )
    wing = Wing(n_panels=4, spanwise_panel_distribution="uniform")
    for y in [2.0, -2.0]:
        wing.add_section([0.0, y, 0.0], [1.0, y, 0.0], section.to_polar_array())
    return wing


def elliptic_wing():
    """The planform of the thesis cases, 40 sections spaced by a cosine."""
    span = 15.709
    wing = Wing(n_panels=39, spanwise_panel_distribution="unchanged")
    half = span / 2 - span * 1e-5
    for y in -half * np.cos(np.linspace(np.pi, 0, 40)):
        chord = np.sqrt(1 - (y / (span / 2)) ** 2)
        wing.add_section([-0.25 * chord, y, 0.0], [0.75 * chord, y, 0.0], INVISCID)
    return wing


def solve(wing, inflow, rates=None, body=None, **settings):
    body_aero = BodyAerodynamics([wing], **(body or {}))
    turning = {}
    if rates is not None:
        speed = np.linalg.norm(rates)
        turning = {"body_rates": speed, "body_axis": rates / speed, "reference_point": POINT}
    type(body_aero).va.fset(body_aero, va=inflow, **turning)
    solver = Solver(
        **{
            "allowed_error": 1e-11,
            "max_iterations": 50000,
            "relaxation_factor": 0.03,
            "reference_point": POINT,
            **settings,
        }
    )
    found = solver.solve(body_aero)
    assert found["gamma_converged"]
    answer = {
        "force": [found["Fx"], found["Fy"], found["Fz"]],
        "moment": [found["Mx"], found["My"], found["Mz"]],
        "gamma_distribution": found["gamma_distribution"],
        "alpha_at_ac": np.asarray(found["alpha_at_ac"]).ravel(),
        "F_distribution": found["F_distribution"],
        "F_attached_trailed_distribution": found["F_attached_trailed_distribution"],
    }
    if rates is None:
        answer["drag_induced_trefftz"] = found["drag_induced_trefftz"]
    if len(found["bridle_line_forces"]):
        answer["bridle_line_forces"] = found["bridle_line_forces"]
    return {name: np.ravel(np.asarray(values, float)).tolist() for name, values in answer.items()}


PLAIN = {"is_aoa_corrected": False, "is_with_attached_trailed_vortex_force": False}
stalled = 10 * np.array([np.cos(np.deg2rad(21)), 0.0, np.sin(np.deg2rad(21))])
reference = {
    **{
        f"{legs} legs": solve(swept_wing(), INFLOW, RATES, {"leg_direction": legs})
        for legs in ("rib", "perpendicular", "streamwise")
    },
    "straight flight": solve(swept_wing(), INFLOW),
    "lifting line": solve(swept_wing(), INFLOW, RATES, aerodynamic_model_type="LLT"),
    "another control point": solve(
        swept_wing(), INFLOW, RATES, {"control_point_location": 0.8}
    ),
    "friction along the span": solve(
        swept_wing(), INFLOW, RATES, is_with_viscous_drag_correction=True
    ),
    "forces turned at the control points": solve(
        swept_wing(), INFLOW, RATES, is_aoa_corrected=False
    ),
    "plain forces": solve(swept_wing(), INFLOW, RATES, **PLAIN),
    "bridle lines": solve(swept_wing(), INFLOW, RATES, {"bridle_line_system": BRIDLE_LINES}),
    "elliptic wing": solve(
        elliptic_wing(),
        20 * np.array([np.cos(np.deg2rad(5)), 0.0, np.sin(np.deg2rad(5))]),
        core_radius_fraction=1e-20,
        reference_point=np.array([0.0, 1.0, 0.0]),
        is_with_attached_trailed_vortex_force=False,
    ),
    "stalled plate": solve(stalling_plate(), stalled),
    "stalled plate with plain forces": solve(stalling_plate(), stalled, **PLAIN),
}
path = Path(__file__).parents[1] / "tests" / "data" / "solver_reference.csv"
path.write_text("".join(f"{case},{name},{','.join(map(repr, values))}\n"
                        for case, answer in sorted(reference.items())
                        for name, values in answer.items() if values))
