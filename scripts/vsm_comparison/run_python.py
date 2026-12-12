"""Aerodynamic coefficients of the V3 wing from the Python VSM v2.3.0.

Usage: python run_python.py <Vortex-Step-Method checkout at v2.3.0> <output csv>
"""

import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver

CASE = yaml.safe_load((Path(__file__).parent / "case.yaml").read_text())
GEOMETRY = (
    "data/TUDELFT_V3_KITE/CAD_derived_geometry/aero_geometry_CAD_CFD_NF_combined.yaml"
)
COEFFICIENTS = ("cl", "cd", "cs", "cmx", "cmy", "cmz")


def apparent_wind(alpha, beta):
    """Inflow velocity [m/s] at angle of attack `alpha` and sideslip `beta` [deg]."""
    a, b = np.deg2rad(alpha), np.deg2rad(beta)
    return CASE["inflow"]["speed"] * np.array(
        [np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)]
    )


def solvers():
    """The solver at its defaults and at the hand-matched settings of `case.yaml`."""
    physics = dict(
        reference_point=CASE["reference_point"],
        rho=CASE["density"],
        mu=CASE["viscosity"],
    )
    matched = CASE["matched"]
    return {
        "default": Solver(**physics),
        "matched": Solver(
            aerodynamic_model_type="VSM",
            gamma_loop_type="base",
            gamma_initial_distribution_type="zero",
            max_iterations=matched["max_iterations"],
            allowed_error=matched["allowed_error"],
            relaxation_factor=matched["relaxation_factor"],
            core_radius_fraction=0.05,
            is_aoa_corrected=True,
            is_with_attached_trailed_vortex_force=True,
            is_with_artificial_viscosity=False,
            is_with_viscous_drag_correction=False,
            **physics,
        ),
    }


def main(python_repo, output):
    body = BodyAerodynamics.instantiate(
        n_panels=CASE["n_panels"],
        file_path=Path(python_repo) / GEOMETRY,
        spanwise_panel_distribution="uniform",
    )
    beta = CASE["inflow"]["beta"]
    with open(output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("code", "settings", "alpha", "beta") + COEFFICIENTS)
        for settings, solver in solvers().items():
            for alpha in CASE["inflow"]["alpha_sweep"]:
                body.va = apparent_wind(alpha, beta)
                results = solver.solve(body)
                if not results["gamma_converged"]:
                    raise RuntimeError(
                        f"{settings} solve at alpha {alpha} did not converge"
                    )
                coefficients = [float(results[key]) for key in COEFFICIENTS]
                writer.writerow(["python", settings, alpha, beta] + coefficients)


if __name__ == "__main__":
    main(*sys.argv[1:])
