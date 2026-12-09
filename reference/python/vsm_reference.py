# SPDX-License-Identifier: MPL-2.0
"""The V3 wing solved by the awegroup Python Vortex-Step-Method v2.3.0, which agrees with
VortexStepMethod.jl#415 to 1e-13: its 40 refined panels, their polars, and the circulation
and coefficients over an angle-of-attack sweep at 5 degrees sideslip, with the settings
hand-matched between the two codes. tests/test_vsm.py holds the CasADi VSM to them.

    python reference/python/vsm_reference.py <Vortex-Step-Method checkout> <out.npz>
"""

import sys
from pathlib import Path

import numpy as np
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver

GEOMETRY = "data/TUDELFT_V3_KITE/CAD_derived_geometry/aero_geometry_CAD_CFD_NF_combined.yaml"
REFERENCE_POINT = [0.422646, 0.0, 9.3667]  # [m]
SPEED, SIDESLIP = 10.0, 5.0  # [m/s], [deg]
ALPHAS = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]  # [deg]
COEFFICIENTS = ("cl", "cd", "cs", "cmx", "cmy", "cmz")


def main(checkout, out):
    body = BodyAerodynamics.instantiate(n_panels=40, file_path=Path(checkout) / GEOMETRY,
                                        spanwise_panel_distribution="uniform")
    solver = Solver(aerodynamic_model_type="VSM", gamma_loop_type="base",
                    gamma_initial_distribution_type="zero", max_iterations=400000,
                    allowed_error=1e-12, relaxation_factor=0.03, core_radius_fraction=0.05,
                    is_aoa_corrected=True, is_with_attached_trailed_vortex_force=True,
                    is_with_artificial_viscosity=False,
                    is_with_viscous_drag_correction=False,
                    reference_point=REFERENCE_POINT, rho=1.225, mu=1.81e-5)
    panels = body.panels
    edge = lambda name: np.array([getattr(p, name) for p in panels])
    results = {key: [] for key in ("gamma",) + COEFFICIENTS}
    sideslip = np.deg2rad(SIDESLIP)
    for alpha in np.deg2rad(ALPHAS):
        body.va = SPEED * np.array([np.cos(alpha) * np.cos(sideslip), np.sin(sideslip),
                                    np.sin(alpha) * np.cos(sideslip)])
        solved = solver.solve(body)
        assert solved["gamma_converged"]
        results["gamma"].append(solved["gamma_distribution"])
        for key in COEFFICIENTS:
            results[key].append(solved[key])
    np.savez_compressed(
        out, le=np.c_[edge("LE_point_1").T, panels[-1].LE_point_2],
        te=np.c_[edge("TE_point_1").T, panels[-1].TE_point_2],
        polar=np.array([p._panel_polar_data for p in panels]),
        reference_point=REFERENCE_POINT,
        projected_area=body.wings[0].compute_projected_area(), alpha_deg=ALPHAS,
        sideslip_deg=SIDESLIP, speed=SPEED, **{k: np.array(v) for k, v in results.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
