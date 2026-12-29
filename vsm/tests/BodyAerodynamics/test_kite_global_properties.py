"""The projected area and span of a kite are those of the sections given, whatever its panels, and
each section has the polar of its own airfoil."""

import numpy as np
import pytest

from tests.BodyAerodynamics.panel_kernel_cases import V3_FILE
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.Solver import Solver

SPAN, AREA = 8.27, 19.422  # [m], [m2] of the drawings


@pytest.mark.parametrize("n_panels", [20, 30, 40, 50])
def test_geometric_properties_mesh_independent(n_panels):
    body_aero = BodyAerodynamics.instantiate(n_panels=n_panels, file_path=V3_FILE,
                                             spanwise_panel_distribution="uniform")
    body_aero.va_initialize(Umag=10.0, angle_of_attack=5.0, side_slip=0.0)
    results = Solver().solve(body_aero)
    assert results["projected_area"] == pytest.approx(AREA, abs=1e-2)
    assert results["wing_span"] == pytest.approx(SPAN, abs=1e-2)
    assert results["aspect_ratio_projected"] == pytest.approx(SPAN**2 / AREA, abs=1e-2)
    assert 1.1 < results["area_all_panels"] / results["projected_area"] < 1.4


def test_sections_have_the_polar_of_their_own_airfoil():
    """The two sets of CFD polars of the V3 kite agree on the lift, drag and moment of every section,
    up to stall."""
    alpha = np.radians(np.arange(0.0, 10.5, 0.5))

    def coefficients(file_path):
        sections = BodyAerodynamics.instantiate(n_panels=36, file_path=file_path).wings[0].sections
        return [[np.interp(alpha, section.polar_data[:, 0], column)
                 for column in section.polar_data[:, 1:4].T] for section in sections]

    combined = V3_FILE.with_name("aero_geometry_CAD_CFD_NF_combined.yaml")
    np.testing.assert_allclose(coefficients(V3_FILE), coefficients(combined), rtol=0, atol=1e-12)
