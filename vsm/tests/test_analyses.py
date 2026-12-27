import matplotlib.pyplot as plt
import numpy as np
import pytest

from VSM.convergence_analysis import generate_n_panel_sensitivity_df
from VSM.core.Solver import Solver
from VSM.sensitivity_analysis import testing_all_solver_settings as vary_solver_settings

GEOMETRY = """
wing_sections:
  headers: [airfoil_id, LE_x, LE_y, LE_z, TE_x, TE_y, TE_z]
  data: [[1, 0, 2, 0, 1, 2, 0], [1, 0, -2, 0, 1, -2, 0]]
wing_airfoils:
  alpha_range: [-20, 20, 1]
  reynolds: 1.0e+6
  headers: [airfoil_id, type, info_dict]
  data: [[1, inviscid, {}]]
"""
RATES = dict(yaw_rate=0.0, pitch_rate=0.0)


@pytest.fixture
def geometry(tmp_path):
    path = tmp_path / "wing.yaml"
    path.write_text(GEOMETRY)
    return path


def test_the_number_of_panels_is_varied_for_a_wing_that_turns(geometry):
    def coefficients(roll_rate):
        return generate_n_panel_sensitivity_df(
            [4, 8], 10.0, 5.0, 0.0, **RATES, roll_rate=roll_rate, config_path=geometry,
            spanwise_panel_distribution="uniform", solver_instance=Solver())

    still, rolling = coefficients(0.0), coefficients(1.0)
    assert list(still.n_panels) == [4, 8]
    np.testing.assert_allclose(still.cmx, 0, atol=1e-9)
    assert (rolling.cmx.abs() > 1e-2).all()


def test_the_settings_of_a_solver_are_varied_one_after_the_other(geometry, tmp_path):
    vary_solver_settings(
        tmp_path / "results", geometry, n_panels=4, Umag=10.0, relaxation_factor_list=[0.05, 0.1],
        alpha_range=[0, 5], alpha_range_distribution=[5], beta_range=[0, 5],
        beta_range_distribution=[0])
    plt.close("all")
    assert list((tmp_path / "results" / "relaxation_factor").glob("*.pdf"))
