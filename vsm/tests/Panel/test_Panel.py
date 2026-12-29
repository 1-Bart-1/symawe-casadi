import pytest
import numpy as np
from VSM.core.Panel import Panel  # Assuming the Panel class is in a file named Panel.py


# Mock Section class for testing
class MockSection:
    def __init__(self, LE_point, TE_point, polar_data):
        self.LE_point = np.array(LE_point)
        self.TE_point = np.array(TE_point)
        self.polar_data = np.array(polar_data)


def create_panel(section1, section2):
    section = {
        "p1": section1.LE_point,
        "p2": section2.LE_point,
        "p3": section2.TE_point,
        "p4": section1.TE_point,
    }
    bound_1 = section["p1"] * 3 / 4 + section["p4"] * 1 / 4
    bound_2 = section["p2"] * 3 / 4 + section["p3"] * 1 / 4

    mid_LE_point = section2.LE_point + 0.5 * (section1.LE_point - section2.LE_point)
    mid_TE_point = section2.TE_point + 0.5 * (section1.TE_point - section2.TE_point)
    mid_LE_vector = mid_TE_point - mid_LE_point
    aerodynamic_center = bound_1 + 0.5 * (bound_2 - bound_1)
    control_point = aerodynamic_center + 0.5 * mid_LE_vector

    LLpoint = aerodynamic_center
    VSMpoint = control_point
    x_airf = np.cross(VSMpoint - LLpoint, section["p2"] - section["p1"])
    x_airf = x_airf / np.linalg.norm(x_airf)

    # TANGENTIAL y_airf defined parallel to the chord-line, from LE-to-TE
    y_airf = VSMpoint - LLpoint
    y_airf = y_airf / np.linalg.norm(y_airf)

    # SPAN z_airf along the LE, in plane (towards left tip, along span) from the airfoil perspective
    z_airf = bound_2 - bound_1
    z_airf = z_airf / np.linalg.norm(z_airf)

    return Panel(
        section1,
        section2,
        aerodynamic_center,
        control_point,
        bound_1,
        bound_2,
        x_airf,
        y_airf,
        z_airf,
    )


@pytest.fixture
def inviscid_polar_data():
    # Create polar_data array for alpha_range -10 to 30 (inclusive), step 1
    alpha_deg = np.arange(-10, 31, 1)
    alpha_rad = np.deg2rad(alpha_deg)
    cl = 2 * np.pi * alpha_rad
    cd = np.zeros_like(alpha_rad)
    cm = np.zeros_like(alpha_rad)
    polar_data = np.column_stack((alpha_rad, cl, cd, cm))
    return polar_data


@pytest.fixture
def sample_panel(inviscid_polar_data):
    section1 = MockSection([0, 0, 0], [1, 0, 0], inviscid_polar_data)
    section2 = MockSection([0, 10, 0], [1, 10, 0], inviscid_polar_data)
    return create_panel(section1, section2)


def test_panel_initialization(sample_panel):
    assert isinstance(sample_panel, Panel)


def test_panel_te_le_points(sample_panel):
    assert np.allclose(sample_panel.TE_point_1, [1, 0, 0])
    assert np.allclose(sample_panel.TE_point_2, [1, 10, 0])
    assert np.allclose(sample_panel.LE_point_1, [0, 0, 0])
    assert np.allclose(sample_panel.LE_point_2, [0, 10, 0])


def test_panel_corner_points(sample_panel):
    expected_corner_points = np.array(
        [
            [0, 0, 0],  # LE_point_1
            [1, 0, 0],  # TE_point_1
            [1, 10, 0],  # TE_point_2
            [0, 10, 0],  # LE_point_2
        ]
    )
    assert np.allclose(sample_panel.corner_points, expected_corner_points)


def test_panel_chord_and_width(sample_panel):
    assert np.isclose(sample_panel.chord, 1)
    assert np.isclose(sample_panel.width, 10)


def test_va_initialization(sample_panel):
    assert sample_panel.va is None


def test_va_setter(sample_panel):
    test_va = np.array([1, 2, 3])
    sample_panel.va = test_va
    assert np.array_equal(sample_panel.va, test_va)


def test_compute_relative_alpha_and_relative_velocity(sample_panel):
    sample_panel.va = np.array([10, 0, 0])
    alpha, velocity = sample_panel.compute_relative_alpha_and_relative_velocity(
        np.array([1, 1, 1]))
    assert np.isclose(alpha, np.arctan(1 / 11))
    assert np.allclose(velocity, [11, 1, 1])


def test_compute_velocity_induced_bound_2D(sample_panel):
    control_point = np.array([0.5, 5, 0])
    gamma = 1.0
    induced_velocity = sample_panel.compute_velocity_induced_bound_2D(control_point)

    assert isinstance(induced_velocity, np.ndarray)
    assert induced_velocity.shape == (3,)  # 2D velocity


def test_velocity_induced_single_ring_semiinfinite(sample_panel):
    control_point = np.array([0.5, 5, 0])
    gamma = 1.0
    va_norm = 1
    va_unit = np.array([1, 0, 0])
    induced_velocity = sample_panel.compute_velocity_induced_single_ring_semiinfinite(
        control_point, False, va_norm, va_unit, gamma, core_radius_fraction=0.01
    )

    assert isinstance(induced_velocity, np.ndarray)
    assert induced_velocity.shape == (3,)  # 3D velocity


def test_compute_filaments_for_plotting(sample_panel):
    filaments_for_plotting = sample_panel.compute_filaments_for_plotting()
    for filament in filaments_for_plotting:
        assert filament[0].shape == (3,)
        assert filament[1].shape == (3,)
        assert isinstance(filament[2], str)


# %% Testing cl,cd,cm calculation


def test_compute_cl_and_cd_cm(inviscid_polar_data):
    # Generate mock polar data, using inviscid standards
    aoa = np.arange(-100, 31, 1)
    airfoil_data = np.empty((len(aoa), 4))
    for j, alpha in enumerate(aoa):
        cl, cd, cm = 2 * np.pi * np.deg2rad(alpha), 0.05, 0.01
        airfoil_data[j, 0] = np.deg2rad(alpha)
        airfoil_data[j, 1] = cl
        airfoil_data[j, 2] = cd
        airfoil_data[j, 3] = cm

    polar_data_test1 = airfoil_data

    # Create two sections with inviscid_polar_data
    inviscid_section1 = MockSection([0, 0, 0], [1, 0, 0], inviscid_polar_data)
    inviscid_section2 = MockSection([0, 10, 0], [1, 10, 0], inviscid_polar_data)
    polar_data_section1 = MockSection([0, 0, 0], [1, 0, 0], polar_data_test1)
    doubled = airfoil_data * [1, 2, 2, 2]
    polar_data_section2 = MockSection([0, 10, 0], [1, 10, 0], doubled)

    # Create panels
    inviscid_panel_instance = create_panel(inviscid_section1, inviscid_section2)
    polar_data_panel_instance = create_panel(polar_data_section1, polar_data_section2)
    # a panel has the mean polar of its sections
    np.testing.assert_allclose(polar_data_panel_instance.panel_polar_data,
                               airfoil_data * [1, 1.5, 1.5, 1.5], atol=1e-6)

    # testing several angles
    test_alphas = [-8, 0, 10, 20]
    for alpha in test_alphas:
        alpha_rad = np.deg2rad(alpha)

        # inviscid panel
        cl_inviscid = inviscid_panel_instance.compute_cl(alpha_rad)
        expected_cl_inviscid = 2 * np.pi * alpha_rad
        assert np.isclose(cl_inviscid, expected_cl_inviscid)

        cd_cm_inviscid = inviscid_panel_instance.compute_cd_cm(alpha_rad)
        expected_cm_cd_inviscid = [0.0, 0.0]
        assert np.isclose(cd_cm_inviscid[0], expected_cm_cd_inviscid[1])

        # polar data panel
        cl_polar_data = polar_data_panel_instance.compute_cl(alpha_rad)
        expected_cl_polar_data = 1.5 * 2 * np.pi * alpha_rad
        assert np.isclose(cl_polar_data, expected_cl_polar_data)

        cd_cm_polar_data = polar_data_panel_instance.compute_cd_cm(alpha_rad)
        expected_cm_cd_polar_data = [0.075, 0.015]
        assert np.isclose(cd_cm_polar_data[0], expected_cm_cd_polar_data[0])
        assert np.isclose(cd_cm_polar_data[1], expected_cm_cd_polar_data[1])
