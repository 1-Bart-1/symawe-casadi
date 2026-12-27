import numpy as np
import pytest
from VSM.core.WingGeometry import Wing, Section


def make_inviscid_polar_data(alpha_range_deg=[-10, 30, 1]):
    alpha_deg = np.arange(
        alpha_range_deg[0], alpha_range_deg[1] + alpha_range_deg[2], alpha_range_deg[2]
    )
    alpha_rad = np.deg2rad(alpha_deg)
    cl = 2 * np.pi * alpha_rad
    cd = np.zeros_like(alpha_rad)
    cm = np.zeros_like(alpha_rad)
    polar_data = np.column_stack((alpha_rad, cl, cd, cm))
    return polar_data


def test_wing_initialization():
    example_wing = Wing(n_panels=10)
    assert example_wing.n_panels == 10
    assert example_wing.spanwise_panel_distribution == "uniform"
    np.testing.assert_array_equal(example_wing.spanwise_direction, np.array([0, 1, 0]))
    assert isinstance(example_wing.sections, list)
    assert len(example_wing.sections) == 0  # Initially, sections list should be empty


def test_add_section():
    example_wing = Wing(n_panels=10)
    polar_data = make_inviscid_polar_data()
    example_wing.add_section(np.array([0, 0, 0]), np.array([-1, 0, 0]), polar_data)
    assert len(example_wing.sections) == 1

    section = example_wing.sections[0]
    np.testing.assert_array_equal(section.LE_point, np.array([0, 0, 0]))
    np.testing.assert_array_equal(section.TE_point, np.array([-1, 0, 0]))
    np.testing.assert_allclose(section.polar_data, polar_data)


@pytest.mark.parametrize("distribution, billowing, expected", [
    ("uniform", 0, [1, 0.5, 0, -0.5, -1]),
    ("cosine", 0, [1, np.sqrt(0.5), 0, -np.sqrt(0.5), -1]),
    ("split_provided", 0, [1, 0.75, 0.5, -0.25, -1]),
    ("split_provided", 5, [1, 0.75, 0.5, -0.25, -1]),
])
def test_sections_in_any_order_are_laid_as_asked_for(distribution, billowing, expected):
    wing = Wing(4, distribution, billowing_percentage=billowing)
    for y in (-1, 1, 0.5):
        wing.add_section([0, y, 0], [1, y, 0], [[0, y, 0, 0], [1, y, 0, 0]])
    laid = wing.refine_aerodynamic_mesh()
    np.testing.assert_allclose([section.LE_point for section in laid],
                               [[0, y, 0] for y in expected], atol=1e-12)
    # each polar has the lift y of its own place
    np.testing.assert_allclose([section.polar_data[:, 1] for section in laid],
                               [[y, y] for y in expected], atol=1e-12)
    sag = [abs(section.TE_point[2]) > 0.01 for section in laid]
    assert sag == [False, billowing > 0, False, billowing > 0, False]


def test_twist_turns_the_sections_of_a_wing():
    wing = Wing(1)
    for y in (1, -1):
        wing.add_section([0, y, 0], [1, y, 0], np.zeros((2, 4)))
    wing.twist([np.pi / 2, 0])
    np.testing.assert_allclose([section.TE_point for section in wing.sections],
                               [[0, 1, -1], [1, -1, 0]], atol=1e-12)


def test_find_farthest_point_and_sort_raises_on_zero_span():
    """A genuinely degenerate wing (all coincident points) must raise clearly."""
    polar_data = make_inviscid_polar_data()
    wing = Wing(n_panels=2, spanwise_panel_distribution="uniform")
    wing.add_section([0, 0, 0], [-1, 0, 0], polar_data)
    wing.add_section([0, 0, 0], [-1, 0, 0], polar_data)
    wing.add_section([0, 0, 0], [-1, 0, 0], polar_data)
    with pytest.raises(ValueError, match="coincide"):
        wing.refine_aerodynamic_mesh()


def test_refine_mesh_by_splitting_provided_sections():
    # Create mock sections with polar data
    polar_data = make_inviscid_polar_data()
    section1 = Section(
        LE_point=np.array([0, 0, 0]),
        TE_point=np.array([1, 0, 0]),
        polar_data=polar_data,
    )
    section2 = Section(
        LE_point=np.array([0, 1, 0]),
        TE_point=np.array([1, 1, 0]),
        polar_data=polar_data,
    )
    section3 = Section(
        LE_point=np.array([0, 2, 0]),
        TE_point=np.array([1, 2, 0]),
        polar_data=polar_data,
    )

    wing = Wing(
        sections=[section1, section2, section3],
        n_panels=6,
        spanwise_panel_distribution="split_provided",
    )

    new_sections = wing.refine_mesh_by_splitting_provided_sections()
    assert (
        len(new_sections) - 1 == 6
    ), f"Expected 6 sections, but got {len(new_sections)}"
    assert new_sections[0] == section1, "First section should be preserved"
    assert new_sections[3] == section2, "Middle section should be preserved"
    assert new_sections[-1] == section3, "Last section should be preserved"
    for section in new_sections:
        np.testing.assert_allclose(section.polar_data, polar_data, rtol=1e-5, atol=1e-8)
