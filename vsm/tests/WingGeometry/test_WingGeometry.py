import numpy as np
import pytest
from VSM.core.WingGeometry import Wing, Section
from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics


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


def test_robustness_left_to_right():
    polar_data = make_inviscid_polar_data()
    example_wing = Wing(n_panels=10)
    example_wing.add_section(np.array([0, 1, 0]), np.array([0, 1, 0]), polar_data)
    example_wing.add_section(np.array([0, -1, 0]), np.array([0, -1, 0]), polar_data)
    example_wing.add_section(np.array([0, -1.5, 0]), np.array([0, -1.5, 0]), polar_data)
    example_wing.refine_aerodynamic_mesh()

    example_wing_1 = Wing(n_panels=10)
    example_wing_1.add_section(
        np.array([0, -1.5, 0]), np.array([0, -1.5, 0]), polar_data
    )
    example_wing_1.add_section(np.array([0, -1, 0]), np.array([0, -1, 0]), polar_data)
    example_wing_1.add_section(np.array([0, 1, 0]), np.array([0, 1, 0]), polar_data)
    example_wing_1.refine_aerodynamic_mesh()

    example_wing_2 = Wing(n_panels=10)
    example_wing_2.add_section(np.array([0, 1, 0]), np.array([0, 1, 0]), polar_data)
    example_wing_2.add_section(
        np.array([0, -1.5, 0]), np.array([0, -1.5, 0]), polar_data
    )
    example_wing_2.add_section(np.array([0, -1, 0]), np.array([0, -1, 0]), polar_data)
    example_wing_2.refine_aerodynamic_mesh()

    for i in range(len(example_wing.sections)):
        np.testing.assert_array_equal(
            example_wing.sections[i].LE_point, example_wing_1.sections[i].LE_point
        )
        np.testing.assert_array_equal(
            example_wing.sections[i].TE_point, example_wing_1.sections[i].TE_point
        )
        np.testing.assert_array_equal(
            example_wing.sections[i].LE_point, example_wing_2.sections[i].LE_point
        )
        np.testing.assert_array_equal(
            example_wing.sections[i].TE_point, example_wing_2.sections[i].TE_point
        )


def test_refine_aerodynamic_mesh():
    n_panels = 4
    span = 20
    polar_data = make_inviscid_polar_data()

    ## Test linear distribution
    wing = Wing(n_panels, spanwise_panel_distribution="uniform")
    wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data)
    wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data)
    sections = wing.refine_aerodynamic_mesh()
    assert len(sections) == wing.n_panels + 1

    for i in range(len(sections)):
        expected_LE = np.array([0, span / 2 - i * span / n_panels, 0])
        expected_TE = np.array([-1, span / 2 - i * span / n_panels, 0])
        np.testing.assert_allclose(sections[i].LE_point, expected_LE, rtol=1e-5)
        np.testing.assert_allclose(sections[i].TE_point, expected_TE, rtol=1e-4)

    ## Test cosine distribution
    wing = Wing(n_panels, spanwise_panel_distribution="cosine")
    wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data)
    wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data)
    sections = wing.refine_aerodynamic_mesh()
    assert len(sections) == wing.n_panels + 1

    for i in range(len(sections)):
        theta = np.linspace(0, np.pi, n_panels + 1)
        expected_LE_y = span / 2 * np.cos(theta)
        expected_LE = np.array([0, expected_LE_y[i], 0])
        expected_TE = np.array([-1, expected_LE_y[i], 0])
        np.testing.assert_allclose(sections[i].LE_point, expected_LE, atol=1e-8)
        np.testing.assert_allclose(sections[i].TE_point, expected_TE, atol=1e-8)


def test_refine_aerodynamic_mesh_1_panel():
    n_panels = 1
    span = 20
    polar_data = make_inviscid_polar_data()

    wing = Wing(n_panels, spanwise_panel_distribution="uniform")
    wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data)
    wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data)
    sections = wing.refine_aerodynamic_mesh()
    assert len(sections) == wing.n_panels + 1
    np.testing.assert_array_equal(sections[0].LE_point, np.array([0, span / 2, 0]))
    np.testing.assert_array_equal(sections[0].TE_point, np.array([-1, span / 2, 0]))


def test_refine_aeordynamic_mesh_2_panel():
    n_panels = 2
    span = 20
    polar_data = make_inviscid_polar_data()

    wing = Wing(n_panels, spanwise_panel_distribution="uniform")
    wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data)
    wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data)
    sections = wing.refine_aerodynamic_mesh()
    assert len(sections) == wing.n_panels + 1
    np.testing.assert_array_equal(sections[0].LE_point, np.array([0, span / 2, 0]))
    np.testing.assert_array_equal(sections[1].LE_point, np.array([0, 0, 0]))
    np.testing.assert_array_equal(sections[2].LE_point, np.array([0, -span / 2, 0]))


def test_refine_aeordynamic_mesh_more_sections_than_panels():
    n_panels = 2
    span = 20
    polar_data = make_inviscid_polar_data()

    wing = Wing(n_panels, spanwise_panel_distribution="uniform")
    wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data)
    wing.add_section([0, span / 4, 0], [-1, span / 4, 0], polar_data)
    wing.add_section([0, 0, 0], [-1, 0, 0], polar_data)
    wing.add_section([0, -span / 4, 0], [-1, -span / 4, 0], polar_data)
    wing.add_section([0, -span / 3, 0], [-1, -span / 3, 0], polar_data)
    wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data)
    sections = wing.refine_aerodynamic_mesh()
    assert len(sections) == wing.n_panels + 1

    for i in range(len(sections)):
        expected_LE = np.array([0, span / 2 - i * span / n_panels, 0])
        expected_TE = np.array([-1, span / 2 - i * span / n_panels, 0])
        np.testing.assert_allclose(sections[i].LE_point, expected_LE, rtol=1e-5)
        np.testing.assert_allclose(sections[i].TE_point, expected_TE, rtol=1e-4)


def test_refine_aerodynamic_mesh_for_symmetrical_wing():
    n_panels = 2
    span = 10  # Total span from -5 to 5
    polar_data = make_inviscid_polar_data()

    wing = Wing(n_panels, spanwise_panel_distribution="uniform")
    wing.add_section([0, 5, 0], [-1, 5, 0], polar_data)
    wing.add_section([0, -5, 0], [-1, -5, 0], polar_data)
    sections = wing.refine_aerodynamic_mesh()

    qc_start = np.array([0.25 * -1, 5, 0])
    qc_end = np.array([0.25 * -1, -5, 0])
    expected_qc_y = np.linspace(qc_start[1], qc_end[1], n_panels + 1)

    for i, section in enumerate(sections):
        expected_qc = np.array([0.25 * -1, expected_qc_y[i], 0])
        chord_start = np.array([-1, 5, 0]) - np.array([0, 5, 0])
        chord_end = np.array([-1, -5, 0]) - np.array([0, -5, 0])
        t = (expected_qc_y[i] - qc_start[1]) / (qc_end[1] - qc_start[1])
        chord_start_norm = chord_start / np.linalg.norm(chord_start)
        chord_end_norm = chord_end / np.linalg.norm(chord_end)
        avg_direction = (1 - t) * chord_start_norm + t * chord_end_norm
        avg_direction = avg_direction / np.linalg.norm(avg_direction)
        chord_start_length = np.linalg.norm(chord_start)
        chord_end_length = np.linalg.norm(chord_end)
        avg_length = (1 - t) * chord_start_length + t * chord_end_length
        expected_chord = avg_direction * avg_length
        expected_LE = expected_qc - 0.25 * expected_chord
        expected_TE = expected_qc + 0.75 * expected_chord
        np.testing.assert_allclose(section.LE_point, expected_LE, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(section.TE_point, expected_TE, rtol=1e-5, atol=1e-5)

    assert len(sections) == n_panels + 1
    assert sections[0].LE_point[1] == pytest.approx(5, abs=1e-5)
    assert sections[-1].LE_point[1] == pytest.approx(-5, abs=1e-5)
    assert sections[0].TE_point[1] == pytest.approx(5, abs=1e-5)
    assert sections[-1].TE_point[1] == pytest.approx(-5, abs=1e-5)


def test_refine_aeordynamic_mesh_lei_airfoil_interpolation():
    n_panels = 4
    span = 20
    # Use Breukels regression for polar data
    alpha_range = [-10, 30, 1]
    polar_data_0 = AirfoilAerodynamics.from_yaml_entry(
        "breukels_regression", {"t": 0, "kappa": 0}, alpha_range=alpha_range
    ).to_polar_array()
    polar_data_1 = AirfoilAerodynamics.from_yaml_entry(
        "breukels_regression", {"t": 2, "kappa": 0.5}, alpha_range=alpha_range
    ).to_polar_array()
    polar_data_2 = AirfoilAerodynamics.from_yaml_entry(
        "breukels_regression", {"t": 4, "kappa": 1}, alpha_range=alpha_range
    ).to_polar_array()

    wing = Wing(n_panels, spanwise_panel_distribution="uniform")
    wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data_0)
    wing.add_section([0, 0, 0], [-1, 0, 0], polar_data_1)
    wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data_2)

    sections = wing.refine_aerodynamic_mesh()
    assert len(sections) == wing.n_panels + 1

    expected_tube_diameter = np.linspace(0, 4, n_panels + 1)
    expected_chamber_height = np.linspace(0, 1, n_panels + 1)
    for i, section in enumerate(sections):
        expected_LE = np.array([0, span / 2 - i * span / n_panels, 0])
        expected_TE = np.array([-1, span / 2 - i * span / n_panels, 0])
        np.testing.assert_allclose(section.LE_point, expected_LE, rtol=1e-5)
        np.testing.assert_allclose(section.TE_point, expected_TE, rtol=1e-4)
        # Check interpolated polar data shape
        assert section.polar_data.shape[1] == 4


def _rotation_matrix(axis, angle_deg):
    """Rodrigues rotation matrix about a unit-able axis."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    theta = np.deg2rad(angle_deg)
    kx, ky, kz = axis
    K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]], dtype=float)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def test_refine_aerodynamic_mesh_robust_to_large_rotation():
    """Meshing must be orientation-agnostic: a large yaw + roll must not crash
    and must yield the same section count and physically consistent ordering as
    the unrotated wing (regression for the +y-only assumption)."""
    n_panels = 6
    span = 20
    polar_data = make_inviscid_polar_data()

    def build_wing():
        wing = Wing(n_panels, spanwise_panel_distribution="uniform")
        wing.add_section([0, span / 2, 0], [-1, span / 2, 0], polar_data)
        wing.add_section([0, span / 4, 0], [-1, span / 4, 0], polar_data)
        wing.add_section([0, 0, 0], [-1, 0, 0], polar_data)
        wing.add_section([0, -span / 4, 0], [-1, -span / 4, 0], polar_data)
        wing.add_section([0, -span / 2, 0], [-1, -span / 2, 0], polar_data)
        return wing

    # Reference (nominal, span along +y) ordering.
    ref_wing = build_wing()
    ref_sections = ref_wing.refine_aerodynamic_mesh()

    # Trimmed attitude: a large yaw (-45 deg about z) and a large roll (50 deg
    # about x), plus a translation that lifts the whole wing so every section
    # ends up at y <= 0 in the global frame (as for a kite flown off-axis).
    R = _rotation_matrix([1, 0, 0], 50.0) @ _rotation_matrix([0, 0, 1], -45.0)
    t = np.array([0.0, -50.0, 0.0])

    rot_wing = build_wing()
    for section in rot_wing.sections:
        section.LE_point = R @ section.LE_point + t
        section.TE_point = R @ section.TE_point + t
    # Keep the spanwise direction aligned with the rotated geometry, mirroring
    # BodyAerodynamics.rotate.
    rot_wing.spanwise_direction = R @ rot_wing.spanwise_direction

    # All section reference points are now at y <= 0; this used to raise
    # ValueError("No section has a positive y-coordinate.").
    assert np.all([s.LE_point[1] <= 1e-9 for s in rot_wing.sections])

    rot_sections = rot_wing.refine_aerodynamic_mesh()

    # Same number of panels/sections as the unrotated case.
    assert len(rot_sections) == len(ref_sections) == n_panels + 1

    # Consistent ordering: section i of the rotated mesh is the same physical
    # section as section i of the reference mesh, i.e. rotated by R (+ t).
    for ref, rot in zip(ref_sections, rot_sections):
        np.testing.assert_allclose(
            rot.LE_point, R @ ref.LE_point + t, rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            rot.TE_point, R @ ref.TE_point + t, rtol=1e-6, atol=1e-8
        )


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
    assert (
        new_sections[1].LE_point[1] > 0 and new_sections[1].LE_point[1] < 1
    ), "New section 1 should be between section 1 and 2"
    assert (
        new_sections[2].LE_point[1] > 0 and new_sections[2].LE_point[1] < 1
    ), "New section 2 should be between section 1 and 2"
    assert (
        new_sections[4].LE_point[1] > 1 and new_sections[4].LE_point[1] < 2
    ), "New section 4 should be between section 2 and 3"
    for section in new_sections:
        np.testing.assert_allclose(section.polar_data, polar_data, rtol=1e-5, atol=1e-8)


def test_compute_flat_area_rectangular_wing():
    """Test flat area calculation for a simple rectangular wing."""
    polar_data = make_inviscid_polar_data()

    # Create a rectangular wing in the XY plane
    # Chord length = 1, Span = 10
    wing = Wing(n_panels=1)
    wing.add_section([0, 5, 0], [1, 5, 0], polar_data)
    wing.add_section([0, -5, 0], [1, -5, 0], polar_data)

    flat_area = wing.compute_flat_area()

    # For a rectangular wing: area = chord * span = 1 * 10 = 10
    expected_area = 1.0 * 10.0
    np.testing.assert_allclose(flat_area, expected_area, rtol=1e-5)


def test_compute_flat_area_twisted_wing_larger_than_projected():
    """Test that flat area is larger than projected area for a twisted wing."""
    polar_data = make_inviscid_polar_data()

    # Create a twisted wing (not planar)
    # Root section at y=5, z=0
    # Tip section at y=-5, z=0.5 (twisted up)
    wing = Wing(n_panels=2)
    wing.add_section([0, 5, 0], [1, 5, 0], polar_data)
    wing.add_section([0, 0, 0.25], [1, 0, 0.25], polar_data)
    wing.add_section([0, -5, 0.5], [1, -5, 0.5], polar_data)

    flat_area = wing.compute_flat_area()
    projected_area_xy = wing.compute_projected_area(z_plane_vector=np.array([0, 0, 1]))

    # For a twisted wing, the flat area should be larger than the projected area
    # because the panels are not flat in the projection plane
    assert flat_area > projected_area_xy, (
        f"Flat area ({flat_area}) should be larger than projected area ({projected_area_xy}) "
        "for a twisted wing"
    )


def test_compute_flat_area_planar_wing_equals_projected():
    """Test that flat area approximately equals projected area for a planar wing."""
    polar_data = make_inviscid_polar_data()

    # Create a planar wing (all in XY plane)
    wing = Wing(n_panels=1)
    wing.add_section([0, 5, 0], [1, 5, 0], polar_data)
    wing.add_section([0, -5, 0], [1, -5, 0], polar_data)

    flat_area = wing.compute_flat_area()
    projected_area = wing.compute_projected_area(z_plane_vector=np.array([0, 0, 1]))

    # For a planar wing in the XY plane, flat area should equal projected area
    np.testing.assert_allclose(flat_area, projected_area, rtol=1e-5)


if __name__ == "__main__":
    pytest.main()


def rectangular_wing(n_panels, **options):
    wing = Wing(n_panels, spanwise_panel_distribution="split_provided", **options)
    for y in (1.0, 0.0, -1.0):
        wing.add_section([0, y, 0], [0.8, y, 0], np.zeros((2, 4)))
    return wing


def test_twist_turns_chords_nose_up():
    wing = rectangular_wing(2)
    angles = np.array([0.1, 0.0, -0.2])
    wing.twist(angles)
    for section, angle in zip(wing.sections, angles):
        assert np.allclose(section.chord_vector, [0.8 * np.cos(angle), 0, -0.8 * np.sin(angle)])


@pytest.mark.parametrize("percentage", [1.0, 5.0])
def test_billowing_lengthens_the_trailing_edge(percentage):
    laid = rectangular_wing(40, billowing_percentage=percentage).refine_aerodynamic_mesh()
    trailing = np.array([section.TE_point for section in laid])
    arc = np.linalg.norm(np.diff(trailing, axis=0), axis=1).sum()
    assert np.isclose(2.0, arc * (1 - percentage / 100))
    assert np.allclose([section.chord_length for section in laid], 0.8)
    assert np.allclose(trailing[::20], [[0.8, y, 0] for y in (1.0, 0.0, -1.0)])
