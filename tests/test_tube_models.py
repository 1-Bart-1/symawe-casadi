from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from conftest import system_of
from symawe_casadi import (LibraryError, breukels_collapse_deflection, breukels_tip_force,
                           frame_quaternion, frame_quaternion_xy, tube_bending_law, tube_mass,
                           tube_rigidities, tube_torsion_law)

LENGTH = 2.0
TIMOSHENKO = dict(EA=1e5, GA=2e4, GJ=300.0, EIy=800.0, EIz=500.0, shear_coeff=8 / 9)
RADIUS, PRESSURE = 0.1, 4e4
V3_BEAM = Path(__file__).parent / "data" / "v3" / "v3_beam_structure.yml"


@pytest.fixture(scope="module")
def breukels():
    """The constants of Breukels' fits, as KiteGeometry writes them into a document."""
    materials = yaml.safe_load(V3_BEAM.read_text())["materials"]["data"]
    return next(parameters for name, _, parameters in materials if name == "breukels2011")


def two_bodies(clamped=True, turned=Rotation.identity(), materials=(), **tube):
    """Two bodies joined by a tube, along x but for the turn of the whole."""
    ends = [np.zeros(3), np.array([LENGTH, 0, 0])]
    blocks = dict(materials=materials) if materials else {}
    return system_of(
        points=[dict(name="ground", pos_ENU=[0, 0, -5], fixed=True, extra_mass=0.0)],
        bodies=[dict(name=name, pos_ENU=turned.apply(end).tolist(),
                     Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist(), extra_mass=1.0,
                     extra_inertia_KA=np.diag([0.1, 0.2, 0.3]).tolist(),
                     fixed=clamped and name == "root")
                for name, end in zip(("root", "tip"), ends)],
        tubes=[dict(name="tube", bodies=["root", "tip"], **tube)], **blocks)


def test_the_rigidities_of_a_tube_have_names_and_take_constants_by_name_or_in_turn(breukels):
    found = tube_rigidities(RADIUS, PRESSURE, breukels)
    assert (found.EA, found.GA, found.GJ, found.EI) == found
    assert tube_rigidities(RADIUS, PRESSURE, list(breukels.values())) == found
    of_fabric = tube_rigidities(RADIUS, PRESSURE, breukels, membrane_stiffness=5e4)
    assert of_fabric.EA == pytest.approx(5e4 * 2 * np.pi * RADIUS) and of_fabric.GJ == found.GJ
    with pytest.raises(ValueError, match="C1 to C19"):
        tube_rigidities(RADIUS, PRESSURE, [1.0, 2.0])


def test_a_law_of_a_tube_is_a_function_of_numbers_and_arrays_and_a_map(breukels):
    law, strains = tube_torsion_law(RADIUS, PRESSURE, breukels), np.array([[0.01], [0.5]])
    assert law.softening == "arctangent" and law(0.0) == law.rigidity
    assert law.moment(strains).shape == law(strains).shape == strains.shape
    np.testing.assert_array_equal(law(strains), law.moment(strains) / strains)
    assert law.moment(-0.5) == -law.moment(0.5) == -law.moment(strains)[1, 0]
    assert tube_torsion_law(RADIUS, PRESSURE, breukels, law="linear").softening == "none"
    bending = tube_bending_law(RADIUS, PRESSURE, law="comer_levy", membrane_stiffness=5e4)
    named = dict(softening="power", limit=bending.limit, knee=bending.knee,
                 exponent=bending.exponent, knee_slope=bending.knee_slope)
    assert bending.as_map() == named
    assert len(two_bodies(bending_law=named, **TIMOSHENKO).tubes) == 1
    with pytest.raises(LibraryError, match="C1 to C19"):
        tube_bending_law(RADIUS, PRESSURE)


def test_the_tip_force_of_a_cantilever_has_the_shape_of_its_deflections(breukels):
    deflections = np.array([[0.0, 0.01], [0.05, 0.2]])
    forces = breukels_tip_force(deflections, RADIUS, PRESSURE, breukels)
    assert forces.shape == deflections.shape
    assert breukels_tip_force(0.05, RADIUS, PRESSURE, breukels) == forces[1, 0] > forces[0, 1]
    assert 0 < breukels_collapse_deflection(RADIUS, PRESSURE, breukels) < 1
    with pytest.raises(LibraryError, match="positive"):
        breukels_tip_force(0.1, RADIUS, -1.0, breukels)


def test_the_mass_of_a_tube_of_negative_radius_is_refused():
    assert tube_mass(0.1, 2.0, 0.05) == pytest.approx(0.05 * 2 * np.pi * 0.1 * 2.0)
    with pytest.raises(LibraryError, match="not negative"):
        tube_mass(-0.1, 2.0, 0.05)


def test_the_frame_along_a_line_takes_a_reference_for_z_or_for_y():
    np.testing.assert_allclose(frame_quaternion([1, 0, 0], [0, 0, 2]), [1, 0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(frame_quaternion_xy([1, 0, 0], [0, 2, 0]), [1, 0, 0, 0],
                               atol=1e-15)
    with pytest.raises(LibraryError, match="not along it"):
        frame_quaternion([1, 0, 0], [-2, 0, 0])
