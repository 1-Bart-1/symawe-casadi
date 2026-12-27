"""The filaments pass their circulation and direction on to the library."""

import numpy as np

from VSM.core.Filament import BoundFilament, SemiInfiniteFilament


def test_a_filament_from_one_end_to_the_other():
    filament = BoundFilament([0, 0, 0], [1, 0, 0])
    angles = np.arctan(0.5), np.arctan(0.5)
    around = 3.0 / (4 * np.pi) * sum(np.sin(angles))  # at 1 m from its middle
    np.testing.assert_allclose(
        filament.velocity_3D_bound_vortex([0.5, 1, 0], 3.0, 0.01), [0, 0, around], atol=1e-12)
    np.testing.assert_allclose(
        filament.velocity_3D_trailing_vortex([0.5, 1, 0], 3.0, 10.0), [0, 0, around], atol=1e-12)


def test_a_filament_without_end_turns_the_other_way_against_its_direction():
    axis = np.array([1.0, 0, 0])
    for direction in (1, -1):
        filament = SemiInfiniteFilament(np.zeros(3), axis, 1.0, direction)
        velocity = filament.velocity_3D_trailing_vortex_semiinfinite(axis, [0, 1, 0], 3.0, 1.0)
        np.testing.assert_allclose(velocity, [0, 0, direction * 3.0 / (4 * np.pi)], atol=1e-12)
