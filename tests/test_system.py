import numpy as np
import pytest

from conftest import hanging_line
from symawe_casadi import LibraryError, Model
from test_properties import fabric
from test_tubes import LENGTH, cantilever


def test_what_segments_tubes_and_faces_join_is_a_row_each():
    line = hanging_line(3)
    for system in (line, Model(line).system):
        assert system.ends("segments").tolist() == [[0, 1], [1, 2], [2, 3]]
    assert cantilever(2).ends("tubes").tolist() == [[0, 1], [1, 2]]
    canopy = fabric()
    corners = [canopy.names("points").index(name) for name in ("rib0_0", "rib0_te", "rib1_te")]
    assert canopy.ends("faces").tolist() == [corners]
    with pytest.raises(LibraryError, match="only segments, tubes and faces have ends"):
        line.ends("points")


def test_the_lines_of_tubes_are_places_by_tube_and_part():
    system = cantilever(2)
    pos, quat = (np.array([getattr(body, name) for body in system.bodies])
                 for name in ("pos", "quat"))
    lines = system.tube_lines(pos, quat, parts=4)
    along = LENGTH / 2 * (np.arange(2)[:, None] + np.linspace(0, 1, 5))
    np.testing.assert_allclose(lines, along[..., None] * [1.0, 0, 0], atol=1e-12)
    with pytest.raises(LibraryError, match="at least one part"):
        system.tube_lines(pos, quat, parts=0)
