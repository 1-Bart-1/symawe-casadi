import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import hanging_line, ribbed_mesh, ribbed_wing
from symawe_casadi import Model


def test_columns_are_known_by_the_components_they_belong_to():
    model = Model(hanging_line(2))
    assert model.names("x.pos") == ["1", "2"]
    assert model.names("p.unit_stiffness") == ["0", "1"]
    winged = Model(ribbed_wing(Rotation.identity(), ribbed_mesh()))
    with pytest.raises(RuntimeError, match="no named component"):
        winged.names("axes")


def test_the_most_stretched_segment_is_told_by_its_name():
    model = Model(hanging_line(2))
    p = model.parameters()
    lower = model.state(pos=np.array([[0, 0, -1.01], [0, 0, -2.04]]))
    assert model.segment_stretch_stats(lower, p) == pytest.approx((0.03, 0.02, "1"))
    slack = model.state(pos=np.array([[0, 0, -0.9], [0, 0, -1.8]]))
    assert model.segment_stretch_stats(slack, p) == (0.0, 0.0, None)
