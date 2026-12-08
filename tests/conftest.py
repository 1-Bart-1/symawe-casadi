import numpy as np
import pytest

from symawe_casadi import (Environment, KiteSystem, Points, Pulleys, Segments, Tethers,
                           Winches)

NO_PULLEYS = Pulleys(segments=np.zeros((0, 2), int), efficiency=np.zeros(0),
                     damping=np.zeros(0), friction_epsilon=np.zeros(0))
NO_WINCHES = Winches(*(np.zeros(0, int),) * 2, *(np.zeros(0),) * 6, brake=np.zeros(0, bool))


def hanging_line(n_segments, end_mass=10.0, stretch=1.01, wind=(0.0, 0.0, 0.0)):
    """A line of `n_segments` 1 m segments hanging from a fixed top, a mass at its end."""
    n = n_segments
    points = Points(names=[str(i) for i in range(n + 1)],
                    pos=np.c_[np.zeros(n + 1), np.zeros(n + 1), -stretch * np.arange(n + 1)],
                    fixed=np.r_[True, np.zeros(n, bool)],
                    extra_mass=np.r_[np.zeros(n), end_mass], area=np.zeros(n + 1),
                    drag_coeff=np.zeros(n + 1), damping_b=np.zeros((n + 1, 3)))
    segments = Segments(names=[str(i) for i in range(n)], src=np.arange(n),
                        dst=np.arange(1, n + 1), rest_length=np.ones(n),
                        diameter=np.full(n, 0.004), density=np.full(n, 724.0),
                        unit_stiffness=np.full(n, 1e5), unit_damping=np.full(n, 1e3),
                        compression_frac=np.full(n, 0.1),
                        compression_damping_frac=np.ones(n), has_drag=np.ones(n, bool))
    return KiteSystem(points=points, segments=segments, pulleys=NO_PULLEYS,
                      tethers=Tethers(segments=[], length=np.zeros(0)), winches=NO_WINCHES,
                      wing=None, environment=Environment(wind_ground=np.array(wind)))


@pytest.fixture
def line():
    return hanging_line(10)
