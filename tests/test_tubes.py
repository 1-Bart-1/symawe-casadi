import numpy as np
import pytest

from conftest import SETTINGS, system_of
from symawe_casadi import Model
from test_model import trimmed

LENGTH = 2.0
TIP_MASS = 1.0
NODE_MASS = 0.2
EA, GA, GJ, EI, SHEAR_COEFF = 1e7, 2e4, 300.0, 800.0, 8 / 9
G = SETTINGS["system"]["g_earth"]


def cantilever(n_elements, inner_mass=NODE_MASS, clamped=True, riders=None):
    """A tube of `n_elements` along x, clamped at x = 0, a mass on a point at its tip unless
    the points are its `riders`."""
    last = f"node_{n_elements}"
    tip = [dict(name="tip", pos_ENU=[LENGTH, 0, 0], body=last, extra_mass=TIP_MASS)]
    return system_of(
        points=riders or tip,
        bodies=[dict(name=f"node_{k}", pos_ENU=[LENGTH * k / n_elements, 0, 0],
                     Q_KA2ENU=[1.0, 0, 0, 0],
                     extra_mass=inner_mass if 0 < k < n_elements else NODE_MASS,
                     extra_inertia_KA=(0.01 * np.eye(3)).tolist(), fixed=clamped and k == 0)
                for k in range(n_elements + 1)],
        tubes=[dict(name=f"tube_{k}", bodies=[f"node_{k}", f"node_{k + 1}"], EA=EA, GA=GA, GJ=GJ,
                    EIy=EI, EIz=EI, shear_coeff=SHEAR_COEFF, damping=0.01)
               for k in range(n_elements)])


@pytest.mark.parametrize("n_elements", [1, 4])
def test_cantilever_tip_deflects_as_timoshenko_beam_theory(n_elements):
    tip = trimmed(cantilever(n_elements), "pos")["pos"][0]
    nodes = np.linspace(0, LENGTH, n_elements + 1)[1:]
    loads = G * (NODE_MASS + TIP_MASS * (nodes == LENGTH))
    expected = np.sum(loads * (nodes**2 * (3 * LENGTH - nodes) / (6 * EI)
                               + nodes / (SHEAR_COEFF * GA)))
    assert np.isclose(-tip[2], expected, rtol=2e-3)


def test_split_cantilever_bends_as_one_built_that_fine():
    built, split = cantilever(4, inner_mass=NODE_MASS / 4), cantilever(1)
    split.split_tubes(4)
    tips = [trimmed(system, "pos")["pos"] for system in (built, split)]
    assert np.allclose(*tips, rtol=0, atol=1e-9)


def test_each_tube_joins_its_two_bodies():
    assert Model(cantilever(3)).tube_bodies.tolist() == [[0, 1], [1, 2], [2, 3]]


def test_free_tube_falls_as_fast_as_the_point_riding_it():
    rider = dict(name="rider", pos_ENU=[0.5 * LENGTH, 0, 0], tube="tube_0", extra_mass=TIP_MASS)
    model = Model(cantilever(1, clamped=False, riders=[rider]))
    fall = model.evaluate(model.state(), model.parameters(), "d.body_vel")["d.body_vel"]
    assert np.allclose(fall, [0, 0, -G])
