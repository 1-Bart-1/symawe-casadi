import numpy as np
import pytest

from conftest import NO_PULLEYS, NO_WINCHES
from symawe_casadi import Environment, KiteSystem, Model, Points, Segments, Tethers
from symawe_casadi.system import Bodies, Tubes
from symawe_casadi.trim import find_trim

LENGTH = 2.0
TIP_MASS = 1.0
NODE_MASS = 0.2
EA, GA, GJ, EI, SHEAR_COEFF = 1e7, 2e4, 300.0, 800.0, 8 / 9
G = 9.81


def cantilever(n_elements):
    """A tube of `n_elements` along x, clamped at x = 0, a mass on a point at its tip."""
    n = n_elements + 1
    bodies = Bodies(names=[f"node_{k}" for k in range(n)],
                    pos=np.c_[np.linspace(0, LENGTH, n), np.zeros(n), np.zeros(n)],
                    quat=np.tile([1.0, 0, 0, 0], (n, 1)), mass=np.full(n, NODE_MASS),
                    inertia=np.full((n, 3), 0.01), fixed=np.r_[True, np.zeros(n - 1, bool)])
    tubes = Tubes(names=[f"tube_{k}" for k in range(n - 1)], body_a=np.arange(n - 1),
                  body_b=np.arange(1, n), axial_stiffness=np.full(n - 1, EA),
                  shear_stiffness=np.full(n - 1, GA), torsion_stiffness=np.full(n - 1, GJ),
                  bending_stiffness=np.full(n - 1, EI), shear_coeff=np.full(n - 1, SHEAR_COEFF),
                  damping=np.full(n - 1, 0.01))
    tip = Points(names=["tip"], pos=np.array([[LENGTH, 0, 0]]), fixed=np.zeros(1, bool),
                 extra_mass=np.array([TIP_MASS]), area=np.zeros(1), drag_coeff=np.zeros(1),
                 damping_b=np.zeros((1, 3)), body=np.array([n - 1]))
    no_segments = Segments([], *(np.zeros(0, int),) * 2, *(np.zeros(0),) * 7,
                           has_drag=np.zeros(0, bool))
    return KiteSystem(points=tip, segments=no_segments, pulleys=NO_PULLEYS,
                      tethers=Tethers(segments=[], length=np.zeros(0)), winches=NO_WINCHES,
                      wing=None, environment=Environment(g=G), bodies=bodies, tubes=tubes)


@pytest.mark.parametrize("n_elements", [1, 4])
def test_cantilever_tip_deflects_as_timoshenko_beam_theory(n_elements):
    model = Model(cantilever(n_elements))
    p = model.initial_parameters()
    x = find_trim(model, model.initial_state(), p)
    tip = model.outputs(x=x, p=p)["pos"].full()[:, 0]
    nodes = np.linspace(0, LENGTH, n_elements + 1)[1:]
    loads = G * (NODE_MASS + TIP_MASS * (nodes == LENGTH))
    expected = np.sum(loads * (nodes**2 * (3 * LENGTH - nodes) / (6 * EI)
                               + nodes / (SHEAR_COEFF * GA)))
    assert np.isclose(-tip[2], expected, rtol=2e-3)


def test_split_cantilever_bends_as_one_built_that_fine():
    from symawe_casadi.refine import split_tubes
    built, split = cantilever(4), split_tubes(cantilever(1), 4)
    split.bodies.mass[2:] = NODE_MASS
    split.bodies.inertia[2:] = 0.01
    tips = []
    for system in (built, split):
        model = Model(system)
        p = model.initial_parameters()
        tips.append(model.outputs(x=find_trim(model, model.initial_state(), p), p=p)["pos"])
    assert np.allclose(tips[0].full(), tips[1].full(), atol=1e-9)


def test_free_tube_falls_as_fast_as_the_point_riding_it():
    from dataclasses import replace
    system = cantilever(1)
    system.bodies.fixed[:] = False
    system.points = replace(system.points, pos=np.array([[0.5 * LENGTH, 0, 0]]),
                            body=np.array([-1]), tube=np.array([0]))
    model = Model(system)
    xdot = model.rhs(model.initial_state(), model.initial_parameters()).full().ravel()
    body_acc = xdot[model.layout.x_slices()["body_vel"]].reshape(-1, 3)
    assert np.allclose(body_acc, [0, 0, -G])
