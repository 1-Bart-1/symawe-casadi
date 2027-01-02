import numpy as np

from conftest import system_of
from symawe_casadi import Model

MODULUS, THICKNESS, POISSON = 588e6, 0.6e-3, 0.4
SIDE, PRESSURE = 1.2 / np.sqrt(2), 5e3
# of Jarasjarungkiat, Wüchner and Bletzinger, "A wrinkling model based on material modification
# for isotropic and orthotropic membranes", 2008: how far the middle, the middle of a side and a
# corner move [m], and the stress in the middle [Pa]
MIDDLE, EDGE, CORNER, STRESS = 0.2175, 0.1203, 0.0494, 3.9e6


def two_sheets(n):
    """The places of two flat square sheets of `n` by `n` cells joined at their rims, the upper
    one's first and row by row, their triangles, facing out, and the lower point of each upper."""
    along = np.linspace(-SIDE / 2, SIDE / 2, n + 1)
    upper = np.array([[x, y, 0.0] for x in along for y in along])
    inside = np.abs(upper).max(axis=1) < SIDE / 2 - 1e-9
    below = np.arange(len(upper))
    below[inside] = len(upper) + np.arange(inside.sum())
    triangles = []
    for i, j in np.ndindex(n, n):
        a = i * (n + 1) + j
        b, c, d = a + n + 1, a + n + 2, a + 1
        triangles += [(a, b, c), (a, c, d)] if (i < n / 2) == (j < n / 2) else [(a, b, d),
                                                                              (b, c, d)]
    triangles = np.array(triangles)
    return (np.vstack([upper, upper[inside]]),
            np.vstack([triangles, below[triangles][:, ::-1]]), below)


def test_a_square_airbag_wrinkles_to_the_shape_others_found():
    n = 16
    flat, triangles, below = two_sheets(n)
    names = [f"p{k}" for k in range(len(flat))]
    fabric = dict(areal_density=0.1, membrane_stiffness=MODULUS * THICKNESS)
    model = Model(system_of(
        materials=[dict(name="fabric", law="membrane", parameters=fabric)],
        points=[dict(name=name, pos_ENU=place.tolist(), extra_mass=0.0)
                for name, place in zip(names, flat)],
        wings=[dict(name="bag", canopy_material="fabric", canopy_model="membrane",
                    aero_mode="none", dynamics_type="PARTICLE_DYNAMICS", origin_idx="p0",
                    z_ref_points=["p0", "p1"], y_ref_points=["p0", names[n + 1]])],
        canopy_faces=[dict(name=f"face{k}", wing="bag", poisson_ratio=POISSON,
                           points=[names[corner] for corner in corners])
                      for k, corners in enumerate(triangles)]))
    p = model.parameters(g=0.0)

    share = 1 - (2 * flat[:, :2] / SIDE) ** 2
    pos = flat * 0.92
    pos[:, 2] = 0.2 * np.sqrt(np.clip(share.prod(axis=1), 0, None))
    pos[len(below):, 2] *= -1
    x = model.state(pos=pos)
    for _ in range(12):  # the pressure follows the fabric as it turns
        first, second, third = (pos[triangles[:, k]] for k in range(3))
        push = PRESSURE / 6 * np.cross(second - first, third - first)
        force = np.zeros_like(pos)
        for k in range(3):
            np.add.at(force, triangles[:, k], push)
        model.part(p, "p.external_force")[:] = force
        x, found = model.find_equilibrium(x, p, hold_pose=False, rtol=1e-7)
        assert found.converged
        pos = np.array(model.part(x, "x.pos"))

    middle, edge = (n + 1) * (n // 2) + n // 2, n // 2
    height = np.linalg.norm(pos[middle] - pos[below[middle]])
    width = np.linalg.norm(pos[edge] - pos[len(below) - 1 - edge])
    diagonal = np.linalg.norm(pos[0] - pos[len(below) - 1])
    tension = model.evaluate(x, p, "face_tension")["face_tension"]
    at_middle = tension[(triangles == middle).any(axis=1)]
    np.testing.assert_allclose([height / 2, (1.2 - diagonal) / 2], [MIDDLE, CORNER], rtol=0.01)
    np.testing.assert_allclose((SIDE - width) / 2, EDGE, rtol=0.04)
    np.testing.assert_allclose(at_middle.mean() / THICKNESS, STRESS, rtol=0.08)
    wrinkled = tension[:, 0] < 2e-3 * tension[:, 1]
    assert wrinkled.mean() > 0.7
