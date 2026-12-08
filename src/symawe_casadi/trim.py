"""Quasi-steady states: the model's own equations solved for zero acceleration."""

import casadi as ca
import numpy as np


def turned(quat, rotation):
    """The scalar-first quaternions `quat` (4, n) turned further by the body-frame rotation
    vectors `rotation` (3, n), to first order and of unit norm."""
    turn = ca.vertcat(ca.DM.ones(1, quat.shape[1]), rotation / 2)
    w, v = quat[0, :], quat[1:, :]
    tw, tv = turn[0, :], turn[1:, :]
    spread = lambda scalar: ca.repmat(scalar, 3, 1)
    product = ca.vertcat(w * tw - ca.sum1(v * tv),
                         spread(w) * tv + spread(tw) * v + ca.cross(v, tv))
    return product / ca.repmat(ca.sqrt(ca.sum1(product**2)), 4, 1)


def find_trim(model, x_guess, p, tolerance=1e-9):
    """State at rest near `x_guess` where every point, pulley rope and body is in equilibrium.

    The unknowns are the free point positions, the pulley splits, and the body positions and
    attitudes; velocities are zero and the tether lengths stay as in `x_guess`. `tolerance`
    [m/s^2] bounds the largest remaining acceleration.
    """
    sl = model.layout.x_slices()
    span = lambda name: np.arange(sl[name].start, sl[name].stop)
    moving = np.flatnonzero(~model.system.bodies.fixed)
    of_moving = lambda name: span(name).reshape(-1, 3)[moving].ravel()
    unknown = np.r_[span("pos"), span("pulley_len"), of_moving("body_pos")]
    balance = np.r_[span("vel"), span("pulley_vel"), of_moving("body_vel"),
                    of_moving("body_omega")]
    at_rest = np.array(x_guess, float)
    at_rest[np.r_[span("vel"), span("pulley_vel"), span("winch_vel"), span("body_vel"),
                  span("body_omega")]] = 0
    n_moving = len(moving)
    z = ca.SX.sym("z", len(unknown) + 3 * n_moving)
    x = ca.SX(at_rest)
    x[unknown] = z[:len(unknown)]
    if n_moving:
        rotation = ca.reshape(z[len(unknown):], 3, n_moving)
        quat_index = span("body_quat").reshape(-1, 4)[moving]
        x[quat_index.ravel()] = ca.vec(turned(ca.DM(at_rest[quat_index].T), rotation))
    residual = ca.Function("residual", [z], [model.rhs(x, p)[balance]])
    solver = ca.rootfinder("trim", "newton", residual,
                           {"linear_solver": "csparse", "abstol": tolerance, "max_iter": 200,
                            "line_search": False})
    z_trim = solver(np.r_[at_rest[unknown], np.zeros(3 * n_moving)])
    return np.asarray(ca.Function("state", [z], [x])(z_trim)).ravel()
