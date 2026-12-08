"""Quasi-steady states: the model's own equations solved for zero acceleration."""

import casadi as ca
import numpy as np


def find_trim(model, x_guess, p, tolerance=1e-9):
    """State at rest near `x_guess` where every point and pulley rope is in equilibrium.

    The unknowns are the free point positions and the pulley splits; velocities are zero
    and the tether lengths stay as in `x_guess`. `tolerance` [m/s^2] bounds the largest
    remaining acceleration.
    """
    sl = model.layout.x_slices()
    span = lambda name: np.arange(sl[name].start, sl[name].stop)
    unknown = np.r_[span("pos"), span("pulley_len")]
    balance = np.r_[span("vel"), span("pulley_vel")]
    at_rest = np.array(x_guess, float)
    at_rest[np.r_[span("vel"), span("pulley_vel"), span("winch_vel")]] = 0
    z = ca.SX.sym("z", len(unknown))
    x = ca.SX(at_rest)
    x[unknown] = z
    residual = ca.Function("residual", [z], [model.rhs(x, p)[balance]])
    solver = ca.rootfinder("trim", "newton", residual,
                           {"linear_solver": "csparse", "abstol": tolerance, "max_iter": 200})
    at_rest[unknown] = np.asarray(solver(at_rest[unknown])).ravel()
    return at_rest
