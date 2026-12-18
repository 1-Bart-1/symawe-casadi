"""Kernel-backend MWE: a chain of point masses hanging from an anchor, released level.

One kernel (a segment) is written once; CasADi gives its Jacobian and maps it over every
segment. The wiring is two index arrays. Linearly implicit Euler with a sparse solve.
Same system and method as chain.jl:

    python scripts/kernel_mwe/chain.py
"""

import time

import casadi as ca
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

N, REST, STIFFNESS, DAMPING, MASS = 20, 1.0, 1e4, 50.0, 0.1
GRAVITY = np.array([0.0, 0.0, -9.81])
DT, STEPS = 0.01, 500

# ---- the kernel: one segment --------------------------------------------------------------
pos_a, pos_b, vel_a, vel_b = (ca.SX.sym(name, 3) for name in ("pos_a", "pos_b", "vel_a", "vel_b"))
delta = pos_b - pos_a
length = ca.norm_2(delta)
unit = delta / length
tension = STIFFNESS * (length - REST) + DAMPING * ca.dot(vel_b - vel_a, unit)
inputs = ca.vertcat(pos_a, pos_b, vel_a, vel_b)
pull = tension * unit  # on point a; point b gets minus it
segment = ca.Function("segment", [inputs], [pull, ca.jacobian(pull, inputs)]).map(N)

# ---- the wiring: segment k joins point k to point k + 1; point 0 is anchored ---------------
src, dst = np.arange(N), np.arange(1, N + 1)


def state_index(points, offset):
    """State indices of the points' three components, -1 for the anchor."""
    index = offset + 3 * (points[:, None] - 1) + np.arange(3)
    return np.where(points[:, None] > 0, index, -1)


columns = np.hstack([state_index(src, 0), state_index(dst, 0),
                     state_index(src, 3 * N), state_index(dst, 3 * N)])  # (N, 12)
rows = np.stack([state_index(src, 3 * N), state_index(dst, 3 * N)])     # (2, N, 3)


def rate_and_jacobian(x):
    pos, vel = np.zeros((N + 1, 3)), np.zeros((N + 1, 3))
    pos[1:], vel[1:] = x[:3 * N].reshape(N, 3), x[3 * N:].reshape(N, 3)
    pulls, jacobians = segment(np.hstack([pos[src], pos[dst], vel[src], vel[dst]]).T)
    pulls = np.array(pulls).T                                          # (N, 3)
    jacobians = np.array(jacobians).reshape(3, N, 12).transpose(1, 0, 2) / MASS

    force = np.zeros((N + 1, 3))
    np.add.at(force, src, pulls)
    np.add.at(force, dst, -pulls)
    rate = np.concatenate([x[3 * N:], (force[1:] / MASS + GRAVITY).ravel()])

    row = np.broadcast_to(rows[..., None], (2, N, 3, 12))
    col = np.broadcast_to(columns[None, :, None, :], (2, N, 3, 12))
    value = np.stack([jacobians, -jacobians])
    used = (row >= 0) & (col >= 0)
    kinematic = np.arange(3 * N)
    jacobian = sp.coo_matrix(
        (np.concatenate([value[used], np.ones(3 * N)]),
         (np.concatenate([row[used], kinematic]), np.concatenate([col[used], kinematic + 3 * N]))),
        shape=(6 * N, 6 * N)).tocsc()
    return rate, jacobian


x = np.zeros(6 * N)
x[:3 * N:3] = REST * np.arange(1, N + 1)
identity = sp.identity(6 * N, format="csc")
start = time.perf_counter()
for _ in range(STEPS):
    rate, jacobian = rate_and_jacobian(x)
    x += spla.spsolve(identity - DT * jacobian, DT * rate)
seconds = time.perf_counter() - start
print("tip at t = 5 s:", np.round(x[3 * N - 3:3 * N], 9))
print(f"{1e6 * seconds / STEPS:.0f} us per step")
