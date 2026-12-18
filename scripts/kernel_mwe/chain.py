"""Kernel-backend MWE: a chain of point masses hanging from an anchor, released level.

One kernel (a link) is written once; the package compiles it with its Jacobian to C. The wiring
is two index arrays. The package's driver flies it for 5 s with Rodas5P on the Jacobian it
assembles and the block LU it plans. Same system and solver as chain.jl:

    python scripts/kernel_mwe/chain.py [masses]
"""

import sys
import timeit

import casadi as ca
import numpy as np
import scipy.sparse as sp

from symawe_casadi.kernels import kernel
from symawe_casadi.network import Network
from symawe_casadi.simulate import Simulator

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
REST, STIFFNESS, DAMPING, MASS = 1.0, 1e4, 50.0, 0.1
GRAVITY = np.array([0.0, 0.0, -9.81])
DURATION, TOLERANCE, REPEATS = 5.0, 1e-6, 20


@kernel(dict(pos_a=3, pos_b=3, vel_a=3, vel_b=3))
def link(pos_a, pos_b, vel_a, vel_b):
    delta = pos_b - pos_a
    length = ca.norm_2(delta)
    unit = delta / length
    tension = STIFFNESS * (length - REST) + DAMPING * ca.dot(vel_b - vel_a, unit)
    return dict(pull=tension * unit)  # on point a; point b gets minus it


def chain(n):
    """`n` links, link k joining point k to point k + 1, with point 0 the anchor."""
    src, dst, free = np.arange(n), np.arange(1, n + 1), np.arange(1, n + 1)
    net = Network()
    for name in ("x.pos", "x.vel", "d.pos", "d.vel"):
        net.add_field(name, 3, n, rows=False)
    net.add_field("pos", 3, n + 1)
    net.add_field("vel", 3, n + 1)
    net.add_field("force", 3, n + 1, MASS * GRAVITY[:, None])
    net.copy("pos", free, "x.pos")
    net.copy("vel", free, "x.vel")
    net.copy("d.pos", np.arange(n), "x.vel")
    net.apply(link, n, dict(pos_a=("pos", src), pos_b=("pos", dst), vel_a=("vel", src),
                            vel_b=("vel", dst)),
              outputs=dict(pull=[("force", src, 1.0), ("force", dst, -1.0)]))
    net.combine("d.vel", "force", sp.eye(n + 1, n, -1) / MASS)
    return net


x = np.zeros(6 * N)
x[:3 * N:3] = REST * np.arange(1, N + 1)
simulator = Simulator(chain(N), DURATION, TOLERANCE, TOLERANCE)
fly = lambda: simulator.fly(x, np.zeros((1, 0)))[-1]
tip = fly()[3 * N - 3:3 * N]
seconds = min(timeit.repeat(fly, number=1, repeat=REPEATS))
steps, rejected = (simulator.evaluations[name] for name in ("steps", "rejected"))
print(f"{N} masses: {steps} steps, {rejected} rejected")
print("tip at t = 5 s:", np.round(tip, 9))
print(f"{1e6 * seconds / steps:.1f} us per step")
