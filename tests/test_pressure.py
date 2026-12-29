import numpy as np
from scipy.spatial.transform import Rotation

from conftest import RIBS

TURNED = Rotation.from_euler("xyz", [0.3, -0.2, 0.8])
FRACTIONS = (0.0, 0.3, 0.6)
ALPHA = np.radians([-40.0, -10.0, 0.0, 8.0, 20.0, 40.0])
DELTA = np.array([-0.3, 0.0, 0.2])
CHORDS = [dict(name=f"rib{k}", wing="wing", type="STATIC",
               points=[f"rib{k}_{j}" for j in (0, 1, 2, "te")]) for k in range(len(RIBS))]


def thick_contour(n=24):
    """A cambered section from its trailing edge over the top to the nose and back, a row per
    deflection of a flap at 0.6 chords."""
    around = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.5 * (1 + np.cos(around))
    y = 0.09 * np.sin(around) * np.sqrt(x) + 0.06 * x * (1 - x)
    return x, y[:, None] - np.maximum(x - 0.6, 0)[:, None] * np.tan(DELTA)


def surface_of(x, y, deltas=DELTA):
    """A made-up pressure and friction, smooth in `alpha` and `delta`, on a contour, the same on
    every rib but for a factor."""
    alpha, delta = np.meshgrid(ALPHA, deltas, indexing="ij")
    place = x[:, None, None]
    upper = np.sign(y[:, len(deltas) // 2] - 0.06 * x * (1 - x))[:, None, None]
    cp = -upper * np.sin(alpha + 0.1) * 4 * np.sqrt((1.05 - place) / (place + 0.05)) + 2 * delta
    cf = 0.004 / np.sqrt(place + 0.02) + 0.01 * alpha**2
    of_ribs = [1.0, 1.2, 0.9]
    contour = dict(x=[np.repeat(x[:, None], len(deltas), 1).tolist()] * 3, y=[y.tolist()] * 3)
    return dict(alpha=ALPHA.tolist(), delta=list(deltas), **contour,
                cp=[(k * cp).tolist() for k in of_ribs], cf=[(k * cf).tolist() for k in of_ribs])
