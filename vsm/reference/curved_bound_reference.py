"""The curved-bound correction and the chord strips of the Python Vortex-Step-Method 2.3.0.

    python vsm/reference/curved_bound_reference.py <src of Vortex-Step-Method>

Writes tests/BodyAerodynamics/data/curved_bound_reference.npz: for each case the arguments of
`assemble_curved_bound_correction_AIC` and its answer, the matrices along x, y and z below each
other, and `thin_airfoil_strips` of two counts. No array has less than one dimension or more than
two, for the tests in C++.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from VSM.core.utils import assemble_curved_bound_correction_AIC, thin_airfoil_strips

NAMES = ("eval_points", "bound_point_1", "bound_point_2", "TE_point_1", "TE_point_2", "chord_dir",
         "chords", "va_norm", "ac_fraction", "core_radius_fraction", "strip_x", "strip_w")


def rings(le, te, ac_fraction, eval_fraction, forward, n_strips, speed, core):
    """The arguments for the wing with the edges `le` and `te` of its sections, its panels in
    the order of the sections or against it, evaluated at `eval_fraction` of the chord."""
    le, te = np.asarray(le, float), np.asarray(te, float)
    bound = le + ac_fraction * (te - le)
    first, second = (slice(1, None), slice(None, -1)) if forward else \
        (slice(None, -1), slice(1, None))
    chord = 0.5 * (te[:-1] + te[1:] - le[:-1] - le[1:])
    chords = np.linalg.norm(chord, axis=1)
    middle = 0.5 * (le[:-1] + le[1:]) + eval_fraction * chord
    strip_x, strip_w = thin_airfoil_strips(n_strips)
    return (middle, bound[first], bound[second], te[first], te[second],
            chord / chords[:, None], chords, speed * (1 + 0.1 * np.arange(len(chords))),
            ac_fraction, core, strip_x, strip_w)


def arc(n, radius=4.0, half_angle=55.0):
    angle = np.radians(np.linspace(-half_angle, half_angle, n + 1))
    le = np.column_stack([0 * angle, radius * np.sin(angle), radius * np.cos(angle)])
    return le, le + [1.0, 0.0, 0.0]


def swept(n):
    y = np.linspace(5.0, -5.0, n + 1)
    le = np.column_stack([0.3 * np.abs(y), y, -0.015 * y**2])
    return le, le + np.column_stack([1.5 - 0.1 * np.abs(y), 0 * y, 0.02 * np.abs(y)])


CASES = {
    "arc": rings(*arc(8), 0.25, 0.25, False, 24, 10.0, 0.05),
    "arc_forward": rings(*arc(8), 0.25, 0.25, True, 24, 10.0, 0.05),
    "swept_few_strips": rings(*swept(6), 0.25, 0.25, False, 7, 20.0, 0.01),
    "swept_forward_other_centre": rings(*swept(5), 0.3, 0.3, True, 12, 15.0, 0.05),
    "swept_off_the_bound": rings(*swept(4), 0.25, 0.4, False, 24, 12.0, 0.05),
    "one_panel": rings(*swept(1), 0.25, 0.25, False, 24, 10.0, 0.05),
}

if __name__ == "__main__":
    stored = {}
    for case, arguments in CASES.items():
        stored |= {f"{case}/{name}": np.atleast_1d(value) for name, value in zip(NAMES, arguments)}
        correction = assemble_curved_bound_correction_AIC(*arguments)
        stored[f"{case}/correction"] = correction.reshape(-1, correction.shape[-1])
    for count in (24, 5):
        stored[f"strips/{count}/x"], stored[f"strips/{count}/w"] = thin_airfoil_strips(count)
    path = Path(__file__).parents[1] / "tests/BodyAerodynamics/data/curved_bound_reference.npz"
    np.savez(path, **stored)
