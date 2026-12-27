"""What a structure document says by name, as functions: the stiffnesses of inflated tubes and
how they soften, the coefficients of flat plates, and the frame of a body along a line."""

import json
from collections import namedtuple
from collections.abc import Mapping
from ctypes import byref

import numpy as np

from .library import TubeLaw, library

TubeRigidities = namedtuple("TubeRigidities", "EA GA GJ EI")


def breukels_constants(constants):
    """The constants C1 to C19 of Breukels' fits, from the `parameters` of a tube's material or
    as they are; None where there are none."""
    if isinstance(constants, Mapping):
        constants = [constants[f"C{number}"] for number in range(1, 20)]
    if constants is None:
        return None
    constants = np.ascontiguousarray(constants, float)
    if constants.shape != (19,):
        raise ValueError("Breukels' fits take their constants C1 to C19")
    return constants


def not_given(number):
    return np.nan if number is None else number


def tube_rigidities(radius, pressure, constants, membrane_stiffness=None):
    """The rigidities EA, GA [N], GJ and EI [N m²] of an inflated tube of a `radius` [m] at a
    `pressure` [Pa] as it begins to deform, as a tube of a structure document has them: by
    Breukels' fits with their `constants`, the `parameters` of the tube's material, or, with a
    `membrane_stiffness` [N/m], by that of its fabric, and in torsion by the fits."""
    rigidities = np.empty(4)
    library.symawe_tube_stiffness(radius, pressure, breukels_constants(constants),
                                  not_given(membrane_stiffness), rigidities)
    return TubeRigidities(*rigidities)


def tube_law(name, is_torsion, radius, pressure, constants, membrane_stiffness):
    law = TubeLaw()
    library.symawe_tube_law(name.encode(), is_torsion, radius, pressure,
                            breukels_constants(constants), not_given(membrane_stiffness),
                            byref(law))
    return law


def tube_torsion_law(radius, pressure, constants, law="breukels"):
    """How the torsion of such a tube softens, as the `torsion_law` `law` of a structure
    document has it: `breukels` or `linear`."""
    return tube_law(law, True, radius, pressure, constants, None)


def tube_bending_law(radius, pressure, constants=None, law="breukels", membrane_stiffness=None):
    """How the bending of such a tube softens, as the `bending_law` `law` of a structure
    document has it: `breukels`, a power law from half the collapse moment of Breukels'
    cantilever to that, `saturating`, the curve of that cantilever itself, `comer_levy`, the
    power law nearest to the wrinkled section of Comer and Levy, or `linear`. With a
    `membrane_stiffness` [N/m] the tube bends at first by its fabric, and `comer_levy` needs no
    `constants`."""
    return tube_law(law, False, radius, pressure, constants, membrane_stiffness)


def breukels_tip_force(deflection, radius, pressure, constants):
    """The tip force [N] of Breukels' cantilever of 1 m of such a tube at each `deflection` [m]
    of its tip."""
    deflections = np.ascontiguousarray(deflection, float)
    forces = np.empty(deflections.size)
    library.symawe_breukels_tip_force(radius, pressure, breukels_constants(constants),
                                      deflections.size, deflections.ravel(), forces)
    return forces.reshape(deflections.shape)[()]


def breukels_collapse_deflection(radius, pressure, constants):
    """The deflection [m] of its tip at which that cantilever collapses."""
    return library.symawe_breukels_collapse(radius, pressure, breukels_constants(constants))


def create_plate_interpolations(alpha_cl, cl, cd, alpha_cd=None):
    """The lift and the drag coefficient of the flat plates of a wing with this `plate_polar`,
    lists of `cl` over the angles `alpha_cl` [deg] and of `cd` over `alpha_cd`, by default the
    same: two functions of angles of attack [deg], the splines through the lists as that wing
    has them, level beyond the angles that both lists have."""
    polar = json.dumps({"alpha_cl": list(alpha_cl), "cl": list(cl), "cd": list(cd),
                        "alpha_cd": list(alpha_cl if alpha_cd is None else alpha_cd)}).encode()

    def coefficients(alpha):
        angles = np.ascontiguousarray(alpha, float)
        found = np.empty((2, angles.size))
        library.symawe_plate_polar(polar, angles.size, angles.ravel(), found[0], found[1])
        return found.reshape(2, *angles.shape)

    return (lambda alpha: coefficients(alpha)[0][()]), (lambda alpha: coefficients(alpha)[1][()])


def frame_quaternion(x_dir, ref, ref_is_y=False):
    """The rotation, as a quaternion scalar first, of the frame whose x axis is along `x_dir`
    and whose z axis is along the part of `ref` square to it: the `Q_b_to_w` of a body that
    lies along a line. With `ref_is_y` the reference is that of the y axis."""
    quat = np.empty(4)
    library.symawe_frame_quaternion(np.array(x_dir, float), np.array(ref, float), ref_is_y, quat)
    return quat


def frame_quaternion_xy(x_dir, y_ref):
    """`frame_quaternion` with the y axis along the part of `y_ref` square to `x_dir`."""
    return frame_quaternion(x_dir, y_ref, ref_is_y=True)
