"""A kite system as arrays, one block per kind of component.

Indices are 0-based positions in the block they point into. Positions are in the world
frame (east, north, up) [m].
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Environment:
    """Gravity, atmosphere and wind."""

    g: float = 9.81
    wind_ground: np.ndarray = field(default_factory=lambda: np.zeros(3))
    "wind vector [m/s] at the reference height"
    profile_law: int = 0
    "0 constant, 1 exponential, 2 logarithmic, 3 exponential-logarithmic"
    h_ref: float = 6.0
    "reference height [m] of the wind profile"
    alpha: float = 0.08163
    "exponent of the exponential wind profile"
    z0: float = 0.0002
    "surface roughness [m]"
    rho_0: float = 1.225
    "air density [kg/m^3] at ground level and 15 degC"
    temp_ref: float = 15.0
    "temperature [degC] at the reference height"
    height_ground: float = 0.0
    "height [m] of the ground station above sea level"
    cd_tether: float = 1.1
    "drag coefficient of every line"


@dataclass
class Points:
    """Point masses; a fixed point does not move."""

    names: list
    pos: np.ndarray
    "positions [m], (n, 3)"
    fixed: np.ndarray
    extra_mass: np.ndarray
    "mass [kg] on top of half the mass of each attached line"
    area: np.ndarray
    "drag area [m^2]"
    drag_coeff: np.ndarray
    damping_b: np.ndarray
    "damping [1/s] per wing body axis against the frame following the wing, (n, 3)"
    body: np.ndarray = None
    "body a point rides rigidly, where it is placed, -1 for none"
    tube: np.ndarray = None
    "tube whose deflected centreline a point rides, where it is placed, -1 for none"

    def __post_init__(self):
        for name in ("body", "tube"):
            if getattr(self, name) is None:
                setattr(self, name, -np.ones(len(self.names), int))

    def __len__(self):
        return len(self.names)

    @property
    def free(self):
        """Whether each point moves on its own, with a state of its own."""
        return ~self.fixed & (self.body < 0) & (self.tube < 0)


@dataclass
class Segments:
    """Straight spring-damper lines between two points."""

    names: list
    src: np.ndarray
    dst: np.ndarray
    rest_length: np.ndarray
    "[m]; replaced by the pulley or tether a segment belongs to"
    diameter: np.ndarray
    "[m]"
    density: np.ndarray
    "[kg/m^3]"
    unit_stiffness: np.ndarray
    "EA [N]"
    unit_damping: np.ndarray
    "[N s]"
    compression_frac: np.ndarray
    compression_damping_frac: np.ndarray
    has_drag: np.ndarray

    def __len__(self):
        return len(self.names)


@dataclass
class Pulleys:
    """Pairs of segments of one rope running over a pulley."""

    segments: np.ndarray
    "(n, 2)"
    efficiency: np.ndarray
    damping: np.ndarray
    "[N s/m]"
    friction_epsilon: np.ndarray
    "[m/s]"

    def __len__(self):
        return len(self.segments)


@dataclass
class Tethers:
    """Chains of equal segments whose total rest length is a state."""

    segments: list
    "segment indices of each tether"
    length: np.ndarray
    "initial rest length [m] of each tether"

    def __len__(self):
        return len(self.segments)


@dataclass
class Winches:
    """Torque-controlled drums reeling one tether each."""

    tether: np.ndarray
    point: np.ndarray
    drum_radius: np.ndarray
    "[m]"
    gear_ratio: np.ndarray
    inertia: np.ndarray
    "[kg m^2] seen from the motor"
    coulomb_friction: np.ndarray
    "[N]"
    viscous_friction: np.ndarray
    "[N s/m]"
    friction_epsilon: np.ndarray
    "[rad/s] of the motor"
    brake: np.ndarray

    def __len__(self):
        return len(self.tether)


@dataclass
class AeroMesh:
    """The wing's aerodynamic panels, tied to the structural points of its struts.

    Refined section `j` lies between struts `strut_left[j]` and `strut_left[j] + 1` at weight
    `strut_weight[j]` on the left one, shifted by `le_offset_b[j]` and `te_offset_b[j]`. Panel
    `i` lies between sections `i` and `i + 1`.
    """

    strut_le: np.ndarray
    "point index of the leading edge of each strut"
    strut_te: np.ndarray
    strut_left: np.ndarray
    strut_weight: np.ndarray
    le_offset_b: np.ndarray
    "(n_sections, 3) [m]"
    te_offset_b: np.ndarray
    inflow_le_frac: float
    "share of the leading edge in a strut's apparent wind"
    chord_weight: np.ndarray
    "per panel"
    alpha_grid: np.ndarray
    "angles of attack [rad] the polars are tabulated at"
    cl: np.ndarray
    "(n_panels, n_alpha)"
    cd: np.ndarray
    cm: np.ndarray
    spanwise_b: np.ndarray
    force_scale: float


@dataclass
class Wing:
    """A wing of free points whose body frame is fitted from weighted point groups."""

    origin: np.ndarray
    "weights over all points of the frame origin"
    z_from: np.ndarray
    z_to: np.ndarray
    y_from: np.ndarray
    y_to: np.ndarray
    base_point: int
    "point the frame following the wing turns about"
    mesh: AeroMesh


@dataclass
class Bodies:
    """Rigid bodies, each with its centre of mass at its origin and its principal axes along
    its frame."""

    names: list
    pos: np.ndarray
    "(n, 3) [m]"
    quat: np.ndarray
    "body-to-world rotation, scalar first, (n, 4)"
    mass: np.ndarray
    "[kg], without the points riding it"
    inertia: np.ndarray
    "principal moments of inertia [kg m^2], (n, 3)"
    fixed: np.ndarray = None
    "whether a body is held where it is placed"

    def __post_init__(self):
        if self.fixed is None:
            self.fixed = np.zeros(len(self.names), bool)

    def __len__(self):
        return len(self.names)


@dataclass
class Tubes:
    """Inflated tubes joining two bodies, each a two-node Timoshenko element unstrained in the
    bodies' initial pose."""

    names: list
    body_a: np.ndarray
    body_b: np.ndarray
    axial_stiffness: np.ndarray
    "EA [N]"
    shear_stiffness: np.ndarray
    "GA [N]"
    torsion_stiffness: np.ndarray
    "GJ [N m^2]"
    bending_stiffness: np.ndarray
    "EI [N m^2], the same about both axes"
    shear_coeff: np.ndarray
    damping: np.ndarray
    "Rayleigh stiffness-proportional damping [s]"

    def __len__(self):
        return len(self.names)


def no_bodies():
    return Bodies(names=[], pos=np.zeros((0, 3)), quat=np.zeros((0, 4)), mass=np.zeros(0),
                  inertia=np.zeros((0, 3)))


def no_tubes():
    return Tubes([], *(np.zeros(0, int),) * 2, *(np.zeros(0),) * 6)


@dataclass
class KiteSystem:
    """Everything a model is assembled from."""

    points: Points
    segments: Segments
    pulleys: Pulleys
    tethers: Tethers
    winches: Winches
    wing: Wing
    environment: Environment
    bodies: Bodies = field(default_factory=no_bodies)
    tubes: Tubes = field(default_factory=no_tubes)
