"""A panel between two sections of a wing."""

import numpy as np

from . import library
from .Filament import BoundFilament
from .utils import jit_dot, jit_norm


class Panel:
    """The part of a wing between `section_1` and `section_2`, with its vortices and polars.

    `x_airf` is normal to the chord, `y_airf` along it from leading to trailing edge and
    `z_airf` along the span towards section 1.
    """

    def __init__(self, section_1, section_2, aerodynamic_center, control_point, bound_point_1,
                 bound_point_2, x_airf, y_airf, z_airf):
        self._LE_point_1, self._LE_point_2 = section_1.LE_point, section_2.LE_point
        self._TE_point_1, self._TE_point_2 = section_1.TE_point, section_2.TE_point
        self._corner_points = np.array(
            [self._LE_point_1, self._TE_point_1, self._TE_point_2, self._LE_point_2])
        self._panel_polar_data = blend_polars(section_1.polar_data, section_2.polar_data)
        self._aerodynamic_center = aerodynamic_center
        self._control_point = control_point
        self._bound_point_1, self._bound_point_2 = bound_point_1, bound_point_2
        self._x_airf, self._y_airf, self._z_airf = x_airf, y_airf, z_airf
        self._width = jit_norm(bound_point_2 - bound_point_1)
        # square to the span, as the flow around the section is
        chords = [self._TE_point_1 - self._LE_point_1, self._TE_point_2 - self._LE_point_2]
        self._chord = float(np.mean([jit_norm(chord - jit_dot(chord, z_airf) * z_airf)
                                     for chord in chords]))
        self._va = None
        self._ribs = (np.array(self._TE_point_1, float), np.array(self._TE_point_2, float),
                      np.array(control_point, float))
        self.set_leg_end_points(*self._ribs[:2])

    def set_leg_end_points(self, te_point_1, te_point_2, control_point=None):
        """Let the wake leave at the two points on the trailing edge, and move the control
        point where one is given."""
        self._TE_point_1 = np.asarray(te_point_1, float)
        self._TE_point_2 = np.asarray(te_point_2, float)
        if control_point is not None:
            self._control_point = np.asarray(control_point, float)
        self._filaments = [BoundFilament(self._bound_point_2, self._bound_point_1),
                           BoundFilament(self._bound_point_1, self._TE_point_1),
                           BoundFilament(self._TE_point_2, self._bound_point_2)]

    def reset_legs_to_ribs(self):
        """Let the wake leave at the ends of the sections again."""
        self.set_leg_end_points(*(np.copy(point) for point in self._ribs))

    @property
    def x_airf(self):
        return self._x_airf

    @property
    def y_airf(self):
        return self._y_airf

    @property
    def z_airf(self):
        return self._z_airf

    @property
    def va(self):
        """Apparent velocity [m/s] at the control point."""
        return self._va

    @va.setter
    def va(self, value):
        self._va = value

    @property
    def aerodynamic_center(self):
        return self._aerodynamic_center

    @property
    def control_point(self):
        return self._control_point

    @property
    def corner_points(self):
        """Leading and trailing edge of section 1, trailing and leading edge of section 2."""
        return self._corner_points

    @property
    def bound_point_1(self):
        return self._bound_point_1

    @property
    def bound_point_2(self):
        return self._bound_point_2

    @property
    def width(self):
        """Length [m] of the bound vortex."""
        return self._width

    @property
    def chord(self):
        """Mean chord [m] of the sections, square to the span."""
        return self._chord

    @property
    def TE_point_1(self):
        return self._TE_point_1

    @property
    def TE_point_2(self):
        return self._TE_point_2

    @property
    def LE_point_1(self):
        return self._LE_point_1

    @property
    def LE_point_2(self):
        return self._LE_point_2

    @property
    def filaments(self):
        """The bound vortex, the two legs and, once there is a flow, the two wake vortices."""
        return self._filaments

    @property
    def panel_polar_data(self):
        """Columns of angle of attack [rad], lift, drag and moment coefficient."""
        return self._panel_polar_data

    def compute_relative_alpha_and_relative_velocity(self, induced_velocity):
        """Angle of attack [rad] and velocity with `induced_velocity` added to the panel's."""
        velocity = self.va + induced_velocity
        alpha, _ = library.section_flow(velocity, self.y_airf, self.x_airf)
        return alpha[0], velocity

    def compute_cl(self, alpha):
        return np.interp(alpha, *self._panel_polar_data[:, :2].T)

    def compute_cd_cm(self, alpha):
        angles, _, cd, cm = self._panel_polar_data.T
        return np.interp(alpha, angles, cd), np.interp(alpha, angles, cm)

    def compute_velocity_induced_bound_2D(self, evaluation_point):
        """Velocity of an infinite vortex of unit circulation along the bound one."""
        panels, flow = row_of([self]), self.y_airf
        whole, less = (library.induction(rings, evaluation_point, panels, flow, 1e-20)
                       for rings in (library.WHOLE, library.WITHOUT_OWN_2D))
        return (whole - less)[:, 0, 0]

    def compute_velocity_induced_single_ring_semiinfinite(
            self, evaluation_point, evaluation_point_on_bound, va_norm, va_unit, gamma,
            core_radius_fraction):
        """Velocity of the panel's horseshoe of circulation `gamma`, its wake along `va_unit`;
        without its bound vortex where the point lies on that."""
        rings = library.WITHOUT_BOUND if evaluation_point_on_bound else library.WHOLE
        wake = float(va_norm) * np.asarray(va_unit, float)
        return gamma * library.induction(rings, evaluation_point, row_of([self]), wake,
                                         core_radius_fraction)[:, 0, 0]

    def compute_filaments_for_plotting(self):
        """Start, end and colour of each vortex."""
        drawn = [[filament.x1, filament.x2, "green" if k else "magenta"]
                 for k, filament in enumerate(self.filaments[:3])]
        for filament in self.filaments[3:]:
            far = filament.x1 + self.chord * self.va / jit_norm(self.va)
            drawn.append([filament.x1, far, "orange"] if filament.filament_direction == 1
                         else [far, filament.x1, "red"])
        return drawn


def blend_polars(one, other):
    """The mean of two polars; where their angles differ, on those of both."""
    one, other = np.asarray(one, float), np.asarray(other, float)
    if one.shape == other.shape and np.array_equal(one[:, 0], other[:, 0]):
        return 0.5 * (one + other)
    angles = np.union1d(one[:, 0], other[:, 0])
    blended = [0.5 * (np.interp(angles, one[:, 0], one[:, k])
                      + np.interp(angles, other[:, 0], other[:, k])) for k in (1, 2, 3)]
    return np.column_stack([angles, *blended])


def row_of(panels):
    """The geometry of `panels` as the library takes it."""
    named = {"x": "y_airf", "y": "z_airf", "z": "x_airf", "chord": "chord", "width": "width",
             "aero_centre": "aerodynamic_center", "control_point": "control_point",
             "bound_1": "bound_point_1", "bound_2": "bound_point_2", "te_1": "TE_point_1",
             "te_2": "TE_point_2"}
    return library.Panels(len(panels), **{
        ours: np.array([getattr(panel, theirs) for panel in panels], float)
        for ours, theirs in named.items()})
