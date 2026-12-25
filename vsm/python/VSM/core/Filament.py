"""The straight vortices a panel's horseshoe is made of."""

from abc import ABC, abstractmethod

import numpy as np

from . import library


class Filament(ABC):
    """A straight vortex from `x1`."""

    def __init__(self, x1=(0.0, 0.0, 0.0)):
        self._x1 = np.array(x1, float)

    @property
    def x1(self):
        return self._x1

    @property
    @abstractmethod
    def end(self):
        """Its other end or, of one without end, its direction."""

    def velocity(self, kind, point, gamma, shape):
        return gamma * library.filament_velocity(kind, point, self.x1, self.end, shape)


class BoundFilament(Filament):
    """A vortex from `x1` to `x2`."""

    def __init__(self, x1, x2):
        super().__init__(x1)
        self._x2 = np.array(x2, float)

    @property
    def x2(self):
        return self._x2

    @property
    def end(self):
        return self._x2

    def velocity_3D_bound_vortex(self, XVP, gamma, core_radius_fraction):
        """Velocity [m/s] at `XVP` of the circulation `gamma` [m^2/s] with a core of
        `core_radius_fraction` times the length."""
        return self.velocity(library.BOUND, XVP, gamma, core_radius_fraction)

    def velocity_3D_trailing_vortex(self, XVP, gamma, Uinf):
        """As above with the core that has grown in a flow of `Uinf` [m/s]."""
        return self.velocity(library.TRAILED, XVP, gamma, Uinf)


class SemiInfiniteFilament(Filament):
    """A wake vortex from `x1` along `direction`; it circulates about it where
    `filament_direction` is -1 and against it where that is 1."""

    def __init__(self, x1, direction, vel_mag, filament_direction):
        super().__init__(x1)
        self._direction = np.array(direction, float)
        self._vel_mag = vel_mag
        self._filament_direction = filament_direction

    @property
    def end(self):
        return self._direction

    @property
    def filament_direction(self):
        return self._filament_direction

    def velocity_3D_trailing_vortex_semiinfinite(self, Vf, XVP, GAMMA, Uinf):
        """Velocity [m/s] at `XVP` of the circulation `GAMMA` [m^2/s] of a wake along the unit
        vector `Vf` in a flow of `Uinf` [m/s]."""
        return self._filament_direction * GAMMA * library.filament_velocity(
            library.WAKE, XVP, self.x1, Vf, Uinf)
