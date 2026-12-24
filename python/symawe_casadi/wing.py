"""A wing alone, its circulation solved by the Vortex-Step-Method."""

import weakref
from ctypes import byref

import numpy as np

from .library import VortexSettings, library


class Wing:
    """A wing of panels in a row, whose polars `cl`, `cd` and `cm`, (panels, angles), are
    tabulated at the angles of attack `alpha` [rad].

    A solve starts from what `circulation` [m^2/s] holds, at first zero, and leaves its result
    there; a stalled wing may have several, and which one is found depends on the first. It
    leaves the velocity [m/s] at each panel's control point in `induced_vel` and the share of
    the panel's first section in its chord line in `chord_weight`.
    """

    def __init__(self, alpha, cl, cd, cm, settings=None):
        self.n_panels, n_angles = np.shape(cl)
        polars = [np.asfortranarray(table, float) for table in (cl, cd, cm)]
        if any(table.shape != (self.n_panels, n_angles) for table in polars) \
                or np.shape(alpha) != (n_angles,):
            raise ValueError("the polars differ in shape")
        self.handle = library.symawe_build_wing(self.n_panels, n_angles,
                                                np.ascontiguousarray(alpha, float), *polars,
                                                byref(settings or VortexSettings()))
        weakref.finalize(self, library.symawe_free_wing, self.handle)
        self.circulation = np.zeros(self.n_panels)
        self.induced_vel = np.zeros((self.n_panels, 3))
        self.chord_weight = np.zeros(self.n_panels)

    def solve(self, le, te, inflow):
        """Solve the circulation in the flow of the section edges `le` and `te` [m], a row per
        section, and the `inflow` [m/s], a row per panel."""
        rows = self.n_panels
        flow = [np.ascontiguousarray(value, float) for value in (le, te, inflow)]
        if [value.shape for value in flow] != [(rows + 1, 3), (rows + 1, 3), (rows, 3)]:
            raise ValueError(f"the wing has {rows} panels between {rows + 1} sections")
        library.symawe_solve_wing(self.handle, *flow, self.circulation, self.induced_vel,
                                  self.chord_weight)
        return self.circulation

    def sensitivity(self):
        """The derivative of `induced_vel` and `chord_weight` to `le`, `te` and `inflow` in the
        flow last solved, each flattened row by row and stacked in this order."""
        derivative = np.zeros((4 * self.n_panels, 9 * self.n_panels + 6), order="F")
        library.symawe_wing_sensitivity(self.handle, derivative)
        return derivative

    def coefficients(self, rho, reference_point, area, spanwise=(0, 1, 0)):
        """The coefficients of lift, drag, side force and moment (3) in the flow last solved,
        uniform and of density `rho` [kg/m^3], on the reference `area` [m^2] and the largest
        chord, lift square to the inflow and to `spanwise`."""
        found = np.zeros(6)
        library.symawe_wing_coefficients(self.handle, rho, np.array(reference_point, float),
                                         area, np.array(spanwise, float), found)
        names = ("cl", "cd", "cs", "cmx", "cmy", "cmz")
        return dict(zip(names, found))
