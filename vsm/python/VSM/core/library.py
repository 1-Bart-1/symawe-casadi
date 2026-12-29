"""The compiled Vortex-Step-Method, `vortex_step_method.h`, on numpy arrays.

An array holds a vector per row, so its memory is what the library calls columns.
"""

import ctypes
import os
import sys
from ctypes import POINTER, byref, c_double, c_int, c_void_p
from pathlib import Path

import numpy as np

UNIFORM, COSINE, SPLIT = range(3)
BOUND, TRAILED, WAKE = range(3)
WHOLE, WITHOUT_BOUND, WITHOUT_OWN_2D = range(3)
RELAXED, ANDERSON, NEWTON = range(3)
ONE_LOOP, AS_PYTHON, AS_JULIA = range(3)


class LibraryError(ValueError):
    """What the library reports of a call that failed."""


class Directions(ctypes.Structure):
    _fields_ = [("first", c_int), ("second", c_int)]


NO_DIRECTIONS = Directions()


class Panels(ctypes.Structure):
    """The arrays that describe a row of panels, as attributes."""

    VECTORS = ("x", "y", "z", "aero_centre", "control_point", "bound_1", "bound_2", "te_1", "te_2")
    SCALARS = ("chord", "width")
    _fields_ = [(name, c_void_p) for name in
                ("x", "y", "z", "chord", "width", "aero_centre", "control_point", "bound_1",
                 "bound_2", "te_1", "te_2")]

    def __init__(self, n, **given):
        self.arrays = {name: np.zeros((n, 3)) for name in self.VECTORS}
        self.arrays |= {name: np.zeros(n) for name in self.SCALARS}
        for name, values in given.items():
            self.arrays[name][:] = values
        super().__init__(**{name: array.ctypes.data for name, array in self.arrays.items()})
        self.n = n

    def __getitem__(self, name):
        return self.arrays[name]


class Polar(ctypes.Structure):
    _fields_ = [("n", c_int), ("has_derivatives", c_int), ("alpha", c_void_p), ("cl", c_void_p),
                ("cd", c_void_p), ("cm", c_void_p), ("stall_angle", c_double)]


class Settings(ctypes.Structure):
    """`struct vsm_circulation_settings`: those of a solve as this package ran it before, but
    for what is `given`."""

    _fields_ = [("loop", c_int), ("max_iterations", c_int), ("anderson_iterations", c_int),
                ("newton_iterations", c_int), ("tolerance", c_double),
                ("smallest_circulation", c_double), ("atol", c_double), ("unrelaxed", c_int),
                ("relaxation", c_double), ("anderson_relaxation", c_double),
                ("at_aero_centre", c_int), ("damped", c_int), ("patience", c_int),
                ("improvement", c_double), ("anderson_depth", c_int),
                ("anderson_mixing", c_double), ("pseudo_time_step", c_double),
                ("falls_back", c_int), ("retried_above", c_double), ("physical_only", c_int)]

    def __init__(self, **given):
        super().__init__()
        library.vsm_default_circulation_settings(AS_PYTHON, byref(self))
        for name, value in given.items():
            if name not in dict(self._fields_):
                raise TypeError(f"there is no setting {name}")
            setattr(self, name, value)


class Report(ctypes.Structure):
    _fields_ = [("converged", c_int), ("iterations", c_int), ("evaluations", c_int),
                ("stagnated", c_int), ("change", c_double), ("loop", c_int),
                ("relaxation", c_double), ("retried", c_int), ("physical", c_int)]


class WingFlow(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in
                ("induction", "inflow", "x", "z", "chord", "width", "polars", "viscosity")]


class SectionLoads(ctypes.Structure):
    _fields_ = [(name, c_void_p) for name in
                ("cl", "cd", "cm", "friction_drag", "friction_span", "force", "moment")]


class Arrays(ctypes.Structure):
    """A structure that keeps the arrays it points to, None where it has none."""

    def __init__(self, **given):
        self.kept = {name: numbers(values) for name, values in given.items()
                     if dict(self._fields_)[name] is c_void_p and values is not None}
        super().__init__(**{name: self.kept[name].ctypes.data if name in self.kept else value
                            for name, value in given.items()})


class Wings(Arrays):
    _fields_ = [("n", c_int), ("n_wings", c_int), ("wing_panels", c_void_p),
                ("panels", POINTER(Panels)), ("polars", POINTER(Polar)), ("corners", c_void_p),
                ("trailing_edge", c_void_p), ("aero_centre", c_double),
                ("control_point", c_double), ("spanwise", c_void_p), ("area", c_void_p),
                ("chord", c_void_p), ("n_cables", c_int), ("cable_1", c_void_p),
                ("cable_2", c_void_p), ("cable_diameter", c_void_p), ("cable_cd", c_double),
                ("cable_cf", c_double)]


class Onset(Arrays):
    _fields_ = [("n_winds", c_int), *((name, c_void_p) for name in
                                      ("wind", "rates", "about", "pitch_rate", "inflow"))]


class WingSettings(Arrays):
    _fields_ = [("loops", Settings), *((name, c_void_p) for name in
                                       ("core_fraction", "stall_viscosity", "rho", "viscosity",
                                        "moment_point")),
                *((name, c_int) for name in ("turns_at_aero_centre", "with_leg_forces",
                                             "with_span_friction", "with_pitching"))]


class WingState(Arrays):
    _fields_ = [(name, c_void_p) for name in ("circulation", "alpha", "speed", "velocity")]


class WingLoads(Arrays):
    _fields_ = [(name, c_void_p) for name in
                ("inflow", "direction", "cl", "cd", "cm", "section_force", "section_moment",
                 "force", "moment", "leg_force", "leg_point", "cable_force", "cable_point",
                 "total_force", "total_moment", "wind", "force_coefficient",
                 "moment_coefficient", "lift", "drag", "side", "own_lift", "own_drag",
                 "own_side", "induced_drag", "centre_of_pressure", "centres_of_pressure")]

    def __init__(self, n, n_wings, n_cables):
        shapes = dict.fromkeys(dict(self._fields_), (n, 3))
        shapes |= dict.fromkeys(("direction", "cl", "cd", "cm", "own_lift", "own_drag",
                                 "own_side"), (n,))
        shapes |= dict.fromkeys(("lift", "drag", "side", "induced_drag"), (1,))
        shapes |= dict.fromkeys(("total_force", "total_moment", "wind", "force_coefficient",
                                 "moment_coefficient", "centre_of_pressure"), (3,))
        shapes |= dict.fromkeys(("leg_force", "leg_point"), (n + n_wings, 3))
        shapes |= dict.fromkeys(("cable_force", "cable_point"), (n_cables, 3))
        found = {name: np.zeros(shape) for name, shape in shapes.items()}
        super().__init__(**found)
        self.found = found


def find_library():
    kind = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
    return (os.environ.get("VORTEX_STEP_METHOD_LIBRARY")
            or str(Path(__file__).parents[1] / f"libvortex_step_method.{kind}"))


library = ctypes.CDLL(find_library())
library.vsm_last_error.restype = library.vsm_version.restype = ctypes.c_char_p
library.vsm_default_circulation_settings.restype = None


def call(name, *arguments):
    """Call the function `name`; numpy arrays go as pointers and floats as doubles."""
    def convert(value):
        if isinstance(value, np.ndarray):
            if not value.flags.c_contiguous:
                raise TypeError("an array has to be contiguous")
            return c_void_p(value.ctypes.data)
        return c_double(value) if isinstance(value, float) else value

    if getattr(library, name)(*map(convert, arguments)):
        raise LibraryError(library.vsm_last_error().decode())


def vectors(values):
    """`values` as contiguous rows of three doubles."""
    return np.ascontiguousarray(values, float).reshape(-1, 3)


def numbers(values):
    return np.ascontiguousarray(values, float).ravel()


def order_sections(le, spanwise):
    """The indices of the sections with the leading edges `le` from the one farthest along
    `spanwise` on, each followed by the nearest that is left."""
    le = vectors(le)
    order = np.zeros(len(le), np.int32)
    call("vsm_order_sections", len(le), le, numbers(spanwise), order)
    return order


def refine(le, te, n_panels, spacing, billowing=0.0):
    """Edges of `n_panels` + 1 sections over the given ones; the index of the given section
    before each and that section's share."""
    le, te = vectors(le), vectors(te)
    le_out, te_out = np.zeros((2, n_panels + 1, 3))
    left, weight = np.zeros(n_panels + 1, np.intc), np.zeros(n_panels + 1)
    call("vsm_refine", len(le), le, te, n_panels, spacing, float(billowing), le_out, te_out, left,
         weight)
    return le_out, te_out, left, weight


def twist(le, te, angle):
    """The trailing edge `te` turned about the span through `le` by `angle` [rad], nose up."""
    le, te = vectors(le), vectors(te)
    out = np.zeros_like(te)
    call("vsm_twist", len(le), NO_DIRECTIONS, le, te, numbers(angle), out)
    return out


def make_panels(le, te, aero_centre=0.25, control_point=0.75):
    le, te = vectors(le), vectors(te)
    panels = Panels(len(le) - 1)
    call("vsm_make_panels", panels.n, NO_DIRECTIONS, le, te, float(aero_centre),
         float(control_point), byref(panels))
    return panels


def turn_legs(panels, te, aero_centre=0.25, control_point=0.75, direction=None):
    """Let the wake leave where legs square to the bound vortex, or along `direction`, end."""
    direction = None if direction is None else numbers(direction)
    call("vsm_turn_legs", panels.n, NO_DIRECTIONS, vectors(te), float(aero_centre),
         float(control_point), direction, byref(panels))


def filament_velocity(filament, point, start, end, shape):
    """Velocity at `point` of a vortex of unit circulation."""
    velocity = np.zeros((1, 3))
    call("vsm_filament_velocity", filament, 1, NO_DIRECTIONS, vectors(point), vectors(start),
         vectors(end), numbers(shape), velocity)
    return velocity[0]


def induction(rings, points, panels, inflow, core_fraction):
    """Velocity per unit circulation, (axes, points, panels)."""
    points = vectors(points)
    out = np.zeros((3, len(points), panels.n))
    call("vsm_induction", rings, len(points), panels.n, NO_DIRECTIONS, points, byref(panels),
         vectors(inflow), numbers(core_fraction), out)
    return out


def chord_strips(n_strips):
    """Where along the chord, as shares of it, the strips lie that the bound vorticity of a thin
    airfoil is spread over, and the share of it that each has."""
    chordwise, share = np.zeros(n_strips), np.zeros(n_strips)
    call("vsm_chord_strips", n_strips, chordwise, share)
    return chordwise, share


def curved_bound_induction(panels, inflow, aero_centre, core_fraction, strips=((), ())):
    """What the bound vortex of a wing being curved, swept or cut by oblique ribs adds to the
    induction without bound vortices at its aerodynamic centres, (axes, panels, panels), its
    vorticity spread over the `strips` or, without, those of a solve."""
    chordwise, share = (numbers(part) for part in strips)
    out = np.zeros((3, panels.n, panels.n))
    call("vsm_curved_bound_induction", panels.n, NO_DIRECTIONS, byref(panels),
         vectors(inflow), float(aero_centre), numbers(core_fraction), len(share), chordwise,
         share, out)
    return out


def aero_centre_induction(wing_panels, panels, aero_centre, inflow, core_fraction,
                          with_shape=True):
    """The induction at the aerodynamic centres of wings of so many panels each, without the bound
    vortices of a panel's own wing but `with_shape` with what their shape adds."""
    wing_panels, out = np.array(wing_panels, np.int32), np.zeros((3, panels.n, panels.n))
    call("vsm_aero_centre_induction", panels.n, len(wing_panels),
         wing_panels.ctypes.data_as(c_void_p), NO_DIRECTIONS, byref(panels), float(aero_centre),
         vectors(inflow), numbers(core_fraction), int(with_shape), out)
    return out


class Polars:
    """The tables (angles, [alpha, cl, cd, cm]) of a row of panels."""

    def __init__(self, tables):
        self.columns = [np.asfortranarray(table, float) for table in tables]
        self.array = (Polar * len(self.columns))(*(
            Polar(len(table), 0, *(table.ctypes.data + 8 * len(table) * k for k in range(4)))
            for table in self.columns))

    def coefficients(self, alpha):
        alpha = numbers(alpha)
        found = np.zeros((3, len(alpha)))
        call("vsm_coefficients", len(alpha), NO_DIRECTIONS, self.array, alpha, *found)
        return found


class Flow:
    """A wing in its inflow, as the circulation is solved in it, smoothed along the span by the
    artificial `viscosity` where stalled."""

    def __init__(self, polars, inflow, x, z, chord, width, induction=None, viscosity=0.0):
        n = len(polars.columns)
        self.polars, self.viscosity = polars, numbers(viscosity)
        self.kept = [np.zeros((3, n, n)) if induction is None else np.ascontiguousarray(induction),
                     vectors(inflow), vectors(x), vectors(z), numbers(chord), numbers(width),
                     self.viscosity]
        *arrays, factor = (array.ctypes.data for array in self.kept)
        self.wing = WingFlow(*arrays, ctypes.addressof(polars.array), factor)
        self.n = n

    def solve(self, settings, circulation):
        """The circulation from `circulation` on, its angles [rad] and speeds, and a report."""
        found, alpha, speed = np.array(circulation, float).ravel(), *np.zeros((2, self.n))
        report = Report()
        call("vsm_solve_circulation", self.n, NO_DIRECTIONS, byref(self.wing), byref(settings),
             found, alpha, speed, byref(report))
        return found, alpha, speed, report

    def target(self, alpha, speed):
        """The circulation that the lift asks for, smoothed where stalled."""
        out = np.zeros(self.n)
        call("vsm_target_circulation", self.n, byref(self.wing), numbers(alpha), numbers(speed),
             out)
        return out

    def relaxation_limit(self, at_aero_centre):
        limit = c_double()
        call("vsm_relaxation_limit", self.n, byref(self.wing), int(at_aero_centre), byref(limit))
        return limit.value


def section_flow(velocity, x, z):
    """Angle of attack [rad] and speed across the span of each row of `velocity`."""
    velocity = vectors(velocity)
    alpha, speed = np.zeros((2, len(velocity)))
    call("vsm_section_flow", len(velocity), NO_DIRECTIONS, velocity, vectors(x), vectors(z),
         alpha, speed)
    return alpha, speed


def section_loads(panels, polars, alpha, speed, direction, rho, viscosity, velocity=None,
                  pitch_rate=None):
    """Coefficients, forces and moments by name."""
    n = panels.n
    found = {name: np.zeros((n, 3) if name in ("force", "moment") else n)
             for name, _ in SectionLoads._fields_}
    out = SectionLoads(*(array.ctypes.data for array in found.values()))
    call("vsm_make_section_loads", n, NO_DIRECTIONS, byref(panels), polars.array, numbers(alpha),
         numbers(speed), numbers(direction), None if velocity is None else vectors(velocity),
         None if pitch_rate is None else numbers(pitch_rate), numbers(rho),
         numbers(viscosity), byref(out))
    return found


def legs(panels, along):
    leg, point = np.zeros((2, panels.n + 1, 3))
    call("vsm_legs", panels.n, NO_DIRECTIONS, byref(panels), float(along), leg, point)
    return leg, point


def leg_forces(leg, inflow, induced, circulation, rho):
    force = np.zeros_like(leg)
    call("vsm_leg_forces", len(leg) - 1, NO_DIRECTIONS, leg, vectors(inflow), vectors(induced),
         numbers(circulation), numbers(rho), force)
    return force


def trefftz_drag(panels, inflow, circulation, rho):
    drag = np.zeros(1)
    call("vsm_trefftz_drag", panels.n, NO_DIRECTIONS, panels["te_1"], panels["te_2"],
         numbers(inflow), numbers(circulation), numbers(rho), drag)
    return float(drag[0])


def cable_drag(end_1, end_2, diameter, inflow, cd, cf, rho):
    end_1 = vectors(end_1)
    force = np.zeros_like(end_1)
    call("vsm_cable_drag", len(end_1), NO_DIRECTIONS, end_1, vectors(end_2), numbers(diameter),
         vectors(inflow), float(cd), float(cf), numbers(rho), force)
    return force


def load_wings(wings, onset, settings, state):
    """What the library finds of the loads of `wings` that fly as `state` says, by name."""
    loads = WingLoads(wings.n, wings.n_wings, wings.n_cables)
    call("vsm_load_wings", NO_DIRECTIONS, byref(wings), byref(onset), byref(settings),
         byref(state), byref(loads))
    return loads.found


class Condition(ctypes.Structure):
    _fields_ = [("speed", c_double), ("alpha", c_double), ("beta", c_double),
                ("rates", 3 * c_double), ("about", 3 * c_double)]

    def __init__(self, speed, alpha, beta, rates, about):
        super().__init__(speed, alpha, beta, tuple(rates), tuple(about))


def wing_derivatives(wings, settings, condition, span, chord, circulation):
    """Coefficients (6) of force and moment, their derivatives (6, 5) to alpha, beta and the three
    rates over 2 speed / span, 2 speed / chord and 2 speed / span, and a report."""
    coefficients, derivatives, report = np.zeros(6), np.zeros((5, 6)), Report()
    call("vsm_wing_derivatives", byref(wings), byref(settings), byref(condition), float(span),
         float(chord), numbers(circulation).copy(), coefficients, derivatives, byref(report))
    return coefficients, derivatives.T, report


def trim_angles(wings, settings, condition, alpha, tolerance, circulation):
    """The pitching moment's coefficient at each `alpha` [rad], and the angles between them where
    it changes sign, with its slope [1/rad] there."""
    alpha, count = numbers(alpha), c_int()
    pitching, trim, slope = np.zeros((3, len(alpha)))
    call("vsm_trim_angles", byref(wings), byref(settings), byref(condition), len(alpha), alpha,
         float(tolerance), numbers(circulation).copy(), pitching, byref(count), trim, slope)
    return pitching, trim[:count.value], slope[:count.value]


def wind(speed, alpha, beta):
    """The wind of a speed [m/s] at the angles of attack and sideslip [rad]."""
    found = np.zeros(3)
    call("vsm_wind", NO_DIRECTIONS, numbers(speed), numbers(alpha), numbers(beta), found)
    return found


def inflow(points, wind, rates, about):
    """The inflow at each of the `points` of a body turning at `rates` [rad/s] about a point, in
    one wind or one for each."""
    points, winds = vectors(points), vectors(wind)
    found = np.zeros_like(points)
    call("vsm_inflow", len(points), NO_DIRECTIONS, points, len(winds), winds, numbers(rates),
         numbers(about), found)
    return found


def mean_wind(inflow, chord, width):
    """The one wind that stands for the inflow of the panels: along its mean over their area, as
    fast as its root mean square over it."""
    found = np.zeros(3)
    call("vsm_mean_wind", len(inflow), NO_DIRECTIONS, vectors(inflow), numbers(chord),
         numbers(width), found)
    return found


def extent(points, direction):
    """How far the points reach along `direction`."""
    points, found = np.concatenate([vectors(some) for some in points]), np.zeros(1)
    call("vsm_extent", len(points), NO_DIRECTIONS, points, numbers(direction), found)
    return float(found[0])


def wing_area(le, te, normal=None):
    """The area between two edges seen along `normal`, or without one that of the surface."""
    le, found = vectors(le), np.zeros(1)
    call("vsm_wing_area", len(le), NO_DIRECTIONS, le, vectors(te),
         None if normal is None else numbers(normal), found)
    return float(found[0])


def load_components(force, inflow, spanwise):
    """Lift, drag and side force, a row each, of every force in its inflow."""
    force = vectors(force)
    found = np.zeros((3, len(force)))
    call("vsm_load_components", len(force), NO_DIRECTIONS, force, vectors(inflow),
         numbers(spanwise), *found)
    return found


def centre_of_pressure(corners, force, moment, about):
    """Where the line the `force` acts along first meets a panel, not a number where none."""
    corners, found = np.ascontiguousarray(corners, float).reshape(-1, 4, 3), np.zeros(3)
    call("vsm_centre_of_pressure", len(corners), NO_DIRECTIONS, corners, numbers(force),
         numbers(moment), numbers(about), found)
    return found


def panel_centres_of_pressure(panels, aero_centre, force, moment, about):
    """Where on each chord the force of its panel alone has the pitching part of its moment."""
    found = np.zeros((panels.n, 3))
    call("vsm_panel_centres_of_pressure", panels.n, NO_DIRECTIONS, byref(panels),
         float(aero_centre), vectors(force), vectors(moment), numbers(about), found)
    return found


def elliptic_circulation(points, edges, spanwise, peak):
    """An ellipse of `peak` over how far the `edges` of a wing reach along `spanwise`."""
    points, edges, found = vectors(points), np.concatenate(edges), np.zeros(len(points))
    call("vsm_elliptic_circulation", len(points), points, len(edges), vectors(edges),
         numbers(spanwise), float(peak), found)
    return found
