"""The Vortex-Step-Method in CasADi: circulation, induced velocity and forces of a wing.

The wing is a row of panels between consecutive sections, each section a leading and a
trailing edge point. Every panel carries a horseshoe vortex: a bound filament on the
quarter chord, two legs to the trailing edge and two semi-infinite filaments along the
panel's inflow. The circulation solves `gamma = 0.5 |v x y| chord cl(alpha)` at the
three-quarter-chord control points by relaxed fixed-point iteration, as VortexStepMethod.jl
does. Axes follow VortexStepMethod.jl: `x` chordwise, `y` spanwise, `z` normal to both.
"""

import contextlib
import tempfile
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .model import compile_component, polar_lookup

OSEEN = 1.25643
AIR_VISCOSITY = 1.48e-5  # [m^2/s] kinematic, sets the wake's viscous core
THIN_AIRFOIL_STRIPS = 24
AERO_CENTRE = 0.25  # chord fraction of the bound vortex
CONTROL_POINT = 0.75  # chord fraction where the circulation is solved


# ---- vortex filaments and panels ------------------------------------------------------------

def norm(v):
    return ca.sqrt(ca.sumsqr(v))


def straight_filament(point, start, end, core):
    """Velocity [m/s] at `point` of a unit-circulation vortex from `start` to `end`.

    Inside the core radius `core` [m] the velocity falls linearly to zero on the line.
    """
    r0, r1, r2 = end - start, point - start, point - end
    dist = norm(ca.cross(r1, r0)) / norm(r0)
    axis = r0 / norm(r0)
    radial = r1 - ca.dot(r1, axis) * axis
    to_core = core * radial / ca.fmax(norm(radial), 1e-300)
    outside = biot_savart(r0, r1, r2)
    on_core = dist / core * biot_savart(r0, r1 - radial + to_core, r2 - radial + to_core)
    return ca.if_else(dist > core, outside, ca.if_else(dist < 1e-12 * core, 0, on_core))


def biot_savart(r0, r1, r2):
    """Biot-Savart velocity of a unit-circulation segment `r0`, seen from `r1` and `r2`."""
    r1xr2 = ca.cross(r1, r2)
    return r1xr2 / (4 * np.pi * ca.sumsqr(r1xr2)) * ca.dot(r0, r1 / norm(r1) - r2 / norm(r2))


def bound_filament(point, start, end, core_fraction):
    """`straight_filament` with a core radius of `core_fraction` times its length."""
    return straight_filament(point, start, end, core_fraction * norm(end - start))


def trailing_filament(point, start, end, speed):
    """`straight_filament` with the Lamb-Oseen core a wake at `speed` [m/s] has grown; zero
    on the filament's line."""
    axis = (end - start) / norm(end - start)
    dist = norm(ca.cross(point - start, axis))
    on_line = dist <= 1e-10 * ca.fmax(norm(point - start), norm(end - start))
    return ca.if_else(on_line, 0, straight_filament(point, start, end, oseen_core(dist, speed)))


def oseen_core(dist, speed):
    """Viscous core radius [m] of a wake filament `dist` [m] downstream at `speed` [m/s]."""
    return ca.sqrt(4 * OSEEN * AIR_VISCOSITY * dist / speed)


def wake_filament(point, start, direction, speed, sign):
    """Velocity at `point` of a unit-circulation vortex from `start` to infinity along the
    unit `direction`, circulating with `sign`."""
    r1 = point - start
    radial = r1 - ca.dot(r1, direction) * direction
    dist = norm(radial)
    core = oseen_core(dist, speed)
    on_core = r1 - radial + core * radial / ca.fmax(dist, 1e-300)
    seen_from = ca.if_else(dist > core, r1, on_core)
    r1xd = ca.cross(seen_from, direction)
    velocity = -sign * r1xd / (4 * np.pi * ca.sumsqr(r1xd)) \
        * (1 + ca.dot(seen_from, direction) / norm(seen_from))
    return ca.if_else(dist < 1e-16, 0, ca.if_else(dist < 1e-12 * core, 0, velocity))


def horseshoe(point, bound_1, bound_2, te_1, te_2, wake_dir, speed, core_fraction,
              with_bound):
    """Velocity at `point` of a panel's unit-circulation horseshoe; `with_bound` is 0 to
    leave out its bound filament."""
    return (with_bound * bound_filament(point, bound_2, bound_1, core_fraction)
            + trailing_filament(point, bound_1, te_1, speed)
            + trailing_filament(point, te_2, bound_2, speed)
            + wake_filament(point, te_1, wake_dir, speed, 1)
            + wake_filament(point, te_2, wake_dir, speed, -1))


def section_self_induction(point, bound_1, bound_2):
    """Velocity at `point` of an infinite 2-D vortex along the bound filament, unit
    circulation: what the control point sees of its own panel in a 2-D section."""
    r3 = point - 0.5 * (bound_1 + bound_2)
    axis_x_r3 = ca.cross((bound_1 - bound_2) / norm(bound_1 - bound_2), r3)
    return axis_x_r3 / (2 * np.pi * ca.sumsqr(axis_x_r3))


def panel_geometry(le_1, te_1, le_2, te_2, chord_weight):
    """Axes, width [m], chord [m], aerodynamic centre, control point and bound vortex ends
    of the panel between sections 1 and 2; `chord_weight` is section 1's share of the
    panel's chord line."""
    bound_1 = (1 - AERO_CENTRE) * le_1 + AERO_CENTRE * te_1
    bound_2 = (1 - AERO_CENTRE) * le_2 + AERO_CENTRE * te_2
    span = bound_1 - bound_2
    width = norm(span)
    y = span / width
    across = lambda v: v - ca.dot(v, y) * y
    chord_line = chord_weight * (te_1 - le_1) + (1 - chord_weight) * (te_2 - le_2)
    x = across(chord_line) / norm(across(chord_line))
    z = ca.cross(x, y)
    chord = 0.5 * (norm(across(te_1 - le_1)) + norm(across(te_2 - le_2)))
    le = chord_weight * le_1 + (1 - chord_weight) * le_2
    te = chord_weight * te_1 + (1 - chord_weight) * te_2
    aero_centre = (1 - AERO_CENTRE) * le + AERO_CENTRE * te
    control_point = (1 - CONTROL_POINT) * le + CONTROL_POINT * te
    return x, y, z, width, chord, aero_centre, control_point, bound_1, bound_2


def section_flow(velocity, x, y, z):
    """Angle of attack [rad] and speed across the span [m/s] of the flow `velocity`."""
    return ca.atan2(ca.dot(velocity, z), ca.dot(velocity, x)), norm(ca.cross(velocity, y))


def circulation(speed, chord, cl):
    """Circulation [m^2/s] a section of `chord` [m] carries at `speed` [m/s] and lift `cl`."""
    return 0.5 * speed * chord * cl


def section_forces(alpha_dir, speed, cl, cd, cm, chord, width, x, y, z, rho):
    """Force [N] and pitching moment [Nm] of a panel: magnitudes at the polar's `cl`, `cd`,
    `cm`, drag along the section-plane flow at angle `alpha_dir`, lift across it."""
    flow = ca.cos(alpha_dir) * x + ca.sin(alpha_dir) * z
    flow = flow / norm(flow)
    lift = ca.cross(flow, y)
    lift = lift / norm(lift)
    load = 0.5 * rho * speed**2 * chord * width
    return load * (cl * lift + cd * flow), load * chord * cm * y


def trailed_force(rho, net_circulation, velocity, leg):
    """Kutta-Joukowski force [N] on a section's leg from bound vortex to trailing edge."""
    return rho * net_circulation * ca.cross(velocity, leg)


# ---- assembly ---------------------------------------------------------------------------------

def chord_weights(width):
    """Each panel's chord weight from its own and its neighbours' widths (1, n)."""
    n = width.numel()
    if n == 1:
        return ca.DM([[0.5]])
    left_share = width[:-1] / (width[:-1] + width[1:])
    share = ca.horzcat(left_share[0],
                      0.25 * (left_share[:-1] + left_share[1:] + 1) if n > 2 else width[:0],
                      left_share[-1])
    return 1 - share


def pairs(n_points, n_rings, point_values, ring_values):
    """Point and ring arguments side by side for every (point, ring) pair, ring-major."""
    points = [ca.repmat(value, 1, n_rings) for value in point_values]
    rings = [ca.kron(value, ca.DM.ones(1, n_points)) for value in ring_values]
    return points, rings


@dataclass
class Settings:
    """How the circulation is solved."""

    relaxation: float = 0.03
    "fixed under-relaxation factor of the circulation update [-]"
    rtol: float = 1e-5
    "unrelaxed circulation change over max(max |gamma|, 1e-3) at which the loop stops [-]"
    max_iterations: int = 5000
    core_fraction: float = 0.05
    "bound filament core radius over its length [-]"
    block: int = 20
    "iterations compiled into one call between convergence tests"


def compiled(name, inputs, outputs, input_names, output_names):
    """A CasADi function compiled to machine code by the C compiler, built in a temporary
    directory."""
    options = {"jit": True, "compiler": "shell", "jit_name": f"symawe_{name}",
               "jit_cleanup": False,
               "jit_options": {"flags": ["-O2"], "cleanup": False}}
    with tempfile.TemporaryDirectory() as build, contextlib.chdir(build):
        return ca.Function(name, inputs, outputs, input_names, output_names, options)


class Wing:
    """A Vortex-Step-Method wing of `n_panels` panels with polar tables per panel.

    `cl`, `cd`, `cm` are (n_panels, len(alpha_grid)) tables on `alpha_grid` [rad], held
    flat beyond it. The geometry is given per call as section edges `le`, `te` (3, n+1) in
    any frame, with the panel inflow `va` (3, n) in the same frame. With `compile` the
    functions a solve calls are compiled to machine code.
    """

    def __init__(self, n_panels, alpha_grid, cl, cd, cm, settings=Settings(), compile=False):
        self.n, self.settings = n_panels, settings
        self.tables = (np.asarray(alpha_grid, float), np.asarray(cl), np.asarray(cd),
                       np.asarray(cm))
        n = n_panels
        le, te = ca.MX.sym("le", 3, n + 1), ca.MX.sym("te", 3, n + 1)
        va, gamma = ca.MX.sym("va", 3, n), ca.MX.sym("gamma", 1, n)
        aic = ca.MX.sym("aic", 3 * n, n)
        function = compiled if compile else ca.Function
        geometry = self.geometry(le, te)
        self.influence = function(
            "influence", [le, te, va],
            [self.influence_matrix(geometry, geometry["control_point"], va, True, True)],
            ["le", "te", "va"], ["aic"])
        step = ca.Function("step", [gamma, aic, le, te, va],
                           [self.relaxed_update(geometry, va, aic, gamma)])
        gamma_next, error = self.iterations(step, gamma, aic, le, te, va)
        self.iterate = function("iterate", [gamma, aic, le, te, va], [gamma_next, error],
                                ["gamma", "aic", "le", "te", "va"], ["gamma_next", "error"])
        self.residual = ca.Function(
            "residual", [gamma, le, te, va],
            [self.relaxed_update(geometry, va, self.influence(le, te, va), gamma) - gamma])
        self.induced = ca.Function("induced", [aic, gamma],
                                   [ca.reshape(ca.mtimes(aic, gamma.T), 3, n)])
        self.chord_weight = ca.Function("chord_weight", [le, te], [geometry["chord_weight"]])
        self.panels = ca.Function("panels", [le, te], list(geometry.values()), ["le", "te"],
                                  list(geometry.keys()))
        self.trailed_influence = ca.Function(
            "trailed_influence", [le, te, va],
            [self.influence_matrix(geometry, geometry["aero_centre"], va, False)])
        aic_qc, rho = ca.MX.sym("aic_qc", 3 * n, n), ca.MX.sym("rho")
        self.loads = ca.Function("loads", [le, te, va, gamma, aic, aic_qc, rho],
                                 list(self.panel_loads(geometry, le, te, va, gamma, aic,
                                                       aic_qc, rho)),
                                 ["le", "te", "va", "gamma", "aic", "aic_qc", "rho"],
                                 ["force", "moment", "trailed_force", "trailed_point"])

    def geometry(self, le, te):
        """Per-panel geometry as rows of named matrices."""
        n = self.n
        width = ca.sqrt(ca.sum1((self.bound(le, te, 0) - self.bound(le, te, 1)) ** 2))
        weight = chord_weights(width)
        panel = compile_component("panel", panel_geometry, 3, 3, 3, 3, 1)
        names = ("x", "y", "z", "width", "chord", "aero_centre", "control_point", "bound_1",
                 "bound_2")
        values = panel.map(n)(le[:, :-1], te[:, :-1], le[:, 1:], te[:, 1:], weight)
        return dict(zip(names, values), chord_weight=weight, te_1=te[:, :-1], te_2=te[:, 1:])

    @staticmethod
    def bound(le, te, shift):
        n = le.shape[1] - 1
        return (1 - AERO_CENTRE) * le[:, shift:shift + n] + AERO_CENTRE * te[:, shift:shift + n]

    def influence_matrix(self, geometry, points, va, with_bound, own_section=False):
        """Velocity at `points` (3, m) from unit circulation on each ring, (3m, n): rows
        3i..3i+2 hold the velocity at point i. With `own_section` point i is on panel i and
        loses that panel's 2-D section induction."""
        m, n = points.shape[1], self.n
        speed = ca.sqrt(ca.sum1(va**2))
        direction = va / ca.repmat(speed, 3, 1)
        ring = [geometry[k] for k in ("bound_1", "bound_2", "te_1", "te_2")] \
            + [direction, speed]
        point_args, ring_args = pairs(m, n, [points], ring)
        shoe = compile_component("horseshoe", horseshoe, 3, 3, 3, 3, 3, 3, 1, 1, 1)
        velocity = shoe.map(m * n)(*point_args, *ring_args, self.settings.core_fraction,
                                   float(with_bound))
        matrix = ca.reshape(velocity, 3 * m, n)
        if own_section:
            own = compile_component("own", section_self_induction, 3, 3, 3).map(n)(
                points, geometry["bound_1"], geometry["bound_2"])
            matrix -= ca.vertcat(*[ca.diag(own[k, :]) for k in range(3)])[self.interleave(n), :]
        return matrix

    @staticmethod
    def interleave(n):
        """Row order taking component-major stacked rows to point-major (3n rows)."""
        return (np.arange(3)[None, :] * n + np.arange(n)[:, None]).ravel()

    def flow(self, geometry, va, aic, gamma):
        """Angle of attack and section speed at every control point."""
        velocity = va + ca.reshape(ca.mtimes(aic, gamma.T), 3, self.n)
        axes = [geometry[k] for k in ("x", "y", "z")]
        return compile_component("flow", section_flow, 3, 3, 3, 3).map(self.n)(velocity, *axes)

    def relaxed_update(self, geometry, va, aic, gamma):
        """One relaxed fixed-point update of the circulation."""
        alpha, speed = self.flow(geometry, va, aic, gamma)
        cl = self.lookup(1, alpha)
        target = circulation(speed, geometry["chord"], cl)
        omega = self.settings.relaxation
        return (1 - omega) * gamma + omega * target

    def lookup(self, column, alpha):
        alpha_grid, *tables = self.tables
        clamped = ca.fmin(ca.fmax(alpha, alpha_grid[0]), alpha_grid[-1])
        return polar_lookup(tables[column - 1], alpha_grid, clamped)

    def iterations(self, step, gamma, *args):
        """`settings.block` updates from `gamma`, and the relative change of the last."""
        current = previous = gamma
        for _ in range(self.settings.block):
            previous, current = current, step(current, *args)
        change = ca.mmax(ca.fabs(current - previous)) / self.settings.relaxation
        return current, change / ca.fmax(ca.mmax(ca.fabs(current)), 1e-3)

    def panel_loads(self, geometry, le, te, va, gamma, aic, aic_qc, rho):
        """Panel forces [N] and section moments [Nm], (3, n), and the forces on the legs
        between panels, (3, n+1), with the points they act at."""
        n = self.n
        alpha, speed = self.flow(geometry, va, aic, gamma)
        quarter_chord = va + ca.reshape(ca.mtimes(aic_qc, gamma.T), 3, n)
        alpha_dir = ca.atan2(ca.sum1(quarter_chord * geometry["z"]),
                             ca.sum1(quarter_chord * geometry["x"]))
        loads = compile_component("section_forces", section_forces, *([1] * 7), 3, 3, 3, 1)
        force, moment = loads.map(n)(alpha_dir, speed, self.lookup(1, alpha),
                                     self.lookup(2, alpha), self.lookup(3, alpha),
                                     geometry["chord"], geometry["width"], geometry["x"],
                                     geometry["y"], geometry["z"], rho)
        trailed, points = self.trailed_forces(geometry, le, te, va, gamma, rho)
        return force, moment, trailed, points

    def trailed_forces(self, geometry, le, te, va, gamma, rho):
        """Forces on the legs from bound vortex to trailing edge at every section."""
        n = self.n
        bound = (1 - AERO_CENTRE) * le + AERO_CENTRE * te
        leg = te - bound
        points = bound + (CONTROL_POINT - AERO_CENTRE) / (1 - AERO_CENTRE) * leg
        induced = ca.reshape(ca.mtimes(self.influence_matrix(geometry, points, va, True),
                                       gamma.T), 3, n + 1)
        net = ca.horzcat(gamma, 0) - ca.horzcat(0, gamma)
        neighbours = 0.5 * (ca.horzcat(va[:, :1], va) + ca.horzcat(va, va[:, -1:]))
        force = compile_component("trailed", trailed_force, 1, 1, 3, 3).map(n + 1)(
            rho, net, neighbours + induced, leg)
        return force, points

    def solve(self, le, te, va, gamma=None):
        """Converged circulation (1, n), its influence matrix and the iterations taken."""
        aic = self.influence(le, te, va)
        gamma = np.zeros((1, self.n)) if gamma is None else gamma
        block, limit = self.settings.block, self.settings.max_iterations
        for done in range(block, limit + block, block):
            gamma, error = self.iterate(gamma, aic, le, te, va)
            if float(error) < self.settings.rtol:
                return gamma.full(), aic, done
        raise RuntimeError(f"circulation not converged in {limit} iterations: {float(error)}")


class Circulation(ca.Callback):
    """The converged circulation of `wing` as a CasADi function of its section edges and
    inflow, solved by the relaxed loop and differentiated by the implicit function theorem
    at the converged circulation."""

    def __init__(self, wing):
        ca.Callback.__init__(self)
        self.wing, self.gamma = wing, None
        self.construct("circulation", {})

    def get_n_in(self):
        return 3

    def get_n_out(self):
        return 1

    def get_sparsity_in(self, i):
        n = self.wing.n
        return ca.Sparsity.dense(3, n if i == 2 else n + 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(1, self.wing.n)

    def eval(self, args):
        self.gamma, _, _ = self.wing.solve(*args, self.gamma)
        return [self.gamma]

    def has_jacobian(self):
        return True

    def get_jacobian(self, name, input_names, output_names, options):
        inputs = [ca.MX.sym(f"in_{i}", self.sparsity_in(i)) for i in range(3)]
        gamma = ca.MX.sym("gamma", self.sparsity_out(0))
        residual = self.wing.residual(gamma, *inputs)
        # relaxation scales the residual alike in both blocks, so it cancels
        sensitivity = -ca.solve(ca.jacobian(residual, gamma),
                                ca.jacobian(residual, ca.vertcat(*map(ca.vec, inputs))))
        sizes = np.cumsum([0] + [arg.numel() for arg in inputs])
        blocks = ca.horzsplit(sensitivity, list(sizes))
        return ca.Function(name, inputs + [gamma], blocks, input_names, output_names, options)


class Refresh:
    """Re-solves the circulation of a model's wing at a state, warm-started from the last
    solve, and puts the induced velocity and chord weights into the model's parameters."""

    def __init__(self, model, settings, compile=True):
        mesh = model.system.wing.mesh
        self.wing = Wing(len(mesh.chord_weight), mesh.alpha_grid, mesh.cl, mesh.cd, mesh.cm,
                         settings, compile)
        self.sections = model.outputs.factory("sections", ["x", "p"],
                                              ["le_b", "te_b", "inflow_b"])
        self.slices = model.layout.p_slices()
        self.gamma = None

    def __call__(self, x, p):
        le, te, va = self.sections(x, p)
        self.gamma, aic, _ = self.wing.solve(le, te, va, self.gamma)
        p = np.array(p, float)
        p[self.slices["induced_vel"]] = np.ravel(self.wing.induced(aic, self.gamma), "F")
        p[self.slices["chord_weight"]] = np.ravel(self.wing.chord_weight(le, te))
        return p


def curved_bound_correction(geometry, va, core_fraction):
    """Quarter-chord velocity per unit circulation that a curved or swept bound vortex adds
    to the trailed system, (3n, n), numeric: the actual horseshoes minus the wing unrolled
    onto each panel's tangent, bound vorticity spread over the chord (thin-airfoil)."""
    value = {k: np.asarray(v) for k, v in geometry.items()}
    n = value["width"].size
    width = value["width"].ravel()
    node = np.r_[0, np.cumsum(width)]
    forward = n == 1 or np.linalg.norm(value["bound_1"][:, 0] - value["bound_2"][:, 1]) \
        < np.linalg.norm(value["bound_2"][:, 0] - value["bound_1"][:, 1])
    sign = 1.0 if forward else -1.0
    phi = (np.arange(THIN_AIRFOIL_STRIPS) + 0.5) * (np.pi / 2) / THIN_AIRFOIL_STRIPS
    strip_x, strip_w = np.sin(phi) ** 2, np.cos(phi) ** 2 / np.sum(np.cos(phi) ** 2)
    speed = np.linalg.norm(np.asarray(va), axis=0)
    unrolled = ca.Function("unrolled", *_unrolled_pair(core_fraction, strip_x, strip_w))
    args = []
    for i in range(n):
        tangent = (value["bound_1"][:, i] - value["bound_2"][:, i]) / width[i]
        middle = 0.5 * (node[i] + node[i + 1])
        for j in range(n):
            start = value["aero_centre"][:, i] + sign * (node[j] - middle) * tangent
            end = value["aero_centre"][:, i] + sign * (node[j + 1] - middle) * tangent
            unrolled_1, unrolled_2 = (end, start) if forward else (start, end)
            args.append(np.r_[value["aero_centre"][:, i], unrolled_1, unrolled_2,
                              (1 - AERO_CENTRE) * value["chord"].ravel()[j] * value["x"][:, i],
                              value["bound_1"][:, j], value["bound_2"][:, j],
                              value["te_1"][:, j], value["te_2"][:, j], speed[i]])
    velocity = unrolled.map(n * n)(np.array(args).T)
    return np.asarray(velocity).reshape(3, n, n, order="F").transpose(2, 0, 1) \
        .reshape(3 * n, n)


def _unrolled_pair(core_fraction, strip_x, strip_w):
    """Inputs and output of the actual-minus-unrolled horseshoe velocity of one pair."""
    packed = ca.SX.sym("pair", 25)
    point, rb1, rb2, leg, bp1, bp2, te1, te2 = (packed[3 * k:3 * k + 3] for k in range(8))
    speed = packed[24]
    rte1, rte2 = rb1 + leg, rb2 + leg
    leg_velocity = lambda a, b: trailing_filament(point, a, b, speed)
    velocity = (leg_velocity(rb1, rte1) + leg_velocity(rte2, rb2)
                - leg_velocity(bp1, te1) - leg_velocity(te2, bp2))
    for x, w in zip(strip_x, strip_w):
        f = (x - AERO_CENTRE) / (1 - AERO_CENTRE)
        n1, n2 = bp1 + f * (te1 - bp1), bp2 + f * (te2 - bp2)
        u1, u2 = rb1 + f * (rte1 - rb1), rb2 + f * (rte2 - rb2)
        velocity += w * (bound_filament(point, n2, n1, core_fraction)
                         - bound_filament(point, u2, u1, core_fraction)
                         + leg_velocity(n1, te1) + leg_velocity(te2, n2)
                         - leg_velocity(u1, rte1) - leg_velocity(rte2, u2))
    return [packed], [velocity]


def coefficients(wing, le, te, va, gamma, aic, rho, reference_point, area,
                 spanwise=(0.0, 1.0, 0.0)):
    """Lift, drag and side force coefficients and moment coefficients about
    `reference_point` of `wing` in the uniform inflow `va` (3,), on the reference `area`
    [m^2] and the largest panel chord."""
    va_panels = np.tile(np.reshape(va, (3, 1)), (1, wing.n))
    geometry = {k: np.asarray(v) for k, v in wing.panels(le=le, te=te).items()}
    aic_qc = np.asarray(wing.trailed_influence(le, te, va_panels)) \
        + curved_bound_correction(geometry, va_panels, wing.settings.core_fraction)
    loads = {k: np.asarray(v) for k, v in wing.loads(le=le, te=te, va=va_panels, gamma=gamma,
                                                     aic=aic, aic_qc=aic_qc, rho=rho).items()}
    arm = lambda points: (points - np.reshape(reference_point, (3, 1))).T
    force = loads["force"].sum(1) + loads["trailed_force"].sum(1)
    moment = (loads["moment"].sum(1)
              + np.cross(arm(geometry["aero_centre"]), loads["force"].T).sum(0)
              + np.cross(arm(loads["trailed_point"]), loads["trailed_force"].T).sum(0))
    speed = np.linalg.norm(va)
    drag_dir = np.asarray(va) / speed
    lift_dir = np.cross(va, spanwise)
    lift_dir /= np.linalg.norm(lift_dir)
    q_area = 0.5 * rho * speed**2 * area
    return dict(cl=force @ lift_dir / q_area, cd=force @ drag_dir / q_area,
                cs=force @ np.cross(lift_dir, drag_dir) / q_area,
                **{f"cm{axis}": moment[k] / (q_area * geometry["chord"].max())
                   for k, axis in enumerate("xyz")})
