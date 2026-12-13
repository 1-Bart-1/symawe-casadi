"""The Vortex-Step-Method in CasADi: circulation, induced velocity and forces of a wing.

The wing is a row of panels between consecutive sections, each section a leading and a
trailing edge point. Every panel carries a horseshoe vortex: a bound filament on the
quarter chord, two legs to the trailing edge and two semi-infinite filaments along the
panel's inflow. The circulation solves `gamma = 0.5 |v x y| chord cl(alpha)` at the
three-quarter-chord control points by relaxed fixed-point iteration, as VortexStepMethod.jl
does. Axes follow VortexStepMethod.jl: `x` chordwise, `y` spanwise, `z` normal to both.
"""

from dataclasses import dataclass

import casadi as ca
import numpy as np

from . import compiled, kernels
from .model import polar_lookup
from .vortex import (AERO_CENTRE, CONTROL_POINT, bound_filament, section_forces,
                     section_self_induction, trailed_force, trailing_filament)

THIN_AIRFOIL_STRIPS = 24


def mapped(equations, n, *args):
    """`equations` evaluated over the `n` columns of every argument."""
    symbols = [ca.SX.sym(f"input_{k}", arg.shape[0]) for k, arg in enumerate(args)]
    results = equations(*symbols)
    results = results if isinstance(results, tuple) else (results,)
    return ca.Function(equations.__name__, symbols, list(results)).map(n)(*args)


def chord_weights(width):
    """Each panel's chord weight from its own and its neighbours' widths (1, n)."""
    n = width.numel()
    before, after = ca.horzcat(width[0], width[:, :-1]), ca.horzcat(width[:, 1:], width[-1])
    index = np.arange(n)[None, :]
    return kernels.chord_weight.function.map(n)(before, width, after, ca.DM(index == 0),
                                                ca.DM(index == n - 1))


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


class Wing:
    """A Vortex-Step-Method wing of `n_panels` panels with polar tables per panel.

    `cl`, `cd`, `cm` are (n_panels, len(alpha_grid)) tables on `alpha_grid` [rad], held
    flat beyond it. The geometry is given per call as section edges `le`, `te` (3, n+1) in
    any frame, with the panel inflow `va` (3, n) in the same frame. `solve` runs in the
    compiled driver.
    """

    def __init__(self, n_panels, alpha_grid, cl, cd, cm, settings=Settings()):
        self.n, self.settings = n_panels, settings
        self.tables = (np.asarray(alpha_grid, float), np.asarray(cl), np.asarray(cd),
                       np.asarray(cm))
        self.compiled = compiled.compile_wing(n_panels, self.tables[0], self.tables[1], settings)
        n = n_panels
        le, te = ca.MX.sym("le", 3, n + 1), ca.MX.sym("te", 3, n + 1)
        va, gamma = ca.MX.sym("va", 3, n), ca.MX.sym("gamma", 1, n)
        aic = ca.MX.sym("aic", 3 * n, n)
        geometry = self.geometry(le, te)
        self.influence = ca.Function(
            "influence", [le, te, va],
            [self.influence_matrix(geometry, geometry["control_point"], va, True, True)],
            ["le", "te", "va"], ["aic"])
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
        panel = kernels.vortex_panel
        values = panel.function.map(n)(le[:, :-1], te[:, :-1], le[:, 1:], te[:, 1:], weight)
        return dict(zip(panel.outputs, values), chord_weight=weight, te_1=te[:, :-1],
                    te_2=te[:, 1:])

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
        velocity = kernels.horseshoe.function.map(m * n)(
            *point_args, *ring_args, self.settings.core_fraction, float(with_bound))
        matrix = ca.reshape(velocity, 3 * m, n)
        if own_section:
            own = mapped(section_self_induction, n, points, geometry["bound_1"],
                         geometry["bound_2"])
            matrix -= ca.vertcat(*[ca.diag(own[k, :]) for k in range(3)])[self.interleave(n), :]
        return matrix

    @staticmethod
    def interleave(n):
        """Row order taking component-major stacked rows to point-major (3n rows)."""
        return (np.arange(3)[None, :] * n + np.arange(n)[:, None]).ravel()

    def flow(self, geometry, va, aic, gamma):
        """Angle of attack and section speed at every control point."""
        velocity = va + ca.reshape(ca.mtimes(aic, gamma.T), 3, self.n)
        along = lambda axis: ca.sum1(velocity * geometry[axis])
        return kernels.section_flow.function.map(self.n)(along("x"), along("z"))

    def relaxed_update(self, geometry, va, aic, gamma):
        """One relaxed fixed-point update of the circulation."""
        alpha, speed = self.flow(geometry, va, aic, gamma)
        return kernels.circulation_update.function.map(self.n)(
            gamma, speed, geometry["chord"], self.lookup(1, alpha), self.settings.relaxation)

    def lookup(self, column, alpha):
        alpha_grid, *tables = self.tables
        clamped = ca.fmin(ca.fmax(alpha, alpha_grid[0]), alpha_grid[-1])
        return polar_lookup(tables[column - 1], alpha_grid, clamped)

    def panel_loads(self, geometry, le, te, va, gamma, aic, aic_qc, rho):
        """Panel forces [N] and section moments [Nm], (3, n), and the forces on the legs
        between panels, (3, n+1), with the points they act at."""
        n = self.n
        alpha, speed = self.flow(geometry, va, aic, gamma)
        quarter_chord = va + ca.reshape(ca.mtimes(aic_qc, gamma.T), 3, n)
        alpha_dir = ca.atan2(ca.sum1(quarter_chord * geometry["z"]),
                             ca.sum1(quarter_chord * geometry["x"]))
        force, moment = mapped(
            section_forces, n, alpha_dir, speed, *(self.lookup(k, alpha) for k in (1, 2, 3)),
            *(geometry[k] for k in ("chord", "width", "x", "y", "z")), ca.repmat(rho, 1, n))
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
        force = mapped(trailed_force, n + 1, ca.repmat(rho, 1, n + 1), net,
                       neighbours + induced, leg)
        return force, points

    def solve(self, le, te, va, gamma=None):
        """Converged circulation (1, n), its influence matrix and the iterations taken."""
        gamma = np.zeros(self.n) if gamma is None else gamma
        gamma, aic, done, _, _ = compiled.solve_circulation(self.compiled, le, te, va, gamma)
        return gamma.reshape(1, -1), aic, done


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
    solve. `Simulator` runs it before every step; called, it gives the parameters with the
    induced velocity and chord weights of the solution in them."""

    def __init__(self, model, settings):
        mesh, fields = model.system.wing.mesh, model.network.fields
        self.model = model
        places = dict(edges_le="le_b", edges_te="te_b", inflow="inflow_b",
                      induced="p.induced_vel", chord_weight="p.chord_weight")
        self.compiled = compiled.compile_wing(
            len(mesh.chord_weight), mesh.alpha_grid, mesh.cl, settings,
            {place: fields[name].offset for place, name in places.items()})

    def __call__(self, x, p):
        out, slices = self.model.outputs(x=x, p=p), self.model.layout.p_slices()
        circulation = self.compiled.given["circulation"]
        circulation[:], _, _, induced, weights = compiled.solve_circulation(
            self.compiled, out["le_b"], out["te_b"], out["inflow_b"], circulation)
        p = np.array(p, float)
        p[slices["induced_vel"]], p[slices["chord_weight"]] = induced, weights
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
    for chordwise, weight in zip(strip_x, strip_w):
        along = (chordwise - AERO_CENTRE) / (1 - AERO_CENTRE)
        actual_1, actual_2 = bp1 + along * (te1 - bp1), bp2 + along * (te2 - bp2)
        flat_1, flat_2 = rb1 + along * (rte1 - rb1), rb2 + along * (rte2 - rb2)
        velocity += weight * (bound_filament(point, actual_2, actual_1, core_fraction)
                              - bound_filament(point, flat_2, flat_1, core_fraction)
                              + leg_velocity(actual_1, te1) + leg_velocity(te2, actual_2)
                              - leg_velocity(flat_1, rte1) - leg_velocity(rte2, flat_2))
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
