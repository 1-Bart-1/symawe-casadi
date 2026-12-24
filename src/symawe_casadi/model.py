"""Assembly of a kite system into one model: x' = f(x, p).

`wire` describes a system once, as a `Network` of kernels over its components. `Model` gives
that description as CasADi functions, which a trim solves; `simulate` steps the same
description in the compiled driver.
"""

from dataclasses import dataclass
from functools import cached_property

import casadi as ca
import numpy as np
import scipy.sparse as sp

from . import components as phys
from . import kernels
from .network import Network

DERIVED = ("pos", "vel", "tension", "rest_length", "mass", "force")
WING_DERIVED = ("axes", "omega_b", "le_b", "te_b", "inflow_b")


@dataclass
class Layout:
    """Where each quantity sits in the state vector `x` and the parameter vector `p`."""

    free: np.ndarray
    "indices of the points that move"
    n_segments: int
    n_pulleys: int
    n_tethers: int
    n_winches: int
    n_panels: int
    n_bodies: int

    def state(self):
        """Size and count of every quantity of the state, in order."""
        n_free, n_bodies = len(self.free), self.n_bodies
        return dict(pos=(3, n_free), vel=(3, n_free), pulley_len=(1, self.n_pulleys),
                    pulley_vel=(1, self.n_pulleys), tether_len=(1, self.n_tethers),
                    winch_vel=(1, self.n_winches), body_pos=(3, n_bodies),
                    body_vel=(3, n_bodies), body_quat=(4, n_bodies), body_omega=(3, n_bodies))

    def parameters(self):
        """Size and count of every parameter, in order."""
        return dict(rest_length=(1, self.n_segments), torque=(1, self.n_winches),
                    induced_vel=(3, self.n_panels), chord_weight=(1, self.n_panels))

    def x_slices(self):
        return slices(self.state())

    def p_slices(self):
        return slices(self.parameters())


def slices(shapes):
    """Consecutive slices of quantities of the given sizes and counts, by name."""
    start, out = 0, {}
    for name, (size, count) in shapes.items():
        out[name] = slice(start, start + size * count)
        start += size * count
    return out


class Model:
    """The equations of motion of a kite system.

    `network` describes them. As CasADi functions, `rhs(x, p)` gives the state derivative and
    `outputs(x, p)` named quantities such as point positions and segment tensions.
    """

    def __init__(self, system):
        self.system = system
        mesh = system.wing.mesh if system.wing else None
        self.layout = Layout(free=np.flatnonzero(system.points.free),
                             n_segments=len(system.segments), n_pulleys=len(system.pulleys),
                             n_tethers=len(system.tethers), n_winches=len(system.winches),
                             n_panels=0 if mesh is None else len(mesh.chord_weight),
                             n_bodies=len(system.bodies))
        self.n_states = self.layout.x_slices()["body_omega"].stop
        self.n_parameters = self.layout.p_slices()["chord_weight"].stop
        self.network = wire(system, self.layout)

    @cached_property
    def functions(self):
        """The CasADi functions `rhs` and `outputs`."""
        x, p = ca.SX.sym("x", self.n_states), ca.SX.sym("p", self.n_parameters)
        known = {}
        for prefix, symbol, shapes in (("x", x, self.layout.state()),
                                       ("p", p, self.layout.parameters())):
            for name, part in slices(shapes).items():
                known[f"{prefix}.{name}"] = ca.reshape(symbol[part], *shapes[name])
        values = self.network.evaluate(known, look_up)
        derivative = ca.vertcat(*(ca.vec(values[f"d.{name}"]) for name in self.layout.state()))
        derived = DERIVED + (WING_DERIVED if self.system.wing is not None else ())
        outputs = {name: ca.densify(values[name]) for name in derived}
        outputs.update({name: known[f"x.{name}"] for name in ("body_pos", "body_quat")})
        return (ca.Function("rhs", [x, p], [ca.densify(derivative)], ["x", "p"], ["xdot"]),
                ca.Function("outputs", [x, p], list(outputs.values()), ["x", "p"],
                            list(outputs)))

    @property
    def rhs(self):
        return self.functions[0]

    @property
    def outputs(self):
        return self.functions[1]

    def initial_state(self):
        """State vector of the system as given: its positions, at rest."""
        system, sl = self.system, self.layout.x_slices()
        x = np.zeros(self.n_states)
        x[sl["pos"]] = system.points.pos[self.layout.free].ravel()
        x[sl["pulley_len"]] = system.segments.rest_length[system.pulleys.segments[:, 0]]
        x[sl["tether_len"]] = system.tethers.length
        x[sl["body_pos"]] = system.bodies.pos.ravel()
        x[sl["body_quat"]] = system.bodies.quat.ravel()
        return x

    def initial_parameters(self):
        """Parameter vector: the segments' rest lengths, zero torque and induced velocity,
        and the mesh's chord weights."""
        return parameters_of(self, self.system.segments.rest_length)


def look_up(stage, alpha):
    """The lines a `Lookup` stage finds at `alpha` (1, n), as CasADi expressions: level at the
    tables' values, through which their derivative goes."""
    level = ca.SX(1, alpha.shape[1])
    return ca.vertcat(*(ca.vertcat(polar_lookup(table, stage.grid, alpha), level)
                        for table in stage.tables))


def polar_lookup(table, alpha_grid, alpha):
    """Each panel's coefficient at its angle of attack `alpha` [rad] (1, n_panels), linear in
    its row of `table` (n_panels, len(alpha_grid))."""
    n_panels = table.shape[0]
    polar = ca.interpolant("polar", "linear", [np.arange(n_panels), alpha_grid],
                           np.ravel(table, order="F"))
    return polar.map(n_panels)(ca.vertcat(ca.DM(np.arange(n_panels)).T, alpha))


def wire(system, layout):
    """The network of `system`: fields `x.*` of the state, `p.*` of the parameters and `d.*`
    of the state's rates, and what lies between them."""
    net = Network()
    for prefix, shapes in (("x", layout.state()), ("p", layout.parameters()),
                           ("d", layout.state())):
        for name, shape in shapes.items():
            net.add_field(f"{prefix}.{name}", *shape, rows=False)
    points, n_points = system.points, len(system.points)
    net.add_field("pos", 3, n_points, points.pos.T * points.fixed)
    net.add_field("vel", 3, n_points)
    net.add_field("wind", 3, n_points)
    net.add_field("rho", 1, n_points)
    net.add_field("mass", 1, n_points, points.extra_mass)
    net.add_field("force", 3, n_points)
    net.add_field("deceleration", 3, n_points)
    for name in ("pos", "vel"):
        net.copy(name, layout.free, f"x.{name}")
    net.copy("d.pos", np.arange(len(layout.free)), "x.vel")
    ride = Riders(system) if len(system.bodies) else None
    if ride:
        wire_riding_points(net, system, ride)

    env = system.environment
    net.apply(kernels.ATMOSPHERES[env.profile_law], n_points, dict(pos="pos"),
              {name: getattr(env, name) for name in kernels.ATMOSPHERE},
              dict(wind="wind", rho="rho"))
    wire_lines(net, system)
    net.apply(kernels.point_load, n_points,
              dict(vel="vel", wind="wind", rho="rho", mass="mass"),
              dict(drag_coeff=points.drag_coeff, area=points.area, g=env.g), dict(load="force"))
    if system.wing is not None:
        wire_wing_frame(net, system)
        if system.wing.mesh is not None:
            wire_aerodynamics(net, system.wing.mesh)
    net.apply(kernels.point_acceleration, len(layout.free),
              dict(force=("force", layout.free), mass=("mass", layout.free),
                   deceleration=("deceleration", layout.free)), {}, dict(acc="d.vel"))
    if ride:
        wire_bodies(net, system, ride)
    return net


def wire_lines(net, system):
    """Segments with their rest lengths from pulleys and tethers, pulleys and winches."""
    segs, pulleys, tethers = system.segments, system.pulleys, system.tethers
    winches, env, n = system.winches, system.environment, len(segs)
    first, second = pulleys.segments[:, 0], pulleys.segments[:, 1]
    rope = segs.rest_length[first] + segs.rest_length[second]
    members = np.concatenate([np.zeros(0, int), *tethers.segments]).astype(int)
    owner = np.repeat(np.arange(len(tethers)), [len(s) for s in tethers.segments])
    base = np.zeros(n)
    base[second] = rope
    net.add_field("rest_length", 1, n, base)
    net.add_field("rest_rate", 1, n)
    net.add_field("tension", 1, n)
    net.add_field("spring", 3, n)
    net.add_field("tether_vel", 1, len(tethers))
    net.add_field("winch_pull", 3, len(winches))

    free_of_pulleys = np.ones(n)
    free_of_pulleys[np.r_[first, second]] = 0
    prescribed = free_of_pulleys.copy()
    prescribed[members] = 0
    net.combine("rest_length", "p.rest_length", sp.diags(prescribed))
    reeling = np.flatnonzero(~winches.brake)
    net.combine("tether_vel", "x.winch_vel", sp.coo_matrix(
        (np.ones(len(reeling)), (reeling, winches.tether[reeling])),
        shape=(len(winches), len(tethers))))
    net.copy("d.tether_len", np.arange(len(tethers)), "tether_vel")
    share = sp.coo_matrix((free_of_pulleys[members] / np.bincount(owner)[owner], (owner, members)),
                          shape=(len(tethers), n))
    for target, pulley_state, tether_state in (("rest_length", "x.pulley_len", "x.tether_len"),
                                               ("rest_rate", "x.pulley_vel", "tether_vel")):
        net.copy(target, first, pulley_state)
        net.copy(target, second, pulley_state, -1.0)
        net.combine(target, tether_state, share)

    at = lambda name: {f"{name}_src": (name, segs.src), f"{name}_dst": (name, segs.dst)}
    both_ends = lambda name, sign: [(name, segs.src, 1.0), (name, segs.dst, sign)]
    net.apply(kernels.segment, n,
              dict(**at("pos"), **at("vel"), **at("wind"), rest_length="rest_length",
                   rest_rate="rest_rate"),
              dict(unit_stiffness=segs.unit_stiffness, unit_damping=segs.unit_damping,
                   compression_frac=segs.compression_frac,
                   compression_damping_frac=segs.compression_damping_frac,
                   diameter=segs.diameter, drag_coeff=env.cd_tether * segs.has_drag,
                   density=segs.density, rho_0=env.rho_0, temp_ref=env.temp_ref,
                   height_ground=env.height_ground),
              dict(tension="tension", spring=both_ends("force", -1.0) + [
                  ("spring", np.arange(n), 1.0)],
                   end_drag=both_ends("force", 1.0), end_mass=both_ends("mass", 1.0)))

    net.copy("d.pulley_len", np.arange(len(pulleys)), "x.pulley_vel")
    net.apply(kernels.pulley, len(pulleys),
              dict(tension_1=("tension", first), tension_2=("tension", second),
                   pulley_vel="x.pulley_vel"),
              dict(rope_mass=rope * segs.density[first] * np.pi * (segs.diameter[first] / 2)**2,
                   efficiency=pulleys.efficiency, damping=pulleys.damping,
                   friction_epsilon=pulleys.friction_epsilon), dict(acc="d.pulley_vel"))
    wire_winches(net, system, reeling)


def wire_winches(net, system, reeling):
    """The winches `reeling`, each pulled by its tether's segments that end at its point."""
    segs, winches = system.segments, system.winches
    for k in reeling:
        members = np.asarray(system.tethers.segments[winches.tether[k]])
        pull = (segs.src[members] == winches.point[k]).astype(float) \
            - (segs.dst[members] == winches.point[k])
        net.combine("winch_pull", "spring", sp.coo_matrix(
            (pull, (members, np.full(len(members), k))), shape=(len(segs), len(winches))))
    net.apply(kernels.winch, len(reeling),
              dict(pull=("winch_pull", reeling), reel_vel=("x.winch_vel", reeling),
                   torque=("p.torque", reeling)),
              {name: getattr(winches, name)[reeling] for name in kernels.winch.constants},
              dict(acc=[("d.winch_vel", reeling, 1.0)]))


def wire_wing_frame(net, system):
    """The body frame of the wing, fitted to its reference points, and the damping of the
    points against the frame that follows the wing."""
    wing, points = system.wing, system.points
    groups = ("z_from", "z_to", "y_from", "y_to")
    weights = np.array([getattr(wing, name) for name in groups]).T
    for name in ("pos", "vel"):
        net.add_field(f"wing_{name}", 3, 1)
        net.add_field(f"reference_{name}", 3, len(groups))
        net.combine(f"wing_{name}", name, wing.origin[:, None])
        net.combine(f"reference_{name}", name, weights)
    net.add_field("axes", 9, 1)
    net.add_field("omega_b", 3, 1)
    net.apply(kernels.wing_frame, 1,
              {f"{name}{suffix}": (f"reference_{of}", k) for k, name in enumerate(groups)
               for suffix, of in (("", "pos"), ("_vel", "vel"))}, {},
              dict(axes="axes", omega_b="omega_b"))
    damped = np.flatnonzero(points.free & np.any(points.damping_b != 0, axis=1))
    net.apply(kernels.frame_damping, len(damped),
              dict(pos=("pos", damped), vel=("vel", damped), wing_pos=("wing_pos", 0),
                   wing_vel=("wing_vel", 0), base=("pos", wing.base_point), axes=("axes", 0),
                   omega_b=("omega_b", 0)),
              dict(damping_b=points.damping_b[damped].T),
              dict(deceleration=[("deceleration", damped, 1.0)]))


def wire_aerodynamics(net, mesh):
    """The wing's panels between sections blended from its struts, and their forces back on
    the struts' points."""
    n_struts, n_sections = len(mesh.strut_le), len(mesh.strut_left)
    n_panels, sections = n_sections - 1, np.arange(n_sections)
    blend = sp.coo_matrix(
        (np.r_[mesh.strut_weight, 1 - mesh.strut_weight],
         (np.r_[mesh.strut_left, mesh.strut_left + 1], np.r_[sections, sections])),
        shape=(n_struts, n_sections)).tocsr()
    left, right = np.arange(n_panels), np.arange(1, n_sections)
    to_panels = 0.5 * (blend[:, left] + blend[:, right])
    for name, size, count in (("strut_le", 3, n_struts), ("strut_te", 3, n_struts),
                              ("strut_inflow", 3, n_struts), ("strut_rho", 1, n_struts),
                              ("inflow_b", 3, n_panels), ("panel_rho", 1, n_panels),
                              ("alpha", 1, n_panels), ("polar_lines", 6, n_panels),
                              ("panel_force_le", 3, n_panels), ("panel_force_te", 3, n_panels),
                              ("strut_force_le", 3, n_struts), ("strut_force_te", 3, n_struts)):
        net.add_field(name, size, count)
    net.add_field("le_b", 3, n_sections, mesh.le_offset_b.T)
    net.add_field("te_b", 3, n_sections, mesh.te_offset_b.T)

    edges = {f"{name}_{side}": (name, points)
             for name in ("pos", "vel", "wind", "rho")
             for side, points in (("le", mesh.strut_le), ("te", mesh.strut_te))}
    net.apply(kernels.strut, n_struts, dict(**edges, axes=("axes", 0), origin=("wing_pos", 0)),
              dict(inflow_le_frac=mesh.inflow_le_frac),
              dict(le="strut_le", te="strut_te", inflow="strut_inflow", rho="strut_rho"))
    net.combine("le_b", "strut_le", blend)
    net.combine("te_b", "strut_te", blend)
    net.combine("inflow_b", "strut_inflow", to_panels)
    net.combine("panel_rho", "strut_rho", to_panels)
    panel = dict(le_1=("le_b", left), te_1=("te_b", left), le_2=("le_b", right),
                 te_2=("te_b", right), inflow="inflow_b", induced_vel="p.induced_vel",
                 chord_weight="p.chord_weight")
    net.apply(kernels.panel_alpha, n_panels, panel, {}, dict(alpha="alpha"))
    net.look_up("polar_lines", "alpha", mesh.alpha_grid, [mesh.cl, mesh.cd, mesh.cm])
    net.apply(kernels.panel_load, n_panels,
              dict(panel, rho="panel_rho", polar_lines="polar_lines"),
              dict(spanwise=mesh.spanwise_b, force_scale=mesh.force_scale),
              dict(force_le="panel_force_le", force_te="panel_force_te"))
    for side, points in (("le", mesh.strut_le), ("te", mesh.strut_te)):
        net.combine(f"strut_force_{side}", f"panel_force_{side}", to_panels.T)
        net.apply(kernels.to_world, n_struts,
                  dict(axes=("axes", 0), force_b=f"strut_force_{side}"), {},
                  dict(force=[("force", points, 1.0)]))
    net.eliminate_first = ("panel_rho", "inflow_b", "le_b", "te_b", "panel_force_le",
                           "panel_force_te")


class Riders:
    """Where each riding point sits, from the bodies' initial pose: on its body, in the body
    frame; on its tube, the chord fraction and the offset in the tube's frame. Also the rest
    length [m] of every tube and the rotation of each end body relative to its element."""

    def __init__(self, system):
        points, bodies, tubes = system.points, system.bodies, system.tubes
        rotation = [phys.quat_rotation(ca.DM(quat)).full() for quat in bodies.quat]
        frames = [phys.element_frame(ca.DM(bodies.pos[a]), ca.DM(bodies.pos[b]),
                                     ca.DM(rotation[a][:, 1]))
                  for a, b in zip(tubes.body_a, tubes.body_b)]
        axes = [frame.full() for frame, _ in frames]
        self.rest_length = np.array([float(length) for _, length in frames])
        relative = lambda ends: np.array([(frame.T @ rotation[k]).ravel("F") for frame, k
                                          in zip(axes, ends)]).reshape(-1, 9).T
        self.rest_rot_a, self.rest_rot_b = relative(tubes.body_a), relative(tubes.body_b)
        self.on_body = np.flatnonzero((points.body >= 0) & (points.tube < 0))
        self.anchor = np.array([
            rotation[body].T @ (points.pos[k] - bodies.pos[body])
            for k, body in zip(self.on_body, points.body[self.on_body])]).reshape(-1, 3)
        self.on_tube = np.flatnonzero(points.tube >= 0)
        self.frac = np.zeros(len(self.on_tube))
        self.offset = np.zeros((len(self.on_tube), 3))
        for j, k in enumerate(self.on_tube):
            tube = points.tube[k]
            rel = points.pos[k] - bodies.pos[tubes.body_a[tube]]
            length = self.rest_length[tube]
            self.frac[j] = np.clip(rel @ axes[tube][:, 0] / length, 0, 1)
            self.offset[j] = axes[tube].T @ (rel - self.frac[j] * length * axes[tube][:, 0])


def tube_ends(tubes, which=slice(None)):
    """The inputs of a tube kernel: the states of the two bodies of the tubes `which`."""
    return {f"{name}_{side}": (f"x.body_{state}", ends[which])
            for side, ends in (("a", tubes.body_a), ("b", tubes.body_b))
            for name, state in (("pos", "pos"), ("vel", "vel"), ("quat", "quat"),
                                ("omega_b", "omega"))}


def wire_riding_points(net, system, ride):
    """Position and velocity of every point riding a body or a tube."""
    points, tube = system.points, system.points.tube[ride.on_tube]
    body = points.body[ride.on_body]
    net.apply(kernels.body_point, len(body),
              dict(body_pos=("x.body_pos", body), body_vel=("x.body_vel", body),
                   quat=("x.body_quat", body), omega_b=("x.body_omega", body)),
              dict(anchor=ride.anchor.T),
              {name: [(name, ride.on_body, 1.0)] for name in ("pos", "vel")})
    net.apply(kernels.tube_point, len(tube), tube_ends(system.tubes, tube),
              dict(rest_rot_a=ride.rest_rot_a[:, tube], rest_rot_b=ride.rest_rot_b[:, tube],
                   frac=ride.frac, offset=ride.offset.T),
              {name: [(name, ride.on_tube, 1.0)] for name in ("pos", "vel")})


def wire_bodies(net, system, ride):
    """Rate of every body's state: the loads of its tubes and of the points riding it."""
    points, bodies, tubes = system.points, system.bodies, system.tubes
    n = len(bodies)
    net.add_field("body_force", 3, n)
    net.add_field("body_moment", 3, n)
    net.add_field("carried_mass", 1, n)
    net.apply(kernels.tube, len(tubes), tube_ends(tubes),
              dict(rest_rot_a=ride.rest_rot_a, rest_rot_b=ride.rest_rot_b,
                   rest_length=ride.rest_length,
                   **{name: getattr(tubes, name) for name in kernels.TUBE[1:]}),
              {f"{load}_{side}": [(f"body_{load}", ends, 1.0)]
               for side, ends in (("a", tubes.body_a), ("b", tubes.body_b))
               for load in ("force", "moment")})
    tube = points.tube[ride.on_tube]
    carriers = np.r_[points.body[ride.on_body], tubes.body_a[tube], tubes.body_b[tube]]
    riders = np.r_[ride.on_body, ride.on_tube, ride.on_tube]
    share = np.r_[np.ones(len(ride.on_body)), 1 - ride.frac, ride.frac]
    net.apply(kernels.rider_load, len(riders),
              dict(pos=("pos", riders), body_pos=("x.body_pos", carriers),
                   force=("force", riders), mass=("mass", riders)), dict(share=share),
              dict(force=[("body_force", carriers, 1.0)],
                   moment=[("body_moment", carriers, 1.0)],
                   mass=[("carried_mass", carriers, 1.0)]))
    net.apply(kernels.body_rates, n,
              dict(vel="x.body_vel", quat="x.body_quat", omega_b="x.body_omega",
                   force="body_force", moment="body_moment", carried_mass="carried_mass"),
              dict(mass=bodies.mass, inertia=bodies.inertia.T, g=system.environment.g,
                   moving=~bodies.fixed),
              dict(vel="d.body_pos", acc="d.body_vel", quat_rate="d.body_quat",
                   omega_rate="d.body_omega"))


def state_of(model, pos, vel, pulley_len, pulley_vel, tether_len, winch_vel):
    """The state vector of `model` from its quantities; `pos`, `vel` are (n_points, 3)."""
    sl, free = model.layout.x_slices(), model.layout.free
    x = np.zeros(model.n_states)
    x[sl["pos"]] = np.asarray(pos)[free].ravel()
    x[sl["vel"]] = np.asarray(vel)[free].ravel()
    for name, value in dict(pulley_len=pulley_len, pulley_vel=pulley_vel,
                            tether_len=tether_len, winch_vel=winch_vel).items():
        x[sl[name]] = np.ravel(value)
    return x


def parameters_of(model, rest_length, torque=None, induced_vel=None, chord_weight=None):
    """The parameter vector of `model`; torque and induced velocity default to zero, the
    chord weights to the mesh's.

    `induced_vel` is the wing's body-frame induced velocity [m/s], (n_panels, 3).
    """
    sl = model.layout.p_slices()
    p = np.zeros(model.n_parameters)
    p[sl["rest_length"]] = rest_length
    if torque is not None:
        p[sl["torque"]] = torque
    if induced_vel is not None:
        p[sl["induced_vel"]] = np.asarray(induced_vel).ravel()
    wing = model.system.wing
    if chord_weight is None and wing is not None and wing.mesh is not None:
        chord_weight = wing.mesh.chord_weight
    if chord_weight is not None:
        p[sl["chord_weight"]] = np.ravel(chord_weight)
    return p
