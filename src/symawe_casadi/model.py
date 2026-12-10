"""Assembly of a kite system into one CasADi model: x' = f(x, p).

Each kind of component is compiled once as a CasADi function and evaluated over all its
instances with `Function.map`. Gathering and scattering between components and points are
index arrays and constant sparse matrices, so no Python runs per element.
"""

from dataclasses import dataclass

import casadi as ca
import numpy as np
import scipy.sparse as sp

from . import components as phys


def compile_component(name, equations, *sizes):
    """Compile `equations` as a CasADi function of symbolic arguments of the given sizes."""
    args = [ca.SX.sym(f"{name}_{i}", *np.atleast_1d(size)) for i, size in enumerate(sizes)]
    outputs = equations(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return ca.Function(name, args, list(outputs))


def mapped(function, n, *args):
    """`function` evaluated over `n` instances, its outputs side by side; none when `n` is 0."""
    if n:
        return function.map(n)(*args)
    empty = tuple(ca.SX(function.size1_out(i), 0) for i in range(function.n_out()))
    return empty if len(empty) > 1 else empty[0]


def sparse_dm(matrix):
    """A scipy sparse matrix as a CasADi sparse constant."""
    matrix = sp.csc_matrix(matrix)
    matrix.sum_duplicates()
    matrix.sort_indices()
    pattern = ca.Sparsity(*matrix.shape, matrix.indptr, matrix.indices)
    return ca.DM(pattern, matrix.data)


def selector(columns, n_cols, weights=None):
    """Sparse (len(columns), n_cols) matrix with `weights[k]` at (k, columns[k])."""
    weights = np.ones(len(columns)) if weights is None else weights
    return sp.coo_matrix((weights, (np.arange(len(columns)), columns)),
                         shape=(len(columns), n_cols))


def row(values):
    """Values as a 1 x n row of constants, one per mapped instance."""
    return ca.DM(np.asarray(values, float).reshape(1, -1))


def slices(sizes):
    """Consecutive slices of the given sizes, by name."""
    start, out = 0, {}
    for name, size in sizes.items():
        out[name] = slice(start, start + size)
        start += size
    return out


@dataclass
class Layout:
    """Where each quantity sits in the state vector `x` and the parameter vector `p`."""

    free: np.ndarray
    "indices of the points that move"
    n_points: int
    n_segments: int
    n_pulleys: int
    n_tethers: int
    n_winches: int
    n_panels: int
    n_bodies: int

    def x_slices(self):
        n_free, n_bodies = len(self.free), self.n_bodies
        return slices(dict(pos=3 * n_free, vel=3 * n_free, pulley_len=self.n_pulleys,
                           pulley_vel=self.n_pulleys, tether_len=self.n_tethers,
                           winch_vel=self.n_winches, body_pos=3 * n_bodies,
                           body_vel=3 * n_bodies, body_quat=4 * n_bodies,
                           body_omega=3 * n_bodies))

    def p_slices(self):
        return slices(dict(rest_length=self.n_segments, torque=self.n_winches,
                           induced_vel=3 * self.n_panels, chord_weight=self.n_panels))


class Model:
    """The equations of motion of a kite system as sparse CasADi functions.

    `rhs(x, p)` gives the state derivative, `jacobian(x, p)` its sparse derivative with
    respect to `x`, and `outputs(x, p)` named quantities such as point positions and
    segment tensions. The Jacobian goes through the wing's polar coefficients by the chain
    rule.
    """

    def __init__(self, system):
        self.system = system
        mesh = system.wing.mesh if system.wing else None
        self.layout = Layout(free=np.flatnonzero(system.points.free),
                             n_points=len(system.points), n_segments=len(system.segments),
                             n_pulleys=len(system.pulleys), n_tethers=len(system.tethers),
                             n_winches=len(system.winches),
                             n_panels=0 if mesh is None else len(mesh.chord_weight),
                             n_bodies=len(system.bodies))
        self.x = ca.SX.sym("x", self.layout.x_slices()["body_omega"].stop)
        self.p = ca.SX.sym("p", self.layout.p_slices()["chord_weight"].stop)
        polars = Polars(mesh)
        derivative, outputs = assemble(system, self.layout, self.x, self.p, polars)
        jacobian = polars.chain_rule(derivative, self.x)
        derivative, jacobian, *values = polars.looked_up([derivative, jacobian,
                                                          *outputs.values()])
        self.xdot = derivative
        self.rhs = ca.Function("rhs", [self.x, self.p], [derivative], ["x", "p"], ["xdot"])
        self.outputs = ca.Function("outputs", [self.x, self.p], values, ["x", "p"],
                                   list(outputs.keys()))
        self.jacobian = ca.Function("jacobian", [self.x, self.p], [jacobian])

    def initial_state(self):
        """State vector of the system as given: its positions, at rest."""
        system, sl = self.system, self.layout.x_slices()
        x = np.zeros(self.x.numel())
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


class Polars:
    """The wing's panel coefficients cl, cd, cm as symbols (3, n_panels), each standing for
    its polar looked up at the panel's angle of attack."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.symbols = ca.SX.sym("polar", 3, 0 if mesh is None else len(mesh.chord_weight))
        self.alpha = ca.SX(1, self.symbols.shape[1])

    def __call__(self, alpha):
        """The coefficients' symbols, cl, cd and cm as rows, at the angle of attack `alpha`
        [rad] (1, n_panels)."""
        self.alpha = alpha
        return [self.symbols[k, :] for k in range(3)]

    def tables(self):
        return () if self.mesh is None else (self.mesh.cl, self.mesh.cd, self.mesh.cm)

    def looked_up(self, expressions):
        """`expressions` with the symbols replaced by their polars' values."""
        values = ca.vertcat(*(polar_lookup(table, self.mesh.alpha_grid, self.alpha)
                              for table in self.tables())) if self.mesh else self.symbols
        return ca.substitute(expressions, [self.symbols], [values])

    def chain_rule(self, expression, x):
        """Jacobian of `expression` with respect to `x`, through the coefficients."""
        direct = ca.jacobian(expression, x)
        if self.mesh is None:
            return direct
        alpha = ca.SX.sym("alpha", self.alpha.shape)
        slopes = ca.vertcat(*(ca.diag(ca.jacobian(polar_lookup(table, self.mesh.alpha_grid,
                                                               alpha), alpha)).T
                              for table in self.tables()))
        slopes = ca.substitute(slopes, alpha, self.alpha)
        n_panels = self.symbols.shape[1]
        panel_rows = list(np.repeat(np.arange(n_panels), 3))
        through = ca.mtimes(ca.diag(ca.vec(slopes)), ca.jacobian(self.alpha.T, x)[panel_rows, :])
        return direct + ca.mtimes(ca.jacobian(expression, ca.vec(self.symbols)), through)


def assemble(system, layout, x, p, polars):
    """State derivative and named outputs of `system` as expressions of `x` and `p`, the
    wing's coefficients those of `polars`."""
    env, points, segs = system.environment, system.points, system.segments
    xs, ps = layout.x_slices(), layout.p_slices()
    n_points, n_free = layout.n_points, len(layout.free)

    place = sparse_dm(selector(layout.free, n_points))
    bodies = body_motion(system.bodies, layout, x)
    tubes = tube_deformations(system, bodies)
    ride_pos, ride_vel = riding_point_motion(system, bodies, tubes)
    pos = (ca.mtimes(ca.reshape(x[xs["pos"]], 3, n_free), place) + points.pos.T * points.fixed
           + ride_pos)
    vel = ca.mtimes(ca.reshape(x[xs["vel"]], 3, n_free), place) + ride_vel
    height = pos[2, :]
    wind = ca.mtimes(ca.DM(env.wind_ground),
                     ca.SX.ones(1, n_points)
                     * phys.wind_factor(height, env.profile_law, env.h_ref, env.alpha, env.z0))
    rho = phys.air_density(height, env.rho_0, env.temp_ref, env.height_ground)

    tether_vel = tether_velocities(system, x[xs["winch_vel"]])
    rest_length, rest_rate = segment_rest_lengths(system, layout, x, p, tether_vel)
    tension, unit, drag = segment_loads(system, pos, vel, wind, rest_length, rest_rate)
    spring = unit * ca.repmat(tension, 3, 1)
    incidence = (selector(segs.src, n_points) - selector(segs.dst, n_points)).tocsc()
    ends = abs(incidence)
    half_mass = rest_length * ca.DM(segs.density * np.pi * (segs.diameter / 2) ** 2 / 2)
    mass = ca.mtimes(half_mass.T, sparse_dm(ends)) + row(points.extra_mass)
    force = (ca.mtimes(spring, sparse_dm(incidence))
             + 0.5 * ca.mtimes(drag, sparse_dm(ends))
             + point_drags(points, wind - vel, rho)
             - ca.mtimes(ca.DM([0, 0, env.g]), mass))
    outputs = {}
    if system.wing is not None:
        frame = wing_frame(system.wing, pos, vel, x[xs["pos"]], x[xs["vel"]])
        aero, sections = aero_forces(system.wing, frame, pos, vel, wind, rho, polars,
                                     ca.reshape(p[ps["induced_vel"]], 3, layout.n_panels),
                                     p[ps["chord_weight"]].T)
        force += aero
        damping = frame_dampings(points, frame, pos, vel)
        outputs.update(axes=frame["axes"], omega_b=frame["omega_b"], aero_force=aero,
                       **sections)
    else:
        damping = ca.SX.zeros(3, n_points)
    acc = force / ca.repmat(mass, 3, 1) - damping

    derivative = ca.vertcat(
        x[xs["vel"]], ca.vec(acc[:, layout.free]), x[xs["pulley_vel"]],
        pulley_accelerations(system, tension, x[xs["pulley_vel"]]), tether_vel,
        winch_accelerations(system, spring, x[xs["winch_vel"]], p[ps["torque"]]),
        body_derivative(system, bodies, tubes, pos, force, mass))
    outputs.update(pos=pos, vel=vel, tension=tension, rest_length=rest_length, mass=mass,
                   force=force, body_pos=bodies["pos"], body_quat=bodies["quat"])
    return derivative, outputs


def tether_velocities(system, winch_vel):
    """Reel-out speed [m/s] of every tether: its winch's, zero when braked or unwinched."""
    winches = system.winches
    reeling = np.flatnonzero(~winches.brake)
    drives = sp.coo_matrix((np.ones(len(reeling)), (winches.tether[reeling], reeling)),
                           shape=(len(system.tethers), len(winches)))
    return ca.mtimes(sparse_dm(drives), winch_vel)


def segment_rest_lengths(system, layout, x, p, tether_vel):
    """Rest length [m] and its rate [m/s] of every segment, from pulleys and tethers."""
    xs, ps = layout.x_slices(), layout.p_slices()
    segs, pulleys, tethers = system.segments, system.pulleys, system.tethers
    rest_length = p[ps["rest_length"]]
    rest_rate = ca.SX.zeros(len(segs))
    if len(pulleys):
        first, second = pulleys.segments[:, 0], pulleys.segments[:, 1]
        rope = segs.rest_length[first] + segs.rest_length[second]
        pulley_len, pulley_vel = x[xs["pulley_len"]], x[xs["pulley_vel"]]
        rest_length[first] = pulley_len
        rest_length[second] = rope - pulley_len
        rest_rate[first] = pulley_vel
        rest_rate[second] = -pulley_vel
    if len(tethers):
        members = np.concatenate(tethers.segments)
        owner = np.repeat(np.arange(len(tethers)), [len(s) for s in tethers.segments])
        share = sparse_dm(selector(owner, len(tethers), 1 / np.bincount(owner)[owner]))
        rest_length[members] = ca.mtimes(share, x[xs["tether_len"]])
        rest_rate[members] = ca.mtimes(share, tether_vel)
    return rest_length, rest_rate


def segment_loads(system, pos, vel, wind, rest_length, rest_rate):
    """Tension [N], unit vector from src to dst, and drag [N] of every segment."""
    segs, env = system.segments, system.environment

    def equations(pos_src, pos_dst, vel_src, vel_dst, wind_src, wind_dst, rest_length,
                  rest_rate, unit_stiffness, unit_damping, compression_frac,
                  compression_damping_frac, diameter, drag_coeff):
        delta = pos_dst - pos_src
        length = phys.smooth_norm(delta)
        unit = delta / length
        extension_rate = ca.dot(vel_dst - vel_src, unit) - rest_rate
        tension = phys.segment_tension(length, rest_length, extension_rate, unit_stiffness,
                                       unit_damping, compression_frac,
                                       compression_damping_frac)
        rho = phys.air_density(0.5 * (pos_src[2] + pos_dst[2]), env.rho_0, env.temp_ref,
                               env.height_ground)
        apparent_wind = 0.5 * (wind_src + wind_dst) - 0.5 * (vel_src + vel_dst)
        drag = phys.segment_drag(length, unit, apparent_wind, rho, drag_coeff, diameter)
        return tension, unit, drag

    segment = compile_component("segment", equations, *([3] * 6), *([1] * 8))
    src, dst = segs.src, segs.dst
    return mapped(
        segment, len(segs), pos[:, src], pos[:, dst], vel[:, src], vel[:, dst], wind[:, src],
        wind[:, dst],
        rest_length.T, rest_rate.T, row(segs.unit_stiffness), row(segs.unit_damping),
        row(segs.compression_frac), row(segs.compression_damping_frac), row(segs.diameter),
        row(env.cd_tether * segs.has_drag))


def point_drags(points, apparent_wind, rho):
    """Drag [N] of every point."""
    drag = compile_component("point_drag", phys.point_drag, 3, 1, 1, 1)
    return mapped(drag, len(points), apparent_wind, rho, row(points.drag_coeff),
                  row(points.area))


def pulley_accelerations(system, tension, pulley_vel):
    """Rope acceleration [m/s^2] through every pulley."""
    pulleys, segs = system.pulleys, system.segments
    if not len(pulleys):
        return ca.SX(0, 1)
    first, second = pulleys.segments[:, 0], pulleys.segments[:, 1]
    rope = segs.rest_length[first] + segs.rest_length[second]
    rope_mass = rope * segs.density[first] * np.pi * (segs.diameter[first] / 2) ** 2
    pulley = compile_component("pulley", phys.pulley_acceleration, *([1] * 7))
    return pulley.map(len(pulleys))(
        tension[first].T, tension[second].T, pulley_vel.T, row(rope_mass),
        row(pulleys.efficiency), row(pulleys.damping), row(pulleys.friction_epsilon)).T


def winch_accelerations(system, spring, winch_vel, torque):
    """Reel-out acceleration [m/s^2] of every winch, zero when braked."""
    winches, segs = system.winches, system.segments
    acc = ca.SX.zeros(len(winches))
    for k in np.flatnonzero(~winches.brake):
        members = np.asarray(system.tethers.segments[winches.tether[k]])
        point = winches.point[k]
        pull = (segs.src[members] == point).astype(float) - (segs.dst[members] == point)
        acc[k] = phys.winch_acceleration(
            phys.smooth_norm(ca.mtimes(spring[:, members], pull)), winch_vel[k], torque[k],
            winches.drum_radius[k], winches.gear_ratio[k], winches.inertia[k],
            winches.coulomb_friction[k], winches.viscous_friction[k],
            winches.friction_epsilon[k])
    return acc


def wing_frame(wing, pos, vel, pos_free, vel_free):
    """Body axes, their angular velocity, and the origin and base of the wing's frame."""
    at = lambda weights, vectors=pos: ca.mtimes(vectors, ca.DM(weights))
    axes = phys.wing_axes(at(wing.z_from), at(wing.z_to), at(wing.y_from), at(wing.y_to))
    axes_rate = ca.reshape(ca.jtimes(ca.vec(axes), pos_free, vel_free), 3, 3)
    return dict(axes=axes, omega_b=phys.body_rate(axes, axes_rate), pos=at(wing.origin),
                vel=at(wing.origin, vel), base=pos[:, wing.base_point])


def frame_dampings(points, frame, pos, vel):
    """Damping deceleration [m/s^2] of every point against the frame following the wing."""
    def equations(point_pos, point_vel, damping_b, wing_pos, wing_vel, base, axes, omega_b):
        frame_vel = phys.tether_frame_velocity(point_pos, wing_pos, wing_vel, base, axes,
                                               omega_b)
        return phys.frame_damping(point_vel, frame_vel, axes, damping_b)

    damping = compile_component("frame_damping", equations, 3, 3, 3, 3, 3, 3, (3, 3), 3)
    return damping.map(len(points))(pos, vel, points.damping_b.T, frame["pos"], frame["vel"],
                                    frame["base"], frame["axes"], frame["omega_b"])


def polar_lookup(table, alpha_grid, alpha):
    """Each panel's coefficient at its angle of attack `alpha` [rad] (1, n_panels), linear in
    its row of `table` (n_panels, len(alpha_grid))."""
    n_panels = table.shape[0]
    polar = ca.interpolant("polar", "linear", [np.arange(n_panels), alpha_grid],
                           np.ravel(table, order="F"))
    return polar.map(n_panels)(ca.vertcat(ca.DM(np.arange(n_panels)).T, alpha))


def aero_forces(wing, frame, pos, vel, wind, rho, polars, induced_vel, chord_weight):
    """Aerodynamic force [N] on every point from the wing's panels, world frame, and the
    sections' edges `le_b`, `te_b` and the panels' inflow `inflow_b`, body frame."""
    mesh, axes = wing.mesh, frame["axes"]
    n_points, n_struts, n_sections = pos.shape[1], len(mesh.strut_le), len(mesh.strut_left)
    sections = np.arange(n_sections)
    blend = sp.coo_matrix(
        (np.r_[mesh.strut_weight, 1 - mesh.strut_weight],
         (np.r_[mesh.strut_left, mesh.strut_left + 1], np.r_[sections, sections])),
        shape=(n_struts, n_sections))
    to_sections = sparse_dm(blend)
    origin = ca.repmat(frame["pos"], 1, n_struts)
    le = ca.mtimes(ca.mtimes(axes.T, pos[:, mesh.strut_le] - origin), to_sections) \
        + mesh.le_offset_b.T
    te = ca.mtimes(ca.mtimes(axes.T, pos[:, mesh.strut_te] - origin), to_sections) \
        + mesh.te_offset_b.T
    strut_mix = lambda values: (mesh.inflow_le_frac * values[:, mesh.strut_le]
                                + (1 - mesh.inflow_le_frac) * values[:, mesh.strut_te])
    inflow = ca.mtimes(strut_mix(ca.mtimes(axes.T, wind - vel)), to_sections)
    section_rho = ca.mtimes(strut_mix(rho), to_sections)

    n_panels = n_sections - 1
    left, right = np.arange(n_panels), np.arange(1, n_sections)
    geometry = (le[:, left], te[:, left], le[:, right], te[:, right], inflow[:, left],
                inflow[:, right])
    alpha = compile_component("panel_alpha", phys.panel_angle_of_attack, *([3] * 7), 1) \
        .map(n_panels)(*geometry, induced_vel, chord_weight)
    panel = compile_component("panel_forces", phys.panel_forces, *([3] * 6), 1, 1, 3,
                              *([1] * 5), 3, 1)
    force_le, force_te = panel.map(n_panels)(
        *geometry, section_rho[left], section_rho[right], induced_vel, chord_weight, alpha,
        *polars(alpha),
        ca.DM(mesh.spanwise_b), mesh.force_scale)

    halves = sparse_dm(sp.coo_matrix((np.full(2 * n_panels, 0.5),
                                      (np.r_[left, left], np.r_[left, right])),
                                     shape=(n_panels, n_sections)))
    to_struts = sparse_dm(blend.T)
    on_points = lambda forces, idx: ca.mtimes(ca.mtimes(ca.mtimes(forces, halves), to_struts),
                                              sparse_dm(selector(idx, n_points)))
    panel_inflow = 0.5 * (inflow[:, left] + inflow[:, right])
    return (ca.mtimes(axes, on_points(force_le, mesh.strut_le)
                      + on_points(force_te, mesh.strut_te)),
            dict(le_b=le, te_b=te, inflow_b=panel_inflow))


def state_of(model, pos, vel, pulley_len, pulley_vel, tether_len, winch_vel):
    """The state vector of `model` from its quantities; `pos`, `vel` are (n_points, 3)."""
    sl, free = model.layout.x_slices(), model.layout.free
    x = np.zeros(model.x.numel())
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
    p = np.zeros(model.p.numel())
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


def blocks(indices, size=3):
    """Columns of the `size`-wide blocks `indices` of a horizontally stacked matrix."""
    return (size * np.asarray(indices)[:, None] + np.arange(size)).ravel()


def body_motion(bodies, layout, x):
    """Position, velocity, rotation and spin of every body from the state."""
    xs, n = layout.x_slices(), len(bodies)
    motion = dict(pos=ca.reshape(x[xs["body_pos"]], 3, n), vel=ca.reshape(x[xs["body_vel"]], 3, n),
                  quat=ca.reshape(x[xs["body_quat"]], 4, n),
                  omega_b=ca.reshape(x[xs["body_omega"]], 3, n))
    if not n:
        return motion
    motion["rotation"] = compile_component("rotation", phys.quat_rotation, 4).map(n)(
        motion["quat"])
    spin = compile_component("spin", lambda rot, w: ca.mtimes(rot, w), (3, 3), 3)
    motion["omega"] = spin.map(n)(motion["rotation"], motion["omega_b"])
    return motion


def tube_rest(system):
    """Rest length [m] of every tube and the rotation of each end body relative to its
    element at rest, from the bodies' initial pose."""
    bodies, tubes = system.bodies, system.tubes
    rotation = compile_component("rotation", phys.quat_rotation, 4)
    frame = compile_component("element_frame", phys.element_frame, 3, 3, 3)
    rest_length, rest_a, rest_b = np.zeros(len(tubes)), [], []
    for k, (a, b) in enumerate(zip(tubes.body_a, tubes.body_b)):
        rot_a, rot_b = (rotation(bodies.quat[i]).full() for i in (a, b))
        axes, length = (v.full() for v in frame(bodies.pos[a], bodies.pos[b], rot_a[:, 1]))
        rest_length[k] = length.item()
        rest_a.append(axes.T @ rot_a)
        rest_b.append(axes.T @ rot_b)
    stack = lambda rotations: np.hstack(rotations or [np.zeros((3, 0))])
    return rest_length, stack(rest_a), stack(rest_b)


def tube_deformations(system, bodies):
    """Element axes, length and end rotations of every tube."""
    tubes = system.tubes
    if not len(tubes):
        return {}
    rest_length, rest_a, rest_b = tube_rest(system)
    a, b = tubes.body_a, tubes.body_b
    deform = compile_component("tube_deformation", phys.tube_deformation, 3, 3, (3, 3), (3, 3),
                               (3, 3), (3, 3))
    rot = bodies["rotation"]
    axes, length, theta_a, theta_b = deform.map(len(tubes))(
        bodies["pos"][:, a], bodies["pos"][:, b], rot[:, blocks(a)], rot[:, blocks(b)],
        ca.DM(rest_a), ca.DM(rest_b))
    return dict(axes=axes, length=length, theta_a=theta_a, theta_b=theta_b,
                rest_length=rest_length)


def ride_constants(system):
    """Where each riding point sits: on its body, in the body frame; on its tube, the chord
    fraction and the offset in the tube's frame, from the initial pose."""
    points, bodies, tubes = system.points, system.bodies, system.tubes
    rotation = compile_component("rotation", phys.quat_rotation, 4)
    frame = compile_component("element_frame", phys.element_frame, 3, 3, 3)
    on_body = np.flatnonzero((points.body >= 0) & (points.tube < 0))
    anchor = np.array([rotation(bodies.quat[points.body[k]]).full().T
                       @ (points.pos[k] - bodies.pos[points.body[k]]) for k in on_body])
    on_tube = np.flatnonzero(points.tube >= 0)
    frac, offset = np.zeros(len(on_tube)), np.zeros((len(on_tube), 3))
    for j, k in enumerate(on_tube):
        a, b = tubes.body_a[points.tube[k]], tubes.body_b[points.tube[k]]
        axes, length = (v.full() for v in frame(bodies.pos[a], bodies.pos[b],
                                                rotation(bodies.quat[a]).full()[:, 1]))
        rel = points.pos[k] - bodies.pos[a]
        frac[j] = np.clip(rel @ axes[:, 0] / length.item(), 0, 1)
        offset[j] = axes.T @ (rel - frac[j] * length.item() * axes[:, 0])
    return on_body, anchor.reshape(-1, 3), on_tube, frac, offset


def riding_point_motion(system, bodies, tubes):
    """Position and velocity of every point riding a body or a tube, zero elsewhere."""
    n_points = len(system.points)
    on_body, anchor, on_tube, frac, offset = ride_constants(system)
    pos, vel = ca.SX.zeros(3, n_points), ca.SX.zeros(3, n_points)
    if len(on_body):
        body = system.points.body[on_body]

        def on_body_motion(body_pos, body_vel, rot, omega, anchor_b):
            arm = ca.mtimes(rot, anchor_b)
            return body_pos + arm, body_vel + ca.cross(omega, arm)

        motion = compile_component("body_point", on_body_motion, 3, 3, (3, 3), 3, 3)
        ride_pos, ride_vel = motion.map(len(on_body))(
            bodies["pos"][:, body], bodies["vel"][:, body], bodies["rotation"][:, blocks(body)],
            bodies["omega"][:, body], anchor.T)
        place = sparse_dm(selector(on_body, n_points))
        pos, vel = pos + ca.mtimes(ride_pos, place), vel + ca.mtimes(ride_vel, place)
    if len(on_tube):
        tube = system.points.tube[on_tube]
        a, b = system.tubes.body_a[tube], system.tubes.body_b[tube]

        def on_tube_motion(pos_a, pos_b, vel_a, vel_b, omega_a, omega_b, axes, length,
                           theta_a, theta_b, frac, offset):
            point = phys.tube_point(pos_a, axes, length, theta_a, theta_b, frac, offset)
            blend = ((1 - frac) * (vel_a + ca.cross(omega_a, point - pos_a))
                     + frac * (vel_b + ca.cross(omega_b, point - pos_b)))
            return point, blend

        motion = compile_component("tube_point", on_tube_motion, *([3] * 6), (3, 3), 1, 3, 3,
                                   1, 3)
        ride_pos, ride_vel = motion.map(len(on_tube))(
            bodies["pos"][:, a], bodies["pos"][:, b], bodies["vel"][:, a], bodies["vel"][:, b],
            bodies["omega"][:, a], bodies["omega"][:, b], tubes["axes"][:, blocks(tube)],
            tubes["length"][:, tube], tubes["theta_a"][:, tube], tubes["theta_b"][:, tube],
            row(frac), offset.T)
        place = sparse_dm(selector(on_tube, n_points))
        pos, vel = pos + ca.mtimes(ride_pos, place), vel + ca.mtimes(ride_vel, place)
    return pos, vel


def tube_wrenches(tube_set, bodies, tubes, to):
    """Force and moment on every body from the tubes joining it."""
    a, b = tube_set.body_a, tube_set.body_b
    loads = compile_component("tube_loads", phys.tube_loads, *([3] * 6), (3, 3), 1, 3, 3,
                              *([1] * 7))
    force_a, moment_a, force_b, moment_b = loads.map(len(tube_set))(
        bodies["pos"][:, a], bodies["pos"][:, b], bodies["vel"][:, a], bodies["vel"][:, b],
        bodies["omega"][:, a], bodies["omega"][:, b], tubes["axes"], tubes["length"],
        tubes["theta_a"], tubes["theta_b"], row(tubes["rest_length"]),
        row(tube_set.shear_coeff), row(tube_set.axial_stiffness),
        row(tube_set.shear_stiffness), row(tube_set.torsion_stiffness),
        row(tube_set.bending_stiffness), row(tube_set.damping))
    return (ca.mtimes(force_a, to(a)) + ca.mtimes(force_b, to(b)),
            ca.mtimes(moment_a, to(a)) + ca.mtimes(moment_b, to(b)))


def body_derivative(system, bodies, tubes, pos, force, mass):
    """Rate of every body's state: the loads of its tubes and of the points riding it."""
    body_set, tube_set, env = system.bodies, system.tubes, system.environment
    n = len(body_set)
    if not n:
        return ca.SX(0, 1)
    body_force, body_moment = ca.SX.zeros(3, n), ca.SX.zeros(3, n)
    to = lambda idx, weights=None: sparse_dm(selector(idx, n, weights))
    if len(tube_set):
        body_force, body_moment = tube_wrenches(tube_set, bodies, tubes, to)

    points = system.points
    on_body = np.flatnonzero((points.body >= 0) & (points.tube < 0))
    on_tube = np.flatnonzero(points.tube >= 0)
    _, _, _, frac, _ = ride_constants(system)
    carriers = np.r_[points.body[on_body], tube_set.body_a[points.tube[on_tube]],
                     tube_set.body_b[points.tube[on_tube]]]
    riders = np.r_[on_body, on_tube, on_tube]
    share = np.r_[np.ones(len(on_body)), 1 - frac, frac]
    total_mass = row(body_set.mass)
    if len(riders):
        load = force[:, riders] * ca.repmat(row(share), 3, 1)
        arm = pos[:, riders] - bodies["pos"][:, carriers]
        torque = compile_component("torque", ca.cross, 3, 3).map(len(riders))(arm, load)
        body_force += ca.mtimes(load, to(carriers))
        body_moment += ca.mtimes(torque, to(carriers))
        total_mass += ca.mtimes(mass[:, riders] * row(share), to(carriers))
    body_force -= ca.mtimes(ca.DM([0, 0, env.g]), row(body_set.mass))
    euler = compile_component(
        "body_rates", lambda q, w, rot, moment, inertia: (
            phys.quat_rate(q, w),
            phys.body_angular_acceleration(ca.mtimes(rot.T, moment), w, inertia)),
        4, 3, (3, 3), 3, 3)
    quat_rate, omega_rate = euler.map(n)(bodies["quat"], bodies["omega_b"], bodies["rotation"],
                                         body_moment, ca.DM(body_set.inertia.T))
    moving = row(~body_set.fixed)
    held = lambda rate: ca.vec(rate * ca.repmat(moving, rate.shape[0], 1))
    return ca.vertcat(held(bodies["vel"]), held(body_force / ca.repmat(total_mass, 3, 1)),
                      held(quat_rate), held(omega_rate))
