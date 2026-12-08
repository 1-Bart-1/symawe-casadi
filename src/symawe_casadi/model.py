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

    def x_slices(self):
        n_free = len(self.free)
        return slices(dict(pos=3 * n_free, vel=3 * n_free, pulley_len=self.n_pulleys,
                           pulley_vel=self.n_pulleys, tether_len=self.n_tethers,
                           winch_vel=self.n_winches))

    def p_slices(self):
        return slices(dict(rest_length=self.n_segments, torque=self.n_winches,
                           induced_vel=3 * self.n_panels))


class Model:
    """The equations of motion of a kite system as sparse CasADi functions.

    `rhs(x, p)` gives the state derivative, `jacobian(x, p)` its sparse derivative with
    respect to `x`, and `outputs(x, p)` named quantities such as point positions and
    segment tensions.
    """

    def __init__(self, system):
        self.system = system
        mesh = system.wing.mesh if system.wing else None
        self.layout = Layout(free=np.flatnonzero(~system.points.fixed),
                             n_points=len(system.points), n_segments=len(system.segments),
                             n_pulleys=len(system.pulleys), n_tethers=len(system.tethers),
                             n_winches=len(system.winches),
                             n_panels=0 if mesh is None else len(mesh.chord_weight))
        self.x = ca.SX.sym("x", self.layout.x_slices()["winch_vel"].stop)
        self.p = ca.SX.sym("p", self.layout.p_slices()["induced_vel"].stop)
        derivative, outputs = assemble(system, self.layout, self.x, self.p)
        self.xdot = derivative
        self.rhs = ca.Function("rhs", [self.x, self.p], [derivative], ["x", "p"], ["xdot"])
        self.outputs = ca.Function("outputs", [self.x, self.p], list(outputs.values()),
                                   ["x", "p"], list(outputs.keys()))
        self.jacobian = ca.Function("jacobian", [self.x, self.p],
                                    [ca.jacobian(derivative, self.x)])

    def initial_state(self):
        """State vector of the system as given: its positions, at rest."""
        system, sl = self.system, self.layout.x_slices()
        x = np.zeros(self.x.numel())
        x[sl["pos"]] = system.points.pos[self.layout.free].ravel()
        x[sl["pulley_len"]] = system.segments.rest_length[system.pulleys.segments[:, 0]]
        x[sl["tether_len"]] = system.tethers.length
        return x

    def initial_parameters(self):
        """Parameter vector: the segments' rest lengths, zero torque and induced velocity."""
        p = np.zeros(self.p.numel())
        p[self.layout.p_slices()["rest_length"]] = self.system.segments.rest_length
        return p


def assemble(system, layout, x, p):
    """State derivative and named outputs of `system` as expressions of `x` and `p`."""
    env, points, segs = system.environment, system.points, system.segments
    xs, ps = layout.x_slices(), layout.p_slices()
    n_points, n_free = layout.n_points, len(layout.free)

    place = sparse_dm(selector(layout.free, n_points))
    pos = ca.mtimes(ca.reshape(x[xs["pos"]], 3, n_free), place) + points.pos.T * points.fixed
    vel = ca.mtimes(ca.reshape(x[xs["vel"]], 3, n_free), place)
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
        aero = aero_forces(system.wing, frame, pos, vel, wind, rho,
                           ca.reshape(p[ps["induced_vel"]], 3, layout.n_panels))
        force += aero
        damping = frame_dampings(points, frame, pos, vel)
        outputs.update(axes=frame["axes"], omega_b=frame["omega_b"], aero_force=aero)
    else:
        damping = ca.SX.zeros(3, n_points)
    acc = force / ca.repmat(mass, 3, 1) - damping

    derivative = ca.vertcat(
        x[xs["vel"]], ca.vec(acc[:, layout.free]), x[xs["pulley_vel"]],
        pulley_accelerations(system, tension, x[xs["pulley_vel"]]), tether_vel,
        winch_accelerations(system, spring, x[xs["winch_vel"]], p[ps["torque"]]))
    outputs.update(pos=pos, vel=vel, tension=tension, rest_length=rest_length, mass=mass,
                   force=force)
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
    return segment.map(len(segs))(
        pos[:, src], pos[:, dst], vel[:, src], vel[:, dst], wind[:, src], wind[:, dst],
        rest_length.T, rest_rate.T, row(segs.unit_stiffness), row(segs.unit_damping),
        row(segs.compression_frac), row(segs.compression_damping_frac), row(segs.diameter),
        row(env.cd_tether * segs.has_drag))


def point_drags(points, apparent_wind, rho):
    """Drag [N] of every point."""
    drag = compile_component("point_drag", phys.point_drag, 3, 1, 1, 1)
    return drag.map(len(points))(apparent_wind, rho, row(points.drag_coeff), row(points.area))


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


def aero_forces(wing, frame, pos, vel, wind, rho, induced_vel):
    """Aerodynamic force [N] on every point from the wing's panels, world frame."""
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
    chord_weight = row(mesh.chord_weight)
    alpha = compile_component("panel_alpha", phys.panel_angle_of_attack, *([3] * 7), 1) \
        .map(n_panels)(*geometry, induced_vel, chord_weight)
    lookup = ca.interpolant("polar", "linear", [mesh.alpha_grid], 1).map(n_panels)
    panel = compile_component("panel_forces", phys.panel_forces, *([3] * 6), 1, 1, 3,
                              *([1] * 5), 3, 1)
    force_le, force_te = panel.map(n_panels)(
        *geometry, section_rho[left], section_rho[right], induced_vel, chord_weight, alpha,
        lookup(alpha, mesh.cl.T), lookup(alpha, mesh.cd.T), lookup(alpha, mesh.cm.T),
        ca.DM(mesh.spanwise_b), mesh.force_scale)

    halves = sparse_dm(sp.coo_matrix((np.full(2 * n_panels, 0.5),
                                      (np.r_[left, left], np.r_[left, right])),
                                     shape=(n_panels, n_sections)))
    to_struts = sparse_dm(blend.T)
    on_points = lambda forces, idx: ca.mtimes(ca.mtimes(ca.mtimes(forces, halves), to_struts),
                                              sparse_dm(selector(idx, n_points)))
    return ca.mtimes(axes, on_points(force_le, mesh.strut_le)
                     + on_points(force_te, mesh.strut_te))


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


def parameters_of(model, rest_length, torque=None, induced_vel=None):
    """The parameter vector of `model`; torque and induced velocity default to zero."""
    sl = model.layout.p_slices()
    p = np.zeros(model.p.numel())
    p[sl["rest_length"]] = rest_length
    if torque is not None:
        p[sl["torque"]] = torque
    if induced_vel is not None:
        p[sl["induced_vel"]] = np.asarray(induced_vel).T.ravel()
    return p
