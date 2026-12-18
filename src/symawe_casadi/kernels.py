"""The compiled pieces a model is assembled from: one small function per kind of component.

A kernel reads the quantities of one instance, its `inputs`, which may depend on the state,
and its `constants`, and returns named outputs. The equations are those of `components` and
`vortex`; a kernel only says which quantities go in and come out. None depends on the size of
a kite, so all of them compile once, with their Jacobians, for every model.
"""

from dataclasses import dataclass
from functools import cached_property

import casadi as ca

from . import components as phys
from . import vortex

LANES = 8
"instances a compiled kernel evaluates at once"
VECTOR, MATRIX = 3, 9
ATMOSPHERE = dict(wind_ground=VECTOR, h_ref=1, alpha=1, z0=1, rho_0=1, temp_ref=1,
                  height_ground=1)
TUBE = ("rest_length", "shear_coeff", "axial_stiffness", "shear_stiffness",
        "torsion_stiffness", "bending_stiffness", "damping")


@dataclass(frozen=True)
class Kernel:
    """`equations(**inputs, **constants)` of one instance, returning its named outputs;
    `inputs` and `constants` give the size of each argument."""

    name: str
    equations: object
    inputs: dict
    constants: dict

    @cached_property
    def symbols(self):
        return {name: ca.SX.sym(name, size)
                for name, size in {**self.inputs, **self.constants}.items()}

    @cached_property
    def outputs(self):
        """The outputs as expressions of `symbols`, dense columns."""
        return {name: ca.densify(ca.vec(value))
                for name, value in self.equations(**self.symbols).items()}

    @cached_property
    def function(self):
        """The CasADi function from the inputs and constants to the outputs."""
        return ca.Function(self.name, list(self.symbols.values()), list(self.outputs.values()))

    @cached_property
    def jacobian(self):
        """The sparse Jacobian of the stacked outputs to the stacked inputs."""
        inputs = [self.symbols[name] for name in self.inputs]
        return ca.jacobian(ca.vertcat(*self.outputs.values()), ca.vertcat(*inputs))


KERNELS = {}


def kernel(inputs, constants=None):
    """Register the decorated equations as the kernel of their name, which no other kernel
    has."""
    def register(equations):
        name = equations.__name__
        if name in KERNELS:
            raise ValueError(f"a kernel named {name} exists already")
        KERNELS[name] = Kernel(name, equations, inputs, constants or {})
        return KERNELS[name]
    return register


def square(values):
    """Nine values, column by column, as a 3 x 3 matrix."""
    return ca.reshape(values, 3, 3)


# ---- lines, points, winch ------------------------------------------------------------------

def atmosphere(profile_law):
    """The kernel of the wind and the air density at a point under a wind profile law."""
    def equations(pos, wind_ground, h_ref, alpha, z0, rho_0, temp_ref, height_ground):
        factor = phys.wind_factor(pos[2], profile_law, h_ref, alpha, z0)
        return dict(wind=wind_ground * factor,
                    rho=phys.air_density(pos[2], rho_0, temp_ref, height_ground))

    equations.__name__ = f"atmosphere_{profile_law}"
    return kernel(dict(pos=VECTOR), ATMOSPHERE)(equations)


ATMOSPHERES = [atmosphere(profile_law) for profile_law in range(4)]


@kernel(dict(pos_src=VECTOR, pos_dst=VECTOR, vel_src=VECTOR, vel_dst=VECTOR, wind_src=VECTOR,
             wind_dst=VECTOR, rest_length=1, rest_rate=1),
        dict(unit_stiffness=1, unit_damping=1, compression_frac=1, compression_damping_frac=1,
             diameter=1, drag_coeff=1, density=1, rho_0=1, temp_ref=1, height_ground=1))
def segment(pos_src, pos_dst, vel_src, vel_dst, wind_src, wind_dst, rest_length, rest_rate,
            unit_stiffness, unit_damping, compression_frac, compression_damping_frac, diameter,
            drag_coeff, density, rho_0, temp_ref, height_ground):
    delta = pos_dst - pos_src
    length = phys.smooth_norm(delta)
    unit = delta / length
    extension_rate = ca.dot(vel_dst - vel_src, unit) - rest_rate
    tension = phys.segment_tension(length, rest_length, extension_rate, unit_stiffness,
                                   unit_damping, compression_frac, compression_damping_frac)
    rho = phys.air_density(0.5 * (pos_src[2] + pos_dst[2]), rho_0, temp_ref, height_ground)
    apparent_wind = 0.5 * (wind_src + wind_dst) - 0.5 * (vel_src + vel_dst)
    drag = phys.segment_drag(length, unit, apparent_wind, rho, drag_coeff, diameter)
    return dict(tension=tension, spring=tension * unit, end_drag=0.5 * drag,
                end_mass=0.5 * rest_length * density * ca.pi * (diameter / 2) ** 2)


@kernel(dict(vel=VECTOR, wind=VECTOR, rho=1, mass=1), dict(drag_coeff=1, area=1, g=1))
def point_load(vel, wind, rho, mass, drag_coeff, area, g):
    weight = ca.vertcat(0, 0, mass * g)
    return dict(load=phys.point_drag(wind - vel, rho, drag_coeff, area) - weight)


@kernel(dict(force=VECTOR, mass=1, deceleration=VECTOR))
def point_acceleration(force, mass, deceleration):
    return dict(acc=force / mass - deceleration)


@kernel(dict(tension_1=1, tension_2=1, pulley_vel=1),
        dict(rope_mass=1, efficiency=1, damping=1, friction_epsilon=1))
def pulley(**quantities):
    return dict(acc=phys.pulley_acceleration(**quantities))


@kernel(dict(pull=VECTOR, reel_vel=1, torque=1),
        dict(drum_radius=1, gear_ratio=1, inertia=1, coulomb_friction=1, viscous_friction=1,
             friction_epsilon=1))
def winch(pull, **quantities):
    return dict(acc=phys.winch_acceleration(phys.smooth_norm(pull), **quantities))


# ---- the wing ------------------------------------------------------------------------------

@kernel(dict(z_from=VECTOR, z_to=VECTOR, y_from=VECTOR, y_to=VECTOR, z_from_vel=VECTOR,
             z_to_vel=VECTOR, y_from_vel=VECTOR, y_to_vel=VECTOR))
def wing_frame(z_from, z_to, y_from, y_to, z_from_vel, z_to_vel, y_from_vel, y_to_vel):
    axes = phys.wing_axes(z_from, z_to, y_from, y_to)
    axes_rate = ca.jtimes(ca.vec(axes), ca.vertcat(z_from, z_to, y_from, y_to),
                          ca.vertcat(z_from_vel, z_to_vel, y_from_vel, y_to_vel))
    return dict(axes=axes, omega_b=phys.body_rate(axes, square(axes_rate)))


@kernel(dict(pos=VECTOR, vel=VECTOR, wing_pos=VECTOR, wing_vel=VECTOR, base=VECTOR,
             axes=MATRIX, omega_b=VECTOR), dict(damping_b=VECTOR))
def frame_damping(pos, vel, wing_pos, wing_vel, base, axes, omega_b, damping_b):
    axes = square(axes)
    frame_vel = phys.tether_frame_velocity(pos, wing_pos, wing_vel, base, axes, omega_b)
    return dict(deceleration=phys.frame_damping(vel, frame_vel, axes, damping_b))


@kernel(dict(pos_le=VECTOR, pos_te=VECTOR, vel_le=VECTOR, vel_te=VECTOR, wind_le=VECTOR,
             wind_te=VECTOR, rho_le=1, rho_te=1, axes=MATRIX, origin=VECTOR),
        dict(inflow_le_frac=1))
def strut(pos_le, pos_te, vel_le, vel_te, wind_le, wind_te, rho_le, rho_te, axes, origin,
          inflow_le_frac):
    to_body = square(axes).T
    mix = lambda le, te: inflow_le_frac * le + (1 - inflow_le_frac) * te
    return dict(le=ca.mtimes(to_body, pos_le - origin), te=ca.mtimes(to_body, pos_te - origin),
                inflow=ca.mtimes(to_body, mix(wind_le - vel_le, wind_te - vel_te)),
                rho=mix(rho_le, rho_te))


SECTIONS = dict(le_1=VECTOR, te_1=VECTOR, le_2=VECTOR, te_2=VECTOR)
PANEL_FLOW = dict(SECTIONS, inflow=VECTOR, induced_vel=VECTOR, chord_weight=1)


@kernel(PANEL_FLOW)
def panel_alpha(**flow):
    return dict(alpha=phys.panel_angle_of_attack(**flow))


@kernel(dict(PANEL_FLOW, rho=1, polar_lines=6), dict(spanwise=VECTOR, force_scale=1))
def panel_load(rho, polar_lines, spanwise, force_scale, **flow):
    alpha = phys.panel_angle_of_attack(**flow)
    cl, cd, cm = (polar_lines[2 * k] + polar_lines[2 * k + 1] * alpha for k in range(3))
    force_le, force_te = phys.panel_forces(rho=rho, alpha=alpha, cl=cl, cd=cd, cm=cm,
                                           spanwise=spanwise, force_scale=force_scale, **flow)
    return dict(force_le=force_le, force_te=force_te)


@kernel(dict(axes=MATRIX, force_b=VECTOR))
def to_world(axes, force_b):
    return dict(force=ca.mtimes(square(axes), force_b))


# ---- rigid bodies and inflated tubes -------------------------------------------------------

def tube_ends(inputs):
    """The poses and motions a tube's two bodies share between `tube` and `tube_point`."""
    end = dict(pos=VECTOR, vel=VECTOR, quat=4, omega_b=VECTOR)
    return {**{f"{name}_{side}": size for side in "ab" for name, size in end.items()}, **inputs}


def deformed(pos_a, pos_b, quat_a, quat_b, rest_rot_a, rest_rot_b):
    """The rotations of a tube's two bodies, and its element axes, length and end rotations."""
    rot_a, rot_b = phys.quat_rotation(quat_a), phys.quat_rotation(quat_b)
    return (rot_a, rot_b) + phys.tube_deformation(pos_a, pos_b, rot_a, rot_b,
                                                  square(rest_rot_a), square(rest_rot_b))


@kernel(tube_ends({}), dict(rest_rot_a=MATRIX, rest_rot_b=MATRIX, **dict.fromkeys(TUBE, 1)))
def tube(pos_a, vel_a, quat_a, omega_b_a, pos_b, vel_b, quat_b, omega_b_b, rest_rot_a,
         rest_rot_b, **rigidities):
    rot_a, rot_b, *deformation = deformed(pos_a, pos_b, quat_a, quat_b, rest_rot_a, rest_rot_b)
    loads = phys.tube_loads(pos_a, pos_b, vel_a, vel_b, ca.mtimes(rot_a, omega_b_a),
                            ca.mtimes(rot_b, omega_b_b), *deformation, **rigidities)
    return dict(zip(("force_a", "moment_a", "force_b", "moment_b"), loads))


@kernel(tube_ends({}), dict(rest_rot_a=MATRIX, rest_rot_b=MATRIX, frac=1, offset=VECTOR))
def tube_point(pos_a, vel_a, quat_a, omega_b_a, pos_b, vel_b, quat_b, omega_b_b, rest_rot_a,
               rest_rot_b, frac, offset):
    rot_a, rot_b, axes, length, theta_a, theta_b = deformed(pos_a, pos_b, quat_a, quat_b,
                                                            rest_rot_a, rest_rot_b)
    point = phys.tube_point(pos_a, axes, length, theta_a, theta_b, frac, offset)
    vel = ((1 - frac) * phys.rigid_velocity(point - pos_a, vel_a, rot_a, omega_b_a)
           + frac * phys.rigid_velocity(point - pos_b, vel_b, rot_b, omega_b_b))
    return dict(pos=point, vel=vel)


@kernel(dict(body_pos=VECTOR, body_vel=VECTOR, quat=4, omega_b=VECTOR), dict(anchor=VECTOR))
def body_point(body_pos, body_vel, quat, omega_b, anchor):
    rotation = phys.quat_rotation(quat)
    arm = ca.mtimes(rotation, anchor)
    return dict(pos=body_pos + arm, vel=phys.rigid_velocity(arm, body_vel, rotation, omega_b))


@kernel(dict(pos=VECTOR, body_pos=VECTOR, force=VECTOR, mass=1), dict(share=1))
def rider_load(pos, body_pos, force, mass, share):
    return dict(force=share * force, moment=ca.cross(pos - body_pos, share * force),
                mass=share * mass)


@kernel(dict(vel=VECTOR, quat=4, omega_b=VECTOR, force=VECTOR, moment=VECTOR, carried_mass=1),
        dict(mass=1, inertia=VECTOR, g=1, moving=1))
def body_rates(vel, quat, omega_b, force, moment, carried_mass, mass, inertia, g, moving):
    moment_b = ca.mtimes(phys.quat_rotation(quat).T, moment)
    net_force = force - ca.vertcat(0, 0, mass * g)
    return dict(vel=moving * vel, acc=moving * net_force / (mass + carried_mass),
                quat_rate=moving * phys.quat_rate(quat, omega_b),
                omega_rate=moving * phys.body_angular_acceleration(moment_b, omega_b, inertia))


# ---- the Vortex-Step-Method ----------------------------------------------------------------

@kernel(dict(SECTIONS, chord_weight=1))
def vortex_panel(**quantities):
    names = ("x", "y", "z", "width", "chord", "aero_centre", "control_point", "bound_1",
             "bound_2")
    return dict(zip(names, vortex.panel_geometry(**quantities)))


@kernel(dict(point=VECTOR, bound_1=VECTOR, bound_2=VECTOR, te_1=VECTOR, te_2=VECTOR,
             wake_dir=VECTOR, speed=1, core_fraction=1, with_bound=1))
def horseshoe(**quantities):
    return dict(velocity=vortex.horseshoe(**quantities))


@kernel(dict(point=VECTOR, bound_1=VECTOR, bound_2=VECTOR))
def section_self_induction(**quantities):
    return dict(velocity=vortex.section_self_induction(**quantities))


@kernel(dict(chordwise=1, normal=1))
def section_flow(chordwise, normal):
    alpha, speed = vortex.section_flow(chordwise, normal)
    return dict(alpha=alpha, speed=speed)


@kernel(dict(circulation=1, speed=1, chord=1, cl=1, relaxation=1))
def circulation_update(**quantities):
    return dict(circulation=vortex.circulation_update(**quantities))


@kernel(dict(width_before=1, width=1, width_after=1, is_first=1, is_last=1))
def chord_weight(**quantities):
    return dict(chord_weight=vortex.chord_weight(**quantities))
