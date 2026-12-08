"""Reading a kite system from an awesIO structure document and a KiteUtils settings file.

The structure document is the one KiteGeometry.jl writes and SymbolicAWEModels.jl reads,
SymbolicAWEModels' own columns included; values it leaves unset take the same defaults as
there, from the settings file.
"""

import hashlib
import json
from dataclasses import replace

import numpy as np
import yaml

from .system import (AeroMesh, Environment, Points, Pulleys, Segments, Tethers, Winches, Wing,
                     KiteSystem)

PULLEY_EFFICIENCY = 0.95
PULLEY_FRICTION_EPSILON = 0.1
WINCH_FRICTION_EPSILON = 6.0
COMPRESSION_FRAC = 0.1
COMPRESSION_DAMPING_FRAC = 1.0


def read_settings(path):
    """The sections of a KiteUtils settings file a model needs, as nested dicts."""
    with open(path) as file:
        return yaml.safe_load(file)


def environment(settings):
    """Gravity, atmosphere and wind of a KiteUtils settings file."""
    env, tether = settings["environment"], settings["tether"]
    return Environment(g=settings["system"]["g_earth"],
                       wind_ground=np.asarray(env["wind_vec"], float),
                       profile_law=env["profile_law"], h_ref=env["h_ref"], alpha=env["alpha"],
                       z0=env["z0"], rho_0=env["rho_0"], temp_ref=env["temp_ref"],
                       height_ground=env["height_gnd"], cd_tether=tether["cd_tether"])


class Table:
    """One block of a structure document, its columns by header."""

    def __init__(self, document, block):
        table = document.get(block) or {"headers": [], "data": []}
        self.headers = table["headers"]
        self.rows = table["data"]

    def __len__(self):
        return len(self.rows)

    def column(self, name, default=None):
        if name not in self.headers:
            return [default] * len(self.rows)
        k = self.headers.index(name)
        return [default if row[k] is None else row[k] for row in self.rows]

    def floats(self, name, default=np.nan):
        return np.array(self.column(name, default), float)


def read_structure(path, settings):
    """The kite system of a structure document, with defaults from `settings`."""
    with open(path) as file:
        document = yaml.safe_load(file)
    points_table = Table(document, "points")
    point_index = {name: k for k, name in enumerate(points_table.column("name"))}
    segments_table = Table(document, "segments")
    segment_index = {name: k for k, name in enumerate(segments_table.column("name"))}
    tethers = read_tethers(Table(document, "tethers"), segment_index)
    segments = read_segments(document, segments_table, point_index, tethers, settings)
    stations = Table(document, "spanwise_stations")
    wing_points = [point_index[name] for pts in stations.column("points") for name in pts]
    points = read_points(points_table, document, tethers, segments, wing_points, settings)
    segments.has_drag = ~(np.isin(segments.src, wing_points) & np.isin(segments.dst, wing_points))
    winches = read_winches(Table(document, "winches"), point_index, settings)
    wings = Table(document, "wings")
    wing = (read_wing(wings, stations, point_index, winches) if len(wings) else None)
    return KiteSystem(points=points, segments=segments,
                      pulleys=read_pulleys(Table(document, "pulleys"), segment_index),
                      tethers=tethers, winches=winches, wing=wing,
                      environment=environment(settings))


def read_tethers(table, segment_index):
    """Tethers by their segments; their rest length is filled in with the segments'."""
    members = [[segment_index[name] for name in names] for names in table.column("segments")]
    return Tethers(segments=members, length=np.zeros(len(members)))


def read_segments(document, table, point_index, tethers, settings):
    """Segments, with stiffness from their material and damping as SymbolicAWEModels sets it."""
    materials = {name: params for name, _, params in Table(document, "materials").rows}
    ends = table.column("points")
    diameter = table.floats("diameter")
    material = [materials[name] for name in table.column("material")]
    density = np.array([m["density"] for m in material])
    stiffness = np.array([m["youngs_modulus"] for m in material]) * np.pi * (diameter / 2) ** 2
    damping = table.floats("unit_damping")
    per_stiffness = table.floats("damping_per_stiffness")
    damping = np.where(np.isnan(damping),
                       np.where(np.isnan(per_stiffness), settings["tether"].get("rel_damping", 0),
                                per_stiffness) * stiffness,
                       damping)
    rest_length = table.floats("rest_length")
    for k, members in enumerate(tethers.segments):
        tethers.length[k] = rest_length[members].sum()
    return Segments(
        names=table.column("name"),
        src=np.array([point_index[a] for a, _ in ends]),
        dst=np.array([point_index[b] for _, b in ends]),
        rest_length=rest_length, diameter=diameter, density=density,
        unit_stiffness=stiffness, unit_damping=damping,
        compression_frac=table.floats("compression_frac", COMPRESSION_FRAC),
        compression_damping_frac=table.floats("compression_damping_frac",
                                              COMPRESSION_DAMPING_FRAC),
        has_drag=np.ones(len(table), bool))


def per_axis(values):
    """A damping given as one value or one per axis, as three values."""
    return np.array([np.broadcast_to(np.asarray(v, float), 3) for v in values])


def read_points(table, document, tethers, segments, wing_points, settings):
    """Points; a wing without mass of its own spreads the kite mass over its station points."""
    extra_mass = table.floats("extra_mass", 0.0)
    if wing_points and not extra_mass[wing_points].any():
        extra_mass[wing_points] += settings["kite"]["mass"] / len(wing_points)
    damping = per_axis(table.column("body_frame_damping", 0.0))
    tether_damping = Table(document, "tethers").column("body_frame_damping")
    for members, inner_damping in zip(tethers.segments, tether_damping):
        inner = np.intersect1d(segments.src[members], segments.dst[members])
        unset = inner[~damping[inner].any(axis=1)]
        damping[unset] = per_axis([inner_damping or 0.0])[0]
    return Points(names=table.column("name"), pos=np.array(table.column("pos_ENU"), float),
                  fixed=np.array(table.column("fixed", False), bool), extra_mass=extra_mass,
                  area=table.floats("area", 0.0), drag_coeff=table.floats("drag_coeff", 0.0),
                  damping_b=damping)


def read_pulleys(table, segment_index):
    """Pulleys by their two segments."""
    pairs = np.array([[segment_index[a], segment_index[b]] for a, b in table.column("segments")],
                     int).reshape(-1, 2)
    return Pulleys(segments=pairs,
                   efficiency=table.floats("efficiency", PULLEY_EFFICIENCY),
                   damping=table.floats("damping", 0.0),
                   friction_epsilon=table.floats("friction_epsilon", PULLEY_FRICTION_EPSILON))


def read_winches(table, point_index, settings):
    """Winches, each reeling its first tether, with the settings' drum and drive."""
    winch = settings["winch"]
    n = len(table)
    setting = lambda name, key: np.where(np.isnan(table.floats(name)), winch[key],
                                         table.floats(name))
    return Winches(tether=np.array([int(names[0]) - 1 if str(names[0]).isdigit() else 0
                                    for names in table.column("tethers")], int),
                   point=np.array([point_index[p] for p in table.column("winch_point")], int),
                   drum_radius=setting("drum_radius", "drum_radius"),
                   gear_ratio=setting("gear_ratio", "gear_ratio"),
                   inertia=setting("inertia_total", "inertia_total"),
                   coulomb_friction=setting("coulomb_friction", "f_coulomb"),
                   viscous_friction=setting("viscous_coefficient", "c_vf"),
                   friction_epsilon=table.floats("friction_epsilon", WINCH_FRICTION_EPSILON),
                   brake=np.array(table.column("brake", 0.0), float).reshape(n) > 0.5)


def point_weights(spec, point_index):
    """Weights over all points of a reference: a point, a list of them, or [point, weight] pairs."""
    weights = np.zeros(len(point_index))
    entries = spec if isinstance(spec, list) else [spec]
    pairs = [entry if isinstance(entry, list) else [entry, 1.0] for entry in entries]
    total = sum(weight for _, weight in pairs)
    for ref, weight in pairs:
        weights[point_index[str(ref)]] += weight / total
    return weights


def read_wing(wings, stations, point_index, winches):
    """The first wing: its frame's reference points and the struts its stations span."""
    origin = point_weights(wings.column("origin_idx")[0], point_index)
    z_from, z_to = (point_weights(ref, point_index) for ref in wings.column("z_ref_points")[0])
    y_from, y_to = (point_weights(ref, point_index) for ref in wings.column("y_ref_points")[0])
    return Wing(origin=origin, z_from=z_from, z_to=z_to, y_from=y_from, y_to=y_to,
                base_point=int(winches.point[0]), mesh=None)


def write_structure(system, path, name):
    """Write a kite system without a wing as an awesIO structure document."""
    points, segs = system.points, system.segments
    area = np.pi * (segs.diameter / 2) ** 2
    laws = sorted({(d, e) for d, e in zip(segs.density, segs.unit_stiffness / area)})
    material = {law: f"line_{k + 1}" for k, law in enumerate(laws)}
    table = lambda headers, units, rows: {"headers": headers, "units": units, "data": rows}
    point_name = lambda k: points.names[k]
    segment_name = lambda k: segs.names[k]
    document = {
        "metadata": {"name": name, "description": "", "note": "", "awesIO_version": "0.1.0",
                     "schema": "structure_schema.yml", "n_points": len(points),
                     "connectivity_sha": connectivity_sha(
                         len(points), np.c_[segs.src, segs.dst] + 1)},
        "materials": table(["name", "law", "parameters"], ["-", "-", "-"],
                           [[material[law], "linear",
                             {"density": float(law[0]), "youngs_modulus": float(law[1])}]
                            for law in laws]),
        "points": table(
            ["name", "fixed", "body", "pos_ENU", "extra_mass", "area", "drag_coeff"],
            ["-", "-", "-", "m", "kg", "m^2", "-"],
            [[point_name(k), bool(points.fixed[k]), None, points.pos[k].tolist(),
              float(points.extra_mass[k]), float(points.area[k]), float(points.drag_coeff[k])]
             for k in range(len(points))]),
        "segments": table(
            ["name", "points", "rest_length", "diameter", "material", "unit_damping",
             "compression_frac", "compression_damping_frac"],
            ["-", "-", "m", "m", "-", "N*s", "-", "-"],
            [[segment_name(k), [point_name(segs.src[k]), point_name(segs.dst[k])],
              float(segs.rest_length[k]), float(segs.diameter[k]),
              material[(segs.density[k], segs.unit_stiffness[k] / area[k])],
              float(segs.unit_damping[k]), float(segs.compression_frac[k]),
              float(segs.compression_damping_frac[k])] for k in range(len(segs))]),
        "pulleys": table(
            ["name", "segments", "efficiency", "damping", "friction_epsilon"],
            ["-", "-", "-", "N*s/m", "m/s"],
            [[f"pulley_{k + 1}", [segment_name(a), segment_name(b)],
              float(system.pulleys.efficiency[k]), float(system.pulleys.damping[k]),
              float(system.pulleys.friction_epsilon[k])]
             for k, (a, b) in enumerate(system.pulleys.segments)]),
        "tethers": table(
            ["name", "start_point", "end_point", "segments"], ["-", "-", "-", "-"],
            [[f"tether_{k + 1}", point_name(tether_end(segs, members, first=True)),
              point_name(tether_end(segs, members, first=False)),
              [segment_name(s) for s in members]]
             for k, members in enumerate(system.tethers.segments)]),
    }
    with open(path, "w") as file:
        yaml.safe_dump(document, file, sort_keys=False)


def connectivity_sha(n_points, segment_points):
    """KiteGeometry's hash of which points each segment joins, one-based, for a document
    without bodies, tubes or canopy faces."""
    elements = "".join(",".join(map(str, pair)) + ";" for pair in segment_points)
    return hashlib.sha256(f"{n_points};{elements}0;0;".encode()).hexdigest()


def tether_end(segs, members, first):
    """The point at the start or end of a chain of segments."""
    ends = np.r_[segs.src[members], segs.dst[members]]
    once = [p for p in ends if np.count_nonzero(ends == p) == 1]
    return once[0] if first else once[-1]


def read_run(structure, settings, conditions):
    """The kite system of a structure document flown as a run's conditions describe it.

    `conditions` is the JSON reference/julia/fly_v3.jl writes: the wind, and the wing's
    aerodynamic mesh with its strut points named as in the structure document.
    """
    with open(conditions) as file:
        run = json.load(file)
    system = read_structure(structure, settings)
    system.environment = replace(system.environment,
                                 wind_ground=np.asarray(run["wind_ground"], float),
                                 profile_law=run["profile_law"], h_ref=run["h_ref"],
                                 alpha=run["alpha"], z0=run["z0"], rho_0=run["rho_0"],
                                 g=run["g"])
    system.wing = replace(system.wing, mesh=read_mesh(run["mesh"], system.points.names))
    return system, run


def read_mesh(mesh, point_names):
    """The aerodynamic mesh of a run's conditions."""
    index = {name: k for k, name in enumerate(point_names)}
    array = lambda key: np.asarray(mesh[key], float)
    return AeroMesh(strut_le=np.array([index[n] for n in mesh["strut_le"]]),
                    strut_te=np.array([index[n] for n in mesh["strut_te"]]),
                    strut_left=np.asarray(mesh["strut_left"], int),
                    strut_weight=array("strut_weight"), le_offset_b=array("le_offset_b"),
                    te_offset_b=array("te_offset_b"),
                    inflow_le_frac=float(mesh["inflow_le_frac"]),
                    chord_weight=array("chord_weight"), alpha_grid=array("alpha"),
                    cl=array("cl"), cd=array("cd"), cm=array("cm"),
                    spanwise_b=array("spanwise_b"), force_scale=float(mesh["force_scale"]))
