"""Reading a kite system from an awesIO structure document and a KiteUtils settings file.

The structure document is the one KiteGeometry.jl writes and SymbolicAWEModels.jl reads,
SymbolicAWEModels' own columns included; values it leaves unset take the same defaults as
there, from the settings file.
"""

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from . import components as phys
from .system import (AeroMesh, Bodies, Environment, Points, Pulleys, Segments, Tethers, Tubes,
                     Winches, Wing, KiteSystem)

TUBE_SHEAR_COEFF = 5 / 6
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
    wings = Table(document, "wings")
    bodies = read_bodies(Table(document, "bodies"), wings.column("body"))
    body_index = {name: k for k, name in enumerate(bodies.names)}
    tubes = read_tubes(Table(document, "tubes"), body_index, materials(document))
    tube_index = {name: k for k, name in enumerate(tubes.names)}
    points = read_points(points_table, document, tethers, segments,
                         [] if len(bodies) else wing_points, settings)
    points.body = np.array([body_index.get(name, -1) for name in points_table.column("body")])
    points.tube = np.array([tube_index.get(name, -1) for name in points_table.column("tube")])
    segments.has_drag = ~(np.isin(segments.src, wing_points) & np.isin(segments.dst, wing_points))
    winches = read_winches(Table(document, "winches"), point_index, settings)
    wing = (read_wing(wings, stations, point_index, winches) if len(wings) else None)
    return KiteSystem(points=points, segments=segments,
                      pulleys=read_pulleys(Table(document, "pulleys"), segment_index),
                      tethers=tethers, winches=winches, wing=wing,
                      environment=environment(settings), bodies=bodies, tubes=tubes)


def materials(document):
    """The law and parameters of each material, by name."""
    return {name: (law, params) for name, law, params in Table(document, "materials").rows}


def read_bodies(table, wing_bodies):
    """Rigid bodies, but for the wings' own, whose pose follows their points."""
    keep = [k for k, name in enumerate(table.column("name")) if name not in wing_bodies]
    pick = lambda name, default=None: [table.column(name, default)[k] for k in keep]
    inertia = np.array(pick("extra_inertia_KA", np.zeros((3, 3)).tolist()), float)
    inertia = inertia.reshape(len(keep), 3, 3)
    if any(np.count_nonzero(tensor - np.diag(np.diag(tensor))) for tensor in inertia):
        raise ValueError("a body's inertia must have its principal axes along its frame")
    return Bodies(names=pick("name"), pos=np.array(pick("pos_ENU"), float).reshape(-1, 3),
                  quat=np.array(pick("Q_KA2ENU"), float).reshape(-1, 4),
                  mass=np.array(pick("extra_mass", 0.0), float),
                  inertia=np.diagonal(inertia, axis1=1, axis2=2).reshape(-1, 3),
                  fixed=np.array(pick("fixed", False), bool))


def read_tubes(table, body_index, material_laws):
    """Tubes, with the rigidities a row leaves unset from its material's law."""
    names = table.column("name")
    given = [table.floats(name) for name in ("EA", "GA", "GJ", "EIy", "EIz")]
    law = [phys.tube_rigidities(d, p, material_laws[m][1]) if m else (np.nan,) * 4
           for d, p, m in zip(table.floats("diameter"), table.floats("pressure"),
                              table.column("material"))]
    from_law = np.array(law, float).reshape(-1, 4)
    axial, shear, torsion, bending, bending_z = (
        np.where(np.isnan(value), from_law[:, column], value)
        for value, column in zip(given, (0, 1, 2, 3, 3)))
    if not np.all(np.isfinite(bending) & (bending > 0) & (shear > 0) & (torsion > 0)):
        raise ValueError("a tube's rigidities are unset or outside its law's fitted range")
    if not np.allclose(bending, bending_z):
        raise ValueError("a tube must bend alike about both axes")
    ends = table.column("bodies")
    return Tubes(names=names, body_a=np.array([body_index[a] for a, _ in ends], int),
                 body_b=np.array([body_index[b] for _, b in ends], int),
                 axial_stiffness=axial, shear_stiffness=shear, torsion_stiffness=torsion,
                 bending_stiffness=bending,
                 shear_coeff=table.floats("shear_coeff", TUBE_SHEAR_COEFF),
                 damping=table.floats("damping", 0.0))


def read_tethers(table, segment_index):
    """Tethers by their segments; their rest length is filled in with the segments'."""
    members = [[segment_index[name] for name in names] for names in table.column("segments")]
    return Tethers(segments=members, length=np.zeros(len(members)))


def read_segments(document, table, point_index, tethers, settings):
    """Segments, with stiffness from their material and damping as SymbolicAWEModels sets it."""
    ends = table.column("points")
    diameter = table.floats("diameter")
    material = [materials(document)[name][1] for name in table.column("material")]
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
    """Points; a wing without mass of its own spreads the kite mass over `wing_points`."""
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


def without_wing(system):
    """`system` as a structure document without a wing holds it: line drag on every segment."""
    segments = replace(system.segments, has_drag=np.ones(len(system.segments), bool))
    return replace(system, wing=None, segments=segments)


def write_structure(system, path, name):
    """Write a kite system without a wing as an awesIO structure document.

    Such a document gives every segment line drag, so a segment without it is an error."""
    points, segs, bodies, tubes = system.points, system.segments, system.bodies, system.tubes
    if not segs.has_drag.all():
        raise ValueError("a structure document without a wing gives every segment line drag")
    area = np.pi * (segs.diameter / 2) ** 2
    laws = sorted({(d, e) for d, e in zip(segs.density, segs.unit_stiffness / area)})
    material = {law: f"line_{k + 1}" for k, law in enumerate(laws)}
    table = lambda headers, units, rows: {"headers": headers, "units": units, "data": rows}
    point_name = lambda k: points.names[k]
    segment_name = lambda k: segs.names[k]
    name_of = lambda names, k: names[k] if k >= 0 else None
    document = {
        "metadata": {"name": name, "description": "", "note": "", "awesIO_version": "0.1.0",
                     "schema": "structure_schema.yml", "n_points": len(points),
                     "connectivity_sha": connectivity_sha(
                         (len(points), np.c_[segs.src, segs.dst] + 1),
                         (len(bodies), np.c_[tubes.body_a, tubes.body_b] + 1), (0, []))},
        "materials": table(["name", "law", "parameters"], ["-", "-", "-"],
                           [[material[law], "linear",
                             {"density": float(law[0]), "youngs_modulus": float(law[1])}]
                            for law in laws]),
        "points": table(
            ["name", "fixed", "body", "pos_ENU", "tube", "extra_mass", "area", "drag_coeff"],
            ["-", "-", "-", "m", "-", "kg", "m^2", "-"],
            [[point_name(k), bool(points.fixed[k]), name_of(bodies.names, points.body[k]),
              points.pos[k].tolist(), name_of(tubes.names, points.tube[k]),
              float(points.extra_mass[k]), float(points.area[k]), float(points.drag_coeff[k])]
             for k in range(len(points))]),
        "bodies": table(
            ["name", "pos_ENU", "Q_KA2ENU", "extra_mass", "extra_inertia_KA", "fixed"],
            ["-", "m", "-", "kg", "kg*m^2", "-"],
            [[bodies.names[k], bodies.pos[k].tolist(), bodies.quat[k].tolist(),
              float(bodies.mass[k]), np.diag(bodies.inertia[k]).tolist(), bool(bodies.fixed[k])]
             for k in range(len(bodies))]),
        "tubes": table(
            ["name", "bodies", "EA", "GA", "GJ", "EIy", "EIz", "shear_coeff", "damping"],
            ["-", "-", "N", "N", "N*m^2", "N*m^2", "N*m^2", "-", "s"],
            [[tubes.names[k], [bodies.names[tubes.body_a[k]], bodies.names[tubes.body_b[k]]],
              float(tubes.axial_stiffness[k]), float(tubes.shear_stiffness[k]),
              float(tubes.torsion_stiffness[k]), float(tubes.bending_stiffness[k]),
              float(tubes.bending_stiffness[k]), float(tubes.shear_coeff[k]),
              float(tubes.damping[k])] for k in range(len(tubes))]),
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
            ["name", "segments", "type", "efficiency", "damping", "friction_epsilon"],
            ["-", "-", "-", "-", "N*s/m", "m/s"],
            [[f"pulley_{k + 1}", [segment_name(a), segment_name(b)], "DYNAMIC",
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


def connectivity_sha(*sections):
    """KiteGeometry's hash of a document's connectivity: for points, bodies and canopy faces
    in turn, their count and the one-based rows each segment, tube or face joins."""
    preimage = "".join(f"{count};" + "".join(",".join(map(str, element)) + ";"
                                            for element in elements)
                       for count, elements in sections)
    return hashlib.sha256(preimage.encode()).hexdigest()


def tether_end(segs, members, first):
    """The point at the start or end of a chain of segments."""
    ends = np.r_[segs.src[members], segs.dst[members]]
    once = [p for p in ends if np.count_nonzero(ends == p) == 1]
    return once[0] if first else once[-1]


def read_run(run_dir):
    """The kite system of a SymbolicAWEModels.jl run, and the run's conditions.

    `run_dir` holds what reference/julia/fly_v3.jl writes: the structure document, the
    settings file, and the conditions: the wind, the winches' brakes, the frozen induced
    velocity and the wing's aerodynamic mesh with its strut points named as in the
    structure document. Any JSON file there may be gzipped.
    """
    with open_text(run_file(run_dir, "v3_conditions.json")) as file:
        run = json.load(file)
    structure = run_file(run_dir, "v3_structure.yml")
    settings = read_settings(run_file(run_dir, "v3_settings.yml"))
    system = read_structure(structure, settings)
    system.environment = replace(system.environment,
                                 wind_ground=np.asarray(run["wind_ground"], float),
                                 profile_law=run["profile_law"], h_ref=run["h_ref"],
                                 alpha=run["alpha"], z0=run["z0"], rho_0=run["rho_0"],
                                 g=run["g"])
    system.winches = replace(system.winches, brake=np.asarray(run["winch_brake"], bool))
    system.wing = replace(system.wing, mesh=read_mesh(run["mesh"], system.points.names))
    return system, run


def run_file(run_dir, name):
    """The file `name` of a run directory, or its gzipped copy where only that exists."""
    path = Path(run_dir) / name
    return path if path.exists() else path.with_name(name + ".gz")


def open_text(path):
    """A text file opened for reading, decompressed where its name ends in .gz."""
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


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
