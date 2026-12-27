"""The structure documents of the examples' small systems.

    python examples/data/structures.py

writes them beside itself, each as awesIO defines it, with `scripts/documents.py`. The kite of
two plates in `2plate_kite` is SymbolicAWEModels.jl's, placed by KiteGeometry.jl, and not
written here.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from documents import table, with_metadata, write  # noqa: E402

DENSITY = 724.0
V3_BEAM = HERE.parents[1] / "tests" / "data" / "v3" / "v3_beam_structure.yml"


def rope(name, unit_stiffness, diameter):
    """A material that gives a line of the `diameter` [m] the `unit_stiffness` [N]."""
    modulus = unit_stiffness / (np.pi / 4 * diameter**2)
    return dict(name=name, law="linear",
                parameters=dict(density=DENSITY, youngs_modulus=float(modulus)))


def point(name, pos, fixed=False, **more):
    return dict(name=str(name), fixed=fixed, body=None, pos_ENU=[float(x) for x in pos], **more)


def chain(places, first=1, **line):
    """The segments that join the points at `places` in a row, each relaxed where it is unless
    the `line` gives a rest length."""
    names = [str(name) for name in places]
    return [dict(name=f"segment_{first + k}", points=[start, end], **line)
            for k, (start, end) in enumerate(zip(names, names[1:]))]


def document(name, **blocks):
    """Write the document `name` of the `blocks`, lists of rows by header."""
    tables = {block: table(block, rows) for block, rows in blocks.items()}
    write(HERE / f"{name}.yml", with_metadata(tables, name))


def hanging_mass():
    document("hanging_mass",
             materials=[rope("spring", 500.0, 0.005)],
             points=[point("anchor", [2, 0, 5], fixed=True),
                     point("mass", [2, 0, 2], extra_mass=1.0)],
             segments=[dict(name="spring", points=["anchor", "mass"], rest_length=4.0,
                            diameter=0.005, material="spring", unit_damping=50.0)])


def line_between(name, ends, n_segments, length, unit_stiffness, unit_damping):
    """A line of `length` [m] in `n_segments` between two held `ends`, laid straight."""
    places = np.linspace(*ends, n_segments + 1)
    names = ["first", *(f"p{k}" for k in range(1, n_segments)), "last"]
    points = [point(label, place, fixed=label in ("first", "last"),
                    **({} if label in ("first", "last") else dict(world_frame_damping=1.0)))
              for label, place in zip(names, places)]
    document(name, materials=[rope("rope", unit_stiffness, 0.004)], points=points,
             segments=chain(names, rest_length=length / n_segments, diameter=0.004,
                            material="rope", unit_damping=unit_damping, compression_frac=0.01))


def pulley():
    line = dict(diameter=0.004, material="rope", unit_damping=50.0)
    document("pulley",
             materials=[rope("rope", 500.0, 0.004)],
             points=[point("anchor1", [0, 0, 2], fixed=True),
                     point("anchor2", [2, 0, 2], fixed=True),
                     point("pulley_pt", [0.1, 0, 1], extra_mass=0.1),
                     point("mass", [0.1, 0, 0], extra_mass=0.1)],
             segments=[dict(name="seg1", points=["pulley_pt", "anchor1"], **line),
                       dict(name="seg2", points=["pulley_pt", "anchor2"], **line),
                       dict(name="seg3", points=["pulley_pt", "mass"], **line)],
             pulleys=[dict(name="pulley", segments=["seg1", "seg2"], type="DYNAMIC")])


def saddle_form(size=4, side=10.0, rise=5.0):
    """A diamond mesh over a square whose held rim rises to two opposite corners; the free
    nodes start at mid height."""
    half = side / (2 * (size - 1))
    points, names = [], {}
    for j in range(2 * size - 1):
        for i in range(j % 2, 2 * size - 1, 2):
            rim = i in (0, 2 * size - 2) or j in (0, 2 * size - 2)
            x, y = i * half, j * half
            height = rise * ((1 - x / side) * y / side + x / side * (1 - y / side))
            names[i, j] = str(len(points) + 1)
            points.append(point(names[i, j], [x, y, height if rim else rise / 2], fixed=rim,
                                extra_mass=0.0 if rim else 1.0,
                                **({} if rim else dict(world_frame_damping=1.0))))
    joined = [(names[i, j], names[i + di, j + 1]) for (i, j) in names for di in (-1, 1)
              if (i + di, j + 1) in names]
    document("saddle_form", materials=[rope("spring", 24.0, 0.002)], points=points,
             segments=[dict(name=str(k), points=list(pair), rest_length=0.01, diameter=0.002,
                            material="spring", unit_damping=1.0, compression_frac=1.0)
                       for k, pair in enumerate(joined, 1)])


def airbag(n=4, side=1.0, lift=0.002):
    """A square membrane of `n` by `n` cells, held at its rim, its inner nodes a little above
    the plane."""
    def name(i, j):
        return f"p_{i}_{j}"

    def rim(i, j):
        return i in (0, n) or j in (0, n)

    points = [point(name(i, j), [i * side / n, j * side / n, 0.0 if rim(i, j) else lift],
                    fixed=rim(i, j),
                    **({} if rim(i, j) else dict(extra_mass=0.01, world_frame_damping=2.0)))
              for j in range(n + 1) for i in range(n + 1)]
    pairs = [((i, j), (i + di, j + dj)) for j in range(n + 1) for i in range(n + 1)
             for di, dj in ((1, 0), (0, 1)) if i + di <= n and j + dj <= n]
    pairs += [pair for j in range(n) for i in range(n)
              for pair in (((i, j), (i + 1, j + 1)), ((i + 1, j), (i, j + 1)))]
    document("airbag", materials=[rope("membrane", 2000.0, 0.002)], points=points,
             segments=[dict(name=str(k), points=[name(*start), name(*end)], diameter=0.002,
                            material="membrane", unit_damping=50.0, compression_frac=0.0)
                       for k, (start, end) in enumerate(pairs, 1)])


def custom_tape_winch():
    document("custom_tape_winch",
             materials=[rope("line", 50_000.0, 0.005)],
             points=[point("ground", [0, 0, 0], fixed=True),
                     point("mass", [0, 0, -50], extra_mass=10.0)],
             segments=[dict(name="line", points=["ground", "mass"], rest_length=50.0,
                            diameter=0.005, material="line", unit_damping=500.0)],
             tethers=[dict(name="main", start_point="ground", end_point="mass",
                           segments=["line"], init_stretched_length=50.0)],
             winches=[dict(name="winch", tethers=["main"], winch_point="ground",
                           drum_radius=0.11, gear_ratio=1.0, inertia_total=0.001,
                           coulomb_friction=122.0, viscous_coefficient=30.6,
                           dynamics=dict(model="CascadedLengthWinch", v_max=1.0,
                                         position_gain=50.0, velocity_gain=10.0))])


def tutorial(n_segments=20, length=50.0):
    """The four steps of the tutorial: a tether, with a winch, with a pulley, with a wing."""
    def along(distance, elevation):
        angle = np.radians(elevation)
        return distance * np.array([np.cos(angle), 0.0, np.sin(angle)])

    def tether(elevation):
        places = [along(k * length / n_segments, elevation) for k in range(n_segments + 1)]
        return [point(k + 1, place, fixed=k == 0, extra_mass=float(k == n_segments))
                for k, place in enumerate(places)]

    dyneema = dict(diameter=0.004, material="dyneema", unit_damping=473.0)
    materials = [rope("dyneema", 614_600.0, 0.004)]
    names = list(range(1, n_segments + 2))
    segments = chain(names, rest_length=length / n_segments, **dyneema)
    document("tutorial_tether", materials=materials, points=tether(-80), segments=segments)

    reeled = dict(tethers=[dict(name="main", start_point="1", end_point=str(names[-1]),
                                segments=[row["name"] for row in segments])],
                  winches=[dict(name="winch", tethers=["main"], winch_point="1",
                                drum_radius=0.11, gear_ratio=1.0, inertia_total=0.024,
                                coulomb_friction=122.0, viscous_coefficient=30.6)])
    document("tutorial_winch", materials=materials, points=tether(-80), segments=segments,
             **reeled)

    points = tether(-85)
    points += [point(22, along(length + 5, -85), extra_mass=0.1),
               point(23, along(length + 5, -85) + [1, 0, 0], fixed=True)]
    segments = segments + [dict(name="segment_21", points=["21", "22"], **dyneema),
                           dict(name="segment_22", points=["21", "23"], **dyneema)]
    blocks = dict(pulleys=[dict(name="pulley", segments=["segment_21", "segment_22"],
                                type="DYNAMIC")], **reeled)
    document("tutorial_pulley", materials=materials, points=points, segments=segments, **blocks)

    centre = along(length + 6, -85)
    stations = []
    for k, y in enumerate((1.0, 0.0, -1.0), 1):
        pair = [str(len(points) + 1), str(len(points) + 2)]
        points += [point(pair[0], centre + [-0.5, y, 0], extra_mass=0.1) | dict(body="wing"),
                   point(pair[1], centre + [0.5, y, 0], extra_mass=0.1) | dict(body="wing")]
        stations.append(dict(name=str(k), wing="wing", points=pair, type="DYNAMIC",
                             moment_frac=0.25))
    document("tutorial_wing", materials=materials, points=points, segments=segments, **blocks,
             spanwise_stations=stations,
             wings=[dict(name="wing", pos_ENU=centre.tolist(), Q_KA2ENU=[1, 0, 0, 0],
                         body="wing")],
             bodies=[dict(name="wing", pos_ENU=centre.tolist(), Q_KA2ENU=[1, 0, 0, 0],
                          extra_mass=0.0, extra_inertia_KA=np.eye(3).tolist(),
                          angular_damping=0.0)])


def cantilever(pressure=0.3e5, length=1.0):
    """An inflated tube along x, clamped at its root, in each formulation and bending law."""
    materials = yaml.safe_load(V3_BEAM.read_text())["materials"]["data"]
    fits = next(parameters for name, _, parameters in materials if name == "breukels2011")
    bodies = [dict(name=name, pos_ENU=[x, 0.0, 0.0], Q_KA2ENU=[1, 0, 0, 0], extra_mass=0.2,
                   extra_inertia_KA=(0.01 * np.eye(3)).tolist(), fixed=name == "root")
              for name, x in (("root", 0.0), ("tip", length))]
    cases = dict(timoshenko=dict(model="timoshenko", bending_law="breukels", diameter=0.15),
                 timoshenko_energy=dict(model="timoshenko_energy", bending_law="breukels",
                                        diameter=0.15),
                 saturating=dict(model="timoshenko_energy", bending_law="saturating",
                                 diameter=0.15),
                 comer_levy=dict(model="timoshenko", bending_law="comer_levy", diameter=0.13,
                                 membrane_stiffness=2e5))
    for name, tube in cases.items():
        document(f"cantilever_{name}",
                 materials=[dict(name="breukels2011", law="breukels2011", parameters=fits)],
                 points=[point("ground", [0, 0, 0], fixed=True)], segments=[], bodies=bodies,
                 tubes=[dict(name="tube", bodies=["root", "tip"], pressure=pressure,
                             material="breukels2011",
                             torsion_law="breukels", damping=0.05, **tube)])


if __name__ == "__main__":
    hanging_mass()
    line_between("catenary_line", ([0, 0, 5], [8, 0, 5]), 10, 10.0, 500.0, 50.0)
    line_between("tether_deflection", ([0, 0, 8], [0, 0, 0]), 10, 8.2, 500_000.0, 1000.0)
    pulley()
    saddle_form()
    airbag()
    custom_tape_winch()
    tutorial()
    cantilever()
