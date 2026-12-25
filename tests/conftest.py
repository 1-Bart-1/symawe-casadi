import json

import numpy as np
import pytest

from symawe_casadi import Model, System
from symawe_casadi.documents import table, with_metadata

SETTINGS = {"system": {"g_earth": 9.81},
            "environment": {"wind_vec": [0, 0, 0], "alpha": 0.08, "rho_0": 1.225}}
GIVEN = {
    "points": {"fixed": False, "body": None},
    "segments": {"drag_coeff": 0.958},
    "winches": {"drum_radius": 0.1, "gear_ratio": 1.0, "inertia_total": 0.05,
                "coulomb_friction": 0.0, "viscous_coefficient": 0.0},
    "wings": {"pos_ENU": [0, 0, 0], "Q_KA2ENU": [1, 0, 0, 0]},
}
"What the rows of a block have unless they say otherwise"


def ends_of(tether, segments):
    """The points at the ends of a row of `tethers`, whose segments follow each other."""
    points = [name for segment in segments if segment["name"] in tether["segments"]
              for name in segment["points"]]
    ends = [name for name in points if points.count(name) == 1] or [None] * 2
    return dict(start_point=ends[0], end_point=ends[-1])


def structure_of(points=(), segments=(), tethers=(), **blocks):
    """The structure document whose blocks are lists of rows by header, of a point that is held
    where none is given."""
    blocks = dict(points=points or [dict(name="origin", fixed=True, pos_ENU=[0, 0, 0])],
                  segments=segments,
                  tethers=[ends_of(row, segments) | row for row in tethers], **blocks)
    return with_metadata({block: table(block, [GIVEN.get(block, {}) | row for row in rows])
                          for block, rows in blocks.items()})


def system_of(wind=(0, 0, 0), conditions=None, settings=SETTINGS, **blocks):
    """The system of a `structure_of` the `blocks`, in the run's `conditions`, with
    `settings`."""
    environment = {**settings["environment"], "wind_vec": list(wind)}
    return System(json.dumps(structure_of(**blocks)),
                  json.dumps({**settings, "environment": environment}),
                  conditions and json.dumps(conditions))


def rates(system, *fields, state=None, **parameters):
    """The `fields` of a system's model at its initial state but for the parts in `state`."""
    model = Model(system)
    return model.evaluate(model.state(**(state or {})), model.parameters(**parameters), *fields)


def at_rest(model, p):
    """The state of `model` near its given one where everything is in balance."""
    x, found = model.find_equilibrium(model.state(), p, hold_pose=False, rtol=1e-9)
    assert found.converged
    return x


def hanging_line(n_segments, end_mass=10.0, stretch=1.01, wind=(0.0, 0.0, 0.0), **blocks):
    """A line of `n_segments` 1 m segments hanging from a fixed top, a mass at its end."""
    diameter = 0.004
    line = {"density": 724.0, "youngs_modulus": 1e5 / (np.pi / 4 * diameter**2)}
    return system_of(
        wind, materials=[dict(name="line", law="linear", parameters=line)],
        points=[dict(name=str(k), fixed=k == 0, pos_ENU=[0, 0, -stretch * k],
                     extra_mass=end_mass * (k == n_segments)) for k in range(n_segments + 1)],
        segments=[dict(name=str(k), points=[str(k), str(k + 1)], rest_length=1.0,
                       diameter=diameter, material="line", unit_damping=1e3)
                  for k in range(n_segments)], **blocks)


@pytest.fixture
def line():
    return hanging_line(10)


HIGH = np.array([3.0, 4.0, 100.0])
RIBS = (1.0, 0.0, -1.0)
"Places [m] along the span of the ribs of a `ribbed_wing`"


def section_coefficients(alpha, delta=0.0):
    """Lift, drag and moment of a thin section with a flap, roughly."""
    return (5.5 * np.sin(alpha) + 3 * delta, 0.02 + 0.6 * alpha**2 + 0.3 * delta**2,
            -0.05 - 0.5 * delta + 0.1 * np.sin(2 * alpha))


def ribbed_mesh(n_panels=6, alpha=np.radians(np.arange(-30.0, 31.0, 2.0)), delta=None,
                coefficients=section_coefficients):
    """The mesh of a `ribbed_wing`, its polars over `alpha` and any `delta`."""
    place = np.linspace(0, len(RIBS) - 1, n_panels + 1)
    left = np.minimum(place.astype(int), len(RIBS) - 2)
    over = alpha if delta is None else np.meshgrid(alpha, delta, indexing="ij")
    tables = coefficients(over) if delta is None else coefficients(*over)
    mesh = dict(alpha=alpha.tolist(), strut_left=left.tolist(),
                strut_weight=(left + 1 - place).tolist(), spanwise_b=[0, 1, 0], force_scale=1.0,
                spanwise_panel_distribution="UNCHANGED",
                inflow_le_frac=0.25, chord_weight=[0.5] * n_panels,
                le_offset_b=np.zeros((n_panels + 1, 3)).tolist(),
                te_offset_b=np.zeros((n_panels + 1, 3)).tolist(),
                strut_le=[f"rib{k}_0" for k in range(len(RIBS))],
                strut_te=[f"rib{k}_te" for k in range(len(RIBS))],
                **{name: [np.broadcast_to(table, np.shape(tables[0])).tolist()] * n_panels
                   for name, table in zip(("cl", "cd", "cm"), tables)})
    return mesh if delta is None else {**mesh, "delta": list(delta)}


def ribbed_wing(turned, mesh, wind=(12.0, 1.0, 2.0), conditions=None, **kite):
    """The system of a `ribbed_kite` with a `mesh`, in a `wind` that is in the wing's frame."""
    return system_of(turned.apply(wind), {"mesh": mesh, **(conditions or {})},
                     **ribbed_kite(turned, **kite))


def ribbed_kite(turned, fractions=(0.0, 0.6), heights=(0.0, 0.0), stations=(), bodies=(),
                chord=1.2, **wing):
    """The blocks of a rectangular wing of free points: ribs with a point at each of the
    `fractions` of the chord, at `heights` [chords] off it, and one at the trailing edge, and a
    mast for the frame's z."""
    ribs = [dict(name=f"rib{k}_{'te' if j == len(fractions) else j}", fixed=False, extra_mass=1.0,
                 pos_ENU=(HIGH + turned.apply([x * chord, y, z * chord])).tolist())
            for k, y in enumerate(RIBS)
            for j, (x, z) in enumerate(zip((*fractions, 1.0), (*heights, 0.0)))]
    ribs.append(dict(name="mast", fixed=False, extra_mass=1.0,
                     pos_ENU=(HIGH + turned.apply([0, 0, 0.5])).tolist()))
    blocks = dict(spanwise_stations=list(stations), bodies=list(bodies))
    return dict(
        points=[dict(name="ground", pos_ENU=[0, 0, 0], fixed=True, extra_mass=0.0),
                dict(name="tied", pos_ENU=[0, 0, 1.0], fixed=False, extra_mass=1.0), *ribs],
        materials=[dict(name="line", law="linear",
                        parameters=dict(density=0.0, youngs_modulus=1e9))],
        segments=[dict(name="line", points=["ground", "tied"], rest_length=1.0, diameter=0.001,
                       material="line")],
        tethers=[dict(name="line", segments=["line"])],
        winches=[dict(name="winch", tethers=["line"], winch_point="ground", brake=True)],
        wings=[{**dict(name="wing", dynamics_type="PARTICLE_DYNAMICS", origin_idx="rib1_0",
                       z_ref_points=["rib1_0", "mast"], y_ref_points=["rib2_0", "rib0_0"]),
                **wing}],
        **{name: rows for name, rows in blocks.items() if rows})
