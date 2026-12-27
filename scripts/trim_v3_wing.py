"""The V3 wing trimmed in the wind with the VSM in the Newton solve.

    python scripts/trim_v3_wing.py <run_dir> [out_dir]

Everything below the wing (bridle, control unit, tether) is held where the Julia run
settled it; the wing's points are the unknowns. The trim is solved twice: on the induced
velocity frozen at the run's start, and with the circulation re-converged in every Newton
iterate, its derivative from the implicit function theorem. Each trim is then checked by
re-solving the VSM at it: the largest acceleration left is what the frozen aerodynamics miss.
The numbers go to `out_dir`/v3_wing_trim.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from symawe_casadi import Model, System, VortexSettings
from symawe_casadi.system import read_text
from v3_run import logged_parameters, logged_state, read_flight, read_run, run_file

SETTINGS = VortexSettings(relaxation=0.01, rtol=1e-10, max_iterations=50000)


def wing_only(run_dir, start):
    """The system of a run with every point but the wing's held at its place in `start`."""
    import yaml
    structure = yaml.safe_load(read_text(run_file(run_dir, "v3_structure.yml")))
    mesh = read_run(run_dir)[1]["mesh"]
    wing = {*mesh["strut_le"], *mesh["strut_te"]}
    points = structure["points"]
    name, fixed, pos = map(points["headers"].index, ("name", "fixed", "pos_ENU"))
    for row, place in zip(points["data"], start):
        row[fixed] = row[fixed] or row[name] not in wing
        row[pos] = place.tolist()
    return System(json.dumps(structure), read_text(run_file(run_dir, "v3_settings.yml")),
                  read_text(run_file(run_dir, "v3_conditions.json")))


def main(run_dir, out_dir="results/v3"):
    flight = read_flight(run_dir)
    system = wing_only(run_dir, flight["pos"][0])
    frozen, coupled = Model(system), Model(system, SETTINGS)
    x = logged_state(frozen, flight, 0)
    p = logged_parameters(frozen, flight, 0, wake=True)
    result = {}
    for name, model in (("frozen", frozen), ("vsm", coupled)):
        start = time.process_time()
        trimmed, found = model.find_equilibrium(x, p, hold_pose=False, rtol=1e-8)
        cpu = time.process_time() - start
        left = np.abs(coupled.evaluate(trimmed, p, "d.vel")["d.vel"]).max()
        moved = np.abs(model.part(trimmed - x, "x.pos")).max()
        result[name] = dict(cpu=cpu, moved=float(moved), left_with_vsm=float(left))
        print(name, result[name], "converged" if found.converged else "not converged")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v3_wing_trim.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
