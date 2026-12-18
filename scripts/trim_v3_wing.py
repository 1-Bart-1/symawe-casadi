"""The V3 wing trimmed in the wind with the CasADi VSM in the Newton solve.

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
from dataclasses import replace
from pathlib import Path

import numpy as np

from symawe_casadi import Model, compiled, io, vsm
from symawe_casadi.model import parameters_of, state_of
from symawe_casadi.replay import STATE, read_flight
from symawe_casadi.trim import find_trim

SETTINGS = vsm.Settings(relaxation=0.01, rtol=1e-10, max_iterations=50000)


def wing_only(system, start):
    """The system with every point but the wing's held at its place in `start`."""
    mesh = system.wing.mesh
    wing = np.isin(np.arange(len(system.points)), np.r_[mesh.strut_le, mesh.strut_te])
    return replace(system, points=replace(system.points, fixed=system.points.fixed | ~wing,
                                          pos=np.asarray(start)))


def largest_acceleration(model, x, p):
    return float(np.abs(model.rhs(x, p).full().ravel()[model.layout.x_slices()["vel"]]).max())


def main(run_dir, out_dir="results/v3"):
    system, _ = io.read_run(run_dir)
    flight = read_flight(run_dir)
    model = Model(wing_only(system, flight["pos"][0]))
    x = state_of(model, *(flight[k][0] for k in STATE))
    p = parameters_of(model, flight["rest_length"][0], induced_vel=flight["induced_vel"][0],
                      chord_weight=flight["chord_weight"][0])
    mesh = system.wing.mesh
    wing = vsm.Wing(len(mesh.chord_weight), mesh.alpha_grid, mesh.cl, mesh.cd, mesh.cm, SETTINGS)
    refresh = vsm.Refresh(model, SETTINGS)
    driver = compiled.compile_model(model.network, 1e-6, 1e-6)
    result = {}
    for name, vsm_wing in (("frozen", None), ("vsm", wing)):
        start = time.process_time()
        trimmed = find_trim(model, x, p, tolerance=1e-6, wing=vsm_wing)
        cpu = time.process_time() - start
        refreshed = compiled.refresh(driver, refresh.compiled, trimmed, p)
        result[name] = dict(cpu=cpu,
                            moved=float(np.abs(trimmed - x)[model.layout.x_slices()["pos"]].max()),
                            left_with_vsm=largest_acceleration(model, trimmed, refreshed))
        print(name, result[name])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v3_wing_trim.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
