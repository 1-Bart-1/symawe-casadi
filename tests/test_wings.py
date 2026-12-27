import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

import test_live_polars as live_polars
import test_pressure as pressure
from conftest import (RIBS, SETTINGS, ribbed_kite, ribbed_mesh, section_coefficients,
                      structure_of)
from symawe_casadi import FlightWarning, LibraryError, Model, System, VortexSettings
from symawe_casadi.documents import definition, load, rows
from symawe_casadi.system import read_text
from v3_run import STATE, V3_VSM, read_flight, run_file

RUN = Path(__file__).parent / "data" / "v3"
CIRCULATION = VortexSettings(relaxation=0.01, rtol=1e-12, max_iterations=20000)
FAR = np.array([300.0, 2000.0, 0.0])
"Between two kites [m], so that neither is in the other's place"


def references(block):
    """The columns of a `block` that name rows of other blocks than the materials."""
    own = definition("structure_columns")
    named = {**own["references"].get(block, {}),
             **{header: column["reference"] for header, column in own["columns"][block].items()
                if "reference" in column}}
    return {header for header, target in named.items() if target != "materials"} | {"name"}


def named_again(value, suffix):
    """A name, or the names in lists, with a `suffix`."""
    if isinstance(value, list):
        return [named_again(item, suffix) for item in value]
    return value + suffix if isinstance(value, str) else value


def beside(blocks, shift=FAR, suffix="_b"):
    """The rows of the `blocks` of a kite again, a `shift` [m] away and named with a `suffix`,
    of the same materials."""
    def again(block, header, value):
        if header in references(block):
            return named_again(value, suffix)
        return (np.add(value, shift)).tolist() if header == "pos_ENU" else value
    return {block: of_block if block == "materials" else
            [{header: again(block, header, value) for header, value in row.items()}
             for row in of_block]
            for block, of_block in blocks.items()}


def together(*kites):
    """The blocks of several kites as those of one system, a material of a name once."""
    blocks = {block: [row for kite in kites for row in kite.get(block, [])]
              for block in dict.fromkeys(block for kite in kites for block in kite)}
    materials = {row["name"]: row for row in blocks.get("materials", [])}
    return {**blocks, "materials": list(materials.values())}


def mesh_again(mesh, suffix="_b"):
    return {**mesh, **{edge: named_again(mesh[edge], suffix) for edge in ("strut_le", "strut_te")}}


def system_of_kites(kites, meshes, settings, **conditions):
    return System(json.dumps(structure_of(**together(*kites))), settings,
                  json.dumps({**conditions, "mesh": meshes}))


def own_rows(whole, alone, field):
    """The rows of a `field` of the model `whole` that belong to the components of `alone`."""
    return [whole.names(field).index(name) for name in alone.names(field)]


def state_fields(model):
    return [field for field in model.fields if field.startswith("x.")]


def put_together(whole, alones, vectors, prefix):
    """The state, or with the prefix `p.` the parameters, of the model `whole` of several kites,
    where each kite has those `vectors` of the models `alones` of it alone."""
    joined = whole.state() if prefix == "x." else whole.parameters()
    for alone, vector in zip(alones, vectors):
        for field in (name for name in alone.fields if name.startswith(prefix)):
            try:
                rows_of_kite = own_rows(whole, alone, field)
            except LibraryError:  # of panels, which have no names: the model solves them
                continue
            whole.part(joined, field)[rows_of_kite] = alone.part(vector, field)
    return joined


def assert_alike(whole, alones, of_whole, of_alones, fields, rtol=1e-9, atol=1e-9):
    """Each kite has in `of_whole`, a vector or the fields of the model `whole`, what it has
    alone."""
    for alone, of_alone in zip(alones, of_alones):
        for field in fields:
            if isinstance(of_whole, dict):
                found, expected = of_whole[field], of_alone[field]
            else:
                found, expected = whole.part(of_whole, field), alone.part(of_alone, field)
            np.testing.assert_allclose(found[own_rows(whole, alone, field)], expected,
                                       rtol=rtol, atol=atol, err_msg=field)


def v3_kites():
    document = load(read_text(run_file(RUN, "v3_structure.yml")))
    blocks = {block: rows(document, block) for block in document if block != "metadata"}
    return blocks, beside(blocks)


@pytest.fixture(scope="module")
def v3_pair():
    """The V3 kite twice in one system, and each of the two alone."""
    conditions = json.loads(read_text(run_file(RUN, "v3_conditions.json")))
    mesh = conditions.pop("mesh")
    brake = conditions.pop("winch_brake")
    settings = read_text(run_file(RUN, "v3_settings.yml"))
    kites, meshes = v3_kites(), [mesh, mesh_again(mesh)]
    alones = [Model(system_of_kites([kite], [own], settings, winch_brake=brake, **conditions),
                    V3_VSM) for kite, own in zip(kites, meshes)]
    whole = Model(system_of_kites(kites, meshes, settings, winch_brake=brake * 2, **conditions),
                  V3_VSM)
    return whole, alones


def logged(alones, flight, step=250):
    """The state and parameters of each of two kites alone that the `flight` of the first logged
    at a `step`."""
    states, parameters = [], []
    for alone, shift in zip(alones, (0, FAR)):
        parts = {key: flight[key][step] for key in STATE}
        parts["pos"] = (parts["pos"] + shift)[alone.free_points]
        parts["vel"] = parts["vel"][alone.free_points]
        states.append(alone.state(**parts))
        parameters.append(alone.parameters(rest_length=flight["rest_length"][step]))
    return states, parameters


def test_two_kites_far_apart_fly_as_each_does_alone(v3_pair):
    whole, alones = v3_pair
    states, parameters = logged(alones, read_flight(RUN))
    x = put_together(whole, alones, states, "x.")
    p = put_together(whole, alones, parameters, "p.")
    assert_alike(whole, alones, whole.rate(x, p),
                 [alone.rate(*at) for alone, at in zip(alones, zip(states, parameters))],
                 state_fields(whole))
    fields = ["elevation", "azimuth", "heading", "angle_of_attack", "aero_force_b",
              "aero_moment_b", "tether_force", "winch_force"]
    for model, start in zip((whole, *alones), (x, *states)):
        model.start(start, 1e-9, 1e-9)
    for _ in range(10):
        x = whole.step(p, 0.05)
        states = [alone.step(own, 0.05) for alone, own in zip(alones, parameters)]
    assert_alike(whole, alones, x, states, state_fields(whole), rtol=1e-6, atol=1e-6)
    assert_alike(whole, alones, whole.evaluate(x, p, *fields),
                 [alone.evaluate(state, own, *fields)
                  for alone, state, own in zip(alones, states, parameters)],
                 fields, rtol=1e-6, atol=1e-6)
    forces = whole.evaluate(x, p, "aero_force_b")["aero_force_b"]
    assert forces.shape == (2, 3) and np.linalg.norm(forces[0]) > 100


def bob(damping):
    """A mass hanging from the middle rib of a `ribbed_kite`, damped against its wing."""
    return dict(points=[dict(name="bob", extra_mass=2.0, pos_ENU=[3.0, 4.0, 98.0],
                             body_frame_damping=damping)],
                segments=[dict(name="bridle", points=["rib1_0", "bob"], rest_length=2.0,
                               diameter=0.002, material="line")])


def unlike_kites(**second):
    """Two kites that differ in their chord, panels, polars and in how they hold their loads, a
    mass hanging from each, and their meshes."""
    turned = Rotation.from_euler("zyx", [20, -10, 5], degrees=True)
    def steeper(alpha):
        return 4.0 * np.sin(alpha) + 0.3, 0.05 + alpha**2, -0.1 + 0 * alpha
    kites = [together(ribbed_kite(turned), bob([4.0, 0.0, 1.0])),
             beside(together(ribbed_kite(turned, chord=0.8, **second), bob(2.5)))]
    return kites, [ribbed_mesh(), mesh_again(ribbed_mesh(n_panels=4, coefficients=steeper))]


def models_of(kites, meshes, wind=(11.0, 1.5, 2.0), vortex=None):
    """The model of some kites in one system, and of each alone, the circulation of each kite's
    wing solved as its own of the settings `vortex` say."""
    settings = json.dumps({**SETTINGS, "environment": {**SETTINGS["environment"],
                                                       "wind_vec": list(wind)}})
    alones = [Model(system_of_kites([kite], [mesh], settings), own)
              for kite, mesh, own in zip(kites, meshes, vortex or [CIRCULATION] * len(kites))]
    return Model(system_of_kites(kites, meshes, settings), vortex or CIRCULATION), alones


@pytest.mark.parametrize("second", [{}, {"aero_mode": "direct"}])
def test_two_unlike_kites_each_keep_their_own_loads_and_damping(second):
    whole, alones = models_of(*unlike_kites(**second))
    noise = np.random.default_rng(3)
    states = [alone.state() for alone in alones]
    for alone, state in zip(alones, states):
        alone.part(state, "x.vel")[:] += noise.standard_normal(alone.shape("x.vel"))
    parameters = [alone.parameters() for alone in alones]
    x = put_together(whole, alones, states, "x.")
    p = put_together(whole, alones, parameters, "p.")
    fields = ["aero_force_b", "aero_moment_b", "force", "deceleration", "angle_of_attack"]
    of_whole = whole.evaluate(x, p, *fields)
    of_alones = [alone.evaluate(*at, *fields) for alone, at in zip(alones, zip(states, parameters))]
    assert_alike(whole, alones, of_whole, of_alones, fields)
    assert_alike(whole, alones, whole.rate(x, p),
                 [alone.rate(*at) for alone, at in zip(alones, zip(states, parameters))],
                 state_fields(whole))
    assert [wing.name for wing in whole.system.wings] == ["wing", "wing_b"]
    assert whole.system.wings["wing_b"].induced_vel.shape == (4, 3)
    loads = np.linalg.norm(of_whole["aero_force_b"], axis=1)
    assert loads.min() > 1 and abs(loads[0] - loads[1]) > 0.2 * loads.max()
    damped = [np.linalg.norm(of["deceleration"][alone.names("deceleration").index(name)])
              for of, alone, name in zip(of_alones, alones, ("bob", "bob_b"))]
    assert min(damped) > 0.1


def solved_with(**more):
    return VortexSettings(relaxation=0.01, rtol=1e-12, max_iterations=20000, **more)


OWN = [solved_with(correct_aoa=1, leg_force=1),
       solved_with(correct_aoa=1, span_friction=1.81e-5, loop=1)]
"Settings of the circulation that differ between the wings of the `unlike_kites`"
DT = 0.01


def test_each_of_two_unlike_wings_is_solved_as_its_own_settings_say():
    whole, alones = models_of(*unlike_kites(), vortex=OWN)
    noise = np.random.default_rng(3)
    states = [alone.state() for alone in alones]
    for alone, state in zip(alones, states):
        alone.part(state, "x.vel")[:] += noise.standard_normal(alone.shape("x.vel"))
    x = put_together(whole, alones, states, "x.")
    fields = ["aero_force_b", "aero_moment_b", "force"]
    wake = {"p.induced_vel": "panels", "p.induced_gap": "panels", "p.leg_force": "sections"}
    of_whole = whole.evaluate(x, whole.parameters(), *fields, *wake)
    of_alones = [alone.evaluate(state, alone.parameters(), *fields, *wake)
                 for alone, state in zip(alones, states)]
    assert_alike(whole, alones, of_whole, of_alones, fields)
    assert_alike(whole, alones, whole.rate(x, whole.parameters()),
                 [alone.rate(state, alone.parameters()) for alone, state in zip(alones, states)],
                 state_fields(whole))
    for wing, of_alone in enumerate(of_alones):
        for field, part in wake.items():
            np.testing.assert_allclose(of_whole[field][whole.wing_columns(wing, part)],
                                       of_alone[field], rtol=1e-9, atol=1e-9, err_msg=field)
        assert np.abs(of_alone["p.induced_gap"]).max() > 0.01
    on_legs = [of_alone["p.leg_force"] for of_alone in of_alones]
    assert np.abs(on_legs[0]).max() > 0.01 and not on_legs[1].any()

    one_for_all = models_of(*unlike_kites(), vortex=OWN[:1] * 2)[0]
    second = own_rows(whole, alones[1], "force")
    forces = [model.evaluate(x, model.parameters(), "force")["force"][second]
              for model in (whole, one_for_all)]
    assert np.abs(forces[0] - forces[1]).max() > 1e-4 * np.abs(forces[0]).max()
    with pytest.raises(LibraryError, match="the system has 2 wings, not 3"):
        models_of(*unlike_kites(), vortex=OWN + OWN[:1])


def flown_alike(whole, alones, steps, fields=("p.induced_vel",)):
    """Fly the model `whole` of two kites and those of each alone for some `steps`, and say
    whether each kite flew as it did alone; gives the states of the whole."""
    logs = [model.keep_log(*fields) for model in (whole, *alones)]
    for model in (whole, *alones):
        model.start(model.state(), 1e-9, 1e-9)
    states = whole.fly(steps, DT)
    of_alones = [alone.fly(steps, DT) for alone in alones]
    assert_alike(whole, alones, states[-1], [flown[-1] for flown in of_alones],
                 state_fields(whole), rtol=1e-6, atol=1e-6)
    for wing, log in enumerate(logs[1:]):
        for field in fields:
            np.testing.assert_allclose(logs[0][field][:, whole.wing_columns(wing, "panels")],
                                       log[field], rtol=1e-6, atol=1e-6, err_msg=field)
    return states


@pytest.mark.parametrize("aero_solve", ["now", "lagged"])
def test_two_unlike_kites_solved_at_intervals_fly_as_each_does_alone(aero_solve):
    whole, alones = models_of(*unlike_kites(), vortex=OWN)
    for model in (whole, *alones):
        model.aero_solve = aero_solve
        model.run.aero_interval = 3
    states = flown_alike(whole, alones, 7)
    held = whole.log["p.induced_vel"]
    assert np.array_equal(held[1], held[2]) and not np.array_equal(held[2], held[3])
    every_step = models_of(*unlike_kites(), vortex=OWN)[0]
    every_step.start(every_step.state(), 1e-9, 1e-9)
    assert abs(every_step.fly(7, DT)[-1] - states[-1]).max() > 1e-6


def test_two_unlike_kites_keep_their_last_solves_through_a_lull_as_each_does_alone():
    few = [VortexSettings(relaxation=0.1, rtol=1e-12, max_iterations=190)] * 2
    whole, alones = models_of(*unlike_kites(), vortex=few)
    for model in (whole, *alones):
        model.run.aero_keep_last = True
        model.run.min_wind = 0  # so that the wings have a wake to solve in the lull as well
    flown_alike(whole, alones, 3)
    for model in (whole, *alones):
        model.system.environment.wind_ground[:] *= 1e-9  # a lull that so few iterations miss
        with pytest.warns(FlightWarning, match="goes by the last that did not: .*did not conv"):
            model.fly(2, DT)
    logs = [model.log["p.induced_vel"] for model in (whole, *alones)]
    assert_alike(whole, alones, whole.present_state(),
                 [alone.present_state() for alone in alones], state_fields(whole),
                 rtol=1e-6, atol=1e-6)
    for wing, log in enumerate(logs[1:]):
        kept = logs[0][:, whole.wing_columns(wing, "panels")]
        np.testing.assert_allclose(kept, log, rtol=1e-6, atol=1e-6)
        assert np.array_equal(kept[2], kept[4]) and np.abs(kept[4]).max() > 1e-3


def test_of_two_wings_only_the_one_that_starts_from_its_last_solve_remembers_it():
    loose = dict(rtol=1e-3, relaxation=0.1)
    own = [VortexSettings(**loose), VortexSettings(**loose, from_last=0)]
    whole, fresh = (models_of(*unlike_kites(), vortex=own)[0] for _ in range(2))
    x, calm = whole.state(), whole.parameters()
    gust = calm.copy()
    whole.part(gust, "p.wind_ground")[:] *= 1.5
    after = [whole.evaluate(x, p, "p.induced_vel")["p.induced_vel"] for p in (gust, calm)][1]
    alone = fresh.evaluate(x, calm, "p.induced_vel")["p.induced_vel"]
    first, second = (whole.wing_columns(wing, "panels") for wing in (0, 1))
    assert np.array_equal(after[second], alone[second])
    assert not np.array_equal(after[first], alone[first])


@pytest.mark.parametrize("aero_solve", Model.AERO_SOLVES)
def test_a_simulation_of_two_unlike_kites_goes_on_from_a_file_to_the_last_bit(
        tmp_path, aero_solve):
    def kites():
        model = models_of(*unlike_kites(), vortex=OWN)[0]
        model.aero_solve = aero_solve
        model.keep_log("p.induced_vel", "p.leg_force")
        return model

    whole, first, resumed, restarted = kites(), kites(), kites(), kites()
    p, steps = whole.parameters(), np.zeros((9, 2))
    states = whole.simulate(None, p, steps, dt=DT)
    first.simulate(None, p, steps[:5], dt=DT)
    first.save_flight(tmp_path / "flight.json")
    resumed.load_flight(tmp_path / "flight.json")
    assert np.array_equal(resumed.simulate(None, p, steps[5:], dt=DT, go_on=True), states[5:])
    for field in ("p.induced_vel", "p.leg_force"):
        assert np.array_equal(resumed.log[field], whole.log[field][5:])
    for wing in (0, 1):
        wake = whole.log["p.induced_vel"][:, whole.wing_columns(wing, "panels")]
        assert np.ptp(wake, axis=0).max() > 1e-6
    restarted.load_flight(tmp_path / "flight.json")
    assert not np.array_equal(restarted.simulate(None, p, steps[5:], dt=DT), states[5:])


@pytest.mark.parametrize("own", [False, True])
def test_a_linearized_model_of_two_kites_answers_as_finite_differences_do(own):
    whole, alones = models_of(*unlike_kites(aero_mode="direct"), vortex=OWN if own else None)
    x, p = whole.state(), whole.parameters()
    dx, dp = np.zeros_like(x), np.zeros_like(p)
    noise = np.random.default_rng(5)
    whole.part(dx, "x.vel")[:] = noise.standard_normal(whole.shape("x.vel"))
    whole.part(dp, "p.wind_ground")[:] = noise.standard_normal(3)
    by_state, by_parameters = whole.linearize(x, p)
    for change, matrix in (((dx, 0 * dp), by_state), ((0 * dx, dp), by_parameters)):
        ahead, behind = (whole.rate(x + sign * change[0], p + sign * change[1])
                         for sign in (1e-6, -1e-6))
        expected = (ahead - behind) / 2e-6
        found = matrix @ change[matrix is by_parameters]
        assert np.abs(found - expected).max() < 1e-5 * np.abs(expected).max()


def test_a_damped_point_that_hangs_from_no_wing_or_from_two_is_refused():
    kites, meshes = unlike_kites()
    loose = together(kites[0], dict(points=[dict(name="loose", pos_ENU=[0, 0, 5.0],
                                                 extra_mass=1.0, body_frame_damping=1.0)]))
    with pytest.raises(LibraryError, match="loose is damped .* hangs from none or several"):
        models_of([loose, kites[1]], meshes)
    tied = dict(segments=[dict(name="between", points=["bob", "bob_b"], rest_length=2000.0,
                               diameter=0.002, material="line")])
    with pytest.raises(LibraryError, match="bob is damped .* hangs from none or several"):
        models_of([*kites, tied], meshes)


def test_a_body_is_damped_against_the_wing_it_names():
    kites, meshes = unlike_kites()
    def with_body(kite, wing):
        body = dict(name="pod", pos_ENU=[1.0, 2.0, 50.0], Q_KA2ENU=[1, 0, 0, 0], extra_mass=3.0,
                    extra_inertia_KA=np.eye(3).tolist(), body_frame_damping=[1.0, 2.0, 3.0],
                    angular_damping=0.5, wing=wing)
        return together(kite, dict(bodies=[body]))
    rates = {}
    for wing, kite in (("wing", 0), ("wing_b", 1)):
        whole, alones = models_of([with_body(kites[0], wing), kites[1]] if kite == 0 else
                                  [kites[0], with_body(kites[1], wing)], meshes)
        noise = np.random.default_rng(7)
        states = [alone.state() for alone in alones]
        for alone, state in zip(alones, states):
            for field in ("x.vel", "x.body_vel", "x.body_omega"):
                alone.part(state, field)[:] += noise.standard_normal(alone.shape(field))
        x = put_together(whole, alones, states, "x.")
        rate = whole.rate(x, whole.parameters())
        expected = alones[kite].rate(states[kite], alones[kite].parameters())
        for field in ("x.body_vel", "x.body_omega"):
            np.testing.assert_allclose(whole.part(rate, field), alones[kite].part(expected, field),
                                       rtol=1e-9, atol=1e-9)
            rates[wing, field] = whole.part(rate, field)
    assert np.abs(rates["wing", "x.body_vel"] - rates["wing_b", "x.body_vel"]).max() > 0.1


def v3_on(end, elevation=None):
    """The V3 kite of the logged run on a braked `winch`, or its tether's end `fixed` with no
    winch in the system, and its conditions; with an `elevation` [deg] it is raised to that."""
    blocks, _ = v3_kites()
    conditions = json.loads(read_text(run_file(RUN, "v3_conditions.json")))
    settings = load(read_text(run_file(RUN, "v3_settings.yml")))
    if elevation is not None:
        settings["initial"] = {**settings.get("initial", {}), "elevations": [elevation]}
    if end == "fixed":
        assert all(point["fixed"] for point in blocks["points"]
                   if point["name"] == blocks["winches"][0]["winch_point"])
        blocks = {**blocks, "winches": []}
        del conditions["winch_brake"]
    system = System(json.dumps(structure_of(**blocks)), json.dumps(settings),
                    json.dumps(conditions))
    return Model(system, V3_VSM)


def test_a_kite_on_a_fixed_tether_end_flies_as_on_a_braked_winch():
    flight = read_flight(RUN)
    winched, fixed = v3_on("winch"), v3_on("fixed")
    assert len(fixed.system.winches) == 0 and fixed.shape("x.winch_vel")[0] == 0
    start = {key: flight[key][250] for key in ("pos", "vel", "pulley_len", "pulley_vel")}
    start["pos"], start["vel"] = (start[key][winched.free_points] for key in ("pos", "vel"))
    fields = ["elevation", "azimuth", "heading", "course", "angle_of_attack", "aero_force_b",
              "tether_force", "stretched_length"]
    flown = []
    start["tether_len"] = flight["tether_len"][250]
    for model, more in ((winched, {"winch_vel": 0.0}), (fixed, {})):
        p = model.parameters(rest_length=flight["rest_length"][250])
        model.start(model.state(**start, **more), 1e-9, 1e-9)
        for _ in range(10):
            x = model.step(p, 0.05)
        flown.append((model.part(x, "x.pos"), model.evaluate(x, p, *fields)))
    np.testing.assert_allclose(flown[1][0], flown[0][0], rtol=1e-7, atol=1e-7)
    for field in fields:
        np.testing.assert_allclose(flown[1][1][field], flown[0][1][field], rtol=1e-6, atol=1e-7,
                                   err_msg=field)
    assert 0.3 < flown[1][1]["elevation"].item() < 1.5


def test_a_kite_on_a_fixed_tether_end_is_raised_and_held_about_that_end():
    winched, fixed = v3_on("winch", 60.0), v3_on("fixed", 60.0)
    np.testing.assert_allclose(fixed.state()[:fixed.shape("x.pos")[0] * 3],
                               winched.part(winched.state(), "x.pos").ravel(), atol=1e-12)
    out = fixed.evaluate(fixed.state(), fixed.parameters(), "elevation")
    assert np.degrees(out["elevation"].item()) == pytest.approx(60.0, abs=1e-6)
    found = [model.find_equilibrium(model.state(), model.parameters(), rtol=1e-9)
             for model in (winched, fixed)]
    assert found[0][1].converged and found[1][1].converged
    np.testing.assert_allclose(fixed.part(found[1][0], "x.pos"),
                               winched.part(found[0][0], "x.pos"), atol=1e-6)


def v3_in(wind, aero_mode):
    """The V3 kite in a `wind` [m/s] at the ground, its aerodynamics in the mode `aero_mode`."""
    blocks, _ = v3_kites()
    conditions = json.loads(read_text(run_file(RUN, "v3_conditions.json")))
    conditions = {**conditions, "wind_ground": list(wind), "aero_mode": aero_mode}
    system = System(json.dumps(structure_of(**blocks)),
                    read_text(run_file(RUN, "v3_settings.yml")), json.dumps(conditions))
    return Model(system, V3_VSM)


@pytest.mark.parametrize("aero_mode", ["continuous", "direct"])
def test_in_no_flow_a_wing_has_no_load_and_its_derivatives_are_none(aero_mode):
    model = v3_in((0.0, 0.0, 0.0), aero_mode)
    x, p = model.state(), model.parameters()
    assert not model.evaluate(x, p, "aero_force_b")["aero_force_b"].any()
    by_state, by_parameters = model.linearize(x, p, "aero_force_b")
    assert np.isfinite(by_state.toarray()).all() and np.isfinite(by_parameters.toarray()).all()
    assert all(np.isfinite(matrix.toarray()).all() for matrix in model.linearize(x, p))
    dx = np.zeros_like(x)
    model.part(dx, "x.vel")[:] = np.random.default_rng(2).standard_normal(model.shape("x.vel"))
    ahead, behind = (model.evaluate(x + sign * 1e-4 * dx, p, "aero_force_b")["aero_force_b"]
                     for sign in (1, -1))
    np.testing.assert_allclose(by_state @ dx, (ahead - behind).ravel() / 2e-4, atol=1e-2)


@pytest.mark.parametrize("aero_mode", ["continuous", "direct"])
def test_the_wake_of_a_wing_comes_in_with_its_inflow_without_a_jump_or_a_kink(aero_mode):
    model = v3_in((1.0, 0.0, 0.0), aero_mode)
    x = model.state()
    gust = np.zeros_like(model.parameters())
    model.part(gust, "p.wind_ground")[:] = [1.0, 0, 0]

    def moved(speed):
        """The rate in a wind of `speed` and how it changes with the wind."""
        p = model.parameters(wind_ground=np.array([speed, 0, 0]))
        return model.rate(x, p), model.linearize(x, p)[1] @ gust

    for edge in (0.25, 0.5):
        (below, slope_below), (above, slope_above) = (moved(edge + side) for side in (-1e-7, 1e-7))
        np.testing.assert_allclose(above, below, atol=1e-5, rtol=0)
        np.testing.assert_allclose(slope_above, slope_below, atol=1e-3, rtol=0)
    for speed in (0.3, 0.375, 0.45):
        ahead, behind = (moved(speed + step)[0] for step in (1e-5, -1e-5))
        np.testing.assert_allclose(moved(speed)[1], (ahead - behind) / 2e-5, atol=2e-2, rtol=0)


def test_the_share_of_its_wake_that_a_wing_has_rises_smoothly_with_its_inflow():
    """A wake grows with the speed of its flow, so that of one speed tells that of another."""
    turned = Rotation.from_euler("zyx", [20, -10, 5], degrees=True)
    wind = turned.apply([np.cos(np.radians(5.0)), 0.0, np.sin(np.radians(5.0))])
    model = Model(system_of_kites([ribbed_kite(turned)], [ribbed_mesh()],
                                  json.dumps(SETTINGS)), CIRCULATION)

    def induced(speed):
        p = model.parameters(wind_ground=speed * wind)
        return model.evaluate(model.state(), p, "p.induced_vel")["p.induced_vel"]

    whole = induced(0.75)
    assert np.abs(whole).max() > 0.01 and not induced(0.24).any()
    for speed, share in ((0.3125, 0.15625), (0.375, 0.5), (0.4375, 0.84375), (0.5, 1.0),
                         (0.6, 1.0), (15.0, 1.0)):
        np.testing.assert_allclose(induced(speed), share * speed / 0.75 * whole,
                                   atol=1e-8 * speed * np.abs(whole).max())


def test_in_a_light_wind_a_wing_is_loaded_by_its_polars_alone():
    turned = Rotation.from_euler("zyx", [20, -10, 5], degrees=True)
    alpha, speed, chord = np.radians(5.0), 0.2, 1.2  # between two angles of the polars
    wind = speed * np.array([np.cos(alpha), 0.0, np.sin(alpha)])
    kite = ribbed_kite(turned, chord=chord)
    settings = json.dumps({**SETTINGS, "environment": {**SETTINGS["environment"],
                                                       "wind_vec": turned.apply(wind).tolist()}})
    model = Model(system_of_kites([kite], [ribbed_mesh()], settings), CIRCULATION)
    x, p = model.state(), model.parameters()
    out = model.evaluate(x, p, "aero_force_b", "rho", "p.induced_vel")
    lift, drag, _ = np.mean([section_coefficients(np.radians(knot)) for knot in (4.0, 6.0)], 0)
    rho = out["rho"][model.names("rho").index("rib1_0"), 0]
    load = 0.5 * rho * speed**2 * chord * (RIBS[0] - RIBS[-1])
    expected = load * (lift * np.array([-np.sin(alpha), 0, np.cos(alpha)]) + drag * wind / speed)
    assert not out["p.induced_vel"].any()
    np.testing.assert_allclose(out["aero_force_b"][0], expected, rtol=1e-4, atol=1e-12)
    by_state = model.linearize(x, p, "aero_force_b")[0]
    dx = np.zeros_like(x)
    model.part(dx, "x.vel")[:] = np.random.default_rng(4).standard_normal(model.shape("x.vel"))
    ahead, behind = (model.evaluate(x + sign * 1e-6 * dx, p, "aero_force_b")["aero_force_b"]
                     for sign in (1, -1))
    expected = (ahead - behind).ravel() / 2e-6
    assert np.abs(by_state @ dx - expected).max() < 1e-5 * np.abs(expected).max()


@pytest.mark.parametrize("aero_mode", ["continuous", "direct"])
def test_a_kite_hanging_in_still_air_carries_its_weight(aero_mode):
    model = v3_in((0.0, 0.0, 0.0), aero_mode)
    p = model.parameters()
    hanging = model.reposition(model.state(), dict(elevation=-88.0, azimuth=0.0, heading=0.0))
    x, found = model.find_equilibrium(hanging, p, hold_pose=False, rtol=1e-9)
    assert found.converged
    out = model.evaluate(x, p, "tension", "mass", "elevation", "aero_force_b", "pos")
    blocks, _ = v3_kites()
    top, = (row["name"] for row in blocks["segments"]
            if blocks["winches"][0]["winch_point"] in row["points"])
    weight = 9.81 * out["mass"][model.free_points].sum()
    assert out["tension"][model.names("tension").index(top), 0] == pytest.approx(weight, rel=1e-6)
    assert out["elevation"].item() == pytest.approx(-np.pi / 2, abs=1e-6)
    assert not out["aero_force_b"].any()


def test_a_system_of_a_rigid_wing_with_stations_and_a_wing_with_flaps_reads_back_as_written():
    turned = Rotation.from_euler("xyz", [0.2, -0.1, 0.6])
    stations = [dict(name=f"rib{k}", wing="wing", twist=0.02 * k,
                     points=[f"rib{k}_0", f"rib{k}_1", f"rib{k}_te"]) for k in range(3)]
    body = dict(name="kite", pos_ENU=(turned.apply([0.3, 0, -0.2]) + [3.0, 4.0, 100.0]).tolist(),
                Q_KA2ENU=np.roll(turned.as_quat(), 1).tolist(), extra_mass=5.0,
                extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist())
    flaps = [dict(name=f"flap{k}", wing="wing", type="KINEMATIC", points=[f"rib{k}_0"],
                  flap_points=[f"rib{k}_{j}" for j in (0, 1, "te")]) for k in range(3)]
    kites = [ribbed_kite(turned, stations=stations, bodies=[body], body="kite",
                         dynamics_type="RIGID_DYNAMICS", aero_mode="linearized"),
             beside(ribbed_kite(turned, stations=flaps, heights=(0.0, 0.05)))]
    meshes = [ribbed_mesh(), mesh_again(ribbed_mesh(delta=np.array([-0.4, -0.1, 0.0, 0.3])))]
    settings = json.dumps({**SETTINGS, "environment": {**SETTINGS["environment"],
                                                       "wind_vec": [11.0, 1.5, 2.0]}})
    conditions = json.dumps({"mesh": meshes})
    system = System(json.dumps(structure_of(**together(*kites))), settings, conditions)
    system.place(dict(elevation=30.0, azimuth=20.0, heading=40.0, base_point="ground"))
    written = system.document("two kites")
    assert [row["name"] for row in rows(load(written), "wings")] == ["wing", "wing_b"]
    assert len(rows(load(written), "spanwise_stations")) == 6
    models = [Model(one, CIRCULATION) for one in (system, System(written, settings, conditions))]
    assert models[0].fields == models[1].fields
    start = [(model.state(), model.parameters()) for model in models]
    np.testing.assert_allclose(start[1][0], start[0][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(start[1][1], start[0][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(models[1].rate(*start[1]), models[0].rate(*start[0]),
                               rtol=1e-9, atol=1e-9)
    assert models[0].shape("flap_deflection")[0] == 3
    np.testing.assert_allclose(models[1].part(start[1][1], "p.station_twist")[:, 0],
                               [0.0, 0.02, 0.04])


def pressed_kites(second, contour=None, **mesh):
    """Two kites whose ribs have points along their chords, the first flying by the pressure on
    its surface and the other, smaller and of fewer panels, in the aero mode `second`; and
    their meshes."""
    surface = pressure.surface_of(*(contour or pressure.thick_contour()),
                                  **({} if contour is None else {"deltas": [0.0]}))
    ribs = dict(fractions=pressure.FRACTIONS, heights=(0, 0, 0), stations=pressure.CHORDS)
    kites = [ribbed_kite(pressure.TURNED, **ribs, aero_mode="pressure"),
             beside(ribbed_kite(pressure.TURNED, **ribs, chord=0.8, aero_mode=second))]
    return kites, [{**ribbed_mesh(**mesh), "surface": surface},
                   mesh_again({**ribbed_mesh(n_panels=4, **mesh), "surface": surface})]


IN_FRAME = pressure.TURNED.apply([12.0, 1.0, 2.0]).tolist()
"A wind [m/s] that meets the wings of `pressed_kites` from ahead and below"
RIB_LOADS = ["aero_force_b", "aero_moment_b", "force", "point_force_b", "surface_traction"]


def assert_flown_alike(whole, alones, states, fields):
    """Each kite of the model `whole` has the `fields` and the rates that it has alone, at
    its state of `states`."""
    x = put_together(whole, alones, states, "x.")
    of_alones = [alone.evaluate(state, alone.parameters(), *(set(fields) & set(alone.fields)))
                 for alone, state in zip(alones, states)]
    of_whole = whole.evaluate(x, whole.parameters(), *fields)
    for alone, of_alone in zip(alones, of_alones):
        named = [field for field in of_alone if field != "surface_traction"]
        assert_alike(whole, [alone], of_whole, [of_alone], named)
    np.testing.assert_allclose(
        of_whole["surface_traction"],
        np.vstack([of["surface_traction"] for of in of_alones if "surface_traction" in of]),
        rtol=1e-9, atol=1e-9)
    assert np.abs(of_whole["point_force_b"]).max() > 1
    assert_alike(whole, alones, whole.rate(x, whole.parameters()),
                 [alone.rate(state, alone.parameters()) for alone, state in zip(alones, states)],
                 state_fields(whole))


@pytest.mark.parametrize("second", ["pressure", "continuous"])
def test_kites_that_fly_by_the_pressure_on_them_each_load_their_own_ribs(second):
    whole, alones = models_of(*pressed_kites(second, delta=pressure.DELTA), wind=IN_FRAME)
    noise = np.random.default_rng(5)
    states = [alone.state() for alone in alones]
    for alone, state in zip(alones, states):
        alone.part(state, "x.vel")[:] += noise.standard_normal(alone.shape("x.vel"))
    assert_flown_alike(whole, alones, states, RIB_LOADS)
    assert whole.shape("surface_traction")[0] == sum(
        alone.shape("surface_traction")[0] for alone in alones[:1 + (second == "pressure")])


@pytest.mark.parametrize("second", ["pressure", "continuous"])
def test_kites_of_live_polars_each_bend_their_own_sections(second):
    kites, meshes = pressed_kites(second, contour=live_polars.symmetric_contour())
    settings = json.dumps({**SETTINGS, "environment": {**SETTINGS["environment"],
                                                       "wind_vec": IN_FRAME}})
    systems = [system_of_kites(some, of_some, settings)
               for some, of_some in (([kites[0]], [meshes[0]]), ([kites[1]], [meshes[1]]),
                                     (kites, meshes))]
    for system in systems[:1 + (second == "pressure")] + systems[2:]:
        system.use_live_polars("large")
    *alones, whole = (Model(system, CIRCULATION) for system in systems)
    states = []
    for alone, suffix, bent in zip(alones, ("", "_b"), (live_polars.BENT, (0.0, -0.02, 0.01, 0.0))):
        state = alone.state()
        for k in range(len(RIBS)):
            for j, height in zip((0, 1, 2, "te"), bent):
                row = alone.names("x.pos").index(f"rib{k}_{j}{suffix}")
                alone.part(state, "x.pos")[row] += pressure.TURNED.apply([0, 0, height])
        states.append(state)
    assert_flown_alike(whole, alones, states, RIB_LOADS)


POSES = (dict(elevation=50.0, azimuth=0.0, heading=0.0),
         dict(elevation=55.0, azimuth=8.0, heading=0.0))
"Where each of the two kites of `v3_pair` is put"


def found_in_balance(v3_pair, wind, poses, rtol=1e-9, **options):
    """The two kites of `v3_pair` in a `wind` [m/s] at the ground, each put in its pose and
    found in balance alone and together: the model of both, the state of each alone and of
    both, and the equilibria of each alone and of both."""
    whole, alones = v3_pair
    parameters = [model.parameters(wind_ground=[wind]) for model in (*alones, whole)]
    starts = [alone.reposition(alone.state(), pose, update_vel="azimuth_vel" in pose)
              for alone, pose in zip(alones, poses)]
    states, equilibria = zip(*(alone.find_equilibrium(start, p, rtol=rtol, **options)
                               for alone, start, p in zip(alones, starts, parameters)))
    x, found = whole.find_equilibrium(put_together(whole, alones, starts, "x."), parameters[-1],
                                      rtol=rtol, **options)
    assert all(one.converged for one in (*equilibria, *found))
    return whole, states, x, equilibria, found


def shapes_of(whole, alones, x, states):
    """The distances between the points of each kite in the state `x` of both, and alone."""
    return [(pdist(whole.part(x, "x.pos")[own_rows(whole, alone, "x.pos")]),
             pdist(alone.part(state, "x.pos"))) for alone, state in zip(alones, states)]


def test_two_kites_held_in_their_poses_come_to_rest_as_each_does_alone(v3_pair):
    wind = [15.51, 0, 0]
    whole, states, x, equilibria, found = found_in_balance(v3_pair, wind, POSES,
                                                           branch="attached")
    assert not whole.part(x, "x.vel").any()
    assert_alike(whole, v3_pair[1], x, states, state_fields(whole), rtol=1e-6, atol=1e-5)
    out = whole.evaluate(x, whole.parameters(wind_ground=[wind]), "elevation", "azimuth")
    np.testing.assert_allclose(np.degrees(out["elevation"].ravel()), [50.0, 55.0], atol=1.0)
    np.testing.assert_allclose(np.degrees(out["azimuth"].ravel()), [0.0, 8.0], atol=1.0)
    for alone, together in zip(equilibria, found):
        scale = np.linalg.norm(alone.moment)
        assert scale > 1e4
        np.testing.assert_allclose(together.moment, alone.moment, atol=1e-5 * scale)
        assert together.steering_moment == pytest.approx(alone.steering_moment, abs=1e-5 * scale)
    assert abs(found[0].steering_moment - found[1].steering_moment) > 50


def test_two_kites_hang_in_balance_in_still_air_as_each_does_alone(v3_pair):
    poses = (dict(elevation=-88.0, azimuth=0.0, heading=0.0),
             dict(elevation=-85.0, azimuth=30.0, heading=0.0))
    whole, states, x, equilibria, found = found_in_balance(v3_pair, [0.0, 0, 0], poses,
                                                           hold_pose=False)
    out = whole.evaluate(x, whole.parameters(wind_ground=[[0.0, 0, 0]]), "elevation")
    np.testing.assert_allclose(out["elevation"].ravel(), -np.pi / 2, atol=1e-6)
    for together, alone in shapes_of(whole, v3_pair[1], x, states):
        np.testing.assert_allclose(together, alone, atol=1e-8)
    assert len(found) == 2 and all(np.linalg.norm(one.moment) < 1e-3 for one in found)


def test_two_kites_are_found_flying_crosswind_each_about_its_own_base(v3_pair):
    circles = (dict(elevation=33.0, azimuth=0.0, heading=90.0, azimuth_vel=-4.0),
               dict(elevation=40.0, azimuth=10.0, heading=90.0, azimuth_vel=-4.0))
    whole, states, x, equilibria, found = found_in_balance(
        v3_pair, [8.0, 0, 0], circles, rtol=1e-6, flying=True, turn_rate=0.144)
    alones = v3_pair[1]
    assert_alike(whole, alones, x, states, state_fields(whole), rtol=1e-6, atol=1e-4)
    p = whole.parameters(wind_ground=[[8.0, 0, 0]])
    for k, (alone, together) in enumerate(zip(equilibria, found)):
        speed = np.linalg.norm(alone.velocity)
        assert speed > 10
        np.testing.assert_allclose(together.velocity, alone.velocity, atol=1e-4 * speed)
        assert together.steering_moment == pytest.approx(alone.steering_moment, rel=1e-3)
        assert together.sideslip == pytest.approx(alone.sideslip, abs=1e-5)
        steered = [model.part(model.steer(state, q, 7.0, **wing), "p.external_force")
                   for model, state, q, wing in
                   ((whole, x, p, dict(wing=k)),
                    (alones[k], states[k], alones[k].parameters(wind_ground=[[8.0, 0, 0]]), {}))]
        mine = own_rows(whole, alones[k], "p.external_force")
        np.testing.assert_allclose(steered[0][mine], steered[1], rtol=1e-4, atol=1e-6)
        others = np.delete(steered[0], mine, axis=0)
        assert not others.any() and steered[1].any()


def test_a_warning_of_live_polars_names_the_wing_it_is_of():
    kites, meshes = pressed_kites("pressure", contour=live_polars.symmetric_contour())
    settings = json.dumps({**SETTINGS, "environment": {**SETTINGS["environment"],
                                                       "wind_vec": IN_FRAME}})
    system = system_of_kites(kites, meshes, settings)
    system.use_live_polars("large")
    model = Model(system, CIRCULATION)
    x = model.state()
    for k in range(len(RIBS)):
        for j, bent in zip((0, 1, 2, "te"), live_polars.BENT):  # six times, of a chord of 0.8
            model.row(x, "x.pos", f"rib{k}_{j}_b")[:] += pressure.TURNED.apply(
                [0, 0, 6 * 0.8 * live_polars.CHORD * bent])
    model.start(x)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        model.fly(2, DT)
    told = [str(one.message) for one in told if "trained on" in str(one.message)]
    assert len(told) == 1 and told[0].startswith('the live polars of the wing "wing_b" are of')


TWO_KITES = Path(__file__).parent / "data" / "two_kites"
"The unlike kites as files, which the tests of the Julia package draw"


def two_kites_written():
    kites, meshes = unlike_kites()
    windy = {**SETTINGS["environment"], "wind_vec": [11.0, 1.5, 2.0]}
    settings = json.dumps({**SETTINGS, "environment": windy}, indent=1) + "\n"
    system = system_of_kites(kites, meshes, settings)
    return {"structure.yml": system.document("two kites"), "settings.json": settings,
            "conditions.json": json.dumps({"mesh": meshes}, indent=1) + "\n"}


def leaves(document):
    """The keys and values of a JSON `document`, in their order."""
    if isinstance(document, dict):
        return [leaf for key, value in document.items() for leaf in (key, *leaves(value))]
    if isinstance(document, list):
        return [leaf for item in document for leaf in leaves(item)]
    return [document]


def test_the_two_kites_on_file_are_the_unlike_ones_and_say_which_panels_are_whose():
    written = two_kites_written()
    on_file = {name: (TWO_KITES / name).read_text() for name in written}
    for name in ("settings.json", "conditions.json"):
        kept, made = (leaves(json.loads(files[name])) for files in (on_file, written))
        assert len(kept) == len(made), name
        assert all(one == other or isinstance(one, float) and one == pytest.approx(other, rel=1e-12)
                   for one, other in zip(kept, made)), name
    model, fresh = (Model(System(*files.values())) for files in (on_file, written))
    np.testing.assert_allclose(model.state(), fresh.state(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.parameters(), fresh.parameters(), rtol=1e-12, atol=1e-12)
    parts = {part: [model.wing_columns(wing, part) for wing in (0, 1)]
             for part in ("panels", "sections", "struts", "pairs")}
    assert parts == dict(panels=[range(0, 6), range(6, 10)], sections=[range(0, 7), range(7, 12)],
                         struts=[range(0, 3), range(3, 6)], pairs=[range(0, 0), range(0, 0)])
    assert model.shape("le_b")[0] == 12 and model.shape("alpha")[0] == 10
    with pytest.raises(LibraryError, match="panels, sections, struts and pairs, not ribs"):
        model.wing_columns(0, "ribs")
    with pytest.raises(LibraryError, match="no wing number 2 of 2"):
        model.wing_columns(2, "panels")
