"""Laws of one's own: the library of `examples/own_laws`, built as a user builds it."""

import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from filelock import FileLock
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from conftest import SETTINGS, at_rest, ribbed_mesh, ribbed_wing, system_of
from symawe_casadi import LibraryError, Model, System, cmake_dir, load_laws
from symawe_casadi.library import LIBRARY_KIND, library
from symawe_casadi.system import read_text
from test_linearized_wing import moving_state, rigid_model
from test_rigid_wing import HIGH, TURNED, wing_of
from v3_run import logged_state, read_flight, run_file

ROOT = Path(__file__).parents[1]
V3 = ROOT / "tests" / "data" / "v3"
G, MASS, LENGTH, STIFFNESS, DAMPING = 9.81, 10.0, 2.0, 2e4, 300.0
RADIUS, INERTIA, GAIN = 0.1, 0.05, 0.5
TIGHT = 1e-10
STIFFENING = dict(density=0.0, stiffness=STIFFNESS, cubic_stiffness=4e7)
SLENDER = dict(mode="slender", area=12.0, lift_slope=5.0, drag_coeff=0.1)


@pytest.fixture(scope="session", autouse=True)
def own_laws():
    """The library of the example, built in `build/own_laws` with the CMake package that the
    Python package holds, and loaded."""
    build = ROOT / "build" / "own_laws"
    build.mkdir(parents=True, exist_ok=True)
    with FileLock(build / "lock"):
        for arguments in (["-S", ROOT / "examples" / "own_laws", "-B", build,
                           f"-Dsymawe_casadi_DIR={cmake_dir()}"], ["--build", build]):
            subprocess.run(["cmake", *arguments], check=True)
    load_laws(build / f"libown_laws.{LIBRARY_KIND}")
    return ctypes.CDLL(str(build / f"libown_laws.{LIBRARY_KIND}"))


def hung(law, parameters, stretch=1.01, winch=None):
    """A mass on a line of a `law` without weight or drag, hanging from a `winch` if any."""
    blocks = {}
    if winch:
        blocks = dict(tethers=[dict(name="line", segments=["line"])],
                      winches=[dict(name="winch", tethers=["line"], winch_point="top",
                                    drum_radius=RADIUS, inertia_total=INERTIA, **winch)])
    return system_of(
        materials=[dict(name="rope", law=law, parameters=parameters)],
        points=[dict(name="top", fixed=True, pos_ENU=[0, 0, 0]),
                dict(name="mass", pos_ENU=[0, 0, -stretch * LENGTH], extra_mass=MASS)],
        segments=[dict(name="line", points=["top", "mass"], rest_length=LENGTH, diameter=0.004,
                       material="rope", unit_damping=DAMPING, drag_coeff=0.0,
                       compression_frac=1.0, compression_damping_frac=1.0)],
        **blocks)


def linear(stiffness=STIFFNESS):
    """The parameters of a linear material of a line of this `stiffness` [N] per strain."""
    return dict(density=0.0, youngs_modulus=stiffness / (np.pi / 4 * 0.004**2))


def flown(system, duration=1.0, steps=20, **parameters):
    """The states of a system's model after each of some steps, at a tight tolerance."""
    model = Model(system)
    model.start(model.state(), TIGHT, TIGHT)
    return model, model.fly([model.parameters(**parameters)] * steps, duration / steps)


def test_a_winch_law_that_is_the_torque_winch_flies_the_same_flight():
    flights = [flown(hung("linear", linear(), winch=dict(dynamics=dict(model=law))), torque=-5.0)
               for law in ("TorqueWinch", "PlainTorqueWinch")]
    (model, built_in), (_, own) = flights
    assert model.part(built_in[-1], "x.tether_len")[0, 0] > LENGTH + 1.0
    np.testing.assert_allclose(own, built_in, rtol=1e-9, atol=1e-9)


def test_the_v3_kite_flies_the_same_on_a_winch_law_that_is_the_torque_winch():
    structure = read_text(V3 / "v3_structure.yml").decode()
    conditions = json.loads(read_text(run_file(V3, "v3_conditions.json")))
    conditions["winch_brake"] = [False]
    flight, rates, states = read_flight(V3), [], []
    for law in ("TorqueWinch", "PlainTorqueWinch"):
        model = Model(System(structure.replace("model: TorqueWinch", f"model: {law}"),
                             read_text(V3 / "v3_settings.yml"), json.dumps(conditions)))
        x, p = logged_state(model, flight, 60), model.parameters(torque=-200.0)
        rates.append(model.rate(x, p))
        model.start(x, 1e-8, 1e-8)
        states.append(model.fly([p] * 4, 0.05))
    reeled = model.part(states[0][-1] - states[0][0], "x.tether_len")[0, 0]
    assert abs(reeled) > 1e-3
    np.testing.assert_allclose(rates[1], rates[0], rtol=1e-12, atol=1e-12 * abs(rates[0]).max())
    # the circulation is iterated to 1e-6, which lets rounding grow to that
    np.testing.assert_allclose(states[1], states[0], rtol=1e-5, atol=1e-5)


def generator_rates(_, state):
    """The mass under a winch whose generator brakes: height and speed of the mass, rest length
    of the line and reel-out speed."""
    height, speed, rest_length, reel_vel = state
    ratio, stretched = RADIUS, -height
    tension = (STIFFNESS * (stretched - rest_length) + DAMPING * (-speed - reel_vel)) / rest_length
    motor_torque = -GAIN * reel_vel / ratio + ratio * abs(tension)
    return [speed, tension / MASS - G, reel_vel, ratio * motor_torque / INERTIA]


def test_a_winch_law_of_ones_own_flies_as_its_equation_integrated_apart():
    dynamics = dict(model="GeneratorWinch", generator_gain=GAIN)
    model, states = flown(hung("linear", linear(), winch=dict(dynamics=dynamics)))
    apart = solve_ivp(generator_rates, (0, 1.0), [-1.01 * LENGTH, 0, LENGTH, 0], rtol=1e-11,
                      atol=1e-11, method="Radau").y[:, -1]
    ours = [model.part(states[-1], field)[0, axis] for field, axis in
            (("x.pos", 2), ("x.vel", 2), ("x.tether_len", 0), ("x.winch_vel", 0))]
    assert apart[2] > LENGTH + 0.5
    np.testing.assert_allclose(ours, apart, rtol=1e-6, atol=1e-7)
    assert apart[3] == pytest.approx(RADIUS**2 * MASS * G / GAIN, rel=0.05)


LAG, TORQUE, STARTED = 0.2, -5.0, -1.0


def lagged(lag=LAG, **more):
    """A mass on a line from a winch whose motor torque lags, starting at `STARTED`."""
    dynamics = dict(model="LaggedWinch", motor_lag=lag, motor_torque=STARTED)
    return hung("linear", linear(), winch=dict(dynamics=dynamics, **more))


def lagged_rates(_, state):
    """`generator_rates` of a winch without generator whose motor torque lags, the last state."""
    height, speed, rest_length, reel_vel, motor_torque = state
    tension = (STIFFNESS * (-height - rest_length) + DAMPING * (-speed - reel_vel)) / rest_length
    return [speed, tension / MASS - G, reel_vel,
            RADIUS * (motor_torque + RADIUS * abs(tension)) / INERTIA,
            (TORQUE - motor_torque) / LAG]


LAGGED_STATES = (("x.pos", 2), ("x.vel", 2), ("x.tether_len", 0), ("x.winch_vel", 0),
                 ("x.winch_motor_torque", 0))


def test_a_winch_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart():
    model, states = flown(lagged(), torque=TORQUE)
    assert model.names("x.winch_motor_torque") == ["winch"]
    assert model.part(model.state(), "x.winch_motor_torque")[0, 0] == STARTED
    apart = solve_ivp(lagged_rates, (0, 1.0), [-1.01 * LENGTH, 0, LENGTH, 0, STARTED], rtol=1e-11,
                      atol=1e-11, method="Radau").y[:, -1]
    ours = [model.part(states[-1], field)[0, axis] for field, axis in LAGGED_STATES]
    assert apart[4] == pytest.approx(TORQUE + (STARTED - TORQUE) * np.exp(-1 / LAG), rel=1e-9)
    np.testing.assert_allclose(ours, apart, rtol=1e-6, atol=1e-7)


def test_a_winch_whose_lag_goes_to_zero_flies_as_the_torque_winch():
    torque = hung("linear", linear(), winch=dict(dynamics=dict(model="TorqueWinch")))
    model, built_in = flown(torque, torque=TORQUE)
    gaps = []
    for lag in (1e-2, 1e-3, 1e-4):
        own, states = flown(lagged(lag), torque=TORQUE)
        gaps.append(max(abs(own.part(states[-1], field)[0, axis]
                            - model.part(built_in[-1], field)[0, axis])
                        for field, axis in LAGGED_STATES[:-1]))
    assert gaps[0] > 1e-3
    np.testing.assert_allclose(np.divide(gaps[1:], gaps[:-1]), 0.1, rtol=0.1)


def test_a_state_of_a_law_is_a_property_has_derivatives_is_found_at_rest_and_is_saved(tmp_path):
    system = lagged(brake=True)
    assert system.winches[0].motor_torque == STARTED
    assert "motor_torque" in dir(system.winches[0]) and "motor_lag" in dir(system.winches[0])
    system.winches[0].motor_torque = 2 * STARTED
    model = Model(system)
    assert model.system.winches[0].motor_torque == 2 * STARTED
    x, p = model.state(), model.parameters(torque=TORQUE)
    states = np.arange(model.n_states)
    motor, speed = (model.part(states, field)[0, 0]
                    for field in ("x.winch_motor_torque", "x.winch_vel"))
    by_state = model.linearize(x, model.parameters(winch_brake=0.0))[0]
    assert by_state[motor, motor] == pytest.approx(-1 / LAG)
    assert by_state[speed, motor] == pytest.approx(RADIUS / INERTIA)
    found, how = model.find_equilibrium(x, p, hold_pose=False)
    assert how.converged
    assert found[motor] == pytest.approx(TORQUE, rel=1e-12)
    np.testing.assert_allclose(model.rate(found, p), 0, atol=1e-6)
    model.save_state(tmp_path / "state.json", found, p)
    assert json.loads((tmp_path / "state.json").read_text())["x.winch_motor_torque"] == {
        "names": ["winch"], "numbers": [[found[motor]]]}
    np.testing.assert_array_equal(model.load_state(tmp_path / "state.json")[0], found)


def test_a_line_law_that_is_the_table_law_flies_the_same_flight():
    table = dict(density=0.0, strain=[0.0, 0.1], force=[0.0, 0.1 * STIFFNESS])
    own = dict(density=0.0, stiffness=STIFFNESS)
    (_, of_table), (_, of_own) = (flown(hung(law, parameters, stretch=0.99))
                                  for law, parameters in (("force_over_strain", table),
                                                          ("straight", own)))
    assert np.ptp(of_table[:, 2]) > 0.01
    np.testing.assert_allclose(of_own, of_table, rtol=1e-9, atol=1e-10)


def stiffening_force(strain):
    return STIFFENING["stiffness"] * strain + STIFFENING["cubic_stiffness"] * strain**3


def stiffening_rates(_, state):
    height, speed = state
    tension = stiffening_force(-height / LENGTH - 1) - DAMPING / LENGTH * speed
    return [speed, tension / MASS - G]


def test_a_line_law_of_ones_own_flies_as_its_equation_integrated_apart():
    model, states = flown(hung("stiffening", STIFFENING, stretch=1.03), duration=0.5)
    apart = solve_ivp(stiffening_rates, (0, 0.5), [-1.03 * LENGTH, 0], rtol=1e-11, atol=1e-11,
                      method="Radau").y[:, -1]
    ours = [model.part(states[-1], "x.pos")[0, 2], model.part(states[-1], "x.vel")[0, 2]]
    assert abs(ours[0] + 1.03 * LENGTH) > 1e-3
    np.testing.assert_allclose(ours, apart, rtol=1e-7, atol=1e-8)
    table = dict(density=0.0, strain=[0.0, 0.1], force=[0.0, 0.1 * STIFFNESS])
    _, of_table = flown(hung("force_over_strain", table, stretch=1.03), duration=0.5)
    assert abs(model.part(of_table[-1], "x.pos")[0, 2] - ours[0]) > 1e-4


RELAXING = dict(density=0.0, stiffness=STIFFNESS, branch_stiffness=3e4, relaxation_time=0.1,
                creep=0.02)


def relaxing_rates(_, state):
    """The mass on a line with a spring in a row with a dashpot beside its spring: height and
    speed of the mass and the strain `creep` of the dashpot."""
    height, speed, creep = state
    strain = -height / LENGTH - 1
    force = RELAXING["stiffness"] * strain + RELAXING["branch_stiffness"] * (strain - creep)
    return [speed, (force - DAMPING / LENGTH * speed) / MASS - G,
            (strain - creep) / RELAXING["relaxation_time"]]


def test_a_line_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart():
    model, states = flown(hung("relaxing", RELAXING, stretch=1.03), duration=0.5)
    assert model.names("x.creep") == ["line"]
    assert model.part(model.state(), "x.creep")[0, 0] == RELAXING["creep"]
    apart = solve_ivp(relaxing_rates, (0, 0.5), [-1.03 * LENGTH, 0, RELAXING["creep"]],
                      rtol=1e-11, atol=1e-11, method="Radau").y[:, -1]
    ours = [model.part(states[-1], field)[0, axis]
            for field, axis in (("x.pos", 2), ("x.vel", 2), ("x.creep", 0))]
    assert abs(apart[2] - RELAXING["creep"]) > 1e-3
    np.testing.assert_allclose(ours, apart, rtol=1e-7, atol=1e-8)


def test_a_mass_hangs_where_a_line_law_of_ones_own_gives_its_weight():
    model = Model(hung("stiffening", STIFFENING))
    strain = brentq(lambda strain: stiffening_force(strain) - MASS * G, 0, 0.1)
    height = model.part(at_rest(model, model.parameters()), "x.pos")[0, 2]
    assert height == pytest.approx(-LENGTH * (1 + strain), rel=1e-9)


def test_a_number_of_a_law_changes_in_place_and_has_its_derivative():
    system = hung("stiffening", STIFFENING,
                  winch=dict(dynamics=dict(model="GeneratorWinch", generator_gain=GAIN)))
    assert system.winches[0].generator_gain == GAIN
    assert system.segments[0].cubic_stiffness == STIFFENING["cubic_stiffness"]
    model = Model(system)
    x = model.state(winch_vel=0.3)

    def acceleration():
        return model.evaluate(x, None, "d.winch_vel")["d.winch_vel"][0, 0]

    before = acceleration()
    model.system.winches[0].generator_gain = 2 * GAIN
    assert acceleration() - before == pytest.approx(-GAIN * 0.3 / INERTIA)
    by_parameters = model.linearize(x, None)[1]
    states, parameters = np.arange(model.n_states), np.arange(model.n_parameters)
    gain = model.part(parameters, "p.winch_generator_gain")[0, 0]
    cubic = model.part(parameters, "p.cubic_stiffness")[0, 0]
    assert by_parameters[model.part(states, "x.winch_vel")[0, 0], gain] \
        == pytest.approx(-0.3 / INERTIA)
    assert by_parameters[model.part(states, "x.vel")[0, 2], cubic] == pytest.approx(0.01**3 / MASS)
    np.testing.assert_array_equal(model.rate(x), model.right_hand_side().rate(0, x))


def test_a_number_of_a_law_is_none_of_a_component_that_follows_another():
    system = hung("linear", linear(), winch=dict(dynamics=dict(model="TorqueWinch")))
    for held in (system, Model(system).system):
        with pytest.raises(AttributeError, match="winches have no generator_gain, except those"):
            held.winches[0].generator_gain = 1.0
        with pytest.raises(AttributeError, match="segments have no cubic_stiffness, except"):
            held.segments[0].cubic_stiffness


def test_a_tube_law_of_ones_own_loads_its_bodies():
    stiffness, damping, apart, speed = 400.0, 30.0, np.array([0.3, 0.0, 1.2]), 0.5
    bodies = [dict(name=name, pos_ENU=pos, Q_KA2ENU=[1.0, 0, 0, 0], extra_mass=2.0,
                   extra_inertia_KA=np.eye(3).tolist())
              for name, pos in (("low", [0.0, 0.0, 0.0]), ("high", apart.tolist()))]
    system = system_of(bodies=bodies, tubes=[dict(
        name="tie", bodies=["low", "high"], EA=1.0, GA=1.0, GJ=1.0, EIy=1.0, EIz=1.0,
        model=dict(model="tie", tie_stiffness=stiffness, tie_damping=damping))])
    model = Model(system)
    x = model.state(body_vel=np.array([[0, 0, 0], [0, 0, speed]]))
    force = model.evaluate(x, None, "body_force")["body_force"]
    expected = stiffness * apart + damping * np.array([0, 0, speed])
    np.testing.assert_allclose(force - force.mean(axis=0), [expected, -expected], rtol=1e-12)
    assert model.system.tubes[0].tie_stiffness == stiffness


TIE = dict(tie_stiffness=400.0, tie_damping=3.0, tie_relaxation=0.1, tie_creep=[0.1, 0.0, 0.3])
TIED_MASS, TIED_APART = 2.0, np.array([0.3, 0.0, 1.2])


def tie_rates(_, state):
    """Two equal masses tied by a spring whose rest offset `creep` follows their offset: the
    offset of the second from the first, its rate and the creep."""
    offset, speed, creep = state.reshape(3, 3)
    force = TIE["tie_stiffness"] * (offset - creep) + TIE["tie_damping"] * speed
    return np.concatenate([speed, -2 * force / TIED_MASS, (offset - creep) / TIE["tie_relaxation"]])


def test_a_tube_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart():
    bodies = [dict(name=name, pos_ENU=pos, Q_KA2ENU=[1.0, 0, 0, 0], extra_mass=TIED_MASS,
                   extra_inertia_KA=np.eye(3).tolist())
              for name, pos in (("low", [0.0, 0.0, 0.0]), ("high", TIED_APART.tolist()))]
    model, states = flown(system_of(bodies=bodies, tubes=[dict(
        name="tie", bodies=["low", "high"], EA=1.0, GA=1.0, GJ=1.0, EIy=1.0, EIz=1.0,
        model=dict(model="relaxing_tie", **TIE))]), duration=0.5)
    assert model.names("x.tube_tie_creep") == ["tie"]
    np.testing.assert_array_equal(model.part(model.state(), "x.tube_tie_creep"), [TIE["tie_creep"]])
    apart = solve_ivp(tie_rates, (0, 0.5), [*TIED_APART, 0, 0, 0, *TIE["tie_creep"]], rtol=1e-11,
                      atol=1e-11, method="Radau").y[:, -1].reshape(3, 3)
    ours = [*(np.diff(model.part(states[-1], field), axis=0)[0]
              for field in ("x.body_pos", "x.body_vel")),
            model.part(states[-1], "x.tube_tie_creep")[0]]
    assert abs(apart[2] - TIE["tie_creep"]).max() > 0.05
    np.testing.assert_allclose(ours, apart, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(model.part(states[-1], "x.body_pos").mean(axis=0),
                               TIED_APART / 2 - [0, 0, G * 0.5**2 / 2], rtol=1e-9)


def slender_force(inflow, rho, lift_slope=SLENDER["lift_slope"], alpha=None):
    """The force of the air on the example's slender wing, in its frame, at the angle of attack
    of the `inflow` unless another `alpha` is given."""
    speed, across = np.linalg.norm(inflow), np.cross(inflow, [0, 1, 0])
    alpha = np.arctan2(inflow[2], inflow[0]) if alpha is None else alpha
    lift = lift_slope * alpha * across / np.linalg.norm(across)
    return 0.5 * rho * SLENDER["area"] * speed**2 * (lift + SLENDER["drag_coeff"] * inflow / speed)


def test_an_aero_law_of_ones_own_loads_a_rigid_wing_as_a_whole():
    system = wing_of(wind=(9.0, 2.0, 1.0), aero_mode=SLENDER)
    velocity = np.array([[1.0, -2.0, 0.5]])
    for one in (system, System(system.document("slender"), json.dumps(SETTINGS))):
        model, still = Model(one), Model(wing_of(wind=(9.0, 2.0, 1.0)))
        fields = ("aero_force_b", "aero_moment_b", "body_force", "wing_air", "wing_rho")
        out = model.evaluate(model.state(body_vel=velocity), None, *fields)
        inflow, rho = TURNED.inv().apply(out["wing_air"][0] - velocity[0]), out["wing_rho"][0, 0]
        force = slender_force(inflow, rho)
        assert np.linalg.norm(force) > 100.0
        np.testing.assert_allclose(out["aero_force_b"][0], force, rtol=1e-12)
        np.testing.assert_array_equal(out["aero_moment_b"], 0.0)
        unloaded = still.evaluate(still.state(body_vel=velocity), None, "body_force")
        np.testing.assert_allclose(out["body_force"] - unloaded["body_force"],
                                   [TURNED.apply(force)], rtol=1e-9)
    model.system.wing.lift_slope = 2.0
    out = model.evaluate(model.state(body_vel=velocity), None, "aero_force_b")
    np.testing.assert_allclose(out["aero_force_b"][0], slender_force(inflow, rho, 2.0), rtol=1e-12)


LAGGING = {**SLENDER, "mode": "lagging", "alpha_lag": 0.2, "felt_alpha": 0.05}
WING_MASS = 5.0


def lone_wing():
    """A rigid wing of the example's lagging law that is a body alone, whose turning nothing
    damps, in still air."""
    return system_of(
        bodies=[dict(name="kite", pos_ENU=HIGH.tolist(), extra_mass=WING_MASS,
                     Q_KA2ENU=np.roll(TURNED.as_quat(), 1).tolist(),
                     extra_inertia_KA=np.diag([4.0, 2.0, 5.0]).tolist())],
        wings=[dict(name="wing", body="kite", dynamics_type="RIGID_DYNAMICS", aero_mode=LAGGING,
                    angular_damping=0.0)])


def lagging_rates(_, state, rho_of):
    """The wing falling without turning through still air of a density `rho_of` its height:
    its position, its velocity and the angle of attack that its lift follows."""
    velocity, felt = state[3:6], state[6]
    inflow = TURNED.inv().apply(-velocity)
    force = TURNED.apply(slender_force(inflow, rho_of(state[2]), alpha=felt))
    return [*velocity, *(force / WING_MASS - [0, 0, G]),
            (np.arctan2(inflow[2], inflow[0]) - felt) / LAGGING["alpha_lag"]]


def test_an_aero_law_with_a_state_of_its_own_flies_as_its_equations_integrated_apart():
    model = Model(lone_wing())
    assert model.names("x.wing_felt_alpha") == ["wing"]
    assert model.part(model.state(), "x.wing_felt_alpha")[0, 0] == LAGGING["felt_alpha"]
    velocity = -TURNED.apply([12.0, 0.5, 1.5])
    x = model.state(body_vel=[velocity])
    # the air's density is the library's, taken as a line over the few metres of the flight
    heights = HIGH[2] + np.array([-3.0, 3.0])
    rho = [model.evaluate(model.state(body_pos=[[*HIGH[:2], height]]), None,
                          "wing_rho")["wing_rho"][0, 0] for height in heights]
    model.start(x, TIGHT, TIGHT)
    last = model.fly([model.parameters()] * 20, 0.2 / 20)[-1]
    apart = solve_ivp(lagging_rates, (0, 0.2), [*HIGH, *velocity, LAGGING["felt_alpha"]],
                      args=(lambda height: np.interp(height, heights, rho),), rtol=1e-11,
                      atol=1e-11, method="Radau").y[:, -1]
    ours = [*model.part(last, "x.body_pos")[0], *model.part(last, "x.body_vel")[0],
            model.part(last, "x.wing_felt_alpha")[0, 0]]
    assert abs(apart[6] - LAGGING["felt_alpha"]) > 0.05 and abs(apart[2] - HIGH[2]) < 3.0
    np.testing.assert_array_equal(model.part(last, "x.body_quat"), model.part(x, "x.body_quat"))
    np.testing.assert_allclose(ours, apart, rtol=1e-6, atol=1e-7)


def v3_by(aero_mode):
    """The V3 kite whose wing flies by an `aero_mode`."""
    conditions = json.loads(read_text(run_file(V3, "v3_conditions.json")))
    conditions["aero_mode"] = aero_mode
    return System(read_text(V3 / "v3_structure.yml"), read_text(V3 / "v3_settings.yml"),
                  json.dumps(conditions))


def test_the_v3_kite_flies_the_same_on_a_panel_law_that_is_the_librarys_polars():
    own_mode = dict(mode="direct", panel_law="polars", lift_gain=1.0)
    flight, rates, states = read_flight(V3), [], []
    for model in (Model(v3_by("direct")), Model(v3_by(own_mode))):
        x = logged_state(model, flight, 60)
        rates.append(model.rate(x))
        model.start(x, 1e-8, 1e-8)
        states.append(model.fly([model.parameters()] * 4, 0.05))
    assert abs(states[0][-1] - states[0][0]).max() > 0.1
    np.testing.assert_allclose(rates[1], rates[0], rtol=1e-12, atol=1e-12 * abs(rates[0]).max())
    # the circulation is iterated to 1e-6, which lets rounding grow to that
    np.testing.assert_allclose(states[1], states[0], rtol=1e-5, atol=1e-5)
    assert model.system.wing.lift_gain == 1.0 and "lift_gain" in dir(model.system.wing)
    x = logged_state(model, flight, 60)
    lift = model.evaluate(x, None, "aero_force_b")["aero_force_b"][0]
    model.system.wing.lift_gain = 0.5
    less = model.evaluate(x, None, "aero_force_b")["aero_force_b"][0]
    assert 0.5 < np.linalg.norm(less) / np.linalg.norm(lift) < 0.75
    written = System(v3_by(own_mode).document("v3"), read_text(V3 / "v3_settings.yml"))
    assert written.wing.lift_gain == 1.0


@pytest.mark.parametrize("mode", ["continuous", "direct", "linearized"])
def test_a_panel_law_twists_the_stations_of_a_rigid_wing_as_the_librarys_polars_do(mode):
    twists = []
    for aero_mode in (mode, dict(mode=mode, panel_law="polars", lift_gain=1.0),
                      dict(mode=mode, panel_law="polars", lift_gain=1.3)):
        model = rigid_model(aero_mode)
        twists.append(model.part(model.rate(moving_state(model)), "x.station_twist_vel")[0])
    assert abs(twists[0]).min() > 0.1
    np.testing.assert_allclose(twists[1], twists[0], rtol=1e-11)
    assert abs(twists[2] - twists[0]).min() > 0.01 * abs(twists[0]).max()


def test_a_panel_law_is_refused_where_no_panels_follow_polars():
    with pytest.raises(LibraryError, match="panel_law is given for the mode pressure"):
        v3_by(dict(mode="pressure", panel_law="polars", lift_gain=1.0))
    with pytest.raises(LibraryError, match="lift_gain is missing"):
        v3_by(dict(mode="continuous", panel_law="polars"))


def test_an_aero_law_is_refused_for_a_wing_of_points():
    with pytest.raises(LibraryError, match="the aero law slender .* needs a rigid wing"):
        ribbed_wing(TURNED, ribbed_mesh(), aero_mode=SLENDER)
    with pytest.raises(LibraryError, match="aero_mode mode is gliding, none of .*slender"):
        wing_of(aero_mode=dict(mode="gliding"))


@pytest.mark.parametrize("blocks, message", [
    (dict(law="woven", parameters=dict(density=0.0)),
     "law is woven, none of the line laws .*force_over_strain.*not loaded"),
    (dict(law="stiffening", parameters=dict(density=0.0, stiffness=1.0)),
     "cubic_stiffness is missing"),
    (dict(law="straight", parameters=dict(density=0.0, stiffness=1.0, cubic_stiffness=2.0)),
     "cubic_stiffness is no number of the law straight"),
    (dict(law="linear", parameters=linear(), winch=dict(dynamics=dict(model="GeneratorWinch"))),
     "generator_gain is missing"),
    (dict(law="linear", parameters=linear(),
          winch=dict(dynamics=dict(model="SailWinch", generator_gain=1.0))),
     "model is SailWinch, none of the winch laws .*TorqueWinch.*GeneratorWinch.*not loaded")])
def test_a_law_that_no_loaded_library_has_or_whose_numbers_are_not_given_is_refused(
        blocks, message):
    with pytest.raises(LibraryError, match=message):
        hung(**blocks)


class Law(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_char_p), ("name", ctypes.c_char_p), ("kernel", ctypes.c_void_p)]


def listed_kernel(own_laws, law):
    """The address of the kernel that the library of the example lists as `law`."""
    listed = (Law * 12).in_dll(own_laws, "symawe_laws")
    return next(entry.kernel for entry in listed if entry.name == law.encode())


@pytest.mark.parametrize("kind, name, listed, message", [
    ("winch", "Line", "straight", "cannot be the winch law Line: it has no output acc of 1"),
    ("winch", "GeneratorWinch", "PlainTorqueWinch", "there is a winch law GeneratorWinch"),
    ("sail", "Line", "straight",
     "there are no laws of a sail, only of a winch, line, tube, aero, panel")])
def test_a_kernel_that_is_no_law_of_its_kind_is_refused(own_laws, kind, name, listed, message):
    address = listed_kernel(own_laws, listed)
    laws = (Law * 2)(Law(kind.encode(), name.encode(), address), Law())
    with pytest.raises(LibraryError, match=message):
        library.symawe_add_laws(laws)
