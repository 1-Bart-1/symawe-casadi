"""The CasADi function of the circulation's residual and its Jacobian, and what
``gamma_loop_type="casadi_newton"`` adds to the library's Newton method, tested in C++."""

import numpy as np
import pytest

casadi = pytest.importorskip("casadi")

from tests import oracle  # noqa: E402
from VSM.core.Solver import Solver  # noqa: E402
from tests.Solver.test_solver import (  # noqa: E402,F401
    _rectangular_body,
    _stalled_polar_data,
    body_aero,  # fixture (and its dependencies), re-exported for this module
    inviscid_polar_data,
    simple_wing,
)


def _numpy_residual(
    solver: Solver, gamma: np.ndarray, averaged_cl: bool = False
) -> np.ndarray:
    """R(gamma) = (I - diag(mu) L) gamma - G_raw(gamma), from the numpy loop's
    own building blocks (compute_aerodynamic_quantities + the oracle's
    viscosity), independent of the CasADi graph. ``averaged_cl`` swaps the
    polar for the two-point average 0.5 (Cl(a + d) + Cl(a - d)), d = 0.5 deg,
    which is what the loop's JACOBIAN surrogate differentiates (its slope is
    the mean of the one-sided slopes at a table corner)."""
    alpha, umag, cl = solver.compute_aerodynamic_quantities(gamma)
    if averaged_cl:
        d = np.deg2rad(0.5)
        cl = np.array(
            [
                0.5 * (panel.compute_cl(a + d) + panel.compute_cl(a - d))
                for panel, a in zip(solver.panels, alpha)
            ]
        )
    gamma_raw = 0.5 * umag * cl * solver.chord_array
    return oracle.smoothing(solver, alpha) @ gamma - gamma_raw


def _assembled_residual_and_jacobian(solver: Solver, gamma: np.ndarray):
    """Replicates the loop's evaluate(): CasADi per-panel physics + numpy
    chain rule through v_rel = va + AIC gamma."""
    fn = solver._casadi_newton_function()
    n = solver.n_panels
    av = solver.is_with_artificial_viscosity
    laplacian = oracle.laplacian(n) if av else np.zeros((n, n))
    stall = solver._panel_stall_angles() if av else np.full(n, np.inf)
    stall_neg = solver._panel_negative_stall_angles() if av else np.full(n, -np.inf)
    aic = (solver.AIC_x, solver.AIC_y, solver.AIC_z)
    v_rel = solver.va_array + np.column_stack([a @ gamma for a in aic])
    h, dh, mu = fn(
        v_rel,
        solver.x_airf_array,
        solver.y_airf_array,
        solver.z_airf_array,
        solver.chord_array,
        solver.width_array,
        stall,
        stall_neg,
        laplacian @ gamma,
    )[:3]
    h = np.asarray(h, dtype=float).ravel()
    dh = np.asarray(dh, dtype=float)
    mu = np.asarray(mu, dtype=float).ravel()
    jac = np.eye(n) - mu[:, None] * laplacian
    for k in range(3):
        jac -= dh[:, k][:, None] * aic[k]
    return gamma - h, jac


@pytest.mark.parametrize(
    "with_viscosity, angle_of_attack", [(False, 5.0), (True, 5.0), (True, 18.0)]
)
def test_casadi_newton_residual_and_jacobian_match_numpy(with_viscosity, angle_of_attack):
    """The CasADi residual equals the numpy fixed-point residual to rounding,
    and the assembled Jacobian matches central differences of it -- with
    sideslip and a yaw rate so no term is trivially zero, and post-stall so the
    viscosity block (mu, its slope, the gate) is exercised."""
    body = _rectangular_body(20, _stalled_polar_data())
    body.va_initialize(
        Umag=10.0,
        angle_of_attack=angle_of_attack,
        side_slip=4.0,
        body_rates=np.array([0.0, 0.0, 0.2]),
    )
    solver = Solver(
        gamma_loop_type="casadi_newton",
        allowed_error=1e-10,
        is_with_artificial_viscosity=with_viscosity,
    )
    res = solver.solve(body)
    assert res["gamma_converged"]
    gamma = np.asarray(res["gamma_distribution"], dtype=float)
    if with_viscosity and angle_of_attack > 15.0:
        alpha, *_ = solver.compute_aerodynamic_quantities(gamma)
        assert oracle.is_stalled(solver, alpha)  # the gate really is open

    point = 0.9 * gamma + 0.01  # off the root, so the residual is not ~0
    residual, jac = _assembled_residual_and_jacobian(solver, point)
    np.testing.assert_allclose(residual, _numpy_residual(solver, point), atol=1e-12)

    # The Jacobian differentiates the corner-averaged polar (exact slope
    # wherever the +-0.5 deg window straddles no change of slope).
    eps = 1e-6
    jac_fd = np.zeros_like(jac)
    for j in range(point.size):
        e = np.zeros(point.size)
        e[j] = eps
        jac_fd[:, j] = (
            _numpy_residual(solver, point + e, averaged_cl=True)
            - _numpy_residual(solver, point - e, averaged_cl=True)
        ) / (2.0 * eps)
    np.testing.assert_allclose(jac, jac_fd, atol=1e-7, rtol=1e-7)


def test_casadi_function_is_kept_per_polar_set(body_aero):
    """Another inflow takes the same function, other polars take another."""
    solver = Solver()

    def function_of(body):
        body.va_initialize(Umag=10.0, angle_of_attack=5.0)
        solver.solve(body)
        return solver._casadi_newton_function()

    first = function_of(body_aero)
    assert function_of(body_aero) is first
    assert function_of(_rectangular_body(4, _stalled_polar_data())) is not first


def test_casadi_panel_function_polar_outputs_match_tables():
    """The extra outputs (cl, cd, cm at alpha) are the panels' own np.interp
    lookups, and with bspline polars the averaged outputs equal the exact ones
    while linear polars average across the +-0.5 deg window."""
    body = _rectangular_body(6, _stalled_polar_data())
    body.va_initialize(Umag=10.0, angle_of_attack=7.0)
    for kind in ("linear", "bspline"):
        solver = Solver(gamma_loop_type="casadi_newton", polar_interpolation=kind)
        res = solver.solve(body)
        gamma = np.asarray(res["gamma_distribution"], dtype=float)
        fn = solver._casadi_newton_function()
        n = solver.n_panels
        aic = (solver.AIC_x, solver.AIC_y, solver.AIC_z)
        v_rel = solver.va_array + np.column_stack([a @ gamma for a in aic])
        out = fn(
            v_rel, solver.x_airf_array, solver.y_airf_array,
            solver.z_airf_array, solver.chord_array, solver.width_array,
            np.full(n, np.inf), np.full(n, -np.inf), np.zeros(n),
        )
        alpha = np.asarray(out[3]).ravel()
        cl, cd, cm = (np.asarray(o).ravel() for o in out[7:10])
        cl_avg, cd_avg, cm_avg = (np.asarray(o).ravel() for o in out[10:13])
        expected_cl = np.array([p.compute_cl(a) for p, a in zip(solver.panels, alpha)])
        expected_cd_cm = np.array([p.compute_cd_cm(a) for p, a in zip(solver.panels, alpha)])
        if kind == "linear":
            np.testing.assert_allclose(cl, expected_cl, atol=1e-12)
            np.testing.assert_allclose(cd, expected_cd_cm[:, 0], atol=1e-12)
            np.testing.assert_allclose(cm, expected_cd_cm[:, 1], atol=1e-12)
            d = np.deg2rad(0.5)
            np.testing.assert_allclose(
                cl_avg,
                [0.5 * (p.compute_cl(a + d) + p.compute_cl(a - d)) for p, a in zip(solver.panels, alpha)],
                atol=1e-12,
            )
        else:
            # Spline through the same nodes: close to, not equal to, the table.
            np.testing.assert_allclose(cl, expected_cl, atol=2e-2)
            np.testing.assert_allclose(cl_avg, cl, atol=1e-14)
            np.testing.assert_allclose(cd_avg, cd, atol=1e-14)
            np.testing.assert_allclose(cm_avg, cm, atol=1e-14)


def test_casadi_newton_rejects_non_increasing_polar_grid():
    body = _rectangular_body(4, _stalled_polar_data())
    body.va_initialize(Umag=10.0, angle_of_attack=5.0)
    solver = Solver(gamma_loop_type="casadi_newton")
    solver.solve(body)  # populates panels
    bad = [np.array([0.0, 0.1, 0.1, 0.2])] * 4
    with pytest.raises(ValueError, match="strictly increasing"):
        solver._build_casadi_newton_function(bad, [np.zeros(4)] * 4, [np.zeros(4)] * 4, [np.zeros(4)] * 4)


def test_casadi_newton_fallback_to_base_flag(body_aero):
    """When the Newton attempt fails, here for want of an iteration, the base loop
    runs after it (flag on, default) or the unconverged result is returned (flag
    off), and the diagnostic ``last_fallback`` says which happened."""
    body_aero.va_initialize(Umag=10.0, angle_of_attack=5.0)
    solver = Solver(
        gamma_loop_type="casadi_newton", allowed_error=1e-8, newton_max_iterations=0
    )
    res = solver.solve(body_aero)
    assert res["gamma_converged"]
    assert solver.last_fallback

    body_aero.va_initialize(Umag=10.0, angle_of_attack=5.0)
    solver_nofb = Solver(
        gamma_loop_type="casadi_newton",
        allowed_error=1e-8,
        newton_max_iterations=0,
        newton_fallback_to_base=False,
    )
    res = solver_nofb.solve(body_aero)
    assert not res["gamma_converged"]
    assert not solver_nofb.last_fallback
