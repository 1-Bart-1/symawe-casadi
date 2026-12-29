"""The circulation of a wing in its flow, and its loads."""

import logging

import numpy as np

from . import library
from .Panel import row_of
from .symbolic import SymbolicSections

LOOPS = {"base": library.RELAXED, "anderson": library.ANDERSON,
         "non_linear": library.NEWTON, "casadi_newton": library.NEWTON}


class Solver(SymbolicSections):
    """Solves the circulation at which each panel's lift agrees with its polar.

    Attributes:
        aerodynamic_model_type: "VSM", which takes the flow at the control points, or "LLT", at
            the aerodynamic centres.
        gamma_loop_type: "base", the relaxed iteration; "anderson", the same accelerated; or
            "casadi_newton" and "non_linear", Newton's method.
        max_iterations, allowed_error: when to stop, the latter on the largest change over the
            largest circulation.
        relaxation_factor: None for 0.8 of the largest that converges in attached flow (Li,
            Gaunaa, Pirrung and Lonbaek, TORQUE 2026, Eq. 11).
        core_radius_fraction: core of the bound vortices over their length.
        gamma_initial_distribution_type: "zero", "elliptical", "cosine" or "previous", the
            circulation this solver found last.
        is_with_viscous_drag_correction: whether the flow along the span adds friction (Gaunaa,
            Sorensen and Li 2024).
        is_aoa_corrected: whether the forces follow the flow at the aerodynamic centre (Gaunaa,
            Li and Pirrung, TORQUE 2026) instead of that at the control point.
        is_with_attached_trailed_vortex_force: whether the legs of the vortices on the wing
            carry force (the same, Sec. 3).
        is_with_artificial_viscosity, artificial_viscosity_factor: smoothing along the span past
            stall (Li et al., TORQUE 2026).
        anderson_depth, anderson_beta, anderson_max_iterations: steps mixed, share of the
            residual taken and iterations of that loop.
        anderson_fallback_to_base, newton_fallback_to_base: whether the relaxed loop follows
            where these do not converge.
        stagnation_patience, stagnation_rtol: stop where the error has not fallen by this share
            in this many iterations; 0 never does.
        newton_max_iterations, newton_pseudo_time_step: iterations of Newton's method, and the
            step it goes on with where it stalls.
        polar_interpolation: "linear" or "bspline", for the CasADi functions only.
        reference_point: the point moments are about.
        mu, rho: viscosity [Pa s] and density [kg/m^3] of the air.

    After a solve `relaxation_factor_used`, `last_iterations`, `last_stagnated`, `last_fallback`
    and `last_newton_evaluations` tell how it went.
    """

    def __init__(self, aerodynamic_model_type="VSM", max_iterations=5000, allowed_error=1e-6,
                 relaxation_factor=None, core_radius_fraction=0.05, gamma_loop_type="base",
                 gamma_initial_distribution_type="zero", is_only_f_and_gamma_output=False,
                 is_with_viscous_drag_correction=False, reference_point=None, mu=1.81e-5,
                 rho=1.225, is_aoa_corrected=True, is_with_attached_trailed_vortex_force=True,
                 is_with_artificial_viscosity=False, artificial_viscosity_factor=0.035,
                 anderson_depth=5, anderson_beta=1.0, anderson_max_iterations=1000,
                 anderson_fallback_to_base=False, stagnation_patience=0, stagnation_rtol=0.05,
                 newton_max_iterations=200, newton_fallback_to_base=True,
                 newton_pseudo_time_step=0.03, polar_interpolation="linear"):
        if polar_interpolation not in ("linear", "bspline"):
            raise ValueError("polar_interpolation must be 'linear' or 'bspline'.")
        self.aerodynamic_model_type = aerodynamic_model_type
        self.max_iterations = int(max_iterations)
        self.allowed_error = allowed_error
        self.relaxation_factor = relaxation_factor
        self.core_radius_fraction = core_radius_fraction
        self.gamma_loop_type = gamma_loop_type
        self.gamma_initial_distribution_type = gamma_initial_distribution_type
        self.is_only_f_and_gamma_output = is_only_f_and_gamma_output
        self.is_with_viscous_drag_correction = is_with_viscous_drag_correction
        self.reference_point = np.zeros(3) if reference_point is None else np.asarray(
            reference_point, float)
        if self.reference_point.shape != (3,):
            raise ValueError(
                f"reference_point must be shape (3,), got {self.reference_point.shape}")
        self.mu, self.rho = mu, rho
        self.is_aoa_corrected = is_aoa_corrected
        self.is_with_attached_trailed_vortex_force = is_with_attached_trailed_vortex_force
        self.is_with_artificial_viscosity = is_with_artificial_viscosity
        self.artificial_viscosity_factor = artificial_viscosity_factor
        self.anderson_depth = int(anderson_depth)
        self.anderson_beta = float(anderson_beta)
        self.anderson_max_iterations = int(anderson_max_iterations)
        self.anderson_fallback_to_base = bool(anderson_fallback_to_base)
        self.stagnation_patience = int(stagnation_patience)
        self.stagnation_rtol = float(stagnation_rtol)
        self.newton_max_iterations = int(newton_max_iterations)
        self.newton_fallback_to_base = bool(newton_fallback_to_base)
        self.newton_pseudo_time_step = float(newton_pseudo_time_step)
        self.polar_interpolation = polar_interpolation
        self.relaxation_factor_used = None
        self.last_stagnated = self.last_fallback = False
        self.last_iterations = self.last_newton_evaluations = 0
        self.panels = self.n_panels = self._flow = self._previous = None
        self._casadi_newton_cache, self._casadi_table_input_cache = {}, {}

    def solve(self, body_aero, gamma_distribution=None):
        """The loads of `body_aero`, by name, solved from `gamma_distribution` on where given."""
        if body_aero.va is None:
            raise ValueError("Inflow conditions are not set")
        if self.gamma_loop_type not in LOOPS:
            raise ValueError(f"Invalid gamma_loop_type {self.gamma_loop_type!r}; expected "
                             "'base', 'non_linear', 'casadi_newton' or 'anderson'.")
        self.take_flow(body_aero)
        initial = self.initial_circulation(body_aero, gamma_distribution)
        converged, gamma, alpha, speed = self.run_loops(initial)
        self._previous = body_aero.gamma_distribution = gamma
        speeds = np.linalg.norm(self.va_array, axis=1)
        results = body_aero.compute_results(
            gamma, self.rho, self.aerodynamic_model_type, self.core_radius_fraction, self.mu,
            alpha, speed, self.chord_array, self.x_airf_array, self.y_airf_array,
            self.z_airf_array, self.va_array, speeds, self.va_array / speeds[:, None],
            self.panels, self.is_only_f_and_gamma_output, self.is_with_viscous_drag_correction,
            self.reference_point, self.is_aoa_corrected,
            relative_velocity_array=self.compute_relative_velocity(gamma),
            is_with_attached_trailed_vortex_force=self.is_with_attached_trailed_vortex_force)
        results["gamma_converged"] = bool(converged)
        return results

    def take_flow(self, body_aero):
        """Set up the panels of `body_aero` in its inflow."""
        self.panels, self.n_panels = body_aero.panels, body_aero.n_panels
        row = row_of(self.panels)
        self.x_airf_array, self.y_airf_array, self.z_airf_array = row["z"], row["x"], row["y"]
        self.chord_array, self.width_array = row["chord"], row["width"]
        self.y_coords = row["control_point"][:, 1]
        self.va_array = np.array([panel.va for panel in self.panels], float)
        speeds = np.linalg.norm(self.va_array, axis=1)
        self.AIC_x, self.AIC_y, self.AIC_z = body_aero.compute_AIC_matrices(
            self.aerodynamic_model_type, self.core_radius_fraction, speeds,
            self.va_array / speeds[:, None])
        polars = library.Polars([panel.panel_polar_data for panel in self.panels])
        self._flow = library.Flow(polars, self.va_array, self.y_airf_array, self.x_airf_array,
                                  self.chord_array, self.width_array,
                                  np.array([self.AIC_x, self.AIC_y, self.AIC_z]),
                                  self.viscosity())
        self.relaxation_factor_used = (
            0.8 * self.compute_relaxation_factor_limit() if self.relaxation_factor is None
            else float(self.relaxation_factor))

    def initial_circulation(self, body_aero, given=None):
        """The circulation to solve from: that `given`, or that of the settings."""
        if given is not None:
            given = np.asarray(given, float)
            if given.shape != (self.n_panels,):
                raise ValueError("gamma_distribution must match number of panels in solve().")
            return given
        kind = self.gamma_initial_distribution_type
        if kind == "elliptical":
            return body_aero.compute_circulation_distribution_elliptical_wing()
        if kind == "cosine":
            return body_aero.compute_circulation_distribution_cosine()
        if kind not in ("previous", "zero"):
            raise ValueError("Invalid gamma_initial_distribution_type, should be either: "
                             "'previous', 'elliptical', 'cosine' or 'zero'")
        if kind == "previous" and np.shape(self._previous) == (self.n_panels,):
            return self._previous
        return np.zeros(self.n_panels)

    def run_loops(self, initial):
        """Run the loop chosen and, where it fails and may be followed, the relaxed one, which
        runs once more with less relaxation where it fails too."""
        found = self.iterate(initial)
        report = self._report
        self.last_fallback = report.loop != LOOPS[self.gamma_loop_type]
        if self.last_fallback:
            logging.info("%s did not converge; fell back to the base loop", self.gamma_loop_type)
        if report.retried:
            logging.info("Ran again with half the relaxation_factor or the stable one = %s",
                         report.relaxation)
        return found

    def gamma_loop(self, gamma_initial, extra_relaxation_factor=1.0):
        """The relaxed iteration: whether it converged, and the circulation, angle of attack
        [rad] and speed across the span of each panel."""
        return self.iterate(gamma_initial, loop=library.RELAXED, retried_above=np.inf,
                            relaxation=self.relaxation_factor_used * extra_relaxation_factor)

    def gamma_loop_anderson(self, gamma_initial):
        """As `gamma_loop`, each step mixed from the last ones (Walker and Ni 2011)."""
        return self.iterate(gamma_initial, loop=library.ANDERSON)

    def gamma_loop_casadi_newton(self, gamma_initial):
        """As `gamma_loop`, by Newton's method."""
        return self.iterate(gamma_initial, loop=library.NEWTON)

    gamma_loop_non_linear = gamma_loop_casadi_newton

    def iterate(self, gamma_initial, **settings):
        """Solve from `gamma_initial` with this solver's settings, but for those given."""
        settings = self.loop_settings(**{"relaxation": self.relaxation_factor_used, **settings})
        gamma, alpha, speed, report = self._flow.solve(settings, gamma_initial)
        self._report = report
        self.last_iterations, self.last_stagnated = report.iterations, bool(report.stagnated)
        if report.loop == library.NEWTON:
            self.last_newton_evaluations = report.evaluations
        if not report.converged:
            logging.warning("NOT Converged after %s iterations", report.iterations)
        return bool(report.converged), gamma, alpha, speed

    def loop_settings(self, **given):
        """The library's settings of the loops chosen here, but for those given."""
        loop = LOOPS[self.gamma_loop_type]
        own = dict(
            loop=loop, max_iterations=self.max_iterations,
            anderson_iterations=min(self.max_iterations, self.anderson_max_iterations),
            newton_iterations=self.newton_max_iterations, tolerance=self.allowed_error,
            relaxation=self.relaxation_factor or 0.0,
            falls_back=(self.anderson_fallback_to_base if loop == library.ANDERSON
                        else self.newton_fallback_to_base),
            at_aero_centre=self.aerodynamic_model_type == "LLT",
            patience=self.stagnation_patience, improvement=self.stagnation_rtol,
            anderson_depth=max(1, self.anderson_depth), anderson_mixing=self.anderson_beta,
            pseudo_time_step=self.newton_pseudo_time_step)
        return library.Settings(**{**own, **given})

    def wing_settings(self, moment_point):
        """The library's settings of a whole solve, with moments about a point."""
        return library.WingSettings(
            loops=self.loop_settings(), core_fraction=self.core_radius_fraction,
            stall_viscosity=self.viscosity(), rho=self.rho, viscosity=self.mu,
            moment_point=moment_point, turns_at_aero_centre=bool(self.is_aoa_corrected),
            with_leg_forces=bool(self.is_with_attached_trailed_vortex_force),
            with_span_friction=bool(self.is_with_viscous_drag_correction))

    def viscosity(self):
        """The factor of the artificial viscosity, 0 where it is off."""
        return self.artificial_viscosity_factor if self.is_with_artificial_viscosity else 0.0

    def compute_relative_velocity(self, gamma):
        """Velocity (panels, 3) at the control points with that of the circulation `gamma`."""
        return self.va_array + np.column_stack(
            [axis @ gamma for axis in (self.AIC_x, self.AIC_y, self.AIC_z)])

    def compute_aerodynamic_quantities(self, gamma):
        """Angle of attack [rad], speed across the span and lift coefficient of the panels."""
        alpha, speed = library.section_flow(self.compute_relative_velocity(gamma),
                                            self.y_airf_array, self.x_airf_array)
        return alpha, speed, self._flow.polars.coefficients(alpha)[0]

    def compute_relaxation_factor_limit(self):
        """The largest relaxation the base loop converges with in attached flow."""
        return self._flow.relaxation_limit(self.aerodynamic_model_type == "LLT")
