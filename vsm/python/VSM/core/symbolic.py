"""The section physics of the solver as CasADi graphs, for a caller that builds its own."""

import hashlib

import numpy as np

from . import panel_kernels

SLOPE_STEP = np.deg2rad(0.5)
KEPT = 32


class SymbolicSections:
    """The parts of `Solver` that build CasADi functions of the panels last solved. They need
    the optional package `casadi`."""

    def casadi_panel_force_function(self, table_inputs=False):
        """Function of the forces of the panels, without those on the legs and the friction of
        spanwise flow.

        From `v_rel` and `v_qc` (n, 3), the velocities at the control point and at the
        aerodynamic centre, `x_airf`, `y_airf`, `z_airf`, `chord`, `width` and `rho` to `force`
        [N], `moment_local` [N m], `alpha`, `alpha_dir`, `umag`, `cl`, `cd` and `cm`. With
        `table_inputs` the polars are inputs too, `casadi_polar_table_inputs`.
        """
        return self._kept_function("panel_forces", self._build_casadi_panel_force_function,
                                   table_inputs)

    def casadi_polar_table_inputs(self):
        """The polars of the panels as the inputs `cl_table`, `cd_table` and `cm_table`,
        (panels, angles) each."""
        tables = self._polar_tables()
        self._check_table_inputs_supported(tables[0])
        return dict(zip(("cl_table", "cd_table", "cm_table"), map(np.vstack, tables[1:])))

    def casadi_stall_angle_inputs(self):
        """The angles [rad] beyond which a panel is stalled, as inputs of the residual."""
        if not self.is_with_artificial_viscosity:
            return {"stall_angles": np.full(self.n_panels, np.inf),
                    "stall_angles_neg": np.full(self.n_panels, -np.inf)}
        return {"stall_angles": self._panel_stall_angles(),
                "stall_angles_neg": self._panel_negative_stall_angles()}

    def _panel_stall_angles(self):
        return np.array([first_peak(angles, lift)
                         for angles, lift, *_ in zip(*self._polar_tables())])

    def _panel_negative_stall_angles(self):
        return np.array([-first_peak(-angles[::-1], -lift[::-1])
                         for angles, lift, *_ in zip(*self._polar_tables())])

    def _casadi_newton_function(self, table_inputs=False):
        """Function of what each panel adds to the balance of the circulation, `gamma - h = 0`."""
        return self._kept_function("newton", self._build_casadi_newton_function, table_inputs)

    def _polar_tables(self):
        """The angles, lift, drag and moment coefficients, each a list with one per panel."""
        tables = [np.asarray(panel.panel_polar_data, float) for panel in self.panels]
        return tuple([table[:, k] for table in tables] for k in range(4))

    def _kept_function(self, kind, build, table_inputs):
        """The function of this `kind` for these polars, built where there is none yet."""
        tables = self._polar_tables()
        if table_inputs:
            self._check_table_inputs_supported(tables[0])
        kept = self._casadi_table_input_cache if table_inputs else self._casadi_newton_cache
        digest = hashlib.blake2b(digest_size=16)
        for column in [tables[0][:1]] if table_inputs else tables:
            for table in column:
                digest.update(np.ascontiguousarray(table).tobytes())
        key = (kind, self.n_panels, bool(self.is_with_artificial_viscosity),
               float(self.artificial_viscosity_factor), self.polar_interpolation,
               digest.hexdigest())
        if key not in kept:
            built = build(*tables, table_inputs=table_inputs)
            if len(kept) >= KEPT:
                kept.pop(next(iter(kept)))
            kept[key] = built
        return kept[key]

    def _check_table_inputs_supported(self, alpha_tables):
        if self.polar_interpolation != "linear":
            raise ValueError("Polar tables as CasADi inputs need polar_interpolation='linear' "
                             f"(got {self.polar_interpolation!r}).")
        if not on_one_grid(alpha_tables):
            raise ValueError(
                "Polar tables as CasADi inputs need every panel polar on one shared alpha grid.")

    def _casadi_polar_lookups(self, tables, symbols=None):
        """Functions of the angles (n) to each coefficient, level beyond the polars."""
        import casadi as ca

        angles = tables[0]
        for i, grid in enumerate(angles):
            if grid.size < 2 or np.any(np.diff(grid) <= 0.0):
                raise ValueError("casadi_newton needs a strictly increasing polar alpha grid "
                                 f"(panel {i} violates this).")
        kind, n = self.polar_interpolation, self.n_panels
        lowest = ca.DM([grid[0] for grid in angles])
        highest = ca.DM([grid[-1] for grid in angles])

        def within(alpha):
            return ca.fmin(ca.fmax(alpha, lowest), highest)

        if symbols is not None:
            alpha, values = ca.MX.sym("alpha"), ca.MX.sym("values", angles[0].size)
            row = ca.interpolant("polar_row", "linear", [angles[0]], 1)
            rows = ca.Function("polar_rows", [alpha, values], [row(alpha, values)]).map(n)
            return [lambda alpha, table=table: rows(within(alpha).T, table.T).T
                    for table in symbols]
        if on_one_grid(angles):
            options = {"degree": [3, 1]} if kind == "bspline" else {}
            numbers = ca.DM(np.arange(n, dtype=float)).T
            fits = [ca.interpolant(f"polar_{k}", kind, [angles[0], np.arange(n, dtype=float)],
                                   np.vstack(column).ravel(), options)
                    for k, column in enumerate(tables[1:])]
            return [lambda alpha, fit=fit: fit(ca.vertcat(within(alpha).T, numbers)).T
                    for fit in fits]
        fits = [[ca.interpolant(f"polar_{k}_{i}", kind, [grid], values)
                 for i, (grid, values) in enumerate(zip(angles, column))]
                for k, column in enumerate(tables[1:])]
        return [lambda alpha, own=own: ca.vertcat(*(fit(within(alpha)[i])
                                                    for i, fit in enumerate(own)))
                for own in fits]

    def _build_casadi_newton_function(self, *tables, table_inputs=False):
        """`h`, its derivative to `v_rel` and what they are made of. The outputs `*_avg` are of
        the mean of the polars half a degree to either side, whose slope exists at a corner."""
        import casadi as ca

        n = self.n_panels
        symbols = table_symbols(n, tables[0]) if table_inputs else None
        lookups = self._casadi_polar_lookups(tables, symbols)
        flow = {name: ca.MX.sym(name, n, 3) for name in ("v_rel", "x_airf", "y_airf", "z_airf")}
        given = {name: ca.MX.sym(name, n) for name in
                 ("chord", "width", "stall_angles", "stall_angles_neg", "l_gamma")}
        alpha, umag = panel_kernels.relative_flow(*flow.values(), xp=ca)
        lift_of = lookups[0]
        gate, mu = ca.MX(0.0), ca.MX.zeros(n, 1)
        if self.is_with_artificial_viscosity:
            slope = (lift_of(alpha + SLOPE_STEP) - lift_of(alpha - SLOPE_STEP)) / (2 * SLOPE_STEP)
            beyond = ca.fmax(alpha - given["stall_angles"], given["stall_angles_neg"] - alpha)
            gate = ca.if_else(ca.mmax(beyond) > 0.0, 1.0, 0.0)
            area = ca.sum1(given["width"] * given["chord"])
            mu = gate * ca.fmax(0.0, -self.artificial_viscosity_factor * area * slope
                                / given["width"]**2)

        def averaged(lookup):
            if self.polar_interpolation == "bspline":
                return lookup(alpha)
            return 0.5 * (lookup(alpha + SLOPE_STEP) + lookup(alpha - SLOPE_STEP))

        exact, mean = ([of(lookup) for lookup in lookups]
                       for of in (lambda lookup: lookup(alpha), averaged))
        h, h_avg = (0.5 * umag * lift * given["chord"] + mu * given["l_gamma"]
                    for lift in (exact[0], mean[0]))
        along = [ca.DM(np.tile(axis, (n, 1))) for axis in np.eye(3)]
        dh_dvrel = ca.horzcat(*(ca.jtimes(h_avg, flow["v_rel"], axis) for axis in along))
        return function("vsm_panel_residual", flow | given, symbols, {
            "h": h, "dh_dvrel": dh_dvrel, "mu": mu, "alpha": alpha, "umag": umag, "gate": gate,
            "h_avg": h_avg, **dict(zip(("cl", "cd", "cm"), exact)),
            **dict(zip(("cl_avg", "cd_avg", "cm_avg"), mean))})

    def _build_casadi_panel_force_function(self, *tables, table_inputs=False):
        import casadi as ca

        n = self.n_panels
        symbols = table_symbols(n, tables[0]) if table_inputs else None
        lookups = self._casadi_polar_lookups(tables, symbols)
        given = {name: ca.MX.sym(name, n, 3)
                 for name in ("v_rel", "v_qc", "x_airf", "y_airf", "z_airf")}
        given |= {"chord": ca.MX.sym("chord", n), "width": ca.MX.sym("width", n),
                  "rho": ca.MX.sym("rho")}
        axes = [given[name] for name in ("x_airf", "y_airf", "z_airf")]
        alpha, umag = panel_kernels.relative_flow(given["v_rel"], *axes, xp=ca)
        alpha_dir = panel_kernels.direction_angle(given["v_qc"], *axes[:2], xp=ca)
        coefficients = [lookup(alpha) for lookup in lookups]
        force, moment = panel_kernels.panel_forces(
            alpha, umag, *coefficients, given["chord"], given["width"], *axes, given["rho"],
            alpha_dir=alpha_dir, xp=ca)
        return function("vsm_panel_forces", given, symbols, {
            "force": force, "moment_local": moment, "alpha": alpha, "alpha_dir": alpha_dir,
            "umag": umag, **dict(zip(("cl", "cd", "cm"), coefficients))})


def on_one_grid(alpha_tables):
    return all(np.array_equal(table, alpha_tables[0]) for table in alpha_tables[1:])


def first_peak(angles, lift):
    """The first angle of a local maximum of positive `lift`; infinite where there is none."""
    inner = lift[1:-1]
    peaks = np.flatnonzero((inner > 0) & (inner > lift[:-2]) & (inner > lift[2:]))
    return float(angles[1 + peaks[0]]) if peaks.size else np.inf


def table_symbols(n_panels, alpha_tables):
    import casadi as ca

    return [ca.MX.sym(name, n_panels, alpha_tables[0].size)
            for name in ("cl_table", "cd_table", "cm_table")]


def function(name, given, symbols, outputs):
    """The CasADi function; a table that a call leaves out counts as not a number."""
    import casadi as ca

    options = {}
    if symbols is not None:
        options["default_in"] = [0.0] * len(given) + [np.nan] * len(symbols)
        given = given | {symbol.name(): symbol for symbol in symbols}
        name += "_tables"
    return ca.Function(name, list(given.values()), list(outputs.values()), list(given),
                       list(outputs), options)
