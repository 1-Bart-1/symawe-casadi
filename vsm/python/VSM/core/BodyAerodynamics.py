"""Wings in a flow: their panels, inflow and loads."""

import logging

import numpy as np
from scipy.spatial.transform import Rotation

from . import library
from .geometry_files import read_bridles, read_wing
from .Panel import Panel, row_of
from .utils import intersect_line_with_plane, point_in_quad
from .Wake import Wake
from .WingGeometry import Wing

LEG_DIRECTIONS = ("rib", "perpendicular", "streamwise")


class BodyAerodynamics:
    """One or more `wings`, and the bridle lines [first end, second end, diameter] under them.

    `aerodynamic_center_location` and `control_point_location` are the shares of the chord at
    which the bound vortex lies and the circulation is solved. `leg_direction` is where the legs
    of the vortices run from the bound vortex to the trailing edge: along the "rib"s, as the
    sections are given; "perpendicular" to the bound vortex (Gaunaa, Li and Pirrung, TORQUE 2026,
    Sec. 3); or "streamwise", along the mean inflow, anew for every one set.
    """

    def __init__(self, wings, bridle_line_system=None, aerodynamic_center_location=0.25,
                 control_point_location=0.75, leg_direction="rib"):
        if leg_direction not in LEG_DIRECTIONS:
            raise ValueError("leg_direction must be 'rib', 'perpendicular' or 'streamwise', "
                             f"got {leg_direction!r}")
        self._wings = wings
        self._bridle_line_system = bridle_line_system
        self._aerodynamic_center_location = aerodynamic_center_location
        self._control_point_location = control_point_location
        self._leg_direction = leg_direction
        self.cd_cable, self.cf_cable = 1.1, 0.01
        self.geometry_rotation = np.eye(3)
        self._va = self._va_distribution = self._gamma_distribution = None
        self._body_rates, self._reference_point = np.zeros(3), np.zeros(3)
        self._build_panels()

    @classmethod
    def instantiate(cls, n_panels, file_path=None, wing_instance=None,
                    spanwise_panel_distribution="uniform", bridle_path=None, ml_models_dir=None,
                    aerodynamic_center_location=0.25, control_point_location=0.75,
                    leg_direction="rib"):
        """A body of `wing_instance`, or of the wing in the YAML file `file_path` with
        `n_panels`, and of the bridle lines in `bridle_path` where one is given.

        A wing's file has the tables `wing_sections` (airfoil_id, LE_x, ..., TE_z) and
        `wing_airfoils` (airfoil_id, type, info_dict), the latter with `alpha_range` [deg]
        (first, last, step) and `reynolds`; the types are those of `AirfoilAerodynamics`.
        """
        if wing_instance is None:
            if n_panels is None:
                raise ValueError("Without a wing_instance, n_panels must be provided.")
            if file_path is None:
                raise ValueError("Either file_path or wing_instance must be provided.")
            wing_instance = read_wing(file_path, n_panels, spanwise_panel_distribution,
                                      ml_models_dir)
        return cls([wing_instance], None if bridle_path is None else read_bridles(bridle_path),
                   aerodynamic_center_location, control_point_location, leg_direction)

    # ---- Geometry ----

    def _build_panels(self):
        self._panels, self._wing_panel_groups = [], []
        for wing in self.wings:
            sections = wing.refine_aerodynamic_mesh()
            properties = self.compute_panel_properties(
                sections, len(sections) - 1, self._aerodynamic_center_location,
                self._control_point_location)
            panels = [Panel(*edges, *own)
                      for *edges, own in zip(sections, sections[1:], zip(*properties))]
            self._panels += panels
            self._wing_panel_groups.append((panels, sections))
        if self._leg_direction == "perpendicular":
            self._turn_legs()
        if self._va_distribution is not None:
            distribution = self._va_distribution
            if len(distribution) != len(self._panels):
                distribution = np.tile(distribution.mean(axis=0), (len(self._panels), 1))
            self._take_inflow(distribution)

    def _turn_legs(self, direction=None):
        """Turn the legs square to the bound vortex, or along `direction`."""
        for panels, sections in self._wing_panel_groups:
            row = row_of(panels)
            library.turn_legs(row, [section.TE_point for section in sections],
                              self._aerodynamic_center_location, self._control_point_location,
                              direction)
            for panel, *points in zip(panels, row["te_1"], row["te_2"], row["control_point"]):
                panel.set_leg_end_points(*points)

    def _turn_legs_downstream(self, va_distribution):
        """Turn the legs along the mean inflow, or back along the ribs where that has none."""
        mean = va_distribution.mean(axis=0)
        try:
            if np.linalg.norm(mean) < 1e-3 * np.linalg.norm(va_distribution, axis=1).mean():
                raise library.LibraryError("the mean apparent velocity is zero (pure rotation?)")
            self._turn_legs(mean)
        except library.LibraryError as error:
            logging.warning("streamwise attached-trailed legs cannot be built for this inflow "
                            "(%s); using the rib legs for this inflow", error)
            for panel in self._panels:
                panel.reset_legs_to_ribs()

    def compute_panel_properties(self, section_list, n_panels, aerodynamic_center_location,
                                 control_point_location):
        """Aerodynamic centre, control point, ends of the bound vortex and the axes `x_airf`,
        `y_airf` and `z_airf` of the panels between the sections, each an array of rows."""
        row = library.make_panels([section.LE_point for section in section_list[:n_panels + 1]],
                                  [section.TE_point for section in section_list[:n_panels + 1]],
                                  aerodynamic_center_location, control_point_location)
        return tuple(row[name] for name in ("aero_centre", "control_point", "bound_1", "bound_2",
                                            "z", "x", "y"))

    def update_from_points(self, le_arr, te_arr, aero_input_type, initial_polar_data):
        """Move the sections of every wing to the given edges, in the same inflow."""
        for wing in self.wings:
            wing.update_wing_from_points(le_arr, te_arr, aero_input_type, initial_polar_data)
        self._build_panels()

    def rotate(self, *, angle_deg=None, angle_rad=None, axis=(0.0, 0.0, 1.0),
               point=(0.0, 0.0, 0.0)):
        """Turn the wings about the `axis` through `point`; the inflow and bridles stay."""
        if (angle_deg is None) == (angle_rad is None):
            raise ValueError("Provide exactly one of angle_deg or angle_rad.")
        axis, point = np.asarray(axis, float), np.asarray(point, float)
        if axis.shape != (3,):
            raise ValueError(f"axis must be a 3-vector, got shape {axis.shape}")
        if point.shape != (3,):
            raise ValueError("point must be a 3-vector specifying the rotation center, "
                             f"got {point.shape}")
        if not np.any(axis):
            raise ValueError("axis must be non-zero.")
        angle = np.deg2rad(angle_deg) if angle_rad is None else float(angle_rad)
        turn = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix()
        for wing in self.wings:
            for section in wing.sections:
                section.LE_point = point + turn @ (section.LE_point - point)
                section.TE_point = point + turn @ (section.TE_point - point)
            wing.spanwise_direction = turn @ wing.spanwise_direction
        self.geometry_rotation = turn @ self.geometry_rotation
        self._build_panels()

    @property
    def panels(self):
        return self._panels

    @panels.setter
    def panels(self, value):
        self._panels = value

    @property
    def n_panels(self):
        return len(self._panels)

    @property
    def wings(self):
        return self._wings

    @property
    def leg_direction(self):
        return self._leg_direction

    def compute_y_coordinates(self):
        """The y coordinate of each control point."""
        return np.array([panel.control_point[1] for panel in self.panels])

    # ---- Inflow ----

    @property
    def va(self):
        """The apparent velocity [m/s] as set, without that of the body's rates."""
        return self._va

    @va.setter
    def va(self, va, *, body_rates=0.0, body_axis=None, reference_point=None,
           rates_in_body_frame=False):
        """Set the apparent velocity, (3,) or one per panel, less that of the body turning at
        `body_rates` [rad/s], one or several, each about its row of `body_axis` (z by default)
        through `reference_point`. Unless `rates_in_body_frame` the axes turn with the body as
        `rotate` did."""
        va = np.asarray(va, float)
        n = self.n_panels
        if va.shape not in ((3,), (n, 3)):
            raise ValueError(f"'va' must be shape (3,) or ({n}, 3); got {va.shape}")
        rates = np.atleast_1d(np.asarray(body_rates, float)).ravel()
        axes = np.asarray([0.0, 0.0, 1.0] if body_axis is None else body_axis, float)
        if axes.shape not in ((3,), (len(rates), 3)):
            raise ValueError("body_axis must be shape (3,) or (n_rates, 3); "
                             f"got {axes.shape} for {len(rates)} rates")
        axes = np.broadcast_to(axes, (len(rates), 3))
        lengths = np.linalg.norm(axes, axis=1)
        if np.any(lengths < 1e-12):
            raise ValueError("body_axis must be nonzero")
        origin = np.zeros(3) if reference_point is None else np.asarray(reference_point, float)
        if origin.shape != (3,):
            raise ValueError(f"reference_point must be shape (3,), got {origin.shape}")
        omega = rates @ (axes / lengths[:, None])
        self._va, self._reference_point = va, origin
        self._body_rates = omega if rates_in_body_frame else self.geometry_rotation @ omega
        self._take_inflow(np.array([self.inflow_at(panel.control_point, own)
                                    for panel, own in zip(self.panels, self.va_rows())]))

    def va_rows(self):
        return np.broadcast_to(self._va, (self.n_panels, 3))

    def inflow_at(self, point, va):
        """`va` less the velocity of `point` on the turning body."""
        return va - np.cross(self._body_rates, point - self._reference_point)

    def _take_inflow(self, va_distribution):
        self._va_distribution = va_distribution
        if self._leg_direction == "streamwise":
            self._turn_legs_downstream(va_distribution)
        for panel, va in zip(self.panels, va_distribution):
            panel.va = va
        Wake.frozen_wake(va_distribution, self.panels)

    @property
    def body_rates(self):
        """The body's angular velocity [rad/s]."""
        return self._body_rates

    @property
    def reference_point(self):
        """The point the body turns about."""
        return self._reference_point

    def va_initialize(self, Umag=3.15, angle_of_attack=6.8, side_slip=0.0, body_rates=0,
                      body_axis=None, reference_point=None, rates_in_body_frame=False):
        """Set the inflow from its speed [m/s] and angles [deg], with rates as setting `va`."""
        alpha, beta = np.deg2rad(angle_of_attack), np.deg2rad(side_slip)
        direction = np.array([np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha)])
        type(self).va.fset(self, Umag * direction, body_rates=body_rates, body_axis=body_axis,
                           reference_point=reference_point,
                           rates_in_body_frame=rates_in_body_frame)

    # ---- Induction ----

    def _wakes(self, speeds, directions):
        """The velocity (panels, 3) each wake leaves with, one for all where one is given."""
        wakes = np.asarray(speeds, float).reshape(-1, 1) * np.reshape(directions, (-1, 3))
        if np.allclose(wakes, wakes[0]):
            wakes = wakes[:1]
        if len(wakes) not in (1, self.n_panels):
            raise ValueError("va_norm_array must be (n_panels,) and va_unit_array (n_panels, 3).")
        if np.any(np.asarray(speeds) <= 0.0):
            raise ValueError("Wake reference speed must be positive on every panel.")
        return np.array(np.broadcast_to(wakes, (self.n_panels, 3)))

    def compute_AIC_matrices(self, aerodynamic_model_type, core_radius_fraction, va_norm_array,
                             va_unit_array):
        """Velocity along x, y and z, (panels, panels) each, at the control points ("VSM") or the
        aerodynamic centres ("LLT") of the unit circulation of each panel."""
        if aerodynamic_model_type not in ("VSM", "LLT"):
            raise ValueError("Invalid aerodynamic model type, should be VSM or LLT")
        row, wakes = row_of(self.panels), self._wakes(va_norm_array, va_unit_array)
        is_vsm = aerodynamic_model_type == "VSM"
        return tuple(library.induction(library.WITHOUT_OWN_2D if is_vsm else library.WITHOUT_BOUND,
                                       row["control_point" if is_vsm else "aero_centre"], row,
                                       wakes, core_radius_fraction))

    def compute_quarter_chord_AIC_matrices(self, core_radius_fraction, va_norm_array,
                                           va_unit_array):
        """As `compute_AIC_matrices`, of the flow at the aerodynamic centres that the forces
        follow: with what a curved or swept bound vortex adds to it."""
        row, wakes = row_of(self.panels), self._wakes(va_norm_array, va_unit_array)
        # a wing's own bound vortex runs through its centres, those of the others do not
        induction = library.induction(
            library.WITHOUT_BOUND if len(self.wings) == 1 else library.WHOLE,
            row["aero_centre"], row, wakes, core_radius_fraction)
        for own in self._wing_slices():
            wing = row_of(self.panels[own])
            within = library.curved_bound_induction(
                wing, wakes[own], self._aerodynamic_center_location, core_radius_fraction)
            within += library.induction(library.WITHOUT_BOUND, wing["aero_centre"], wing,
                                        wakes[own], core_radius_fraction)
            induction[:, own, own] = within
        return tuple(induction)

    def _wing_slices(self):
        """The panels of each wing."""
        ends = np.cumsum([len(panels) for panels, _ in self._wing_panel_groups])
        return [slice(start, end) for start, end in zip((0, *ends), ends)]

    def update_effective_angle_of_attack_if_VSM(self, gamma, core_radius_fraction, x_airf_array,
                                                y_airf_array, va_array, va_norm_array,
                                                va_unit_array):
        """The angle [rad] of the flow at each aerodynamic centre, (panels, 1)."""
        induction = self.compute_quarter_chord_AIC_matrices(core_radius_fraction, va_norm_array,
                                                            va_unit_array)
        velocity = va_array + np.column_stack([axis @ gamma for axis in induction])
        return library.section_flow(velocity, y_airf_array, x_airf_array)[0][:, None]

    # ---- Circulation to start from ----

    @property
    def gamma_distribution(self):
        """Circulation [m^2/s] of the panels as last solved or set."""
        return self._gamma_distribution

    @gamma_distribution.setter
    def gamma_distribution(self, value):
        self._gamma_distribution = value

    def compute_circulation_distribution_elliptical_wing(self, gamma_0=1):
        """An ellipse over the span of the first wing, `gamma_0` in its middle."""
        if len(self.wings) > 1:
            raise NotImplementedError("Multiple wings not yet implemented")
        direction = np.asarray(self.wings[0].spanwise_direction, float)
        if not np.any(direction):
            raise ValueError("Wing spanwise_direction must be non-zero.")
        axis = direction / np.linalg.norm(direction)
        edges = np.concatenate(self.wings[0].edges()) @ axis
        span, middle = np.ptp(edges), 0.5 * (edges.min() + edges.max())
        if span <= 0:
            raise ValueError("Wing span must be positive for elliptical circulation.")
        places = np.array([panel.control_point @ axis for panel in self.panels]) - middle
        height = 1 - (2 * places / span) ** 2
        if np.any(height < -1e-12):
            raise ValueError("Panel control points extend outside the wing span used for "
                             "elliptical circulation initialization.")
        return gamma_0 * np.sqrt(np.maximum(height, 0.0))

    def compute_circulation_distribution_cosine(self, gamma_0=1):
        """`gamma_0` (1 - cos x) over the panels, x from 0 to pi."""
        return gamma_0 * (1 - np.cos(np.linspace(0, np.pi, self.n_panels)))

    # ---- Loads ----

    def compute_attached_trailed_vortex_forces(self, gamma, rho, core_radius_fraction, va_array):
        """Force [N] on the legs of the vortices at each section and the points it acts at,
        (sections, 3) each, the sections of one wing after the other."""
        row, va_array = row_of(self.panels), np.asarray(va_array, float)
        centre = self._aerodynamic_center_location
        along = (self._control_point_location - centre) / (1 - centre)
        forces, points = [], []
        for own in self._wing_slices():
            leg, point = library.legs(row_of(self.panels[own]), along)
            induced = library.induction(library.WHOLE, point, row, va_array, core_radius_fraction)
            forces.append(library.leg_forces(leg, va_array[own], (induced @ np.ravel(gamma)).T,
                                             np.ravel(gamma)[own], rho))
            points.append(point)
        return np.concatenate(forces), np.concatenate(points)

    def compute_trefftz_plane_induced_drag(self, gamma, rho):
        """Induced drag [N] from the wake far behind; None unless one wing is in one uniform
        inflow."""
        if self._va.shape != (3,) or np.any(self._body_rates) or not np.any(self._va) \
                or len(self.wings) > 1:
            return None
        return library.trefftz_drag(row_of(self.panels), self._va, gamma, rho)

    @staticmethod
    def viscous_drag_correction(v_rel, chord, dir_induced_va, z_airf, rho, mu):
        """Force per unit span that the flow along the span adds to a section's friction: along
        `dir_induced_va` and along `z_airf`."""
        across = np.cross(z_airf, dir_induced_va)
        row = library.Panels(1, x=dir_induced_va, y=z_airf, z=-across, chord=chord, width=1.0)
        still = library.Polars([[[-1.0, 0, 0, 0], [1.0, 0, 0, 0]]])
        _, speed = library.section_flow(v_rel, row["x"], row["z"])
        if speed[0] <= 0.0:
            return np.zeros(3), np.zeros(3)
        force = library.section_loads(row, still, [0.0], speed, [0.0], rho, mu,
                                      velocity=v_rel)["force"][0]
        along_span = force @ z_airf * np.asarray(z_airf)
        return force - along_span, along_span

    def compute_line_aerodynamic_force(self, va, line, cd_cable=1.1, cf_cable=0.01, rho=1.225):
        """Force [N] on the line [first end, second end, diameter] in the inflow `va`."""
        lower, upper = sorted(line[:2], key=lambda end: end[2])
        return library.cable_drag(lower, upper, line[2], va, cd_cable, cf_cable, rho)[0]

    def _reference_velocity(self, areas):
        """The inflow's root mean square speed along its mean direction, over the `areas`."""
        if self._va.shape == (3,):
            return self._va
        speed = np.sqrt(np.average(np.sum(self._va**2, axis=1), weights=areas))
        mean = areas @ self._va
        length = np.linalg.norm(mean)
        return speed * (mean / length if length > 0 else np.array([1.0, 0.0, 0.0]))

    def find_center_of_pressure(self, force_array, moment_array, reference_point):
        """Where the line on which the force has no moment across it first meets a panel; None
        where it meets none."""
        force, moment = np.asarray(force_array, float), np.asarray(moment_array, float)
        if not np.any(force):
            logging.warning("Force vector is zero, cannot compute center of pressure.")
            return None
        on_line = np.asarray(reference_point) + np.cross(force, moment) / (force @ force)
        for panel in self.panels:
            corners = panel.corner_points
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            met = intersect_line_with_plane(on_line, force / np.linalg.norm(force), corners[0],
                                            normal / np.linalg.norm(normal))
            if met is not None and point_in_quad(met, corners):
                return met
        return None

    def compute_panel_center_of_pressures(self, results_dict, reference_point=(0, 0, 0)):
        """The point on each panel's chord where its force alone gives the pitching moment it
        has in `results_dict`, about `reference_point` there."""
        located = []
        for panel, force, moment in zip(self.panels, results_dict["F_distribution"],
                                        results_dict["M_distribution"]):
            centre, chordwise, span = panel.aerodynamic_center, panel.y_airf, panel.z_airf
            pitching = (moment - np.cross(centre - np.asarray(reference_point), force)) @ span
            arm = pitching / (np.cross(chordwise, force) @ span)
            located.append(centre + np.clip(arm, -0.25 * panel.chord, 0.75 * panel.chord)
                           * chordwise)
        return located

    def _bridle_loads(self, uniform, rho):
        """Force on each bridle line and its middle."""
        lines = self._bridle_line_system or []
        middles = [0.5 * (line[0] + line[1]) for line in lines]
        turning = self._va.shape == (3,) and np.any(self._body_rates)
        forces = [self.compute_line_aerodynamic_force(
            self.inflow_at(middle, uniform) if turning else uniform, line, self.cd_cable,
            self.cf_cable, rho) for line, middle in zip(lines, middles)]
        return np.array(forces), np.array(middles)

    def compute_results(self, gamma_new, rho, aerodynamic_model_type, core_radius_fraction, mu,
                        alpha_array, Umag_array, chord_array, x_airf_array, y_airf_array,
                        z_airf_array, va_array, va_norm_array, va_unit_array, panels,
                        is_only_f_and_gamma_output, is_with_viscous_drag_correction,
                        reference_point, is_aoa_corrected, relative_velocity_array=None,
                        is_with_attached_trailed_vortex_force=False, pitch_rate_array=None):
        """The loads of the circulation `gamma_new`, by name."""
        reference_point = np.zeros(3) if reference_point is None else np.asarray(
            reference_point, float)
        alpha_uncorrected = np.reshape(alpha_array, (-1, 1))
        alpha_direction = alpha_uncorrected
        if is_aoa_corrected and aerodynamic_model_type == "VSM":
            alpha_direction = self.update_effective_angle_of_attack_if_VSM(
                gamma_new, core_radius_fraction, x_airf_array, y_airf_array, va_array,
                va_norm_array, va_unit_array)
        row = row_of(panels)
        velocity = va_array if relative_velocity_array is None else relative_velocity_array
        loads = library.section_loads(
            row, library.Polars([panel.panel_polar_data for panel in panels]), alpha_array,
            Umag_array, alpha_direction, rho, mu,
            velocity if is_with_viscous_drag_correction else None, pitch_rate_array)
        section_force = loads["force"]
        moments = loads["moment"] + np.cross(row["aero_centre"] - reference_point, section_force)
        forces, leg_forces = section_force.copy(), []
        if is_with_attached_trailed_vortex_force:
            leg_forces, points = self.compute_attached_trailed_vortex_forces(
                gamma_new, rho, core_radius_fraction, va_array)
            leg_moments = np.cross(points - reference_point, leg_forces)
            for number, own in enumerate(self._wing_slices()):
                sections = slice(own.start + number, own.stop + number + 1)
                forces[own] += shared_by_panels(leg_forces[sections])
                moments[own] += shared_by_panels(leg_moments[sections])
        if is_only_f_and_gamma_output:
            return {"F_distribution": list(forces), "gamma_distribution": gamma_new}

        width, chord = row["width"], chord_array
        va_ref = self._reference_velocity(chord * width)
        spanwise = np.asarray(self.wings[0].spanwise_direction, float)
        bridle_forces, bridle_middles = self._bridle_loads(va_ref, rho)
        force, moment = forces.sum(axis=0), moments.sum(axis=0)
        if len(bridle_forces):
            force = force + bridle_forces.sum(axis=0)
            moment = moment + np.cross(bridle_middles - reference_point, bridle_forces).sum(axis=0)
        lift, drag, side = flow_components(force[None], va_ref[None], spanwise)[:, 0]
        area = sum(wing.compute_projected_area() for wing in self.wings)
        span = extent([wing.edges() for wing in self.wings], spanwise)
        max_chord, speed = np.max(chord), np.linalg.norm(va_ref)
        pressure = 0.5 * rho * speed**2
        load = pressure * area
        own_load = 0.5 * rho * va_norm_array**2 * chord * width
        cl, cd, cs = flow_components(section_force, va_array, spanwise) / own_load
        alpha_centre, beta_centre = self._centre_angles()
        results = dict(zip(("Fx", "Fy", "Fz", "Mx", "My", "Mz"), (*force, *moment)))
        results |= {
            "lift": lift, "drag": drag,
            "drag_induced_trefftz": self.compute_trefftz_plane_induced_drag(gamma_new, rho),
            "side": side, "cl": lift / load, "cd": drag / load, "cs": side / load}
        results |= dict(zip(("cmx", "cmy", "cmz"), moment / (load * max_chord)))
        results |= {
            "cl_distribution": list(cl), "cd_distribution": list(cd), "cs_distribution": list(cs),
            "F_distribution": list(forces), "F_attached_trailed_distribution": list(leg_forces),
            "M_distribution": list(moments), "bridle_line_forces": bridle_forces,
            "bridle_line_midpoints": bridle_middles}
        results |= dict(zip(("cfx_distribution", "cfy_distribution", "cfz_distribution"),
                            forces.T / load))
        results |= {
            "cm_panel_dist": loads["cm"], "cmx_distribution": moments[:, 0] / (load * max_chord),
            "cmy_distribution": moments[:, 1] / (load * chord),
            "cmz_distribution": moments[:, 2] / (load * chord), "alpha_at_ac": alpha_direction,
            "alpha_uncorrected": alpha_uncorrected,
            "alpha_geometric": np.rad2deg(np.arccos(np.clip(row["x"][:, 0], -1, 1))),
            "alpha_center_chord_deg": alpha_centre, "beta_center_chord_deg": beta_centre,
            "gamma_distribution": gamma_new, "area_all_panels": float(np.sum(chord * width)),
            "projected_area": area, "va_distribution": va_array, "wing_span": span,
            "aspect_ratio_projected": span**2 / area, "Rey": rho * speed * max_chord / mu,
            "q_ref": pressure, "va_ref": np.asarray(va_ref, float),
            "center_of_pressure": self.find_center_of_pressure(force, moment, reference_point)}
        results["panel_cp_locations"] = self.compute_panel_center_of_pressures(
            results, reference_point)
        return results

    def _centre_angles(self):
        """Angles [deg] of attack and sideslip of the inflow to the panels in the middle."""
        middle = sorted({(self.n_panels - 1) // 2, self.n_panels // 2})
        va = self.va_rows()[middle].mean(axis=0)
        if np.linalg.norm(va) < 1e-12:
            return np.nan, np.nan
        axes = [np.mean([getattr(self.panels[k], name) for k in middle], axis=0)
                for name in ("y_airf", "x_airf", "z_airf")]
        chordwise, normal, along = (va @ axis / np.linalg.norm(axis) for axis in axes)
        return (np.rad2deg(np.arctan2(normal, chordwise)),
                np.rad2deg(np.arctan2(along, np.hypot(chordwise, normal))))


def shared_by_panels(at_sections):
    """What acts at the sections of a wing given to the panels beside them: half to each, all to
    the one panel at a tip."""
    share = np.array(at_sections)
    share[1:-1] *= 0.5
    return share[:-1] + share[1:]


def flow_components(forces, va, spanwise):
    """Lift, drag and side force, (3, rows), of `forces` in the inflows `va`, the lift square to
    the inflow and to `spanwise`."""
    drag_dir = va / np.linalg.norm(va, axis=1)[:, None]
    lift_dir = np.cross(va, spanwise)
    lengths = np.linalg.norm(lift_dir, axis=1)
    if np.any(lengths <= 0.0):
        raise ValueError("Reference lift direction is undefined because reference flow is "
                         "parallel to spanwise direction.")
    lift_dir /= lengths[:, None]
    return np.array([np.sum(forces * direction, axis=1)
                     for direction in (lift_dir, drag_dir, np.cross(lift_dir, drag_dir))])


def extent(edges, direction):
    """How far all the `edges` reach along `direction`."""
    points = np.concatenate([np.concatenate(edge) for edge in edges])
    return float(np.ptp(points @ direction / np.linalg.norm(direction)))
