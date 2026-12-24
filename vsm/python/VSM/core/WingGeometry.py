"""The sections of a wing and the mesh laid over them."""

import logging
from dataclasses import dataclass, field

import numpy as np

from . import library

DISTRIBUTIONS = {"uniform": library.UNIFORM, "cosine": library.COSINE,
                 "split_provided": library.SPLIT}


@dataclass
class Section:
    """A section of a wing: its edges and its polar, columns of angle of attack [rad], lift, drag
    and moment coefficient."""

    LE_point: np.ndarray = field(default_factory=lambda: np.array([0, 1, 0]))
    TE_point: np.ndarray = field(default_factory=lambda: np.array([0, 1, 0]))
    polar_data: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))

    @property
    def chord_vector(self):
        """From leading to trailing edge."""
        return self.TE_point - self.LE_point

    @property
    def chord_length(self):
        return np.linalg.norm(self.chord_vector)


@dataclass
class Wing:
    """The sections of a wing and how its panels are laid over them.

    `spanwise_panel_distribution` is "uniform" or "cosine" along the quarter-chord line,
    "split_provided", which splits each given panel into equal ones, or "unchanged".
    `billowing_percentage` is how much shorter than its arc the straight trailing edge between two
    given sections is; it needs "split_provided". With `preserve_section_order` the sections are taken
    in the order given, else sorted along the span.
    """

    n_panels: int
    spanwise_panel_distribution: str = "uniform"
    spanwise_direction: np.ndarray = field(default_factory=lambda: np.array([0, 1, 0]))
    sections: list[Section] = field(default_factory=list)
    preserve_section_order: bool = False
    billowing_percentage: float = 0.0

    def update_wing_from_points(self, le_arr, te_arr, aero_input_type, polar_data_arr):
        """Replace the sections, in the order given; `aero_input_type` is
        "reuse_initial_polar_data"."""
        if aero_input_type != "reuse_initial_polar_data":
            raise ValueError(f"Unsupported aero model: {aero_input_type}. "
                             "Supported: reuse_initial_polar_data")
        self.sections.clear()
        for le, te, polar_data in zip(le_arr, te_arr, polar_data_arr):
            self.add_section(le, te, polar_data)
        self.preserve_section_order = True

    def add_section(self, LE_point, TE_point, polar_data):
        self.sections.append(Section(np.array(LE_point), np.array(TE_point), np.array(polar_data)))

    def twist(self, angles):
        """Turn the chord of each section about the local span by its angle [rad], nose up."""
        le, te = self.edges()
        for section, te_point in zip(self.sections, library.twist(le, te, angles)):
            section.TE_point = te_point

    def edges(self):
        """Leading and trailing edge points of the sections, a row each."""
        return (np.array([section.LE_point for section in self.sections], float),
                np.array([section.TE_point for section in self.sections], float))

    def find_farthest_point_and_sort(self, sections):
        """The sections from the one farthest along `spanwise_direction`, each followed by the
        nearest that is left."""
        if len(sections) < 2:
            return list(sections)
        points = np.array([section.LE_point for section in sections], float)
        centred = points - points.mean(axis=0)
        _, spread, axes = np.linalg.svd(centred, full_matrices=False)
        if spread[0] <= 1e-12:
            raise ValueError("Cannot order wing sections: all section reference points coincide "
                             "(zero span). Provide at least two distinct sections.")
        axis = axes[0]
        along = np.dot(axis, library.numbers(self.spanwise_direction))
        if abs(along) < 1e-8:
            along = axis[np.argmax(np.abs(axis))]
        distances = np.linalg.norm(points[:, None] - points[None], axis=2)
        places = centred @ axis * np.sign(along)
        order = [max(range(len(points)),
                     key=lambda i: (places[i], distances[i].sum(), tuple(points[i])))]
        left = [i for i in range(len(points)) if i != order[0]]
        while left:
            order.append(left.pop(int(np.argmin(distances[order[-1], left]))))
        return [sections[i] for i in order]

    def refine_aerodynamic_mesh(self):
        """The `n_panels` + 1 sections of the mesh; sorts the wing's own."""
        distribution = self.spanwise_panel_distribution
        if distribution not in (*DISTRIBUTIONS, "unchanged"):
            raise ValueError(f"Unsupported spanwise panel distribution: {distribution}, choose: "
                             f"{', '.join(DISTRIBUTIONS)}, unchanged")
        if not self.preserve_section_order:
            self.sections = self.find_farthest_point_and_sort(self.sections)
        le, te = self.edges()
        warn_if_doubling_back(le + 0.25 * (te - le))
        if distribution == "unchanged":
            return self.sections
        if distribution == "split_provided":
            return self.refine_mesh_by_splitting_provided_sections()
        return self.lay_sections(DISTRIBUTIONS[distribution], self.n_panels, le, te,
                                 [section.polar_data for section in self.sections],
                                 self.billowing_percentage / 100)

    def refine_mesh_for_uniform_or_cosine_distribution(self, spanwise_panel_distribution,
                                                       n_sections, LE, TE, polar_data):
        """`n_sections` spaced over the given edges and polars."""
        return self.lay_sections(DISTRIBUTIONS[spanwise_panel_distribution], n_sections - 1, LE,
                                 TE, polar_data)

    def refine_mesh_by_splitting_provided_sections(self):
        """The sections with new ones between, `n_panels` + 1 in all."""
        if len(self.sections) == self.n_panels + 1:
            return self.sections
        le, te = self.edges()
        laid = self.lay_sections(library.SPLIT, self.n_panels, le, te,
                                 [section.polar_data for section in self.sections],
                                 self.billowing_percentage / 100)
        given = iter(self.sections)
        following = next(given)
        for k, section in enumerate(laid):
            if following is not None and np.array_equal(section.LE_point, following.LE_point):
                laid[k], following = following, next(given, None)
        return laid

    def lay_sections(self, spacing, n_panels, le, te, polars, billowing=0.0):
        laid = library.refine(le, te, n_panels, spacing, billowing)
        return [Section(le_point, te_point, self.compute_new_polar_data(polars, left, weight,
                                                                        1 - weight))
                for le_point, te_point, left, weight in zip(*laid)]

    def compute_new_polar_data(self, polar_data, section_index, left_weight, right_weight):
        """The polar between the section `section_index` and the next at the given weights, on
        the angles of both."""
        left, right = (np.asarray(polar, float)
                       for polar in polar_data[section_index:section_index + 2])
        angles = (left[:, 0] if np.array_equal(left[:, 0], right[:, 0])
                  else np.union1d(left[:, 0], right[:, 0]))
        columns = [left_weight * np.interp(angles, left[:, 0], left[:, k])
                   + right_weight * np.interp(angles, right[:, 0], right[:, k]) for k in (1, 2, 3)]
        return np.column_stack([angles, *columns])

    @property
    def span(self):
        """Extent [m] of the sections along `spanwise_direction`."""
        places = np.concatenate(self.edges()) @ (
            self.spanwise_direction / np.linalg.norm(self.spanwise_direction))
        return np.max(places) - np.min(places)

    def compute_projected_area(self, z_plane_vector=(0.0, 0.0, 1.0)):
        """Area [m^2] of the wing projected along `z_plane_vector`."""
        normal = np.asarray(z_plane_vector, float) / np.linalg.norm(z_plane_vector)
        return area_between(*(edge - np.outer(edge @ normal, normal) for edge in self.edges()))

    def compute_flat_area(self):
        """Area [m^2] of the wing's surface."""
        return area_between(*self.edges())


def area_between(le, te):
    """Area of the quadrilaterals between consecutive points of two edges, as two triangles."""
    diagonal = te[1:] - le[:-1]
    return 0.5 * float(np.linalg.norm(np.cross(te[:-1] - le[:-1], diagonal), axis=1).sum()
                       + np.linalg.norm(np.cross(diagonal, le[1:] - le[:-1]), axis=1).sum())


def warn_if_doubling_back(line):
    """Warn where the quarter-chord `line` turns back, on which no loop converges."""
    steps = np.diff(line, axis=0)
    turned = np.where(np.sum(steps[1:] * steps[:-1], axis=1) < 0)[0]
    if turned.size:
        logging.warning(
            "Wing sections double back between sections %s: the lifting line reverses direction "
            "there (folded tip or wrong section order); the circulation loop will not converge "
            "on this mesh.", [(int(i), int(i) + 2) for i in turned])
