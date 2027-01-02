"""Kite systems, read from and written as awesIO structure documents."""

import gzip
import json
import weakref
from importlib import resources
from pathlib import Path

import numpy as np

from .components import Component, Components
from .library import LibraryError, library, taken


def transform_text(transforms):
    """The `transforms` as the text the library reads."""
    return json.dumps({"transforms": transforms}).encode()


def read_text(path):
    """The bytes of a text file, decompressed where its name ends in .gz."""
    content = Path(path).read_bytes()
    return gzip.decompress(content) if str(path).endswith(".gz") else content


def networks():
    """The directory of NeuralFoil's networks, while it is open."""
    return resources.as_file(resources.files(__package__) / "neuralfoil")


class System:
    """The kite system of the YAML text `structure`, as the YAML text `settings` starts it.

    A text that is not as `schema/` defines it is refused with all that is wrong. Unless `strict`,
    a column of the structure that is not defined there changes nothing and is written back.

    `conditions`, a JSON or YAML text, may give the wind (`wind_ground`, `wind_field`,
    `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the brakes of the winches
    (`winch_brake`), the aerodynamic mesh of the wing or a list of one for each wing (`mesh`),
    how the wings' loads are found (`aero_mode`) and what their motion adds (`unsteady`). The
    `wind_field` is `profile`, the ground wind along the height profile, or `per_point`, a wind
    of each point's own.

    The components of each of `System.KINDS` are an attribute, by index or name, and so are the
    `environment`, the `wings` and the first of them, the `wing`, None where there is none. Their
    numbers are those that a model
    is built from, and of `Model.system` those of the model: `system.segments["kcu"].diameter`
    reads and sets one, `system.points[0].pos[2]` an element of an array.
    """

    KINDS = ("points", "segments", "faces", "pulleys", "tethers", "winches", "bodies",
             "tubes", "stations", "flaps")

    def __init__(self, structure, settings, conditions=None, strict=True):
        texts = (text.encode() if isinstance(text, str) else text
                 for text in (structure, settings, conditions))
        self.adopt(library.symawe_read_system(*texts, strict))
        weakref.finalize(self, library.symawe_free_system, self.handle)

    def adopt(self, handle):
        self.handle = handle
        self.arrays = weakref.WeakSet()
        "Arrays in use over the system's numbers."

    @classmethod
    def of_model(cls, model):
        """The system of a `model`, whose numbers are the model's."""
        system = cls.__new__(cls)
        system.adopt(library.symawe_model_system(model.handle))
        system.model = model
        return system

    def __getattr__(self, name):
        if name in self.KINDS:
            return Components(self, name)
        if name == "environment":
            return Component(self, name, 0)
        if name == "wings":
            return Components(self, "wing")
        if name == "wing":
            return Component(self, name, 0) if self.names(name) else None
        raise AttributeError(f"a system has no {name}")

    def __dir__(self):
        return [*super().__dir__(), *self.KINDS, "environment", "wings", "wing"]

    def whole(self):
        """The handle to change the system as a whole by, which would move numbers in use."""
        if self.arrays:
            raise BufferError("arrays over the system's numbers are still in use")
        return self.handle

    def names(self, kind):
        """The names of the components of a `kind`, one of `System.KINDS`, in order."""
        count = library.symawe_count(self.handle, kind.encode())
        return [library.symawe_name(self.handle, kind.encode(), k).decode()
                for k in range(count)]

    def ends(self, kind):
        """The indices of the two points that each of the "segments" joins, of the two bodies of
        each of the "tubes" or of the three points of each of the "faces", a row each."""
        ends = np.zeros((len(self.names(kind)), 3 if kind == "faces" else 2), np.intc)
        for index, joined in enumerate(ends):
            library.symawe_ends(self.handle, kind.encode(), index, joined)
        return ends

    def tube_lines(self, body_pos, body_quat, parts=12):
        """The centre line of every tube where the bodies are at `body_pos` [m] and `body_quat`,
        a row per body: where a point riding the tube is at each of `parts` equal parts of its
        chord, their ends included, as (tubes, `parts` + 1, 3)."""
        places = np.zeros((len(self.names("tubes")), parts + 1, 3))
        library.symawe_tube_lines(self.handle, np.ascontiguousarray(body_pos, float),
                                  np.ascontiguousarray(body_quat, float), parts, places)
        return places

    def add_mesh(self, aero_geometry=None, vsm_settings=None):
        """Give the wing its aerodynamic mesh from files, unless it has one or flies without
        panels.

        `aero_geometry` is an awesIO aerodynamic geometry or an .obj file, by default the one the
        settings name; `vsm_settings` a VortexStepMethod settings file, whose first wing says how
        panels are laid. An .obj file also gives a rigid wing the centre and inertia of its mass
        where the structure does not."""
        paths = (path and bytes(Path(path)) for path in (aero_geometry, vsm_settings))
        with networks() as directory:
            library.symawe_add_mesh(self.whole(), *paths, bytes(directory))

    def split_lines(self, n_parts):
        """Split every line outside the wing, but no rod, a segment with a `compression_frac` of
        1, into `n_parts` segments, as stiff and as heavy together as the line. The settings'
        `lines` do so for tethers and bridle lines apart."""
        library.symawe_split_lines(self.whole(), n_parts)

    def split_tubes(self, n_parts):
        """Split every tube into `n_parts` elements of equal length, joined by new bodies
        that each have 1/n_parts of the mean mass of the tube's end bodies."""
        library.symawe_split_tubes(self.whole(), n_parts)

    def remove_wing(self):
        """Take the wing's frame and aerodynamics off, leaving its points and lines."""
        library.symawe_remove_wing(self.whole())

    def use_live_polars(self, model_size="xlarge"):
        """Fly the wings of `aero_mode` pressure by polars and pressures that NeuralFoil's
        network of `model_size`, "xxsmall" to "xxxlarge", gives as their ribs bend, in place of
        their meshes' tables."""
        with networks() as directory:
            library.symawe_use_live_polars(self.whole(), bytes(directory), model_size.encode())

    def place(self, *transforms):
        """Turn the system about its base to where the `transforms` put it.

        A transform is a dictionary, angles in degrees: the `elevation` and `azimuth` of what it
        turns, seen from its base, and the `heading` of its nose. It may give a `name`; its
        `base_point`, else the one the wing flies about, with the `base_pos` [m] it is moved to,
        or `base_transform`, whose object is the base; what it turns, a `rot_point` or a `body`,
        else the wing; and the `points` and `bodies` that turn along, else all but the fixed
        points."""
        library.symawe_place(self.handle, transform_text(transforms))

    def document(self, name):
        """The system as it is placed, as the text of the structure document `name`, with all that
        others put in the one it was read from."""
        return taken(library.symawe_write_system(self.handle, name.encode()))

    def write(self, path, name):
        """Write the `document` `name` of the system."""
        Path(path).write_text(self.document(name), encoding="utf-8")


def read_system(structure, settings, conditions=None, strict=True, aero_geometry=None,
                vsm_settings=None):
    """The `System` of the files at these paths, the first three decompressed where they end in
    .gz, with the aerodynamic mesh of the last two (`System.add_mesh`) if the conditions give
    none."""
    system = System(read_text(structure), read_text(settings),
                    None if conditions is None else read_text(conditions), strict)
    if aero_geometry or vsm_settings:
        system.add_mesh(aero_geometry, vsm_settings)
    return system


def tube_mass(radius, length, areal_density):
    """Mass [kg] of the fabric of an inflated tube of a `radius` and `length` [m], of
    `areal_density` [kg/m²], to give to the bodies at its ends."""
    return library.symawe_tube_mass(radius, length, areal_density)


def project_file(project, entry):
    """The path of the file that the project file `project` names under `system` `entry`, such
    as `vsm_settings`, relative to itself."""
    try:
        name = taken(library.symawe_project_file(read_text(project), entry.encode()))
    except LibraryError as error:
        raise LibraryError(f"{project}: {error}") from None
    return Path(project).parent / name


def read_project(project, conditions=None):
    """The `System` of the `structural_geometry` and `sim_settings` that a project file names,
    with the `conditions` at a path and, if these give no aerodynamic mesh, that of the
    `aero_geometry` and `vsm_settings` it names, if any."""
    system = read_system(project_file(project, "structural_geometry"),
                         project_file(project, "sim_settings"), conditions)
    with networks() as directory:
        library.symawe_add_project_mesh(system.whole(), bytes(Path(project)), bytes(directory))
    return system
