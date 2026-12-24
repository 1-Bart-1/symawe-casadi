"""Kite systems, read from and written as awesIO structure documents."""

import gzip
import json
import weakref
from importlib import resources
from pathlib import Path

from .components import Component, Components
from .library import LibraryError, library, taken


def transform_text(transforms):
    """The `transforms` as the text the library reads."""
    return json.dumps({"transforms": transforms}).encode()


def read_text(path):
    """The bytes of a text file, decompressed where its name ends in .gz."""
    content = Path(path).read_bytes()
    return gzip.decompress(content) if str(path).endswith(".gz") else content


class System:
    """The kite system of the YAML text `structure`, with defaults from the YAML text
    `settings`.

    `conditions`, a JSON or YAML text, may give the wind (`wind_ground`, `wind_field`,
    `profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the brakes of the winches
    (`winch_brake`), the wing's aerodynamic mesh (`mesh`), how its loads are found (`aero_mode`)
    and what its motion adds (`unsteady`). The `wind_field` is `profile`, the ground wind along
    the height profile, or `per_point`, a wind of each point's own.

    The components of each of `System.KINDS` are an attribute, by index or name, and so are the
    `environment` and the `wing`, None where there is none. Their numbers are those that a model
    is built from, and of `Model.system` those of the model: `system.segments["kcu"].diameter`
    reads and sets one, `system.points[0].pos[2]` an element of an array.
    """

    KINDS = ("points", "segments", "pulleys", "tethers", "winches", "bodies", "tubes",
             "stations", "flaps")

    def __init__(self, structure, settings, conditions=None):
        texts = (text.encode() if isinstance(text, str) else text
                 for text in (structure, settings, conditions))
        self.adopt(library.symawe_read_system(*texts))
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
        if name == "wing":
            return Component(self, name, 0) if self.names(name) else None
        raise AttributeError(f"a system has no {name}")

    def __dir__(self):
        return [*super().__dir__(), *self.KINDS, "environment", "wing"]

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

    def split_lines(self, n_parts):
        """Split every line that carries drag and runs over no pulley into `n_parts` segments,
        as stiff and as heavy together as the line."""
        library.symawe_split_lines(self.whole(), n_parts)

    def split_tubes(self, n_parts):
        """Split every tube into `n_parts` elements of equal length, joined by new bodies
        that each have 1/n_parts of the mean mass of the tube's end bodies."""
        library.symawe_split_tubes(self.whole(), n_parts)

    def remove_wing(self):
        """Take the wing's frame and aerodynamics off, leaving its points and lines."""
        library.symawe_remove_wing(self.whole())

    def use_live_polars(self, model_size="xlarge"):
        """Fly the wing, one of `aero_mode` pressure, by polars and pressures that NeuralFoil's
        network of `model_size`, "xxsmall" to "xxxlarge", gives as its ribs bend, in place of the
        mesh's tables."""
        with resources.as_file(resources.files(__package__) / "neuralfoil") as directory:
            library.symawe_use_live_polars(self.whole(), str(directory).encode(),
                                           model_size.encode())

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
        """The system, which must have no wing, as the text of the structure document
        `name`."""
        return taken(library.symawe_write_system(self.handle, name.encode()))

    def write(self, path, name):
        """Write the system, which must have no wing, as the structure document `name`."""
        Path(path).write_text(self.document(name))


def read_system(structure, settings, conditions=None):
    """The `System` of the files at these paths, each decompressed where it ends in .gz."""
    return System(read_text(structure), read_text(settings),
                  None if conditions is None else read_text(conditions))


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
    with the `conditions` at a path."""
    return read_system(project_file(project, "structural_geometry"),
                       project_file(project, "sim_settings"), conditions)
