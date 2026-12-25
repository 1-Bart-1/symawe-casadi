"""Kite systems, read from and written as awesIO structure documents."""

import gzip
import weakref
from ctypes import c_char_p, cast
from pathlib import Path

from .library import library


def read_text(path):
    """The bytes of a text file, decompressed where its name ends in .gz."""
    content = Path(path).read_bytes()
    return gzip.decompress(content) if str(path).endswith(".gz") else content


class System:
    """The kite system of the YAML text `structure`, with defaults from the YAML text
    `settings`.

    `conditions`, a JSON or YAML text, may give the wind (`wind_ground`, `profile_law`,
    `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the brakes of the winches (`winch_brake`) and the
    wing's aerodynamic mesh (`mesh`).
    """

    KINDS = ("points", "segments", "pulleys", "tethers", "winches", "bodies", "tubes")

    def __init__(self, structure, settings, conditions=None):
        texts = (text.encode() if isinstance(text, str) else text
                 for text in (structure, settings, conditions))
        self.handle = library.symawe_read_system(*texts)
        weakref.finalize(self, library.symawe_free_system, self.handle)

    def names(self, kind):
        """The names of the components of a `kind`, one of `System.KINDS`, in
        order."""
        count = library.symawe_count(self.handle, kind.encode())
        return [library.symawe_name(self.handle, kind.encode(), k).decode()
                for k in range(count)]

    def split_lines(self, n_parts):
        """Split every line that carries drag and runs over no pulley into `n_parts` segments,
        as stiff and as heavy together as the line."""
        library.symawe_split_lines(self.handle, n_parts)

    def split_tubes(self, n_parts):
        """Split every tube into `n_parts` elements of equal length, joined by new bodies
        that each have 1/n_parts of the mean mass of the tube's end bodies."""
        library.symawe_split_tubes(self.handle, n_parts)

    def remove_wing(self):
        """Take the wing's frame and aerodynamics off, leaving its points and lines."""
        library.symawe_remove_wing(self.handle)

    def document(self, name):
        """The system, which must have no wing, as the text of the structure document
        `name`."""
        text = library.symawe_write_system(self.handle, name.encode())
        try:
            return cast(text, c_char_p).value.decode()
        finally:
            library.symawe_free_text(text)

    def write(self, path, name):
        """Write the system, which must have no wing, as the structure document `name`."""
        Path(path).write_text(self.document(name))


def read_system(structure, settings, conditions=None):
    """The `System` of the files at these paths, each decompressed where it ends in .gz."""
    return System(read_text(structure), read_text(settings),
                  None if conditions is None else read_text(conditions))
