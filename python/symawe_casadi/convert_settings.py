"""A settings file of KiteUtils.jl and a structure document as the files this library reads.

    symawe-convert-settings <settings.yaml> <structure.yml> <new_settings.yml> \
        <new_structure.yml> [<depower tape> <length at 0 %> <length at 100 %>]

or `python -m symawe_casadi.convert_settings` with the same arguments.

What the settings say of the structure goes into it, where it does not say so itself: the
kite's mass, spread over the points of a wing that has no mass of its own; the drag coefficient
and damping of its lines; the drum and drive of its winches; the polar of a wing of flat
plates. The depower needs the lengths [m] of the segment that sets it. All that was moved or
dropped is told.
"""

import sys
from ctypes import byref, c_void_p
from pathlib import Path

import numpy as np

from .library import library, taken


def convert(settings, structure, tape=None):
    """The texts of the settings and of the structure document that this library reads, from
    those of KiteUtils.jl, and what became of each `(section, key)` that the new settings do
    not have. `tape` is the name of the segment that sets the depower and its lengths [m] at
    0 % and at 100 %."""
    name, released, pulled = tape or (None, 0.0, 0.0)
    texts = [c_void_p() for _ in range(3)]
    library.symawe_convert_settings(settings.encode(), structure.encode(),
                                    name and name.encode(), np.array([released, pulled], float),
                                    *map(byref, texts))
    new_settings, new_structure, lines = map(taken, texts)
    told = (line.split(": ", 1) for line in lines.splitlines())
    return new_settings, new_structure, {tuple(key.split(" ", 1)): what for key, what in told}


def main(settings, structure, new_settings, new_structure, *tape):
    """Write the two files this library reads from those of KiteUtils.jl, and print what became
    of each key that was moved or dropped."""
    given = (Path(file).read_text(encoding="utf-8") for file in (settings, structure))
    new, document, told = convert(*given, tape)
    Path(new_settings).write_text(new, encoding="utf-8")
    Path(new_structure).write_text(document, encoding="utf-8")
    for (section, key), what in told.items():
        print(f"{section} {key}: {what}")


def run():
    """What the command `symawe-convert-settings` does with its arguments."""
    if not 4 <= len(sys.argv) - 1 <= 7 or len(sys.argv) - 1 in (5, 6):
        sys.exit(__doc__)
    main(*sys.argv[1:])


if __name__ == "__main__":
    run()
