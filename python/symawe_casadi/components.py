"""The components of a kite system, whose numbers are read and changed where the library holds
them."""

from collections.abc import Sequence
from ctypes import addressof, byref

import numpy as np

from .library import LibraryError, Property, library, taken


class Held:
    """Numbers of the library that numpy takes for an array, and what keeps them there."""

    def __init__(self, owner, found, shape):
        self.owner = owner
        self.__array_interface__ = {"version": 3, "typestr": "<f8", "shape": shape,
                                    "data": (addressof(found.numbers.contents), False)}


class Component:
    """One component of a system: its numbers are attributes, listed by `dir`, those of the own
    of the law that it follows last.

    A single one reads as a number, a truth or an integer; more are an array over the library's
    own memory, whose elements may be assigned. Those that cannot be changed are read-only, and
    setting them says why.
    """

    __slots__ = ("system", "kind", "index")

    def __init__(self, system, kind, index):
        for name, value in zip(self.__slots__, (system, kind, index)):
            object.__setattr__(self, name, value)

    def find(self, name):
        """The property `name` and the shape of its array, a row per column of numbers."""
        found = Property()
        try:
            library.symawe_find_property(self.system.handle, self.kind.encode(), self.index,
                                         name.encode(), byref(found))
        except LibraryError as error:
            raise AttributeError(str(error)) from None
        return found, tuple(n for n in (found.count, found.size) if n != 1)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name == "name" and self.kind != "environment":
            return library.symawe_name(self.system.handle, self.kind.encode(),
                                       self.index).decode()
        found, shape = self.find(name)
        if not shape:
            return found.TYPES[found.kind](found.numbers[0])
        held = Held(self.system, found, shape)
        array = np.asarray(held)
        if found.refusal:
            array = array.copy()
            array.flags.writeable = False
        else:
            self.system.arrays.add(held)
        return array

    def __setattr__(self, name, value):
        found, shape = self.find(name)
        if found.refusal:
            raise AttributeError(found.refusal.decode())
        if np.shape(value) != shape:
            raise ValueError(f"{name} takes numbers of shape {shape}, not {np.shape(value)}")
        np.asarray(Held(self.system, found, shape))[...] = value

    def __dir__(self):
        of = self.system.handle, self.kind.encode(), self.index
        own = [taken(library.symawe_own_property_name(*of, k))
               for k in range(library.symawe_n_own_properties(*of))]
        return [*super().__dir__(), *property_names(self.kind), *own]

    def __repr__(self):
        return f"<{self.kind} {self.index} of a {type(self.system).__name__}>"


class Components(Sequence):
    """The components of a kind, by index from 0 or by name."""

    def __init__(self, system, kind):
        self.system, self.kind = system, kind

    def __len__(self):
        return library.symawe_count(self.system.handle, self.kind.encode())

    def __getitem__(self, which):
        if isinstance(which, str):
            names = self.system.names(self.kind)
            if which not in names:
                raise KeyError(f"no {self.kind} named {which}")
            return Component(self.system, self.kind, names.index(which))
        if isinstance(which, slice):
            return [self[k] for k in range(len(self))[which]]
        return Component(self.system, self.kind, range(len(self))[which])


def property_names(kind):
    """The names of the numbers that a `kind` of component has: `environment`, `wing` or one of
    `System.KINDS`."""
    return [taken(library.symawe_property_name(kind.encode(), k))
            for k in range(library.symawe_n_properties(kind.encode()))]
