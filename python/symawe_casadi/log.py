"""The log of a flight: its time and fields after every step, kept by a model or read from a
file."""

import weakref
from ctypes import byref, c_int
from pathlib import Path

import numpy as np

from .library import LibraryError, library, taken


class Log:
    """The time [s] of a flight and some of its fields after each of its steps: the one a model
    keeps, which grows as it flies, or one of a file.

    `log[field]` holds the field after every step, (steps, rows, columns) with one row per
    component, and `log.states` the states, a row each.
    """

    def __init__(self, handle, model=None):
        self.handle, self.model = handle, model  # a model's log lasts as long as the model
        if model is None:
            weakref.finalize(self, library.symawe_free_log, handle)

    def __len__(self):
        return library.symawe_log_n_steps(self.handle)

    @property
    def time(self):
        """The time [s] after each step."""
        time = np.zeros(len(self))
        library.symawe_log_time(self.handle, time)
        return time

    @property
    def fields(self):
        """The names of the fields that the log holds, those of the state first."""
        return [library.symawe_log_field_name(self.handle, k).decode()
                for k in range(library.symawe_log_n_fields(self.handle))]

    def shape(self, field):
        """Rows and columns of a `field`, one row per component."""
        size, count = c_int(), c_int()
        library.symawe_log_field_shape(self.handle, field.encode(), byref(size), byref(count))
        return count.value, size.value

    def names(self, field):
        """The names of the components that the rows of a `field` belong to, none where they
        have no names."""
        try:
            return [library.symawe_log_column_name(self.handle, field.encode(), k).decode()
                    for k in range(self.shape(field)[0])]
        except LibraryError:
            return []

    def __getitem__(self, field):
        numbers = np.zeros((len(self), *self.shape(field)))
        library.symawe_log_read(self.handle, field.encode(), numbers)
        return numbers

    @property
    def states(self):
        """The state after each step, a row each."""
        parts = [self[field].reshape(len(self), -1) for field in self.fields
                 if field.startswith("x.")]
        return np.concatenate(parts, axis=1)

    def save(self, path):
        """Write the log as a JSON file that holds every number as it is."""
        Path(path).write_text(taken(library.symawe_write_log(self.handle)), encoding="utf-8")


def load_log(path):
    """The `Log` of a file that `Log.save` wrote."""
    return Log(library.symawe_read_log(Path(path).read_bytes()))
