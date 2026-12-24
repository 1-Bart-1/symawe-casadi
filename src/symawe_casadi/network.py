"""A model as data: named fields of numbers and the stages that fill them in.

A field holds one column per point, segment, panel or whatever it belongs to. A stage adds to
fields from fields before it: a kernel evaluated over many instances, a constant matrix
combining columns, or a table looked up. The same description is evaluated symbolically by
CasADi (`evaluate`) and, laid out by `compiled`, by the compiled driver, so the wiring of a
model is written once.
"""

from dataclasses import dataclass, field

import casadi as ca
import numpy as np
import scipy.sparse as sp

from .kernels import LANES


def whole_lanes(count):
    """`count` rounded up to fill the lanes of its last block."""
    return -(-count // LANES) * LANES


@dataclass
class Field:
    """`count` columns of `size` numbers, starting at `offset` in the flat value vector:
    column after column, or, in `rows` of a whole number of lanes, number after number."""

    name: str
    size: int
    count: int
    offset: int
    base: np.ndarray
    "what the stages add to, (size, count)"
    rows: bool

    def at(self, columns):
        """Flat indices of the numbers of `columns`, (size, len(columns))."""
        columns, number = np.asarray(columns, int), np.arange(self.size)[:, None]
        if self.rows:
            return self.offset + number * whole_lanes(self.count) + columns
        return self.offset + self.size * columns + number

    @property
    def extent(self):
        """Numbers the field takes in the value vector."""
        return self.size * (whole_lanes(self.count) if self.rows else self.count)


@dataclass
class Apply:
    """A kernel over `count` instances. `inputs` maps each input to (field, columns) and
    `outputs` each output used to a list of (field, columns, weight per instance)."""

    kernel: object
    count: int
    inputs: dict
    constants: dict
    "(size, count) per constant of the kernel"
    outputs: dict


@dataclass
class Combine:
    """`target` += `source` @ `matrix`."""

    target: str
    source: str
    matrix: sp.coo_matrix


@dataclass
class Lookup:
    """Each column of `target` += the intercept and slope, table by table, of the lines its
    tables follow at its number in `source`. The tables are linear between the values of
    `grid` and keep their outer lines beyond it; `tables` is (n_tables, count, len(grid)).
    What reads the lines evaluates them, so between grid values they are constant."""

    target: str
    source: str
    grid: np.ndarray
    tables: np.ndarray


@dataclass
class Network:
    """Fields by name and the stages that fill them, in the order they run.

    A network the driver steps begins with its state's fields `x.*`, its parameters' `p.*` and
    the state's rates `d.*` in the order of `x.*`, each added with `rows=False`.
    """

    fields: dict = field(default_factory=dict)
    stages: list = field(default_factory=list)
    size: int = 0
    eliminate_first: tuple = ()
    "fields in the order the Jacobian's chain rule should go through them, before any other"

    def add_field(self, name, size, count, base=0.0, rows=True):
        base = np.broadcast_to(np.asarray(base, float), (size, count))
        self.fields[name] = Field(name, size, count, self.size, base, rows)
        self.size += self.fields[name].extent

    def apply(self, kernel, count, inputs, constants=None, outputs=None):
        """Evaluate `kernel` over `count` instances. An input is a field, or a field and the
        column each instance reads; a constant is one value for all or one column each. An
        output goes to a field, or to a list of (field, columns, weight)."""
        if not count:
            return
        everyone = np.arange(count)
        read = lambda source: (source, everyone) if isinstance(source, str) else (
            source[0], np.broadcast_to(np.asarray(source[1], int), count))
        write = lambda targets: [(targets, everyone, np.ones(count))] \
            if isinstance(targets, str) else [
            (name, np.asarray(columns, int), np.broadcast_to(np.asarray(weight, float), count))
            for name, columns, weight in targets]
        spread = lambda value, size: np.broadcast_to(
            np.asarray(value, float).reshape(size, -1) if np.size(value) > 1
            else np.asarray(value, float), (size, count))
        self.stages.append(Apply(
            kernel, count, {name: read(inputs[name]) for name in kernel.inputs},
            {name: spread(constants[name], size) for name, size in kernel.constants.items()},
            {name: write(targets) for name, targets in outputs.items()}))

    def combine(self, target, source, matrix):
        """Add the columns of `source` combined by `matrix`, (source.count, target.count)."""
        self.stages.append(Combine(target, source, sp.coo_matrix(matrix)))

    def copy(self, target, columns, source, weight=1.0):
        """Add column k of `source`, times `weight`, to column `columns[k]` of `target`."""
        columns = np.asarray(columns, int)
        self.combine(target, source, sp.coo_matrix(
            (np.broadcast_to(np.asarray(weight, float), len(columns)),
             (np.arange(len(columns)), columns)),
            shape=(self.fields[source].count, self.fields[target].count)))

    def look_up(self, target, source, grid, tables):
        self.stages.append(Lookup(target, source, np.asarray(grid, float),
                                  np.asarray(tables, float)))

    def base(self):
        """The value vector before any stage has added to it."""
        values = np.zeros(self.size)
        for f in self.fields.values():
            values[f.at(np.arange(f.count))] = f.base
        return values

    def evaluate(self, known, lookup):
        """The value of every field as CasADi expressions, those of the fields in `known`
        given; `lookup(stage, values)` gives the lines a `Lookup` finds."""
        values = {name: known.get(name, ca.SX(ca.DM(f.base))) for name, f in self.fields.items()}
        for stage in self.stages:
            if isinstance(stage, Combine):
                values[stage.target] += ca.mtimes(values[stage.source], sparse_dm(stage.matrix))
            elif isinstance(stage, Lookup):
                values[stage.target] += lookup(stage, values[stage.source])
            else:
                self.evaluate_kernel(stage, values)
        return values

    def evaluate_kernel(self, stage, values):
        args = [values[name][:, columns] for name, columns in stage.inputs.values()]
        args += [ca.DM(value) for value in stage.constants.values()]
        results = stage.kernel.function.map(stage.count).call(args)
        for name, result in zip(stage.kernel.outputs, results):
            for target, columns, weight in stage.outputs.get(name, ()):
                place = sp.coo_matrix((weight, (np.arange(stage.count), columns)),
                                      shape=(stage.count, self.fields[target].count))
                values[target] += ca.mtimes(result, sparse_dm(place))


def sparse_dm(matrix):
    """A scipy sparse matrix as a CasADi sparse constant."""
    matrix = sp.csc_matrix(matrix)
    matrix.sum_duplicates()
    matrix.sort_indices()
    pattern = ca.Sparsity(*matrix.shape, matrix.indptr, matrix.indices)
    return ca.DM(pattern, matrix.data)
