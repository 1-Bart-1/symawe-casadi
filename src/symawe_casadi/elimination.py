"""The sparse Jacobian of a network from its kernels' small ones, as a list of products.

Every stage's derivative is an edge list between numbers of the value vector. Eliminating the
fields between the state and its rate by the chain rule leaves the Jacobian. That is worked
out once, on the pattern alone, and gives a program `pool[target] += pool[a] * pool[b]` over
one pool of numbers, which the driver runs at every state. The products of one elimination do
not read each other's sums, so they run in any order, and those whose numbers follow each
other in the pool run `WIDTH` at once.
"""

from dataclasses import dataclass

import numpy as np

from .kernels import LANES
from .network import Combine, Lookup

WIDTH = 4
"products one instruction takes"
SUMS = 1 << 40
"where the sums are numbered from until the size of the pool before them is known"


@dataclass
class Program:
    """The products in order, and where the pool then holds the Jacobian."""

    stage_offsets: list
    "start in the pool of the derivatives of each kernel stage"
    on_rate_path: list
    "whether the state's rate depends on each stage"
    constants_offset: int
    constants: np.ndarray
    sums_offset: int
    "from here to `size` the pool starts at zero"
    size: int
    phases: np.ndarray
    """per elimination, how many entries of `target`, `a` and `b` stand for `WIDTH` products in
    a row, how many for as many that share their b, and how many for one"""
    target: np.ndarray
    a: np.ndarray
    b: np.ndarray
    rows: np.ndarray
    "flat index of the rate each entry of the result belongs to"
    columns: np.ndarray
    "flat index of the state it is the derivative to"
    entries: np.ndarray
    "place in the pool"


def blocks_of(count):
    """Blocks of `LANES` instances that hold `count`."""
    return -(-count // LANES)


def in_lane_order(a, b):
    """The order of the products of `a` and `b` that takes neighbours in the pool together:
    the k-th product of each number in a lane, then the k + 1-th."""
    by_a = np.lexsort((b, a))
    first = np.r_[True, np.diff(a[by_a]) != 0]
    start = np.flatnonzero(first)[np.cumsum(first) - 1]
    turn = np.empty(len(a), int)
    turn[by_a] = np.arange(len(a)) - start
    return np.lexsort((b, a, turn, a // LANES))


def in_batches(target, a, b):
    """The products regrouped as (counts, target, a, b): first those that run `WIDTH` at once
    with consecutive numbers, then those that share their b, each by its first product, and
    then the single ones."""
    steps = np.stack([np.diff(values) for values in (target, a, b)], axis=1)
    kind = np.zeros(len(steps), int)
    for number, step in enumerate(((1, 1, 1), (1, 1, 0), (1, 0, 1)), 1):
        kind[np.all(steps == step, axis=1)] = number
    breaks = (kind == 0) | np.r_[False, (kind[1:] != kind[:-1]) & (kind[:-1] != 0)]
    start = np.r_[0, np.flatnonzero(breaks) + 1][:len(target)]
    length = np.diff(np.r_[start, len(target)])
    within = np.arange(len(target)) - np.repeat(start, length)
    whole = within < np.repeat(length // WIDTH * WIDTH, length)
    lead = np.flatnonzero(whole & (within % WIDTH == 0))
    of_lead = kind[lead]
    swapped = of_lead == 3
    first, second = np.where(swapped, b[lead], a[lead]), np.where(swapped, a[lead], b[lead])
    along, shared = of_lead == 1, of_lead > 1
    pick = lambda values, single: np.r_[values[along], values[shared], single[~whole]]
    return ((along.sum(), shared.sum(), (~whole).sum()), pick(target[lead], target),
            pick(first, a), pick(second, b))


def stage_edges(network, stage, offset):
    """Rows, columns, places in the pool and weights of a kernel stage's derivatives, its own
    numbers starting at `offset`, and how many those are."""
    pattern = stage.kernel.jacobian.sparsity()
    nz_row, nz_col = np.array(pattern.row()), np.repeat(np.arange(pattern.size2()),
                                                        np.diff(pattern.colind()))
    inputs = np.vstack([network.fields[name].at(columns)
                        for name, columns in stage.inputs.values()])
    instance = np.arange(stage.count)
    place = (offset + (instance // LANES * len(nz_row) + np.arange(len(nz_row))[:, None])
             * LANES + instance % LANES)
    first, parts = 0, []
    for name, expression in stage.kernel.outputs.items():
        size = expression.numel()
        within = (nz_row >= first) & (nz_row < first + size)
        for field, columns, weight in stage.outputs.get(name, ()):
            rows = network.fields[field].at(columns)[nz_row[within] - first]
            parts.append((rows, inputs[nz_col[within]], place[within],
                          np.broadcast_to(weight, rows.shape)))
        first += size
    return (*(np.concatenate([part[k].ravel() for part in parts]) for k in range(4)),
            blocks_of(stage.count) * len(nz_row) * LANES)


class Eliminator:
    """The edges left between the numbers of a network, and the program so far."""

    def __init__(self, network):
        self.n = network.size
        self.fields = network.fields
        self.stage_offsets, edges, matrices, size = [], [], [], 0
        for stage in network.stages:
            if isinstance(stage, Combine):
                source, target = network.fields[stage.source], network.fields[stage.target]
                rows, columns = target.at(stage.matrix.col), source.at(stage.matrix.row)
                weight = np.broadcast_to(stage.matrix.data, rows.shape)
                edges.append([rows.ravel(), columns.ravel(), np.full(rows.size, -1),
                              weight.ravel()])
                self.stage_offsets.append(0)
                continue
            if isinstance(stage, Lookup):
                self.stage_offsets.append(0)
                continue
            *edge, used = stage_edges(network, stage, size)
            edges.append(edge)
            self.stage_offsets.append(size)
            size += used
        self.constants_offset = size
        self.constants = [1.0]
        edges = self.relevant(edges)
        self.on_rate_path = self.rate_path(network)
        self.remaining = {name: f for name, f in network.fields.items()
                          if name[:2] not in ("x.", "p.", "d.")}
        self.products = []
        self.n_sums = 0
        self.rows = self.columns = self.places = np.zeros(0, int)
        self.owned = np.zeros(0, bool)
        row, column, place, weight = (np.concatenate(part) for part in zip(*edges))
        constant = self.constant(weight)
        place = np.where(place < 0, constant, place)
        self.accumulate(row, column, place, np.where(place == constant, self.one, constant))

    @property
    def one(self):
        return self.constants_offset

    def constant(self, values):
        """Places in the pool of the constants `values`."""
        found, inverse = np.unique(values, return_inverse=True)
        known = {value: k for k, value in enumerate(self.constants)}
        places = np.array([known.setdefault(value, len(known)) for value in found.tolist()],
                          int)
        self.constants = list(known)
        return self.constants_offset + places[inverse.ravel()]

    def relevant(self, edges):
        """The edges on a path from the state to its rate."""
        reached, leads = np.zeros(self.n, bool), np.zeros(self.n, bool)
        for name, f in self.fields.items():
            part = slice(f.offset, f.offset + f.extent)
            reached[part] = name.startswith("x.")
            leads[part] = name.startswith("d.")
        for row, column, _, weight in edges:
            reached[row[reached[column] & (weight != 0)]] = True
        for row, column, _, weight in reversed(edges):
            leads[column[leads[row] & (weight != 0)]] = True
        keep = [reached[edge[1]] & leads[edge[0]] & (edge[3] != 0) for edge in edges]
        return [[part[mask] for part in edge] for edge, mask in zip(edges, keep)]

    @staticmethod
    def rate_path(network):
        """Whether the state's rate depends on each stage, through its value or derivative."""
        needed = {name for name in network.fields if name.startswith("d.")}
        on_path = []
        for stage in reversed(network.stages):
            simple = isinstance(stage, (Combine, Lookup))
            writes = {stage.target} if simple else {
                target[0] for targets in stage.outputs.values() for target in targets}
            on_path.append(bool(writes & needed))
            if on_path[-1]:
                needed |= {stage.source} if simple else {name for name, _ in
                                                         stage.inputs.values()}
        return on_path[::-1]

    def is_constant(self, place):
        return (place >= self.constants_offset) \
            & (place < self.constants_offset + len(self.constants))

    def accumulate(self, row, column, a, b):
        """Add the products of the pool's numbers at `a` and `b` to the edges (row, column)."""
        present = np.flatnonzero(np.isin(self.rows * self.n + self.columns,
                                         row * self.n + column))
        in_place = self.owned[present]
        moved = present[~in_place]
        rest = np.ones(len(self.rows), bool)
        rest[present] = False
        key = np.r_[row * self.n + column, (self.rows * self.n + self.columns)[moved]]
        a = np.r_[a, self.places[moved]]
        b = np.r_[b, np.full(len(moved), self.one)]
        keys, group, count = np.unique(key, return_inverse=True, return_counts=True)
        place = np.full(len(keys), -1)
        old_key = (self.rows * self.n + self.columns)[present[in_place]]
        place[np.searchsorted(keys, old_key)] = self.places[present[in_place]]

        swap = a == self.one
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        alone = (count[group] == 1) & (place[group] < 0)
        alias = alone & (b == self.one)
        place[group[alias]] = a[alias]
        owned = ~np.isin(np.arange(len(keys)), group[alias])
        fold = alone & ~alias & self.is_constant(a) & self.is_constant(b)
        values = np.array(self.constants)
        place[group[fold]] = self.constant(values[a[fold] - self.constants_offset]
                                           * values[b[fold] - self.constants_offset])
        owned[group[fold]] = False
        summed = np.flatnonzero(~(alias | fold))
        a, b, group = a[summed], b[summed], group[summed]
        order = in_lane_order(a, b)
        a, b, group = a[order], b[order], group[order]
        met, when = np.unique(group, return_index=True)
        new = met[np.argsort(when)]
        new = new[place[new] < 0]
        place[new] = SUMS + self.n_sums + np.arange(len(new))
        self.n_sums += len(new)
        self.products.append(in_batches(place[group], a, b))
        self.rows = np.r_[self.rows[rest], keys // self.n]
        self.columns = np.r_[self.columns[rest], keys % self.n]
        self.places = np.r_[self.places[rest], place]
        self.owned = np.r_[self.owned[rest], owned]

    def eliminate(self, first):
        """Eliminate the fields named in `first`, then every other, each time the one that
        costs the fewest products."""
        in_order = [name for name in first if name in self.remaining]
        while self.remaining:
            work = np.bincount(self.columns, minlength=self.n) \
                * np.bincount(self.rows, minlength=self.n)
            cost = {name: work[f.offset:f.offset + f.extent].sum()
                    for name, f in self.remaining.items()}
            f = self.remaining.pop(in_order.pop(0) if in_order else min(cost, key=cost.get))
            within = lambda index: (index >= f.offset) & (index < f.offset + f.extent)
            leaving, entering = within(self.columns), within(self.rows)
            through, a = self.columns[leaving], self.places[leaving]
            order = np.argsort(self.rows[entering], kind="stable")
            sources = self.rows[entering][order]
            first = np.searchsorted(sources, through, "left")
            number = np.searchsorted(sources, through, "right") - first
            pair = np.repeat(np.arange(len(through)), number)
            other = order[np.repeat(first - np.r_[0, np.cumsum(number)[:-1]], number)
                          + np.arange(number.sum())]
            row, column = self.rows[leaving][pair], self.columns[entering][other]
            b = self.places[entering][other]
            keep = ~(leaving | entering)
            for name in ("rows", "columns", "places", "owned"):
                setattr(self, name, getattr(self, name)[keep])
            self.accumulate(row, column, a[pair], b)


def eliminate(network):
    """The `Program` for the Jacobian of `network`."""
    edges = Eliminator(network)
    edges.eliminate(network.eliminate_first)
    sums = edges.constants_offset + len(edges.constants)
    final = lambda place: np.where(place >= SUMS, sums - SUMS + place, place)
    phases, *products = zip(*edges.products)
    return Program(edges.stage_offsets, edges.on_rate_path, edges.constants_offset,
                   np.array(edges.constants), sums, sums + edges.n_sums, np.array(phases),
                   *(final(np.concatenate(part)) for part in products), edges.rows, edges.columns,
                   final(edges.places))
