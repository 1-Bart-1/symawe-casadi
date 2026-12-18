"""The sparse LU of the integrator's linear system, planned once on its pattern.

The unknowns come in small dense nodes, one per point, body or scalar. The plan picks the
order that fills in least (Markowitz), places every block of the factors in one array and
lists, per pivot, the blocks its elimination updates. The driver then factors by dense block
products alone, with no search and no pivoting between nodes: the systems are `I/h - J` of
damped mechanical systems, whose diagonal blocks dominate.
"""

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class Plan:
    """Pivot k eliminates the unknowns from `start[k]`, `width[k]` of them. Its blocks below
    the diagonal are numbers `below_pointer[k]` to `below_pointer[k + 1]` of the `below_*`
    arrays, and those to its right the same of the `right_*` arrays. Blocks are stored row by
    row, rows of three padded to four."""

    start: np.ndarray
    width: np.ndarray
    diagonal: np.ndarray
    below_pointer: np.ndarray
    below_node: np.ndarray
    "pivot each block's rows belong to"
    below_block: np.ndarray
    right_pointer: np.ndarray
    right_node: np.ndarray
    right_block: np.ndarray
    update_pointer: np.ndarray
    update_block: np.ndarray
    "block each pair (below, right) of a pivot is subtracted from"
    size: int
    slots: np.ndarray
    "place in the factors' array of each given entry"


def elimination_order(widths, below, right):
    """The nodes in the order to eliminate them, filling in `below[k]` and `right[k]`, the
    sets of nodes coupled to node k by its column and by its row."""
    def cost(k):
        return widths[k] * sum(widths[i] for i in below[k]) * sum(widths[j] for j in right[k])

    queue = [(cost(k), k) for k in range(len(widths))]
    heapq.heapify(queue)
    done, order = np.zeros(len(widths), bool), []
    while queue:
        expected, k = heapq.heappop(queue)
        if done[k]:
            continue
        if cost(k) > expected:
            heapq.heappush(queue, (cost(k), k))
            continue
        done[k] = True
        order.append(k)
        for i in below[k]:
            right[i].discard(k)
            right[i] |= right[k]
            right[i].discard(i)
        for j in right[k]:
            below[j].discard(k)
            below[j] |= below[k]
            below[j].discard(j)
        for i in below[k] | right[k]:
            heapq.heappush(queue, (cost(i), i))
    return order


def plan(starts, widths, rows, columns):
    """The `Plan` for a matrix with entries at `rows`, `columns`, its unknowns in nodes that
    start at `starts` and are `widths` wide."""
    n, n_unknowns = len(starts), int(np.sum(widths))
    node = np.repeat(np.arange(n), widths)
    coupled = np.unique(node[rows] * n + node[columns])
    below, right = [set() for _ in range(n)], [set() for _ in range(n)]
    for i, j in zip((coupled // n).tolist(), (coupled % n).tolist()):
        if i != j:
            below[j].add(i)
            right[i].add(j)
    order = elimination_order([int(width) for width in widths], below, right)
    position = np.empty(n, int)
    position[order] = np.arange(n)

    size, block = 0, {}
    below_pointer, right_pointer, update_pointer = [0], [0], [0]
    below_node, right_node, below_block, right_block, diagonal, update = [], [], [], [], [], []
    wide = [int(width) for width in widths]
    stride = np.where(np.asarray(widths) == 3, 4, widths)
    for k in order:
        rows_below, columns_right = (sorted(nodes, key=position.__getitem__)
                                     for nodes in (below[k], right[k]))
        for i, j in [(k, k)] + [(i, k) for i in rows_below] + [(k, j) for j in columns_right]:
            block[i, j] = size
            size += wide[i] * int(stride[j])
        diagonal.append(block[k, k])
        below_node += [position[i] for i in rows_below]
        right_node += [position[j] for j in columns_right]
        below_block += [block[i, k] for i in rows_below]
        right_block += [block[k, j] for j in columns_right]
        below_pointer.append(len(below_node))
        right_pointer.append(len(right_node))
    for k in order:
        rows_below, columns_right = (sorted(nodes, key=position.__getitem__)
                                     for nodes in (below[k], right[k]))
        update += [block[i, j] for i in rows_below for j in columns_right]
        update_pointer.append(len(update))

    within = np.arange(n_unknowns) - np.asarray(starts)[node]
    corner = np.array([block[i, j] for i, j in zip((coupled // n).tolist(),
                                                   (coupled % n).tolist())], int)
    pair = np.searchsorted(coupled, node[rows] * n + node[columns])
    slots = corner[pair] + within[rows] * stride[node[columns]] + within[columns]
    return Plan(np.asarray(starts)[order], np.asarray(widths)[order], np.array(diagonal),
                np.array(below_pointer), np.array(below_node, int), np.array(below_block, int),
                np.array(right_pointer), np.array(right_node, int), np.array(right_block, int),
                np.array(update_pointer), np.array(update, int), size, slots)
