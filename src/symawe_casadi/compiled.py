"""Models and wings laid out as the arrays the compiled driver works on."""

import ctypes
from ctypes import POINTER, c_double, c_int, c_long

import numpy as np
import scipy.sparse as sp

from .codegen import LANES, library
from .elimination import blocks_of, eliminate
from .factorization import plan
from .kernels import KERNELS
from .network import Combine, Lookup

INT, LONG, DOUBLE = POINTER(c_int), POINTER(c_long), POINTER(c_double)
TYPES = {INT: np.dtype(c_int), LONG: np.dtype(c_long), DOUBLE: np.dtype(c_double)}
TIMERS = ("right-hand side", "Jacobian", "factorization", "triangular solves", "VSM", "flight")
"what the driver sums the CPU seconds of where `timed` is set, the whole `flight` last"


class Record(ctypes.Structure):
    """A C struct whose pointer fields take numpy arrays; `given` keeps what they point to."""

    def __setattr__(self, name, value):
        kind = dict(self._fields_).get(name)
        if kind is None:
            return object.__setattr__(self, name, value)
        if kind in TYPES:
            value = np.ascontiguousarray(value, TYPES[kind]).ravel()
        vars(self).setdefault("given", {})[name] = value
        super().__setattr__(name, value.ctypes.data_as(kind) if kind in TYPES else value)


class Table(Record):
    _fields_ = [("count", c_int), ("size", c_int), ("n_cells", c_int), ("n_buckets", c_int),
                ("grid", DOUBLE), ("lines", DOUBLE), ("buckets", INT),
                ("buckets_per_unit", c_double)]


class Stage(Record):
    _fields_ = [("kind", c_int), ("on_rate_path", c_int), ("kernel", c_int),
                ("count", c_int), ("n_inputs", c_int), ("n_constants", c_int),
                ("n_nonzeros", c_int), ("n_targets", c_int),
                ("inputs", INT), ("constants", DOUBLE), ("target_slots", INT),
                ("targets", INT), ("weights", DOUBLE), ("table", Table),
                ("derivatives", c_long)]


class Plan(Record):
    _fields_ = [("n_nodes", c_int), ("start", INT), ("width", INT), ("below_pointer", INT),
                ("below_node", INT), ("right_pointer", INT), ("right_node", INT),
                ("diagonal", LONG), ("below_block", LONG), ("right_block", LONG),
                ("update_pointer", LONG), ("update_block", LONG), ("size", c_long)]


class CompiledModel(Record):
    _fields_ = [("n_values", c_int), ("n_states", c_int), ("n_parameters", c_int),
                ("rate_offset", c_int), ("n_stages", c_int), ("stages", POINTER(Stage)),
                ("base", DOUBLE), ("values", DOUBLE), ("n_phases", c_long),
                ("n_entries", c_long), ("sums_offset", c_long), ("pool_size", c_long),
                ("phases", LONG), ("product_target", INT), ("product_a", INT), ("product_b", INT),
                ("entry_place", INT), ("entry_slot", LONG), ("diagonal_slot", LONG),
                ("pool", DOUBLE), ("jacobian", DOUBLE), ("factors", DOUBLE), ("plan", Plan),
                ("abstol", c_double), ("reltol", c_double), ("step_size", c_double),
                ("n_rates", c_long), ("n_jacobians", c_long), ("n_factorizations", c_long),
                ("n_steps", c_long), ("n_rejected", c_long), ("timed", c_int),
                ("seconds", c_double * len(TIMERS))]


class CompiledWing(Record):
    _fields_ = [("n_panels", c_int), ("max_iterations", c_int), ("relaxation", c_double),
                ("rtol", c_double), ("core_fraction", c_double), ("lift", Table),
                ("panel_kernel", c_int), ("weight_kernel", c_int), ("horseshoe_kernel", c_int),
                ("self_kernel", c_int), ("flow_kernel", c_int), ("update_kernel", c_int),
                ("edges_le", c_int), ("edges_te", c_int), ("inflow", c_int), ("induced", c_int),
                ("chord_weight", c_int), ("circulation", DOUBLE), ("n_solves", c_long),
                ("n_iterations", c_long)]


def aligned(values):
    """A copy of `values`, flat, that starts at a cache line."""
    values = np.ravel(values)
    memory = np.empty(values.size + 8)
    start = -(memory.ctypes.data // 8) % 8
    memory[start:start + values.size] = values
    return memory[start:start + values.size]


def in_lanes(columns):
    """(numbers, count) columns as [block][number][lane], the last column repeated to fill."""
    numbers, count = columns.shape
    blocks = blocks_of(count)
    filled = columns[:, np.minimum(np.arange(blocks * LANES), count - 1)]
    return filled.reshape(numbers, blocks, LANES).transpose(1, 0, 2)


def places_in_lanes(network, ends, spare):
    """The flat indices of the (field, columns) pairs `ends` as [block][number][lane], ~i
    first where a block's are i, i + 1, ... and the lanes left over lie in the field's padding;
    `spare` fills those lanes elsewhere, unless None, which repeats the last column there."""
    blocks = []
    for name, columns in ends:
        f, count = network.fields[name], len(columns)
        places = in_lanes(f.at(columns))
        used = (np.arange(len(places) * LANES) < count).reshape(-1, 1, LANES)
        in_a_row = np.all((places == places[..., :1] + np.arange(LANES)) | ~used, axis=-1)
        first = columns[(len(places) - 1) * LANES]
        fills_field = f.rows and first % LANES == 0 and columns[-1] == f.count - 1
        in_a_row &= fills_field | np.all(used, axis=-1)
        if spare is not None:
            places = np.where(used, places, spare)
        places[in_a_row, 0] = ~places[in_a_row, 0]
        blocks.append(places)
    return np.concatenate(blocks, axis=1)


def table_of(grid, tables):
    """The `Table` of `tables`, (n_tables, count, len(grid)), linear between the `grid`
    values."""
    tables = np.asarray(tables)
    n_tables, count, n_grid = tables.shape
    slopes = np.diff(tables) / np.diff(grid)
    lines = np.stack([tables[..., :-1] - slopes * grid[:-1], slopes], axis=1)
    per_unit = 1 / np.min(np.diff(grid))
    n_buckets = int(np.ceil((grid[-1] - grid[0]) * per_unit))
    cells = np.searchsorted(grid, grid[0] + np.arange(n_buckets) / per_unit, "right") - 1
    return Table(count=count, size=2 * n_tables, n_cells=n_grid - 1, n_buckets=n_buckets,
                 grid=grid, lines=np.transpose(lines, (2, 3, 0, 1)),
                 buckets=np.clip(cells, 0, n_grid - 2), buckets_per_unit=per_unit)


def compiled_stage(network, stage, derivatives):
    """The `Stage` of a network's stage, its derivatives at `derivatives` in the pool."""
    if isinstance(stage, Combine):
        source, target = network.fields[stage.source], network.fields[stage.target]
        inputs, targets = source.at(stage.matrix.row), target.at(stage.matrix.col)
        return Stage(kind=1, count=inputs.size, inputs=inputs, targets=targets,
                     weights=np.broadcast_to(stage.matrix.data, inputs.shape))
    if isinstance(stage, Lookup):
        source, target = network.fields[stage.source], network.fields[stage.target]
        everyone = np.arange(target.count)
        return Stage(kind=2, count=target.count, inputs=source.at(everyone),
                     targets=target.at(everyone).T, table=table_of(stage.grid, stage.tables))
    kernel, first = stage.kernel, 0
    slots, targets, weights = [], [], []
    for name, expression in kernel.outputs.items():
        size = expression.numel()
        for field, columns, weight in stage.outputs.get(name, ()):
            slots.append(first + np.arange(size))
            targets.append((field, columns))
            weights.append(np.broadcast_to(weight, (size, stage.count)))
        first += size
    constants = np.vstack([np.zeros((0, stage.count)), *stage.constants.values()])
    return Stage(kind=0, kernel=kernel_number(kernel.name), count=stage.count,
                 n_inputs=sum(kernel.inputs.values()), n_constants=len(constants),
                 n_nonzeros=kernel.jacobian.nnz(), n_targets=sum(map(len, slots)),
                 inputs=places_in_lanes(network, stage.inputs.values(), None),
                 constants=aligned(in_lanes(constants)), target_slots=np.concatenate(slots),
                 targets=places_in_lanes(network, targets, network.size),
                 weights=in_lanes(np.vstack(weights)), derivatives=derivatives)


def kernel_number(name):
    """The place of the kernel `name` in the compiled library's table."""
    return list(KERNELS).index(name)


def fields_of(network, prefix):
    """The fields of `network` whose names start with `prefix`, in order."""
    return [f for name, f in network.fields.items() if name.startswith(prefix)]


def in_one_run(fields, start):
    """Whether `fields` lie column after column, one after the other, from `start`."""
    ends = start + np.cumsum([0] + [f.extent for f in fields])
    return all(not f.rows and f.offset == end for f, end in zip(fields, ends))


def driver_fields(network):
    """The fields `x.*`, `p.*` and `d.*` of `network`, refused unless laid out as the driver
    reads them: `x.*` then `p.*` from the start, `d.*` in one run in the order of `x.*`."""
    states, parameters, rates = (fields_of(network, prefix) for prefix in ("x.", "p.", "d."))
    shape = lambda fields: [(f.name[2:], f.size, f.count) for f in fields]
    if not (states and in_one_run(states + parameters, 0) and shape(rates) == shape(states)
            and in_one_run(rates, rates[0].offset)):
        raise ValueError("the driver steps a network that begins with its fields x.* and p.*,"
                         " with d.* in the order of x.*, each added with rows=False")
    return states, parameters, rates


def compile_model(network, abstol, reltol):
    """`network` as the driver's struct, its Jacobian and the LU of its systems planned."""
    states, parameters, rates = driver_fields(network)
    n = sum(f.extent for f in states)
    program = eliminate(network)
    rate_offset = rates[0].offset
    starts = [f.offset + f.size * np.arange(f.count) for f in states]
    widths = [np.full(f.count, f.size) for f in states]
    diagonal = np.arange(n)
    lu = plan(np.concatenate(starts), np.concatenate(widths),
              np.r_[program.rows - rate_offset, diagonal], np.r_[program.columns, diagonal])
    parts = [compiled_stage(network, stage, offset)
             for stage, offset in zip(network.stages, program.stage_offsets)]
    for part, on_path in zip(parts, program.on_rate_path):
        part.on_rate_path = on_path
    stages = (Stage * len(parts))(*parts)
    pool = aligned(np.zeros(program.size))
    pool[program.constants_offset:][:len(program.constants)] = program.constants
    compiled = CompiledModel(
        n_values=network.size, n_states=n,
        n_parameters=sum(f.extent for f in parameters),
        rate_offset=rate_offset, n_stages=len(stages), stages=stages,
        base=network.base(), values=aligned(np.zeros(network.size + 1)),
        n_phases=len(program.phases), phases=program.phases,
        n_entries=len(program.entries), sums_offset=program.sums_offset,
        pool_size=program.size, product_target=program.target, product_a=program.a,
        product_b=program.b, entry_place=program.entries, entry_slot=lu.slots[:-n],
        diagonal_slot=lu.slots[-n:], pool=pool, jacobian=aligned(np.zeros(lu.size)),
        factors=aligned(np.zeros(lu.size)), abstol=abstol, reltol=reltol,
        plan=Plan(n_nodes=len(lu.start),
                  **{name: value for name, value in vars(lu).items() if name != "slots"}))
    compiled.parts = parts
    compiled.pattern = program.rows - rate_offset, program.columns
    return compiled


def compile_wing(n_panels, alpha_grid, cl, settings, places=None):
    """A Vortex-Step-Method wing of `n_panels` with lift tables `cl` as the driver's struct.
    `places` gives where a model's values hold its section edges, inflow and solution."""
    return CompiledWing(
        n_panels=n_panels, max_iterations=settings.max_iterations,
        relaxation=settings.relaxation, rtol=settings.rtol,
        core_fraction=settings.core_fraction, lift=table_of(alpha_grid, [cl]),
        panel_kernel=kernel_number("vortex_panel"),
        weight_kernel=kernel_number("chord_weight"),
        horseshoe_kernel=kernel_number("horseshoe"),
        self_kernel=kernel_number("section_self_induction"),
        flow_kernel=kernel_number("section_flow"),
        update_kernel=kernel_number("circulation_update"), circulation=np.zeros(n_panels),
        **(places or {}))


def solve_circulation(wing, le, te, inflow, circulation):
    """Circulation (n,), influence matrix (3n, n), iterations taken, induced velocity (3n,) and
    chord weights (n,) of the compiled `wing` for its section edges and panel inflow,
    (3, n + 1) and (3, n), from `circulation`."""
    n = wing.n_panels
    arrays = [np.array(value, float).ravel("F") for value in (le, te, inflow, circulation)]
    induced, weights, influence = np.zeros(3 * n), np.zeros(n), np.zeros(3 * n * n)
    iterations = library().solve_circulation(
        ctypes.byref(wing), *(array.ctypes.data_as(DOUBLE)
                              for array in (*arrays, induced, weights, influence)))
    if iterations < 0:
        raise RuntimeError(f"circulation not converged in {wing.max_iterations} iterations")
    return arrays[3], influence.reshape(3 * n, n, order="F"), iterations, induced, weights


def refresh(model, wing, x, p):
    """Parameters `p` of the compiled `model` with the induced velocity and chord weights of
    the circulation of `wing` re-solved at state `x`."""
    n, values = model.n_states, model.given["values"]
    values[n:n + model.n_parameters] = p
    x = np.array(x, float)
    if library().refresh(ctypes.byref(model), ctypes.byref(wing), x.ctypes.data_as(DOUBLE)):
        raise RuntimeError(f"circulation not converged in {wing.max_iterations} iterations")
    return values[n:n + model.n_parameters].copy()


def fly(model, wing, x, dt, parameters):
    """States of the compiled `model` after each step of `dt` [s] from `x`, step k on
    `parameters[k]`, the circulation of `wing`, unless None, re-solved before every step."""
    states = np.zeros((len(parameters), model.n_states))
    x, parameters = np.array(x, float), np.ascontiguousarray(parameters, float)
    flown = library().fly(
        ctypes.byref(model), None if wing is None else ctypes.byref(wing),
        x.ctypes.data_as(DOUBLE), c_double(dt), len(parameters),
        parameters.ctypes.data_as(DOUBLE), states.ctypes.data_as(DOUBLE))
    if flown < len(parameters):
        raise RuntimeError(f"step {flown + 1} of {len(parameters)} failed: no step size meets "
                           "the tolerance, or the circulation does not converge")
    return states


def linearize(model, x, p):
    """The state's rate and its Jacobian as a scipy sparse matrix at `x` and `p`."""
    rate = np.zeros(model.n_states)
    x, p = np.array(x, float), np.array(p, float)
    library().linearize(ctypes.byref(model), x.ctypes.data_as(DOUBLE),
                        p.ctypes.data_as(DOUBLE), rate.ctypes.data_as(DOUBLE))
    values = model.given["jacobian"][model.given["entry_slot"]]
    return rate, sp.csc_matrix((values, model.pattern), shape=(len(x), len(x)))
