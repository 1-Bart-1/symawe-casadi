"""The compiled library: every kernel and its Jacobian as C, and the driver that runs them.

    python -m symawe_casadi.codegen

builds it, which a first simulation otherwise does itself. It holds every kernel registered
when it is asked for: the package's, and any a script adds. Nothing in it depends on a model,
so it is built once per machine, source version and set of kernels and serves every kite.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import casadi as ca

from .kernels import KERNELS, LANES

DRIVER = Path(__file__).parent / "driver.c"
FLAGS = ["-O3", "-march=native", "-fPIC", "-std=gnu11", "-fopenmp-simd", f"-DLANES={LANES}"]
KERNEL_FLAGS = ["-ffast-math"]
EXPRESSIONS = {
    ca.OP_ASSIGN: "{0}", ca.OP_ADD: "{0} + {1}", ca.OP_SUB: "{0} - {1}",
    ca.OP_MUL: "{0} * {1}", ca.OP_DIV: "{0} / {1}", ca.OP_NEG: "-{0}", ca.OP_EXP: "exp({0})",
    ca.OP_LOG: "log({0})", ca.OP_POW: "pow({0}, {1})", ca.OP_CONSTPOW: "pow({0}, {1})",
    ca.OP_SQRT: "sqrt({0})", ca.OP_SQ: "{0} * {0}", ca.OP_TWICE: "2 * {0}",
    ca.OP_SIN: "sin({0})", ca.OP_COS: "cos({0})", ca.OP_LT: "(double)({0} < {1})",
    ca.OP_LE: "(double)({0} <= {1})", ca.OP_EQ: "(double)({0} == {1})",
    ca.OP_NE: "(double)({0} != {1})", ca.OP_NOT: "(double)({0} == 0)",
    ca.OP_AND: "(double)({0} != 0 && {1} != 0)", ca.OP_OR: "(double)({0} != 0 || {1} != 0)",
    ca.OP_FABS: "fabs({0})", ca.OP_FMIN: "fmin({0}, {1})", ca.OP_FMAX: "fmax({0}, {1})",
    ca.OP_IF_ELSE_ZERO: "({0} != 0 ? {1} : 0)", ca.OP_INV: "1 / {0}",
    ca.OP_ATAN2: "atan2({0}, {1})",
}


def c_function(name, function):
    """C source of `function`, two stacked inputs to one stacked output, over `LANES`
    instances stored lane by lane."""
    lines, used = [], set()
    for k in range(function.n_instructions()):
        operation = function.instruction_id(k)
        read, written = function.instruction_input(k), function.instruction_output(k)
        if operation == ca.OP_OUTPUT:
            lines.append(f"out[{written[1]} * LANES + i] = w{read[0]};")
            continue
        used.add(written[0])
        if operation == ca.OP_INPUT:
            value = f"{('in', 'constants')[read[0]]}[{read[1]} * LANES + i]"
        elif operation == ca.OP_CONST:
            value = float(function.instruction_constant(k)).hex()
        else:
            value = EXPRESSIONS[operation].format(*(f"w{register}" for register in read))
        lines.append(f"w{written[0]} = {value};")
    registers = f"double {', '.join(f'w{register}' for register in sorted(used))};"
    body = "\n        ".join(([registers] if used else []) + lines)
    return (f"void {name}(const double *restrict in, const double *restrict constants,\n"
            f"          double *restrict out) {{\n    #pragma omp simd\n"
            f"    for (int i = 0; i < LANES; i++) {{\n        {body}\n    }}\n}}\n")


def kernel_source(kernel):
    """C source of a kernel's outputs and of its Jacobian's nonzeros."""
    stacked = [ca.vertcat(*(kernel.symbols[name] for name in names))
               for names in (kernel.inputs, kernel.constants)]
    values = ca.Function("values", stacked, [ca.vertcat(*kernel.outputs.values())])
    jacobian = ca.Function("jacobian", stacked, [ca.cse(kernel.jacobian)])
    return ("#include <math.h>\n" + c_function(f"{kernel.name}_values", values)
            + c_function(f"{kernel.name}_jacobian", jacobian))


def kernel_table():
    """C source of the table the driver finds the kernels in, in the order of `KERNELS`."""
    declare = "void {0}(const double *restrict, const double *restrict, double *restrict);\n"
    names = [f"{name}_{part}" for name in KERNELS for part in ("values", "jacobian")]
    return ("typedef void kernel(const double *restrict, const double *restrict, "
            "double *restrict);\n" + "".join(declare.format(name) for name in names)
            + f"kernel *const KERNELS[] = {{{', '.join(names)}}};\n")


def build(target):
    """Compile every kernel and the driver with the C compiler into the library `target`."""
    compiler = os.environ.get("CC", "cc")
    sources = {name: kernel_source(kernel) for name, kernel in KERNELS.items()}
    with tempfile.TemporaryDirectory() as directory:
        def compile_one(name, source, flags):
            path = Path(directory) / f"{name}.c"
            path.write_text(source)
            command = [compiler, *FLAGS, *flags, "-c", path, "-o", path.with_suffix(".o")]
            subprocess.run(command, check=True)
            return path.with_suffix(".o")

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            jobs = [pool.submit(compile_one, f"kernel_{name}", source, KERNEL_FLAGS)
                    for name, source in sources.items()]
            jobs.append(pool.submit(compile_one, "table", kernel_table(), []))
            jobs.append(pool.submit(compile_one, "driver", DRIVER.read_text(), []))
            objects = [job.result() for job in jobs]
        built = Path(directory) / "library.so"
        subprocess.run([compiler, "-shared", *objects, "-o", built, "-lm"], check=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(f".{os.getpid()}")
        partial.write_bytes(built.read_bytes())
        partial.replace(target)


def library():
    """The compiled library of every kernel registered so far, built first where this source
    and these kernels have not been on this machine."""
    return library_of(tuple(KERNELS))


@cache
def library_of(names):
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    source = b"".join(path.read_bytes() for path in sorted(Path(__file__).parent.glob("*"))
                      if path.name in ("codegen.py", "components.py", "driver.c", "kernels.py",
                                       "vortex.py"))
    source += b"".join(kernel_source(KERNELS[name]).encode() for name in names
                       if KERNELS[name].equations.__module__.partition(".")[0] != __package__)
    machine = next((line for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("flags")), "") if Path("/proc/cpuinfo").exists() else ""
    key = hashlib.sha256(source + machine.encode() + ca.__version__.encode()).hexdigest()[:16]
    path = cache_home / "symawe_casadi" / f"{key}.so"
    if not path.exists():
        build(path)
    return ctypes.CDLL(str(path))


if __name__ == "__main__":
    library()
