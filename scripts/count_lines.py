"""Lines of code of the kite library and of the solver package, and of the packages with the
same features.

    python scripts/count_lines.py <SymbolicAWEModels.jl> <VortexStepMethod.jl> <VSM in Python>

takes checkouts of the three. A line counts when it is not blank, not a comment and not part of
a docstring.
"""

import io
import re
import sys
import tokenize
from pathlib import Path

KITES = {
    "component equations": ["kernels"],
    "the rest of the C++ library": ["cpp", "include"],
    "Python package": ["python"],
    "Julia package": ["src"],
}
SOLVER = {
    "running and differentiating kernels": ["vsm/engine"],
    "Vortex-Step-Method": ["vsm/kernels", "vsm/include/vortex_step_method.h"]
    + [f"vsm/cpp/{name}" for name in ("circulation", "errors", "instances", "loads", "panels",
                                      "polars", "sections", "vortex_wing")],
    "airfoils, NeuralFoil, section pressures": ["vsm/cpp/airfoil", "vsm/include/vsm_airfoil.h"],
    "Python package": ["vsm/python"],
    "Julia package": ["vsm/src", "vsm/ext"],
}
SUFFIXES = {".c", ".cpp", ".h", ".hpp", ".jl", ".py"}


def python_lines(path):
    """Code lines of a Python file, docstrings and comments excluded."""
    source = path.read_text()
    skip = set()
    previous = tokenize.INDENT
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.STRING and previous in (tokenize.INDENT, tokenize.NEWLINE,
                                                          tokenize.DEDENT):
            skip.update(range(token.start[0], token.end[0] + 1))
        if token.type not in (tokenize.NL, tokenize.COMMENT):
            previous = token.type
    lines = source.splitlines()
    return sum(1 for k, line in enumerate(lines, 1)
               if k not in skip and line.strip() and not line.strip().startswith("#"))


def julia_lines(path):
    """Code lines of a Julia file, docstrings and comments excluded."""
    source = re.sub(r"#=.*?=#", "", path.read_text(), flags=re.S)
    count, in_docstring = 0, False
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.count('"""') % 2 == 1:
            in_docstring = not in_docstring
            continue
        if in_docstring or not stripped or stripped.startswith("#"):
            continue
        count += 1
    return count


def code_lines(path):
    if path.suffix == ".py":
        return python_lines(path)
    if path.suffix == ".jl":
        return julia_lines(path)
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
    return sum(1 for line in source.splitlines() if line.strip())


def lines_under(place):
    """Code lines of the file `place`, of all files in the folder `place`, or of those of any
    suffix where neither exists."""
    if place.is_dir():
        files = place.rglob("*")
    else:
        files = [place] if place.exists() else place.parent.glob(place.name + ".*")
    counted = [code_lines(file) for file in files if file.suffix in SUFFIXES]
    if not counted:
        raise FileNotFoundError(f"no code in {place}")
    return sum(counted)


def main(*checkouts):
    root = Path(__file__).resolve().parents[1]
    for title, parts in (("kite library", KITES), ("solver package", SOLVER)):
        counts = {part: sum(lines_under(root / place) for place in places)
                  for part, places in parts.items()}
        print(title)
        for part, count in counts.items():
            print(f"  {part:42s} {count:7,d}")
        print(f"  {'total':42s} {sum(counts.values()):7,d}")
    print("replaced")
    for checkout in map(Path, checkouts):
        count = sum(lines_under(checkout / part) for part in ("src", "ext")
                    if (checkout / part).is_dir())
        print(f"  {checkout.name:42s} {count:7,d}")


if __name__ == "__main__":
    main(*sys.argv[1:])
