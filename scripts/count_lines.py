"""Lines of code of this package and of the SymbolicAWEModels.jl files with the same features,
and of its Vortex-Step-Method against the VortexStepMethod.jl files holding the same steps.

    python scripts/count_lines.py <SymbolicAWEModels.jl checkout> <VortexStepMethod.jl checkout>

A line counts when it is not blank, not a comment and not part of a docstring.
"""

import io
import re
import sys
import tokenize
from pathlib import Path

HERE = {
    "component equations": ["kernels/components.hpp"],
    "wiring the components": ["kernels/lines.cpp", "kernels/wing.cpp", "kernels/bodies.cpp",
                              "cpp/network.hpp", "cpp/network.cpp", "cpp/wiring.hpp",
                              "cpp/wiring.cpp"],
    "generating their code": ["kernels/kernel.hpp", "kernels/kernel.cpp",
                              "kernels/generate.cpp"],
    "running them": ["cpp/compiled_kernel.h", "cpp/simd.hpp", "cpp/compiled_network.hpp",
                     "cpp/compiled_network.cpp"],
    "Jacobian": ["cpp/elimination.hpp", "cpp/elimination.cpp"],
    "sparse solver and integrator": ["cpp/factorization.hpp", "cpp/factorization.cpp",
                                     "cpp/integrator.hpp", "cpp/integrator.cpp"],
    "structure, reading and refining": ["cpp/system.hpp", "cpp/system.cpp", "cpp/structure.hpp",
                                        "cpp/read_structure.cpp", "cpp/write_structure.cpp",
                                        "cpp/document.hpp", "cpp/document.cpp",
                                        "cpp/sha256.hpp", "cpp/sha256.cpp"],
    "time stepping, linearization and trim": ["cpp/model.hpp", "cpp/model.cpp"],
    "Vortex-Step-Method": ["kernels/vortex.hpp", "kernels/vortices.cpp", "cpp/vortex_wing.hpp",
                           "cpp/vortex_wing.cpp"],
}
WRAPPERS = {
    "C interface": ["include/symawe_casadi.h", "cpp/interface.cpp"],
    "Python package": [f"python/symawe_casadi/{name}.py"
                       for name in ("__init__", "library", "system", "model", "wing")],
    "Julia package": ["src/SymAWECasADi.jl"],
    "Julia plots": ["ext/SymAWECasADiMakieExt.jl"],
}
JULIA_VSM = {"Vortex-Step-Method": ["filament.jl", "wake.jl", "panel.jl", "panel_aerodynamics.jl",
                                    "body_aerodynamics.jl", "solver.jl"]}
JULIA = {
    "component equations": [
        "components/kernels.jl", "generate_system/helpers.jl", "generate_system/point_eqs.jl",
        "generate_system/segment_eqs.jl", "generate_system/pulley_eqs.jl",
        "generate_system/tether_eqs.jl", "generate_system/winch_eqs.jl",
        "generate_system/wing_eqs.jl", "winch_models/torque.jl", "aero_modes/continuous.jl",
        "generate_system/body_eqs.jl", "generate_system/rigid_body_eqs.jl",
        "generate_system/timoshenko_tube_eqs.jl", ("system_structure/tube_laws.jl", 186, 279),
        ("components/components.jl", 1, 1168), ("aero_modes/common.jl", 201, 345),
        ("aero_modes/common.jl", 1460, 1612)],
    "wiring the components": ["generate_system/create_sys.jl", "kernel_backend/assembly.jl",
                              "kernel_backend/state.jl", "kernel_backend/params.jl",
                              "backends.jl", ("components/components.jl", 1169, 2938)],
    "generating their code": ["kernel_backend/kernel.jl",
                              "kernel_backend/codegen/mtk_codegen.jl"],
    "running them": ["kernel_backend/runtime.jl", "kernel_backend/backend.jl"],
    "Jacobian": ["kernel_backend/jacobian.jl"],
    "sparse solver and integrator": [],
    "structure, reading and refining": ["system_structure/types.jl",
                                        "system_structure/definition_models.jl",
                                        "system_structure/system_structure_core.jl",
                                        "system_structure/run_values.jl",
                                        "system_structure/rigid_body.jl"],
    "time stepping, linearization and trim": [
        "simulate.jl", "equilibrium.jl", "linearize.jl", ("symbolic_awe_model.jl", 575, 654),
        ("model_management.jl", 573, 757)],
}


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


def julia_lines(path, first=1, last=None):
    """Code lines of a Julia file, or of its lines `first` to `last`, docstrings and comments
    excluded."""
    source = "\n".join(path.read_text().splitlines()[first - 1:last])
    source = re.sub(r"#=.*?=#", "", source, flags=re.S)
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


def own_lines(path):
    """Code lines of one of this package's files."""
    if path.suffix == ".py":
        return python_lines(path)
    if path.suffix == ".jl":
        return julia_lines(path)
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
    return sum(1 for line in source.splitlines() if line.strip())


def table(groups, root, count):
    entry = lambda name: (name,) if isinstance(name, str) else name
    return {group: sum(count(root / entry(name)[0], *entry(name)[1:]) for name in names)
            for group, names in groups.items()}


def main(julia_checkout, vsm_checkout):
    root = Path(__file__).resolve().parents[1]
    here = table(HERE, root, own_lines)
    julia = table(JULIA, Path(julia_checkout) / "src", julia_lines)
    julia.update(table(JULIA_VSM, Path(vsm_checkout) / "src", julia_lines))
    print(f"{'feature':38s} {'here':>7s} {'Julia':>7s}")
    for group in here:
        print(f"{group:38s} {here[group]:7d} {julia[group]:7d}")
    print(f"{'total':38s} {sum(here.values()):7d} {sum(julia.values()):7d}")
    for wrapper, count in table(WRAPPERS, root, own_lines).items():
        print(f"{wrapper:38s} {count:7d}")


if __name__ == "__main__":
    main(*sys.argv[1:])
