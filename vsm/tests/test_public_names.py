"""Every public name of VSM 2.3.0 is here, with its arguments.

`tests/data/names_2_3_0.json` is written from the source of 2.3.0 by
`reference/public_names.py`.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from tests.public_names import names_of

THEIRS = json.loads((Path(__file__).parent / "data" / "names_2_3_0.json").read_text())
OURS = names_of()
# the two vectors that 2.3.0 compiles its products with when it is loaded, and the steps of
# finding the centre of pressure, which the library takes
NOT_KEPT = {("VSM.core", "a"), ("VSM.core", "b"), ("VSM.core.utils", "intersect_line_with_plane"),
            ("VSM.core.utils", "point_in_quad"), ("VSM.core.utils", "point_in_triangle")}
# the steps of differences, where the library follows the derivatives of the flow itself
NOT_KEPT |= {("VSM.stability_derivatives", "central_diff"),
             ("VSM.stability_derivatives", "annotations"), ("VSM.trim_angle", "annotations")}
CHANGED = {f"VSM.trim_angle.compute_trim_angle lacks the parameter {name}"
           for name in ("derivative_step", "max_bisection_iter")}
CHANGED |= {f"VSM.stability_derivatives.{function} lacks the parameter {name}"
            for function, names in (
                ("compute_rigid_body_stability_derivatives", ["step_sizes"]),
                ("build_malz_coeff_table_from_solver",
                 ["beta_step_deg", "p_hat_step", "q_hat_step", "r_hat_step"]))
            for name in names}


def same_default(theirs, ours):
    """Whether two defaults, as they are printed, are the same value."""
    if theirs == ours or None in (theirs, ours):
        return theirs == ours
    try:
        values = [np.asarray(ast.literal_eval(text[6:-1] if text.startswith("array(") else text),
                             float) for text in (theirs, ours)]
    except (ValueError, SyntaxError):
        return False
    return values[0].shape == values[1].shape and bool(np.all(values[0] == values[1]))


def differences(theirs, ours, where):
    """What `ours` lacks of `theirs`: names, and parameters by name, kind and default."""
    if isinstance(theirs, dict):
        if not isinstance(ours, dict):
            return [f"{where} is no class"]
        return [problem for name, member in theirs["members"].items() for problem in (
            differences(member, ours["members"][name], f"{where}.{name}")
            if name in ours["members"] else [f"{where}.{name} is missing"])]
    if not isinstance(theirs, list):
        return [] if theirs == ours else [f"{where} is {ours}, not {theirs}"]
    if not isinstance(ours, list):
        return [f"{where} is {ours}, not a function"]
    own = {name: (kind, default) for name, kind, default in ours}
    problems = [f"{where} lacks the parameter {name}" for name, _, _ in theirs if name not in own]
    problems += [f"{where} has {name} as {own[name]}, not {(kind, default)}"
                 for name, kind, default in theirs if name in own
                 and (own[name][0] != kind or not same_default(default, own[name][1]))]
    kept = [name for name, _, _ in ours if name in {name for name, _, _ in theirs}]
    if not problems and kept != [name for name, _, _ in theirs]:
        problems.append(f"{where} has its parameters in another order")
    added = {name for name, _, _ in ours} - {name for name, _, _ in theirs}
    return problems + [f"{where} needs {name}, which 2.3.0 does not have"
                       for name in added if own[name][1] is None
                       and not own[name][0].startswith("VAR")]


@pytest.mark.parametrize("module", sorted(THEIRS))
def test_a_module_has_the_names_and_arguments_of_vsm_2_3_0(module):
    assert module in OURS, f"the module {module} is missing"
    problems = [problem for name, theirs in THEIRS[module].items()
                if (module, name) not in NOT_KEPT
                for problem in (differences(theirs, OURS[module][name], f"{module}.{name}")
                                if name in OURS[module] else [f"{module}.{name} is missing"])]
    problems = [problem for problem in problems if problem not in CHANGED]
    assert not problems, "\n".join(problems)


def test_a_dropped_name_or_argument_is_found():
    theirs = THEIRS["VSM.core.Solver"]["Solver"]
    ours = json.loads(json.dumps(OURS["VSM.core.Solver"]["Solver"]))
    del ours["members"]["solve"]
    ours["members"]["__init__"] = ours["members"]["__init__"][:-1]
    found = differences(theirs, ours, "Solver")
    assert "Solver.solve is missing" in found
    assert any("lacks the parameter" in problem for problem in found)
    assert differences([["point", "KEYWORD_ONLY", "array([0., 0., 0.])"]],
                       [["point", "KEYWORD_ONLY", "(0.0, 0.0, 1.0)"]], "f")
    assert not differences([["point", "KEYWORD_ONLY", "array([0., 0., 0.])"]],
                           [["point", "KEYWORD_ONLY", "(0.0, 0.0, 0.0)"]], "f")
