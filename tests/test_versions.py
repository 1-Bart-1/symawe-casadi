import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_wrappers_of_a_package_declare_one_version():
    def declared(path):
        return tomllib.loads((ROOT / path).read_text())

    assert declared("pyproject.toml")["project"]["version"] == declared("Project.toml")["version"]
    library = re.search(r"project\(vortex_step_method VERSION ([0-9.]+)",
                        (ROOT / "vsm/CMakeLists.txt").read_text())
    assert library[1] == declared("vsm/Project.toml")["version"]
    for package, binaries in [("Project.toml", "symawe_casadi_jll"),
                              ("vsm/Project.toml", "vortex_step_method_jll")]:
        assert declared(package)["compat"][binaries] == declared(package)["version"]
