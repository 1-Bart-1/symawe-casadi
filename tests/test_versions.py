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
    for folder, binaries in [(".", "symawe_casadi_jll"), ("vsm", "vortex_step_method_jll")]:
        package = declared(f"{folder}/Project.toml")
        assert package["compat"][binaries] == package["version"]
        for manifest in (ROOT / folder).glob("Manifest-v*.toml.default"):
            pinned = tomllib.loads(manifest.read_text())["deps"]
            assert pinned[package["name"]][0]["version"] == package["version"], manifest
            assert pinned[binaries][0]["version"].split("+")[0] == package["version"], manifest
