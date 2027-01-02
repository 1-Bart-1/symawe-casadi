"""When `bin/build_libraries` builds, on a small checkout with a `julia` that only notes it ran."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the libraries are built on Linux")

JULIA = """#!/bin/bash
case "$*" in
    *VERSION.minor*) printf 12 ;;
    *vsm/deps/build_tarballs.jl*) library=vortex_step_method package=../vsm ;;
    *deps/build_tarballs.jl*) library=symawe_casadi package=.. ;;
esac
[[ -n ${library:-} ]] || exit 0
if [[ $* == *--skip-build* ]]; then
    { echo "$@"; ls products; ls -d "$CHECKOUT"/{,vsm/}jll/*; } > "$CHECKOUT/published"
    exit 0
fi
echo built >> ../builds
mkdir -p products "$package/jll/${library}_jll"
touch "products/$library.v1.0.0.${*: -1}.tar.gz"
exit "${JULIA_EXIT:-0}"
"""


@pytest.fixture
def checkout(tmp_path):
    files = {"cpp/law.cpp": "1", "README.md": "1", "Project.toml": "", "vsm/Project.toml": "",
             "vsm/cpp/solver.cpp": "1", "deps/sources.txt": "cpp\n",
             "vsm/deps/sources.txt": "cpp\n"}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    for folder in ("bin", "tools"):
        (tmp_path / folder).mkdir()
    shutil.copy(ROOT / "bin/build_libraries", tmp_path / "bin")
    shutil.copy(ROOT / "deps/build_inputs.sh", tmp_path / "deps")
    (tmp_path / "tools/julia").write_text(JULIA)
    (tmp_path / "tools/julia").chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def builds(checkout, *platforms, julia_exit=0):
    """Whether a run of the script, which ends as `julia` does, built the libraries."""
    log = checkout / "builds"
    log.unlink(missing_ok=True)
    path = f"{checkout / 'tools'}{os.pathsep}{os.environ['PATH']}"
    run = subprocess.run([checkout / "bin/build_libraries", *platforms], cwd=checkout, text=True,
                         env={**os.environ, "PATH": path, "JULIA_EXIT": str(julia_exit),
                              "CHECKOUT": str(checkout)},
                         capture_output=True)
    assert run.returncode == julia_exit, run.stderr
    return log.exists()


def test_unchanged_sources_are_built_once(checkout):
    assert builds(checkout)
    assert not builds(checkout)
    (checkout / "README.md").write_text("2")
    assert not builds(checkout)


@pytest.mark.parametrize("source", ["cpp/law.cpp", "vsm/cpp/solver.cpp", "deps/sources.txt"])
def test_a_changed_source_is_built(checkout, source):
    assert builds(checkout)
    with open(checkout / source, "a") as file:
        file.write("README.md\n")
    assert builds(checkout)


def test_another_platform_is_built(checkout):
    assert builds(checkout)
    assert builds(checkout, "x86_64-w64-mingw32")


def test_a_failed_build_is_built_again(checkout):
    assert builds(checkout, julia_exit=1)
    assert builds(checkout)


@pytest.mark.parametrize("output", [
    "jll/symawe_casadi_jll", "vsm/jll/vortex_step_method_jll",
    "binaries/products/symawe_casadi.v1.0.0.x86_64-w64-mingw32.tar.gz",
    "binaries/products/vortex_step_method.v1.0.0.x86_64-w64-mingw32.tar.gz"])
def test_a_deleted_output_is_built_again(checkout, output):
    assert builds(checkout, "x86_64-w64-mingw32")
    deleted = checkout / output
    shutil.rmtree(deleted) if deleted.is_dir() else deleted.unlink()
    assert builds(checkout, "x86_64-w64-mingw32")


def test_only_the_kite_library_is_published(checkout):
    platforms = ["x86_64-linux-gnu", "x86_64-w64-mingw32"]
    for platform in platforms:
        assert builds(checkout, platform)
    (checkout / "binaries/products/symawe_casadi-logs.v1.0.0.x86_64-linux-gnu.tar.gz").touch()
    assert not builds(checkout, "--publish", "owner", *platforms)
    arguments, *archives, package = (checkout / "published").read_text().splitlines()
    assert arguments.endswith(
        "--skip-build --deploy=owner/symawe_casadi_jll.jl x86_64-linux-gnu,x86_64-w64-mingw32")
    assert archives == [f"symawe_casadi.v1.0.0.{platform}.tar.gz" for platform in platforms]
    assert package == str(checkout / "vsm/jll/vortex_step_method_jll")
