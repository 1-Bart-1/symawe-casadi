"""When `bin/build_libraries` builds, on a small checkout with a `julia` that only notes it ran."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "bin" / "build_libraries"

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the libraries are built on Linux")

JULIA = """#!/bin/bash
case "$*" in
    *VERSION.minor*) printf 12 ;;
    *build_tarballs.jl*)
        mkdir -p ../jll ../vsm/jll
        echo built >> ../builds
        exit "${JULIA_EXIT:-0}" ;;
esac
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
    shutil.copy(SCRIPT, tmp_path / "bin")
    (tmp_path / "tools/julia").write_text(JULIA)
    (tmp_path / "tools/julia").chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def builds(checkout, *platforms, **env):
    """Whether a run of the script built the libraries."""
    log = checkout / "builds"
    log.unlink(missing_ok=True)
    path = f"{checkout / 'tools'}{os.pathsep}{os.environ['PATH']}"
    subprocess.run([checkout / "bin/build_libraries", *platforms], cwd=checkout,
                   env={**os.environ, "PATH": path, **env}, capture_output=True)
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
    assert builds(checkout, JULIA_EXIT="1")
    assert builds(checkout)


def test_a_deleted_package_is_built_again(checkout):
    assert builds(checkout)
    shutil.rmtree(checkout / "jll")
    assert builds(checkout)
