"""The steps of `bin/release`, on a small repository with stand-ins for `gh` and `curl`."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]

pytestmark = pytest.mark.skipif(sys.platform != "linux" or not shutil.which("jq"),
                                reason="the script runs on Linux, and its stand-in for gh needs jq")

REPOSITORY = "repos/owner/symawe-casadi"
LIBRARY = "repos/owner/symawe_casadi_jll.jl"
LIBRARY_COMMIT = "1234567"
GENERAL = "https://raw.githubusercontent.com/JuliaRegistries/General/master"

GH = f"""#!{sys.executable}
import json, os, subprocess, sys
world = json.load(open(os.environ["WORLD"]))
command, arguments = sys.argv[1:3], sys.argv[3:]
if command == ["auth", "token"]:
    sys.exit("no token" if world.get("logged out") else 0)
if command == ["release", "create"]:
    world["writes"].append("release " + arguments[0] + ": " + sys.stdin.read())
    commit = arguments[arguments.index("--target") + 1]
    subprocess.run(["git", "-C", os.environ["ORIGIN"], "tag", arguments[0], commit], check=True)
elif "-f" in arguments:
    body = arguments[arguments.index("-f") + 1].removeprefix("body=")
    world["writes"].append(command[1] + ": " + body)
    world["answers"][command[1] + "?per_page=100"] = [
        {{"body": body, "created_at": world["asked at"], "html_url": "link",
          "user": {{"login": "owner"}}}}]
elif command[1] not in world["answers"]:
    sys.exit("gh: " + world.get("error", "Not Found (HTTP 404)"))
else:
    filtered = ["jq", "-r", arguments[arguments.index("--jq") + 1]]
    subprocess.run(filtered, input=json.dumps(world["answers"][command[1]]), text=True, check=True)
json.dump(world, open(os.environ["WORLD"], "w"))
"""

CURL = f"""#!{sys.executable}
import json, os, sys
versions = json.load(open(os.environ["WORLD"]))["registry"].get(sys.argv[-1])
with open(sys.argv[sys.argv.index("-o") + 1], "w") as file:
    file.write(versions or "")
print("200" if versions else os.environ.get("REGISTRY_STATUS", "404"), end="")
"""


def git(folder, *arguments):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    return subprocess.run(["git", "-C", folder, *identity, *arguments], check=True, text=True,
                          capture_output=True).stdout.strip()


class Release:
    """A checkout of a repository on GitHub, what GitHub answers about it, and the script."""

    def __init__(self, folder):
        self.origin, self.checkout, self.file = (
            folder / name for name in ("origin", "checkout", "world.json"))
        (self.origin / "bin").mkdir(parents=True)
        shutil.copy(ROOT / "bin/release", self.origin / "bin")
        (self.origin / "Project.toml").write_text('name = "SymAWECasADi"\nversion = "0.1.0"\n')
        git(self.origin, "init", "-q", "-b", "main")
        self.commit = self.merge("## Unreleased\n\n- a kite\n")
        git(folder, "clone", "-q", self.origin, self.checkout)
        self.tools = folder / "tools"
        self.tools.mkdir()
        for name, text in {"gh": GH, "curl": CURL}.items():
            (self.tools / name).write_text(text)
            (self.tools / name).chmod(0o755)
        self.world = {"writes": [], "registry": {}, "asked at": "2100-01-01T00:00:00Z", "answers": {
            "repos/{owner}/{repo}": {"full_name": "owner/symawe-casadi"},
            f"{REPOSITORY}/actions/secrets": {"secrets": [{"name": "JLL_TOKEN"}]}}}

    def merge(self, changelog):
        """Merge the changes of the package, and give the commit."""
        (self.origin / "CHANGELOG.md").write_text("# Changelog\n\n" + changelog)
        git(self.origin, "add", ".")
        git(self.origin, "commit", "-q", "-m", "merge")
        return git(self.origin, "rev-parse", "HEAD")

    def merge_version(self):
        self.commit = self.merge(
            "## SymAWECasADi v0.1.0 2027-01-02\n\n- a kite\n\n## Older\n\n- no\n")

    def run_ci(self, branch, conclusion):
        path = f"actions/workflows/CI.yml/runs?event=push&branch={branch}&head_sha={self.commit}"
        self.world["answers"][f"{REPOSITORY}/{path}"] = {
            "workflow_runs": [{"conclusion": conclusion, "html_url": "run"}]}

    def answer(self, comments, text):
        """JuliaRegistrator answers the last request among the comments."""
        self.world["answers"][f"{comments}?per_page=100"].append(
            {"body": text, "created_at": "2100-01-01T00:00:00Z", "html_url": "answer",
             "user": {"login": "JuliaRegistrator"}})

    def run(self, *arguments, **environment):
        """Run the script: how it ended, what it printed, and what it wrote on GitHub."""
        self.world["writes"] = []
        self.file.write_text(json.dumps(self.world))
        run = subprocess.run(
            [self.checkout / "bin/release", *arguments], text=True, capture_output=True,
            env={**os.environ, "PATH": f"{self.tools}{os.pathsep}{os.environ['PATH']}",
                 "WORLD": str(self.file), "ORIGIN": str(self.origin), **environment})
        self.world = json.loads(self.file.read_text())
        return run.returncode, run.stdout + run.stderr, self.world["writes"]


@pytest.fixture
def release(tmp_path):
    return Release(tmp_path)


def states(output):
    return [line.split()[1] for line in output.splitlines() if line[:1].isdigit()]


def test_a_merged_version_is_released_a_step_at_a_time(release):
    release.merge_version()
    release.run_ci("main", None)
    assert release.run("--yes")[::2] == (0, [])
    release.run_ci("main", "success")
    assert release.run("--yes")[::2] == (0, ["release v0.1.0: - a kite\n\n"])

    release.merge("## Unreleased\n\n- a later change\n")  # the release goes on from its tag
    release.run_ci("v0.1.0", None)
    assert release.run("--yes")[::2] == (0, [])
    release.run_ci("v0.1.0", "success")
    release.world["answers"][f"{LIBRARY}/commits/main"] = {"sha": LIBRARY_COMMIT}
    library = f"{LIBRARY}/commits/{LIBRARY_COMMIT}/comments"
    assert release.run("--yes")[::2] == (0, [f"{library}: @JuliaRegistrator register"])

    assert release.run("--yes")[::2] == (0, [])
    release.answer(library, "Registration pull request created: General/1")
    status, output, writes = release.run("--yes")
    assert (status, writes) == (0, []) and "General/1" in output
    release.world["registry"][f"{GENERAL}/jll/S/symawe_casadi_jll/Versions.toml"] = '["0.1.0+0"]\n'
    assert release.run("--yes")[::2] == (0, [
        f"{REPOSITORY}/commits/{release.commit}/comments: "
        "@JuliaRegistrator register\n\nRelease notes:\n\n- a kite"])

    release.world["registry"][f"{GENERAL}/S/SymAWECasADi/Versions.toml"] = '["0.1.0"]\n'
    status, output, writes = release.run("--yes")
    assert (status, states(output), writes) == (0, ["finished"] * 6, [])


def test_a_dry_run_shows_every_step_and_changes_nothing(release):
    status, output, writes = release.run("--dry-run")
    assert (status, writes) == (2, [])
    assert states(output) == ["missing", "missing", "later", "waiting", "later", "later"]
    release.merge_version()
    release.run_ci("main", "success")
    status, output, writes = release.run("--dry-run")
    assert (status, writes) == (0, [])
    assert states(output) == ["finished", "finished", "ready", "waiting", "later", "later"]
    assert git(release.origin, "tag") == ""


def test_without_a_new_version_nothing_is_released(release):
    release.run_ci("main", "success")
    status, output, writes = release.run("--yes")
    assert (status, writes) == (2, []) and "## Unreleased" in output


def test_a_version_held_up_is_released_after_later_merges(release):
    release.merge_version()
    release.run_ci("main", "success")
    miss_secret(release)
    release.merge("## Unreleased\n\n- a later change\n\n"
                  "## SymAWECasADi v0.1.0 2027-01-02\n\n- a kite\n")
    status, output, writes = release.run("--yes")
    assert (status, writes) == (1, []) and "JLL_TOKEN" in output
    release.world["answers"][f"{REPOSITORY}/actions/secrets"] = {"secrets": [{"name": "JLL_TOKEN"}]}
    assert release.run("--yes")[::2] == (0, ["release v0.1.0: - a kite\n\n"])
    assert git(release.origin, "rev-parse", "v0.1.0") == release.commit


def test_nothing_is_released_without_a_yes(release):
    release.merge_version()
    release.run_ci("main", "success")
    assert release.run()[::2] == (1, [])


def miss_secret(release):
    release.world["answers"][f"{REPOSITORY}/actions/secrets"] = {"secrets": []}


def log_out(release):
    release.world["logged out"] = True


def fail_ci(release):
    release.run_ci("main", "failure")


@pytest.mark.parametrize("lack, named", [
    (miss_secret, "JLL_TOKEN"), (log_out, "gh auth login"), (fail_ci, "CI did not pass")])
def test_what_is_missing_is_named_before_the_tag_is_made(release, lack, named):
    release.merge_version()
    release.run_ci("main", "success")
    lack(release)
    status, output, writes = release.run("--yes")
    assert (status, writes) == (1, []) and named in output


@pytest.mark.parametrize("conclusion, named", [
    (None, "has not run on the tag"), ("failure", "did not pass")])
def test_a_tag_without_its_libraries_is_reported(release, conclusion, named):
    release.merge_version()
    git(release.origin, "tag", "v0.1.0")
    if conclusion:
        release.run_ci("v0.1.0", conclusion)
    status, output, writes = release.run("--yes")
    assert (status, writes) == (1, []) and named in output


@pytest.fixture
def asked(release):
    """A release whose library JuliaRegistrator was asked to register."""
    release.merge_version()
    git(release.origin, "tag", "v0.1.0")
    release.run_ci("v0.1.0", "success")
    release.world["answers"][f"{LIBRARY}/commits/main"] = {"sha": LIBRARY_COMMIT}
    release.world["asked at"] = "2020-01-01T00:00:00Z"
    assert len(release.run("--yes")[2]) == 1
    return release


def test_a_registration_without_an_answer_is_reported(asked):
    status, output, writes = asked.run("--yes")
    assert (status, writes) == (1, []) and "has not answered" in output


@pytest.mark.parametrize("answer", ["Error while trying to register: no licence",
                                    "**Register Failed** you have no collaborator status"])
def test_a_refused_registration_is_reported(asked, answer):
    asked.answer(f"{LIBRARY}/commits/{LIBRARY_COMMIT}/comments", answer)
    status, output, writes = asked.run("--yes")
    assert (status, writes) == (1, []) and answer in output


def test_nothing_is_asked_twice_where_a_service_fails(asked):
    del asked.world["answers"][f"{LIBRARY}/commits/{LIBRARY_COMMIT}/comments?per_page=100"]
    assert asked.run("--yes", REGISTRY_STATUS="500")[::2] == (1, [])
    asked.world["error"] = "Server Error (HTTP 502)"
    assert asked.run("--yes")[::2] == (1, [])
