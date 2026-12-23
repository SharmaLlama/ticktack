"""Tests for the CI tier scripts and the tolerance-isolation ratchet."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / ".github" / "scripts"


def _load_script(name: str) -> ModuleType:
    mod_name = f"_ticktack_ci_tiers_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


ci_tiers = _load_script("ci_tiers")
check_ratchets = _load_script("check_ratchets")
run_notebooks = _load_script("run_notebooks")


@pytest.mark.parametrize(
    "path",
    [
        "src/ticktack/_utils.py",
        "src/ticktack/constants.py",
        "src/ticktack/__init__.py",
        "src/ticktack/data/README.md",
        "src/ticktack/brand_new_module.py",
        "tests/conftest.py",
        ".github/workflows/tests.yml",
        "pyproject.toml",
        "something/unknown.txt",
    ],
)
def test_shared_or_unmappable_paths_run_everything(path: str) -> None:
    files, _ = ci_tiers.select_tests(REPO_ROOT, [path])
    assert files is None


def test_module_change_selects_its_tests_and_the_always_set() -> None:
    files, _ = ci_tiers.select_tests(REPO_ROOT, ["src/ticktack/kalman.py"])
    assert files is not None
    assert set(ci_tiers.ALWAYS) <= set(files)
    assert "tests/test_kalman_intcal_scale.py" in files
    assert "tests/test_ci_ratchets.py" not in files


@pytest.mark.parametrize("path", ["docs/index.md", "CONTRIBUTING.md", "mkdocs.yml"])
def test_documentation_change_stays_selective(path: str) -> None:
    files, _ = ci_tiers.select_tests(REPO_ROOT, [path])
    assert files is not None and set(ci_tiers.ALWAYS) <= set(files)
    assert "tests/test_core_solvers.py" not in files


def test_changed_test_file_brings_its_importers() -> None:
    files, _ = ci_tiers.select_tests(REPO_ROOT, ["tests/test_core_solvers.py"])
    assert files is not None
    importers = ci_tiers.TestIndex(REPO_ROOT).importers("test_core_solvers")
    assert importers and {"tests/test_core_solvers.py", *importers} <= set(files)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import ticktack as tt\ntt.load_preset('x')\n", {"presets"}),
        ("from ticktack import fields as F\nF.fit_ift_field\n", {"fields"}),
        ("from ticktack.linear import kalman_gp_marginal\n", {"linear", "kalman"}),
        ("import ticktack as tt\ngetattr(tt, name)\n", {"*"}),
        ("import ticktack as tt\ntt.no_such_name\n", {"*"}),
        ("import importlib\nimportlib.import_module('ticktack.solvers')\n", {"solvers"}),
        ("import numpy\n", set()),
    ],
)
def test_module_refs(source: str, expected: set[str]) -> None:
    assert ci_tiers.module_refs(source, ci_tiers.PackageMap(REPO_ROOT)) == expected


def test_split_shards_keeps_every_id_once_in_collection_order() -> None:
    ids = [f"t::{i}" for i in range(20)]
    durations = {"t::0": 100.0, "t::1": 60.0, "t::2": 40.0}
    shards = ci_tiers.split_shards(ids, durations, 3)
    assert sorted(i for _, members in shards for i in members) == sorted(ids)
    for _, members in shards:
        assert members == sorted(members, key=ids.index)
    assert [sum(i in m for i in ("t::0", "t::1", "t::2")) for _, m in shards] == [1, 1, 1]


def test_split_shards_never_makes_an_empty_shard() -> None:
    assert len(ci_tiers.split_shards(["a::b"], {}, 10)) == 1


def test_full_plan_covers_every_collected_test() -> None:
    plan = ci_tiers.build_plan(REPO_ROOT, "full", None)
    sharded = [i for shard in plan["shards"] for i in shard["ids"]]
    assert plan["full"] and sorted(sharded) == sorted(plan["ids"])
    assert {i.split("::")[0] for i in plan["ids"]} == {
        p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tests").rglob("test_*.py")
    }


def test_select_plan_without_a_usable_base_runs_everything() -> None:
    assert ci_tiers._changed_or_none(REPO_ROOT, None) is None
    assert ci_tiers._changed_or_none(REPO_ROOT, "0" * 40) is None


@pytest.mark.parametrize(
    ("results", "message"),
    [
        ([{"a": {}, "b": {}}], None),
        ([{"a": {}}], "did not run"),
        ([{"a": {}, "b": {}}, {"a": {}}], "more than one shard"),
        ([{"a": {}, "b": {}, "c": {}}], "unplanned"),
    ],
)
def test_verify_results(results: list[dict], message: str | None) -> None:
    errors = ci_tiers.verify_results({"ids": ["a", "b"]}, results)
    assert errors == [] if message is None else any(message in e for e in errors)


def test_record_plugin_writes_one_record_per_test(tmp_path: Path) -> None:
    (tmp_path / "test_x.py").write_text("def test_a():\n    pass\n\ndef test_b():\n    assert 0\n")
    out = tmp_path / "results.json"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "ci_record", "-p", "no:cacheprovider", "-q"],
        cwd=tmp_path,
        env={"PYTHONPATH": str(SCRIPTS_DIR), "CI_RESULTS_FILE": str(out), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        check=False,
    )
    results = json.loads(out.read_text())
    assert {k.split("::")[1]: v["outcome"] for k, v in results.items()} == {
        "test_a": "passed",
        "test_b": "failed",
    }


def test_nightly_runs_all_maintained_notebooks() -> None:
    found = run_notebooks.all_notebooks(REPO_ROOT)
    assert len(found) == 11
    assert set(run_notebooks.DEFAULT_NOTEBOOKS) <= set(found)
    assert not any(p.startswith("notebooks/tests/") for p in found)


@pytest.mark.parametrize(
    ("changed", "expected"),
    [(["docs/api.md"], True), (["src/ticktack/cbm.py"], True), (["CONTRIBUTING.md"], False)],
)
def test_needs_notebooks(changed: list[str], expected: bool) -> None:
    assert ci_tiers.needs_notebooks(changed) is expected


def _golden(value: float = 1.0, rtol: float = 1e-12, extra: bool = False) -> str:
    entries = {"a": {"k": value}}
    tolerances = {"a": {"k": {"rtol": rtol}}}
    if extra:
        entries["b"], tolerances["b"] = {"k": 2.0}, {"k": {"rtol": 1e-12}}
    return json.dumps({"entries": entries, "tolerances": tolerances})


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "change")


RATCHETS = ".github/ci_ratchets.json"
GOLDEN = "tests/golden/reference.json"


@pytest.mark.parametrize(
    ("change", "body", "fails"),
    [
        ({RATCHETS: '{"max": 2}'}, "", False),
        ({RATCHETS: '{"max": 2}', "src/x.py": "y\n"}, "", True),
        ({RATCHETS: '{"max": 2}', "tests/test_x.py": "y\n"}, "", True),
        ({RATCHETS: '{"max": 2}', "src/x.py": "y\n"}, "Tolerance-change-reason: new runner", False),
        ({RATCHETS: '{"max": 2}', "src/x.py": "y\n"}, "Tolerance-change-reason: n/a", True),
        ({RATCHETS: '{"max": 2}', "src/x.py": "y\n"}, "<!-- Tolerance-change-reason: x -->", True),
        ({GOLDEN: _golden(rtol=1e-6)}, "", False),
        ({GOLDEN: _golden(rtol=1e-6), "src/x.py": "y\n"}, "", True),
        ({GOLDEN: _golden(value=3.0, rtol=1e-6)}, "", True),
        ({GOLDEN: _golden(value=3.0), "src/x.py": "y\n"}, "", False),
        ({GOLDEN: _golden(extra=True), "src/x.py": "y\n"}, "", False),
        ({"src/x.py": "y\n"}, "", False),
    ],
)
def test_tolerance_isolation(tmp_path: Path, change: dict[str, str], body: str, fails: bool) -> None:
    _git(tmp_path, "init", "-q", "-b", "main")
    _write(tmp_path, {RATCHETS: '{"max": 1}', GOLDEN: _golden(), "src/x.py": "x\n"})
    _git(tmp_path, "checkout", "-qb", "pr")
    _write(tmp_path, change)
    failures = check_ratchets.check_tolerance_isolation(tmp_path, "main", body)
    assert bool(failures) is fails, failures


def test_pinned_jax_matches_the_golden_reference() -> None:
    pins = dict(
        line.split("==")
        for line in (REPO_ROOT / ".github/constraints.txt").read_text().splitlines()
        if "==" in line
    )
    environment = json.loads((REPO_ROOT / GOLDEN).read_text())["environment"]
    assert pins == {"jax": environment["jax"], "jaxlib": environment["jaxlib"]}


def test_change_inside_a_subpackage_stays_selective() -> None:
    files, _ = ci_tiers.select_tests(REPO_ROOT, ["src/ticktack/fields/evidence.py"])
    assert files is not None and "tests/test_ift_fields.py" in files
    assert "tests/test_ci_ratchets.py" not in files
