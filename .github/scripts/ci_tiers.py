"""Choose, split and verify the tests run by each CI tier.

``notebooks`` say whether a change can affect the example notebooks.
``plan``      select test files (all of ``tests/``, or those a change can reach) and split the
              collected test ids into shards of similar expected duration.
``verify``    check that every planned test produced exactly one result.
``durations`` rewrite ``.github/test_durations.json`` from the shard results.

The pull-request selection maps changed modules to tests by *direct* reference: an import, or a
public name such as ``tt.load_preset`` that ``ticktack/__init__.py`` takes from that module.  It does
not follow imports inside ``src/``; the golden suite and the nightly full run cover that.  Whenever
the mapping cannot decide, everything runs.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ALWAYS = (
    "tests/golden/test_golden.py",
    "tests/test_public_surface.py",
    "tests/v1_reference/test_v1_reference.py",
)
SHARED_PATHS = frozenset(
    {
        "src/ticktack/_utils.py",
        "src/ticktack/constants.py",
        "src/ticktack/__init__.py",
        "pyproject.toml",
    }
)
# Paths that no test executes or reads unless a test names them.
INERT_PATHS = frozenset({"mkdocs.yml", "LICENSE", "codemeta.json"})
NOTEBOOK_TRIGGERS = ("src/", "docs/", "notebooks/")
NOTEBOOK_FILES = frozenset(
    {"pyproject.toml", ".github/scripts/run_notebooks.py", ".github/workflows/tests.yml"}
)
DURATIONS_PATH = ".github/test_durations.json"
FULL_SHARDS = 10
MAX_SHARDS = 10
TARGET_SHARD_SECONDS = 600.0
EVERYTHING = "*"


def changed_files(repo_root: Path, base_ref: str) -> list[str]:
    """Paths that differ between the merge base with ``base_ref`` and HEAD (renames split)."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base_ref}...HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in proc.stdout.splitlines() if line]


def _changed_or_none(repo_root: Path, base_ref: str | None) -> list[str] | None:
    """``changed_files``, or ``None`` when there is nothing usable to compare with."""
    if not base_ref:
        return None
    try:
        return changed_files(repo_root, base_ref)
    except subprocess.CalledProcessError:
        return None


def needs_notebooks(changed: list[str]) -> bool:
    """True when a change can alter what the example notebooks do."""
    return any(p.startswith(NOTEBOOK_TRIGGERS) or p in NOTEBOOK_FILES for p in changed)


def _relative_imports(path: Path, level: int = 1) -> list[tuple[str, str]]:
    """``(submodule, name)`` for every ``from .submodule import name`` in ``path``.

    ``level=2`` gives the ``from ..submodule`` imports of a module inside a subpackage.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        (node.module.split(".")[0], alias.asname or alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == level and node.module
        for alias in node.names
    ]


class PackageMap:
    """Which modules of ``src/ticktack`` define each importable name."""

    def __init__(self, repo_root: Path) -> None:
        package = repo_root / "src" / "ticktack"
        self.modules = {p.stem for p in package.glob("*.py")} - {"__init__"}
        self.modules.add("data")
        self.reexports = {
            m: {name: origin for origin, name in _relative_imports(package / f"{m}.py")}
            for m in self.modules
            if (package / f"{m}.py").exists()
        }
        for init in package.glob("*/__init__.py"):
            self.modules.add(init.parent.name)
            self.reexports[init.parent.name] = {
                name: origin
                for path in init.parent.glob("*.py")
                for origin, name in _relative_imports(path, level=2)
            }
        self.public = {name: m for m, name in _relative_imports(package / "__init__.py")}

    def origins(self, module: str, name: str) -> set[str]:
        """``module`` itself plus every module it re-exports ``name`` from."""
        found = {module}
        while (module := self.reexports.get(module, {}).get(name)) and module not in found:
            found.add(module)
        return found

    def lookup(self, name: str) -> set[str]:
        """Modules behind ``ticktack.<name>``; ``{"*"}`` if unknown."""
        if name in self.modules:
            return {name}
        if name in self.public:
            return self.origins(self.public[name], name)
        return set() if name.startswith("__") else {EVERYTHING}


def _import_refs(tree: ast.AST, pkg: PackageMap) -> tuple[set[str], dict[str, str]]:
    """Modules named by import statements, and local alias -> module ('' for the package)."""
    refs: set[str] = set()
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head, _, sub = alias.name.partition(".")
                if head != "ticktack":
                    continue
                refs.update({sub.split(".")[0]} - {""})
                if alias.asname:
                    aliases[alias.asname] = sub.split(".")[0]
                else:
                    aliases["ticktack"] = ""
        elif isinstance(node, ast.ImportFrom) and node.module:
            head, _, sub = node.module.partition(".")
            if head != "ticktack":
                continue
            for alias in node.names:
                if sub:
                    refs.update(pkg.origins(sub.split(".")[0], alias.name))
                    continue
                refs.update(pkg.lookup(alias.name))
                if alias.name in pkg.modules:
                    aliases[alias.asname or alias.name] = alias.name
    return refs, aliases


def module_refs(source: str, pkg: PackageMap) -> set[str]:
    """Every ``ticktack`` module that ``source`` refers to; ``"*"`` means it may use any."""
    tree = ast.parse(source)
    refs, aliases = _import_refs(tree, pkg)
    attribute_bases: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = aliases.get(node.value.id)
            if module is None:
                continue
            attribute_bases.add(id(node.value))
            refs.update(pkg.origins(module, node.attr) if module else pkg.lookup(node.attr))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            refs.update(set(re.findall(r"ticktack\.(\w+)", node.value)) & pkg.modules)
    for node in ast.walk(tree):
        # The bare package passed around (``getattr(tt, name)``) can reach anything.
        if isinstance(node, ast.Name) and aliases.get(node.id) == "":
            if id(node) not in attribute_bases:
                refs.add(EVERYTHING)
    return refs


def _string_constants(source: str) -> list[str]:
    return [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


class TestIndex:
    """What each ``tests/**/test_*.py`` file refers to."""

    def __init__(self, repo_root: Path) -> None:
        pkg = PackageMap(repo_root)
        self.modules = pkg.modules
        self.sources = {
            p.relative_to(repo_root).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted((repo_root / "tests").rglob("test_*.py"))
        }
        self.refs = {path: module_refs(src, pkg) for path, src in self.sources.items()}
        self.strings = {path: _string_constants(src) for path, src in self.sources.items()}
        for path in self.sources:  # helpers imported from another test file
            for other in self.importers(Path(path).stem):
                self.refs[other] |= self.refs[path]

    def importers(self, stem: str) -> set[str]:
        """Test files that import from the test file called ``stem``."""
        pattern = re.compile(rf"^\s*(?:from|import)\s+{re.escape(stem)}\b", re.MULTILINE)
        return {path for path, src in self.sources.items() if pattern.search(src)}

    def mentioning(self, text: str) -> set[str]:
        """Test files with a string literal containing ``text``."""
        return {path for path, strings in self.strings.items() if any(text in s for s in strings)}


def _tests_for_path(path: str, index: TestIndex) -> set[str] | None:
    """Extra test files a changed path needs, or ``None`` when everything must run."""
    name = Path(path).name
    if path in SHARED_PATHS or name == "conftest.py" or path.startswith(".github/"):
        return None
    module = re.fullmatch(r"src/ticktack/(\w+)(?:/\w+)?\.py", path)
    if module:
        stem = module.group(1)
        hits = {p for p, refs in index.refs.items() if stem in refs}
        if stem not in index.modules or not hits:
            return None
        return hits | {p for p, refs in index.refs.items() if EVERYTHING in refs}
    if path.startswith(("tests/golden/", "tests/v1_reference/")):
        return set()  # both always run
    if re.fullmatch(r"tests/test_\w+\.py", path):
        return ({path} & set(index.sources)) | index.importers(Path(path).stem)
    if path == "tests/public_surface_snapshot.json":
        return set()
    top = path.split("/")[0]
    if top in ("docs", "notebooks"):
        return index.mentioning(top)
    if path in INERT_PATHS or top == "joss":
        return set()
    if "/" not in path and path.endswith(".md"):
        return index.mentioning(path)
    return None


def select_tests(repo_root: Path, changed: list[str]) -> tuple[list[str] | None, str]:
    """Return ``(test_files, reason)``; ``None`` for the files means the whole suite."""
    try:
        index = TestIndex(repo_root)
    except SyntaxError as error:
        return None, f"could not parse a source file ({error})"
    selected = set(ALWAYS)
    for path in changed:
        hits = _tests_for_path(path, index)
        if hits is None:
            return None, f"{path} is shared, or cannot be mapped to tests"
        selected |= hits
    return sorted(selected), f"{len(changed)} changed file(s)"


def collect_ids(repo_root: Path, targets: list[str]) -> list[str]:
    """Test ids pytest collects from ``targets``, in collection order."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "--collect-only", "-q", *targets],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pytest collection failed:\n{proc.stdout}\n{proc.stderr}")
    return [line for line in proc.stdout.splitlines() if "::" in line]


def split_shards(
    ids: list[str], durations: dict[str, float], count: int
) -> list[tuple[float, list[str]]]:
    """Greedy longest-first packing; each shard keeps collection order."""
    default = statistics.median(durations.values()) if durations else 1.0
    cost = {i: durations.get(i, default) for i in ids}
    loads = [0.0] * max(1, min(count, len(ids)))
    members: list[set[str]] = [set() for _ in loads]
    for test_id in sorted(ids, key=lambda i: (-cost[i], i)):
        lightest = loads.index(min(loads))
        loads[lightest] += cost[test_id]
        members[lightest].add(test_id)
    return [(load, [i for i in ids if i in m]) for load, m in zip(loads, members)]


def build_plan(repo_root: Path, mode: str, base_ref: str | None) -> dict[str, object]:
    """Select, collect and shard the tests for ``mode`` (``"full"`` or ``"select"``)."""
    files, reason = None, "full tier requested"
    if mode == "select":
        changed = _changed_or_none(repo_root, base_ref)
        if changed is None:
            reason = f"cannot compare with base ref {base_ref!r}"
        else:
            files, reason = select_tests(repo_root, changed)
    ids = collect_ids(repo_root, files or ["tests"])
    durations_file = repo_root / DURATIONS_PATH
    durations = json.loads(durations_file.read_text()) if durations_file.exists() else {}
    if files is None:
        count = FULL_SHARDS
    else:
        default = statistics.median(durations.values()) if durations else 1.0
        total = sum(durations.get(i, default) for i in ids)
        count = min(MAX_SHARDS, max(1, math.ceil(total / TARGET_SHARD_SECONDS)))
    shards = split_shards(ids, durations, count)
    return {
        "full": files is None,
        "reason": reason,
        "files": files or ["tests"],
        "ids": ids,
        "shards": [{"expected_seconds": round(t), "ids": s} for t, s in shards],
    }


def read_results(results_dir: Path) -> list[dict[str, dict[str, object]]]:
    """Load every ``results-*.json`` written by ``ci_record``."""
    return [json.loads(p.read_text()) for p in sorted(results_dir.rglob("results-*.json"))]


def verify_results(plan: dict, results: list[dict]) -> list[str]:
    """Errors unless every planned test ran exactly once."""
    ran = [test_id for shard in results for test_id in shard]
    planned = set(plan["ids"])
    errors = []
    if missing := sorted(planned - set(ran)):
        errors.append(f"{len(missing)} planned tests did not run, e.g. {missing[:5]}")
    if extra := sorted(set(ran) - planned):
        errors.append(f"{len(extra)} unplanned tests ran, e.g. {extra[:5]}")
    if len(ran) != len(set(ran)):
        errors.append(f"{len(ran) - len(set(ran))} tests ran in more than one shard")
    return errors


def _write_github_output(values: dict[str, str]) -> None:
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.writelines(f"{key}={value}\n" for key, value in values.items())


def _run_plan(args: argparse.Namespace) -> int:
    plan = build_plan(args.repo_root, args.mode, args.base_ref)
    args.out.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"Mode: {'full suite' if plan['full'] else 'selected tests'} ({plan['reason']})")
    if not plan["full"]:
        print("Selected files:", *plan["files"], sep="\n  ")
    for i, shard in enumerate(plan["shards"]):
        print(f"Shard {i}: {len(shard['ids'])} tests, ~{shard['expected_seconds']} s")
    print(f"Total collected: {len(plan['ids'])}")
    _write_github_output(
        {
            "shards": json.dumps(list(range(len(plan["shards"])))),
            "full": str(plan["full"]).lower(),
        }
    )
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    plan = json.loads(args.plan.read_text())
    results = read_results(args.results)
    ran = sum(len(r) for r in results)
    print(f"Collected for this tier: {len(plan['ids'])}; ran across {len(results)} shards: {ran}")
    errors = verify_results(plan, results)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if errors else 0


def _run_durations(args: argparse.Namespace) -> int:
    merged = {
        test_id: round(float(record["seconds"]), 2)
        for shard in read_results(args.results)
        for test_id, record in shard.items()
    }
    args.out.write_text(json.dumps(merged, indent=0, sort_keys=True) + "\n")
    print(f"Wrote {len(merged)} durations, {sum(merged.values()) / 60:.1f} min in total.")
    return 0


def _run_notebooks_needed(args: argparse.Namespace) -> int:
    changed = _changed_or_none(args.repo_root, args.base_ref)
    needed = changed is None or needs_notebooks(changed)
    print(f"Run the fast notebooks: {needed}")
    _write_github_output({"notebooks": str(needed).lower()})
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Plan and verify ticktack CI test tiers.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--mode", choices=("select", "full"), required=True)
    plan.add_argument("--base-ref", default=None)
    plan.add_argument("--out", type=Path, default=Path("plan.json"))
    plan.set_defaults(run=_run_plan)
    notebooks = commands.add_parser("notebooks")
    notebooks.add_argument("--base-ref", default=None)
    notebooks.set_defaults(run=_run_notebooks_needed)
    verify = commands.add_parser("verify")
    verify.add_argument("--plan", type=Path, default=Path("plan.json"))
    verify.add_argument("--results", type=Path, required=True)
    verify.set_defaults(run=_run_verify)
    durations = commands.add_parser("durations")
    durations.add_argument("--results", type=Path, required=True)
    durations.add_argument("--out", type=Path, default=Path(DURATIONS_PATH))
    durations.set_defaults(run=_run_durations)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
