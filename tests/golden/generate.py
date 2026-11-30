"""Golden-suite generator: fixed-input outputs for ticktack's public entry points.

Run on the CI Linux runner (``.github/workflows/golden-generate.yml``) to make
the committed reference; run locally on any platform to compare.  Usage::

    python tests/golden/generate.py run --out linux.json [--only forward. fields.]
    python tests/golden/generate.py calibrate --reference linux.json --other mac.json \
        --out reference.json
    python tests/golden/generate.py coverage --out COVERAGE.md

Each entry is a function registered with :func:`entry`; its docstring states
its inputs, and it returns ``{key: array-like}``.  Entries live in the
``entries_*.py`` modules next to this file.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault(
    "generate", sys.modules[__name__]
)  # entry modules import this module by name

ENTRIES: dict = {}
ENTRY_MODULES = (
    "entries_forward",
    "entries_linear",
    "entries_fields",
    "entries_inference",
    "entries_plots",
)


def entry(name: str):
    """Register a golden entry under ``name`` (a dotted, unique string)."""

    def register(fn):
        if name in ENTRIES:
            raise ValueError(f"duplicate golden entry {name!r}")
        ENTRIES[name] = fn
        return fn

    return register


def flatten(outputs: dict) -> dict:
    """Coerce outputs to ``{key: float64 ndarray}``; complex splits into ``.re``/``.im``."""
    flat = {}
    for key, value in outputs.items():
        arr = np.asarray(value)
        if np.iscomplexobj(arr):
            flat[key + ".re"], flat[key + ".im"] = arr.real, arr.imag
        else:
            flat[key] = arr.astype(np.float64)
    return flat


def load_entries() -> dict:
    for module in ENTRY_MODULES:
        importlib.import_module(module)
    return ENTRIES


def run_entry(name: str) -> dict:
    return flatten(load_entries()[name]())


def environment() -> dict:
    import jax

    import ticktack

    return dict(
        platform=platform.platform(),
        machine=platform.machine(),
        python=platform.python_version(),
        jax=jax.__version__,
        numpy=np.__version__,
        ticktack=ticktack.__version__,
    )


def generate(only: list[str] | None = None) -> dict:
    entries = load_entries()
    names = [n for n in entries if not only or any(n.startswith(p) for p in only)]
    result, seconds = {}, {}
    for name in names:
        start = time.perf_counter()
        result[name] = {k: v.tolist() for k, v in run_entry(name).items()}
        seconds[name] = round(time.perf_counter() - start, 2)
        print(f"{name}: {seconds[name]} s", flush=True)
    return dict(environment=environment(), seconds=seconds, entries=result)


# ---------------------------------------------------------------------------
# Comparison and tolerances
# ---------------------------------------------------------------------------

TOLERANCE_FACTOR = 10.0  # tolerance is at least this multiple of the measured platform difference
RTOL_FLOOR = 1e-12  # relative to the largest magnitude in each array
ATOL = 1e-14  # absolute floor, for arrays that are identically zero


def array_differences(actual: dict, reference: dict) -> dict:
    """Per key: largest absolute difference divided by the reference's largest magnitude.

    Missing or reshaped keys give ``inf``.  Zero-magnitude references use the absolute difference.
    """
    out = {}
    for key, ref in reference.items():
        ref = np.asarray(ref, dtype=np.float64)
        got = np.asarray(actual.get(key, np.nan), dtype=np.float64)
        if got.shape != ref.shape:
            out[key] = float("inf")
            continue
        scale = float(np.max(np.abs(ref))) if ref.size else 0.0
        diff = np.abs(got - ref)
        worst = float("inf") if np.isnan(diff).any() else float(diff.max(initial=0.0))
        out[key] = worst / scale if scale > 0.0 else worst
    for key in actual:
        if key not in reference:
            out[key] = float("inf")
    return out


def entry_difference(actual: dict, reference: dict) -> float:
    """Largest ``array_differences`` over the keys of one entry."""
    return max(array_differences(actual, reference).values(), default=0.0)


def tolerance_for(measured: float) -> float:
    """Relative tolerance: ``TOLERANCE_FACTOR`` times the measured difference, never below the floor."""
    return max(TOLERANCE_FACTOR * measured, RTOL_FLOOR)


def failures(actual: dict, reference: dict, rtol: float) -> list[str]:
    """Keys whose scaled difference exceeds ``rtol`` (plus ``ATOL`` for all-zero arrays)."""
    return [
        f"{key}: {diff:.3e} > {rtol:.3e}"
        for key, diff in array_differences(actual, reference).items()
        if diff > rtol + ATOL
    ]


def calibrate(reference: dict, other: dict) -> dict:
    """Add per-entry measured differences and tolerances to ``reference`` (entries untouched)."""
    tolerances = {}
    for name, ref_entry in reference["entries"].items():
        measured = entry_difference(other["entries"][name], ref_entry)
        tolerances[name] = dict(
            measured_difference=measured, rtol=tolerance_for(measured), factor=TOLERANCE_FACTOR
        )
    return {
        **reference,
        "tolerance_rule": (
            "An entry passes when, for every key, max|actual - reference| / max|reference| <= rtol "
            f"(+{ATOL} absolute for all-zero arrays).  rtol = max({TOLERANCE_FACTOR} x measured "
            f"difference between the reference platform and {other['environment']['platform']}, "
            f"{RTOL_FLOOR})."
        ),
        "comparison_environment": other["environment"],
        "tolerances": tolerances,
    }


# ---------------------------------------------------------------------------
# Coverage: which functions each entry executes
# ---------------------------------------------------------------------------


def function_spans(path: Path) -> list[tuple[str, int, int]]:
    """``(qualified name, first body line, last line)`` for every function in ``path``."""
    import ast

    spans = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                spans.append((f"{prefix}{child.name}", child.body[0].lineno, child.end_lineno))
                visit(child, f"{prefix}{child.name}.")

    visit(ast.parse(path.read_text()), "")
    return spans


def executed_functions(name: str) -> set[str]:
    """Functions of the ticktack package with at least one line executed by entry ``name``."""
    import coverage
    import jax

    import ticktack

    jax.clear_caches()  # a cached jit would otherwise skip the Python body being traced
    package = Path(ticktack.__file__).parent
    cov = coverage.Coverage(source=[str(package)], data_file=None)
    cov.start()
    try:
        run_entry(name)
    finally:
        cov.stop()
    data, hit = cov.get_data(), set()
    for filename in data.measured_files():
        lines = set(data.lines(filename) or ())
        module = Path(filename).relative_to(package).with_suffix("").as_posix().replace("/", ".")
        for qualname, first, last in function_spans(Path(filename)):
            if any(first <= line <= last for line in lines):
                hit.add(f"{module}:{qualname}")
    return hit


def coverage_report(only: list[str] | None = None) -> str:
    """Markdown table of the ticktack functions each entry executes, plus unexecuted public names."""
    import ticktack

    entries = load_entries()
    names = [n for n in entries if not only or any(n.startswith(p) for p in only)]
    hits = {}
    for name in names:
        hits[name] = executed_functions(name)
        print(f"{name}: {len(hits[name])} functions", flush=True)
    union = set().union(*hits.values())
    lines = [
        "# Golden-suite coverage",
        "",
        "Functions of `ticktack` with at least one line executed by each entry, from `coverage`",
        "run with JAX caches cleared before every entry.  Generated by",
        "`python tests/golden/generate.py coverage`; do not edit by hand.",
        "",
        f"{len(names)} entries execute {len(union)} functions in total.",
        "",
        "## Public names no entry executes",
        "",
    ]
    bare = {part for item in union for part in item.split(":")[1].split(".")}
    public = [n for n in ticktack.__all__ if callable(getattr(ticktack, n))]
    missing = sorted(n for n in public if n not in bare)
    lines += [f"- `{n}`" for n in missing] or ["(none)"]
    lines += ["", "## Functions executed by each entry", ""]
    for name in names:
        lines += [
            f"### `{name}`",
            "",
            f"{len(hits[name])} functions",
            "",
            "<details><summary>list</summary>",
            "",
        ]
        lines += [f"- `{item}`" for item in sorted(hits[name])] + ["", "</details>", ""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compute entries and write them as JSON")
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--only", nargs="*", help="entry-name prefixes to run")
    cal = sub.add_parser("calibrate", help="merge measured platform differences into a reference")
    cal.add_argument("--reference", required=True, type=Path)
    cal.add_argument("--other", required=True, type=Path)
    cal.add_argument("--out", required=True, type=Path)
    cov = sub.add_parser("coverage", help="write the functions-per-entry report")
    cov.add_argument("--out", required=True, type=Path)
    cov.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "run":
        args.out.write_text(json.dumps(generate(args.only)) + "\n")
    elif args.command == "calibrate":
        merged = calibrate(
            json.loads(args.reference.read_text()), json.loads(args.other.read_text())
        )
        args.out.write_text(json.dumps(merged) + "\n")
    else:
        args.out.write_text(coverage_report(args.only))


if __name__ == "__main__":
    main()
