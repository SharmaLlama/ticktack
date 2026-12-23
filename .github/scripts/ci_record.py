"""Pytest plugin: write each test's outcome and total duration to ``$CI_RESULTS_FILE``.

Load with ``PYTHONPATH=.github/scripts pytest -p ci_record``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_RESULTS: dict[str, dict[str, object]] = {}


def pytest_runtest_logreport(report) -> None:
    """Add setup, call and teardown time, keeping the worst outcome."""
    record = _RESULTS.setdefault(report.nodeid, {"seconds": 0.0, "outcome": "passed"})
    record["seconds"] += report.duration
    if report.outcome != "passed":
        record["outcome"] = report.outcome


def pytest_sessionfinish(session) -> None:
    """Write the results once the run ends, pass or fail."""
    target = os.environ.get("CI_RESULTS_FILE")
    if target:
        Path(target).write_text(json.dumps(_RESULTS))
