"""Compare every golden entry with the committed Linux reference.

See ``README.md`` for the rules.  Each entry is checked against the tolerance stored
beside it in ``reference.json`` (at least 10x the measured macOS-Linux difference).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate  # noqa: E402

REFERENCE = json.loads((HERE / "reference.json").read_text())
ENTRIES = generate.load_entries()


def test_reference_covers_exactly_the_registered_entries():
    assert sorted(REFERENCE["entries"]) == sorted(ENTRIES)
    assert sorted(REFERENCE["tolerances"]) == sorted(ENTRIES)


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_entry_matches_reference(name):
    reference = REFERENCE["entries"][name]
    rtol = REFERENCE["tolerances"][name]["rtol"]
    bad = generate.failures(generate.run_entry(name), reference, rtol)
    assert not bad, "\n".join([f"golden entry {name} changed:", *bad])


def test_tolerances_are_at_least_ten_times_the_measured_difference():
    for name, tol in REFERENCE["tolerances"].items():
        assert tol["rtol"] >= 10.0 * tol["measured_difference"], name


def test_perturbed_decay_constant_fails(monkeypatch):
    """Scaling the radiocarbon decay constant by 0.3 per cent must break the forward-model entries."""
    import ticktack.presets as presets

    monkeypatch.setattr(presets, "_DECAY_CAMBRIDGE", presets._DECAY_CAMBRIDGE * 1.003)
    name = "forward.Brehm21"
    reference = REFERENCE["entries"][name]
    rtol = REFERENCE["tolerances"][name]["rtol"]
    assert generate.failures(generate.run_entry(name), reference, rtol)
