"""Compare every golden entry with the committed Linux reference.

See ``README.md`` for the rules.  Each key of each entry is checked against the tolerance stored
beside it in ``reference.json`` (at least 10x the measured macOS-Linux difference for that key).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fixtures as F  # noqa: E402
import generate  # noqa: E402

REFERENCE = json.loads((HERE / "reference.json").read_text())
ENTRIES = generate.load_entries()

# Entries that must change when the decay constant changes by 0.3 per cent (the size of the v1 to v2
# change).  They are the fast entries that build a carbon box model through ``fixtures``; the
# one-off whole-suite run recorded in the pull request checks the rest.
# ``forward.one_box`` is left out on purpose: its sink rate is calibrated to hold the reference activity
# fixed, so the calibration absorbs a change of lambda_14 and its predictions do not move.
DECAY_SENSITIVE = [
    name for name in ENTRIES if name.startswith("forward.") and name != "forward.one_box"
] + ["solvers.exact_linear", "kalman.gp_marginal_guttler15"]

# Relative tolerances used only when the running JAX is not the reference's, so the pinned
# pull-request tier keeps the calibrated ones.  Each is about 3x the largest difference seen with
# JAX 0.12.2.  The fit's MAP point is only defined to ``map_tol=1e-5``; 3e-6 on the spike start
# year is 0.06 of its posterior standard deviation.
JAX_DRIFT_RTOL = {
    "fields.subspace_gp_fit_laplace": {
        "u_map": 3e-6,
        "weights_is": 2e-6,
        "log_evidence_exact": 6e-9,
        "alpha_draws": 1e-4,
    },
    # Small elements of the weakest POD modes (singular values down to 6e-5 of the largest).
    "linear.causal_gp_projection": {"production_modes_abs": 2e-10},
}


def tolerances_for(name: str, jax_version: str) -> dict:
    """The reference's per-key tolerances, widened for JAX drift where ``JAX_DRIFT_RTOL`` says so."""
    tolerances = dict(REFERENCE["tolerances"][name])
    if jax_version != REFERENCE["environment"]["jax"]:
        for key, rtol in JAX_DRIFT_RTOL.get(name, {}).items():
            tolerances[key] = {**tolerances[key], "rtol": max(rtol, tolerances[key]["rtol"])}
    return tolerances


def test_reference_covers_exactly_the_registered_entries():
    assert sorted(REFERENCE["entries"]) == sorted(ENTRIES)
    assert sorted(REFERENCE["tolerances"]) == sorted(ENTRIES)
    for name, entry in REFERENCE["entries"].items():
        assert sorted(REFERENCE["tolerances"][name]) == sorted(entry), name


def test_library_versions_match_the_reference():
    """Warn, not fail, when JAX or NumPy differ from the reference run: small numerical drift is expected."""
    import jax
    import numpy

    environment = REFERENCE["environment"]
    for label, current in (("jax", jax.__version__), ("numpy", numpy.__version__)):
        if current != environment[label]:
            warnings.warn(
                f"{label} {current} differs from the golden reference's {environment[label]}",
                stacklevel=1,
            )


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_entry_matches_reference(name):
    import jax

    bad = generate.failures(
        generate.run_entry(name), REFERENCE["entries"][name], tolerances_for(name, jax.__version__)
    )
    assert not bad, "\n".join([f"golden entry {name} changed:", *bad])


def test_tolerances_are_at_least_ten_times_the_measured_difference():
    for name, keys in REFERENCE["tolerances"].items():
        for key, tol in keys.items():
            assert tol["rtol"] >= 10.0 * tol["measured_difference"], (name, key)
            assert tol["rtol"] >= generate.RTOL_FLOOR, (name, key)


def test_drift_tolerances_apply_only_to_another_jax():
    pinned = REFERENCE["environment"]["jax"]
    for name, keys in JAX_DRIFT_RTOL.items():
        assert tolerances_for(name, pinned) == REFERENCE["tolerances"][name]
        for key, rtol in keys.items():
            assert tolerances_for(name, "0.0.0")[key]["rtol"] == rtol


@pytest.fixture
def decay_perturbed(monkeypatch):
    """Scale the decay constant of every model the entries build by 0.3 per cent."""
    from ticktack.constants import DECAY_CAMBRIDGE

    F.dataset()  # build the synthetic data first, at the unperturbed constant
    monkeypatch.setattr(F, "DECAY_RATE", DECAY_CAMBRIDGE * 1.003)


@pytest.mark.parametrize("name", sorted(set(DECAY_SENSITIVE)))
def test_perturbed_decay_constant_fails(name, decay_perturbed):
    """A 0.3 per cent change of lambda_14 must change every decay-sensitive entry, in its predictions."""
    reference = REFERENCE["entries"][name]
    bad = generate.failures(generate.run_entry(name), reference, REFERENCE["tolerances"][name])
    assert bad, f"{name} did not notice a 0.3 per cent change of the decay constant"
    if name.startswith("forward."):
        failing_keys = {line.split(":")[0] for line in bad}
        assert {"d14c_binned", "d14c_nh"} <= failing_keys, failing_keys
