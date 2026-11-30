"""Compare ticktack 2 with the published ticktack v1.1.0 on all four bundled presets.

References live in ``tests/v1_reference/<preset>.npz`` and are regenerated from the v1.1.0 tag by
``generate.py`` in this folder. Three levels of agreement are tested, all with
``legacy_v1_units=True`` (v1's decay constant, flux scaling and Miyake17 closure):

1. Flux and transfer matrices, production coefficients and steady states: 1e-12.
2. Responses to a one-year impulse and to a step in production against SciPy's DOP853 integrating
   the *v1 matrices* with v1's decay constant: 1e-9 per mille. This is the real test of the v2 solver.
3. Responses against v1's own Dopri5 integrator: 5e-3 per mille. This is looser on purpose. v1
   integrates with a tolerance of 5e-11 but a minimum step of 1/96 yr, and its impulse response is
   off the exact answer by up to 1.9e-3 per mille (measured against DOP853 in the audit of
   30 November 2026); the hemispheric presets show a similar size. The bound documents v1's accuracy,
   it is not a statement about v2. v1's output is first rescaled to v2's Delta14C convention
   (see ``reference_specific_activity``), which would otherwise add 8e-3 per mille for Buntgen18.

The response signal is the window-mean change in Delta14C of the troposphere (northern troposphere
for the two hemispheric presets) for annual windows over 30 years, after a production change of
1 atom/cm^2/s on top of a steady 1.76 atoms/cm^2/s.
"""

from __future__ import annotations

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from ticktack.constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, ALPHA_LEGACY_V1, DECAY_KUTSCHERA, DEFAULT_Q_STD
from ticktack.presets import load_preset
from ticktack.production import MiyakeSpike
from ticktack.solvers import ExactLinearSolver

REFERENCE_DIR = Path(__file__).resolve().parent
PRESETS = ("Guttler15", "Miyake17", "Brehm21", "Buntgen18")
MATRIX_RTOL = 1e-12
DOP853_ATOL_PERMILLE = 1e-9
V1_INTEGRATOR_ATOL_PERMILLE = 5e-3


@pytest.fixture(scope="module", params=PRESETS)
def reference(request):
    """The v1.1.0 arrays for one preset, with its name."""
    with np.load(REFERENCE_DIR / f"{request.param}.npz") as stored:
        return request.param, {key: stored[key] for key in stored.files}


def reference_specific_activity(ref: dict) -> float:
    """Global tropospheric 14C per unit 12C at steady state, in kg/GtC (v2's ``R_ref``).

    v2 reports Delta14C relative to this single global value, whereas v1 divided by the reported
    box's own steady-state content. The two agree for the one-troposphere presets and differ by
    the box's specific activity over ``R_ref`` (0.22% Brehm21, 0.32% Buntgen18) for the hemispheric ones.
    """
    mask = ref["troposphere_mask"]
    return float(ref["steady_state"][mask].sum() / ref["reservoir"][mask].sum())


def convention_factor(ref: dict) -> float:
    """Ratio of v2's Delta14C to v1's for the same departure: box specific activity over ``R_ref``."""
    box = int(ref["troposphere_index"])
    return float(ref["steady_state"][box] / ref["reservoir"][box] / reference_specific_activity(ref))


def exact_window_means(ref: dict, shape: str) -> np.ndarray:
    """Truth for the response: DOP853 on v1's matrix, with the window mean as an extra ODE state.

    Solves ``dy/dt = A y + alpha b dq(t)`` for ``y`` (kg 14C departure from steady state) and
    ``dz/dt = y[box]``; the window mean is the difference of ``z`` over the window length.
    Returns per mille in v2's convention: relative to ``R_ref`` times the box's 12C content.
    """
    matrix, b = ref["matrix"], ref["production_coefficients"] * ALPHA_LEGACY_V1
    box = int(ref["troposphere_index"])
    n = len(b)
    # The impulse switches off at t = 1, so every integration interval has constant production.
    edges = sorted(set(ref["window_start"]) | set(ref["window_end"]) | {0.0, 1.0})
    state, cumulative = np.zeros(n + 1), {edges[0]: 0.0}
    for lo, hi in zip(edges[:-1], edges[1:]):
        dq = 1.0 if (shape == "step" or lo < 1.0) else 0.0
        state = solve_ivp(
            lambda t, s: np.concatenate([matrix @ s[:n] + b * dq, [s[box]]]), (lo, hi), state,
            method="DOP853", rtol=1e-13, atol=1e-16).y[:, -1]
        cumulative[hi] = state[n]
    means = np.array([(cumulative[e] - cumulative[s]) / (e - s)
                      for s, e in zip(ref["window_start"], ref["window_end"])])
    return means / (reference_specific_activity(ref) * ref["reservoir"][box]) * 1000.0


def v2_response(name: str, shape: str, ref: dict, *, legacy_v1_units: bool = True) -> np.ndarray:
    """v2 annual-window response (per mille) of the reported box, same signal as the reference.

    With ``legacy_v1_units=False`` the v2 defaults are used: 5730 yr half-life, CODATA production
    conversion and, for Miyake17, the marine-surface sink and flux rescaling.
    """
    model = load_preset(name, legacy_v1_units=legacy_v1_units)
    alpha = ALPHA_LEGACY_V1 if legacy_v1_units else ALPHA_ATOMS_CM2_S_TO_KG_YR
    box = int(ref["troposphere_index"])
    horizon = float(ref["window_end"][-1])
    # A step of height 1 is a boxcar of height 1 lasting the whole horizon.
    duration = 1.0 if shape == "impulse" else horizon
    term = MiyakeSpike(t_start=0.0, duration=duration, fluence=duration, profile="boxcar")
    kwargs = dict(box_indices=box, q_std=DEFAULT_Q_STD, alpha_unit=alpha)
    solver = ExactLinearSolver()
    perturbed = solver.predict_d14c(model, term, ref["window_start"], ref["window_end"], **kwargs)
    steady = model.steady_state_d14c(q_std=DEFAULT_Q_STD, alpha_unit=alpha)[box]
    return np.asarray(perturbed - steady)


def test_v1_decay_constant_is_kutschera(reference):
    """The reference was generated with the 5700 yr half-life that ``legacy_v1_units`` selects."""
    _, ref = reference
    assert float(ref["decay_constant"]) == pytest.approx(DECAY_KUTSCHERA, rel=1e-15)


def test_matrices_and_steady_state_equal_v1(reference):
    """Fluxes, ODE matrix, production vector and steady state equal v1's to 1e-12."""
    name, ref = reference
    model = load_preset(name, legacy_v1_units=True)
    for label, v2, v1 in (
        ("flux matrix", model.flux_matrix(), ref["fluxes"]),
        ("ODE matrix", model.matrix_A(), ref["matrix"]),
        ("production vector", model.production_vector(), ref["production_coefficients"]),
        ("steady state", model.steady_state_c14(q_std=DEFAULT_Q_STD, alpha_unit=ALPHA_LEGACY_V1),
         ref["steady_state"]),
    ):
        scale = np.max(np.abs(v1))
        error = np.max(np.abs(np.asarray(v2) - v1)) / scale
        assert error < MATRIX_RTOL, f"{name} {label}: max error {error:.2e} of the largest entry"


@pytest.mark.parametrize("shape", ["impulse", "step"])
def test_response_equals_dop853_on_v1_matrices(reference, shape):
    """v2's exact solver matches SciPy DOP853 on v1's matrices to 1e-9 per mille."""
    name, ref = reference
    truth = exact_window_means(ref, shape)
    error = np.max(np.abs(v2_response(name, shape, ref) - truth))
    assert error < DOP853_ATOL_PERMILLE, f"{name} {shape}: {error:.2e} per mille (peak {np.max(np.abs(truth)):.2f})"


@pytest.mark.parametrize("shape", ["impulse", "step"])
def test_response_agrees_with_v1_integrator(reference, shape):
    """Looser check against v1's Dopri5 output, 5e-3 per mille (v1 itself is off by up to 1.9e-3)."""
    name, ref = reference
    v1_in_v2_convention = ref[f"{shape}_d14c_permille"] * convention_factor(ref)
    error = np.max(np.abs(v2_response(name, shape, ref) - v1_in_v2_convention))
    assert error < V1_INTEGRATOR_ATOL_PERMILLE, f"{name} {shape}: {error:.2e} per mille"


def test_default_versus_legacy_matches_migration_guide(reference):
    """The impulse-response ratios quoted in ``docs/migration.md`` hold (default over legacy, peak window).

    Presets with the same structure as v1 lose 0.3-0.4% (5700 -> 5730 yr half-life and the production
    conversion). Miyake17 gains about 12.8x because v2 adds the marine-surface sink and rescales its fluxes.
    """
    name, ref = reference
    legacy = np.max(np.abs(v2_response(name, "impulse", ref)))
    default = np.max(np.abs(v2_response(name, "impulse", ref, legacy_v1_units=False)))
    low, high = (12.5, 13.0) if name == "Miyake17" else (0.995, 0.997)
    assert low < default / legacy < high, f"{name}: default/legacy impulse peak {default / legacy:.4f}"
