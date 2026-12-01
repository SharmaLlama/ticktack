"""Tests for multi-year explicit_bounds seasonal comb expansion and 2D sub_weights."""

from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal
import tinygp.kernels as tk

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import ticktack as tt
from ticktack.data import (
    Dataset,
    SeasonalWeights,
    TreeRingSeries,
    _core_season_span,
    _resolve_series_windows,
    expand_explicit_bounds_seasonal_comb,
)
from ticktack.fields import GaussianField, build_dct_response_matrix, fit_ift_field
from ticktack.likelihood import (
    LinearMarginalConfig,
    hierarchical_offset_design,
    marginal_log_likelihood,
)
from ticktack.model import RadiocarbonModel
from ticktack.production import (
    GPProduction,
    HarmonicSolar,
    LinearTrend,
    MiyakeSpike,
    ProductionSum,
    SteadyProduction,
)
from ticktack.solvers import DiffraxSolver, ExactLinearSolver, ModaxSolver


def _ring_porous_oak_weights() -> SeasonalWeights:
    """NH ring-porous oak template with detached prior-autumn NSC lobe + Apr-Sep growth."""
    return SeasonalWeights(
        offset_starts=[-5.0 / 12.0, 3.0 / 12.0, 6.0 / 12.0],
        offset_ends=[-2.0 / 12.0, 6.0 / 12.0, 9.0 / 12.0],
        weights=[0.20, 0.35, 0.45],
        label="ring_porous_oak",
    )


def _six_month_nh_weights() -> SeasonalWeights:
    """Six 1-month bins spanning April-September with non-uniform weights."""
    starts = [m / 12.0 for m in range(3, 9)]
    ends = [(m + 1) / 12.0 for m in range(3, 9)]
    weights = [0.10, 0.20, 0.25, 0.20, 0.15, 0.10]
    return SeasonalWeights(starts, ends, weights, label="nh_6bin")


def test_core_season_span_isolates_dominant_growing_lobe() -> None:
    sw_conifer = SeasonalWeights.from_string("april-september")
    assert _core_season_span(sw_conifer) == pytest.approx((0.25, 0.75), abs=1e-14)

    sw_sh = SeasonalWeights.from_string("october-march", year_convention="schulman_start")
    assert _core_season_span(sw_sh) == pytest.approx((0.75, 1.25), abs=1e-14)

    # Ring-porous oak spans [-5/12, 9/12] = 14/12 > 1.0 yr; dominant contiguous lobe is [3/12, 9/12]
    sw_oak = _ring_porous_oak_weights()
    s_core, e_core = _core_season_span(sw_oak)
    assert s_core == pytest.approx(3.0 / 12.0, abs=1e-14)
    assert e_core == pytest.approx(9.0 / 12.0, abs=1e-14)

    # Disjoint case where the first lobe is heavier than the trailing lobe
    sw_first_heavy = SeasonalWeights(
        offset_starts=[-0.5, 0.75],
        offset_ends=[-0.1, 1.0],
        weights=[0.7, 0.3],
        label="first_heavy",
    )
    assert _core_season_span(sw_first_heavy) == pytest.approx((-0.5, -0.1), abs=1e-14)


def test_expand_explicit_bounds_calendar_branches_and_anchors() -> None:
    sw_nh = SeasonalWeights.from_string("april-september")
    sw_6m = _six_month_nh_weights()
    sw_oak = _ring_porous_oak_weights()
    sw_bard = SeasonalWeights.from_string("may-august")  # s_core=4/12, d_core=4/12

    # 1. Integer & centred half-integer calendar blocks (including rounding-cliff guard at +2e-7)
    sub_s, sub_e, sub_w = expand_explicit_bounds_seasonal_comb(
        [770.0, 770.0 + 2e-7, -9722.5, -819.5, 1669.5],
        [771.0, 775.0, -9712.5, -814.5, 1672.5],
        sw_6m,
    )
    assert sub_s.shape == (5, 60)
    assert sub_e.shape == (5, 60)
    assert sub_w.shape == (5, 60)
    np.testing.assert_allclose(np.sum(sub_w, axis=1), 1.0, atol=1e-14)

    # Row 0: [770, 771] -> 1 ring (770) = 6 active bins, 54 zero-weight padded bins
    assert int(np.sum(sub_w[0] > 0.0)) == 6
    np.testing.assert_allclose(sub_s[0, :6], 770.0 + np.asarray(sw_6m.offset_starts), atol=1e-13)
    np.testing.assert_allclose(sub_s[0, 6:], sub_s[0, 5], atol=0.0)
    np.testing.assert_allclose(sub_e[0, 6:], sub_e[0, 5], atol=0.0)
    np.testing.assert_allclose(sub_w[0, 6:], 0.0, atol=0.0)

    # Row 1: [770 + 2e-7, 775] stays anchored at y0 = 770 (no +1 yr rounding cliff to 771..775)
    assert int(np.sum(sub_w[1] > 0.0)) == 30
    np.testing.assert_allclose(sub_s[1, :30:6], np.arange(770.0, 775.0) + 3.0 / 12.0, atol=1e-13)

    # Row 2: IntCal centred [-9722.5, -9712.5] -> strictly 10 rings [-9722..-9713] (60 bins, never 11)
    assert int(np.sum(sub_w[2] > 0.0)) == 60
    expected_ic_years = np.arange(-9722.0, -9712.0, 1.0)
    np.testing.assert_allclose(sub_s[2, ::6], expected_ic_years + 3.0 / 12.0, atol=1e-12)
    np.testing.assert_allclose(sub_e[2, 5::6], expected_ic_years + 9.0 / 12.0, atol=1e-12)

    # Row 3: [-819.5, -814.5] -> 5 rings [-819..-815]
    assert int(np.sum(sub_w[3] > 0.0)) == 30
    np.testing.assert_allclose(sub_s[3, :30:6], np.arange(-819.0, -814.0) + 3.0 / 12.0, atol=1e-12)

    # Row 4: [1669.5, 1672.5] -> 3 rings [1670, 1671, 1672]
    assert int(np.sum(sub_w[4] > 0.0)) == 18
    np.testing.assert_allclose(sub_s[4, :18:6], np.array([1670.0, 1671.0, 1672.0]) + 3.0 / 12.0, atol=1e-12)

    # 2. Integer-aligned enclosed seasonal blocks (K=1 oak, Erdil26 1.50 yr, Kuitems20 9.50 yr, Bard23)
    s_oak1, e_oak1, w_oak1 = expand_explicit_bounds_seasonal_comb([774.25], [774.75], sw_oak)
    assert s_oak1.shape == (1, 3)
    np.testing.assert_allclose(s_oak1[0], 774.0 + np.asarray(sw_oak.offset_starts), atol=1e-13)
    np.testing.assert_allclose(e_oak1[0], 774.0 + np.asarray(sw_oak.offset_ends), atol=1e-13)
    np.testing.assert_allclose(w_oak1[0], [0.20, 0.35, 0.45], atol=1e-14)

    s_erd, e_erd, w_erd = expand_explicit_bounds_seasonal_comb(
        [770.25, -1649.75],
        [771.75, -1640.25],
        sw_nh,
    )
    assert s_erd.shape == (2, 10)
    np.testing.assert_allclose(s_erd[0, :2], [770.25, 771.25], atol=1e-13)
    np.testing.assert_allclose(e_erd[0, :2], [770.75, 771.75], atol=1e-13)
    np.testing.assert_allclose(w_erd[0, :2], [0.5, 0.5], atol=1e-14)
    np.testing.assert_allclose(w_erd[0, 2:], 0.0, atol=0.0)
    np.testing.assert_allclose(s_erd[1], np.arange(-1650.0, -1640.0) + 0.25, atol=1e-13)
    np.testing.assert_allclose(e_erd[1], np.arange(-1650.0, -1640.0) + 0.75, atol=1e-13)
    np.testing.assert_allclose(w_erd[1], np.full(10, 0.1), atol=1e-14)

    s_bard, e_bard, w_bard = expand_explicit_bounds_seasonal_comb(
        [770.0 + 4.0 / 12.0],
        [779.0 + 8.0 / 12.0],
        sw_bard,
    )
    assert s_bard.shape == (1, 10)
    np.testing.assert_allclose(s_bard[0], np.arange(770.0, 780.0) + 4.0 / 12.0, atol=1e-12)
    np.testing.assert_allclose(e_bard[0], np.arange(770.0, 780.0) + 8.0 / 12.0, atol=1e-12)
    np.testing.assert_allclose(w_bard[0], np.full(10, 0.1), atol=1e-14)

    # Enclosed 12-month profile [770.75, 775.75] with offsets [0.75, 1.75] keeps rings [770..774]
    sw_12m_oct = SeasonalWeights([0.75], [1.75], [1.0], label="oct_sep_12m")
    s_12, e_12, w_12 = expand_explicit_bounds_seasonal_comb([770.75], [775.75], sw_12m_oct)
    np.testing.assert_allclose(s_12[0], np.arange(770.0, 775.0) + 0.75, atol=1e-13)
    np.testing.assert_allclose(e_12[0], np.arange(770.0, 775.0) + 1.75, atol=1e-13)
    np.testing.assert_allclose(w_12[0], np.full(5, 0.2), atol=1e-14)

    # 3. Non-aligned integer-width & arbitrary multi-year spans stay locked to integer calendar years
    s_frac, e_frac, _ = expand_explicit_bounds_seasonal_comb([770.25], [775.25], sw_nh)
    np.testing.assert_allclose(s_frac[0], np.arange(770.0, 775.0) + 0.25, atol=1e-13)
    np.testing.assert_allclose(e_frac[0], np.arange(770.0, 775.0) + 0.75, atol=1e-13)

    s_arb, e_arb, w_arb = expand_explicit_bounds_seasonal_comb(
        [770.0, 770.0], [773.3, 773.51], sw_nh
    )
    assert s_arb.shape == (2, 4)
    np.testing.assert_allclose(s_arb[0, :3], [770.25, 771.25, 772.25], atol=1e-13)
    np.testing.assert_allclose(e_arb[0, :3], [770.75, 771.75, 772.75], atol=1e-13)
    np.testing.assert_allclose(w_arb[0], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(s_arb[1], [770.25, 771.25, 772.25, 773.25], atol=1e-13)
    np.testing.assert_allclose(e_arb[1], [770.75, 771.75, 772.75, 773.75], atol=1e-13)
    np.testing.assert_allclose(w_arb[1], [0.25, 0.25, 0.25, 0.25], atol=1e-14)


def test_sh_schulman_and_end_year_templates_are_physically_invariant() -> None:
    sw_schulman = SeasonalWeights.from_string("october-march", year_convention="schulman_start")
    sw_end = SeasonalWeights.from_string("october-march", year_convention="end_year")

    starts = [772.0, 950.5, -9722.5, 772.75, 774.75, 770.0]
    ends = [777.0, 960.5, -9712.5, 777.25, 775.25, 773.3]
    s_sch, e_sch, w_sch = expand_explicit_bounds_seasonal_comb(starts, ends, sw_schulman)
    s_end, e_end, w_end = expand_explicit_bounds_seasonal_comb(starts, ends, sw_end)

    np.testing.assert_allclose(s_end, s_sch, atol=1e-14)
    np.testing.assert_allclose(e_end, e_sch, atol=1e-14)
    np.testing.assert_allclose(w_end, w_sch, atol=1e-14)

    # SHCal20 half-integer [950.5, 960.5] stays strictly inside [950.75..960.25] (midpoint 955.5)
    np.testing.assert_allclose(s_sch[1], np.arange(950.0, 960.0) + 0.75, atol=1e-13)
    np.testing.assert_allclose(e_sch[1], np.arange(950.0, 960.0) + 1.25, atol=1e-13)
    assert float(np.sum(0.5 * (s_sch[1] + e_sch[1]) * w_sch[1])) == pytest.approx(955.5, abs=1e-13)


def test_tiling_machine_precision_parity_brehm21_nh_oak_and_sh() -> None:
    cbm = tt.load_preset("Brehm21")
    prod = ProductionSum(
        {
            "steady": SteadyProduction(tt.DEFAULT_Q_STD),
            "spike": MiyakeSpike(
                t_start=774.4, duration=0.22, fluence=8.5, profile="supergaussian"
            ),
            "solar": HarmonicSolar.from_polar(periods=11.0, amplitudes=0.2, phases=0.4),
        }
    )
    model = RadiocarbonModel(cbm, prod, solver=ExactLinearSolver())

    sw_nh = SeasonalWeights.from_string("april-september")
    sw_oak = _ring_porous_oak_weights()
    sw_sh = SeasonalWeights.from_string("october-march", year_convention="schulman_start")

    # 1. Single-year [770, 771] and enclosed K=1 oak [774.25, 774.75] match standard TreeRingSeries
    s_std_1 = TreeRingSeries([770.0], [0.0], [2.0], hemisphere="north", seasonal_weights=sw_nh)
    s_eb_1 = TreeRingSeries(
        [770.5],
        [0.0],
        [2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[770.0],
        t_ends=[771.0],
        seasonal_weights=sw_nh,
    )
    np.testing.assert_allclose(model.predict_d14c(s_eb_1), model.predict_d14c(s_std_1), atol=1e-13)

    s_std_oak = TreeRingSeries([774.0], [0.0], [2.0], hemisphere="north", seasonal_weights=sw_oak)
    s_eb_oak1 = TreeRingSeries(
        [774.5],
        [0.0],
        [2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[774.25],
        t_ends=[774.75],
        seasonal_weights=sw_oak,
    )
    np.testing.assert_allclose(
        model.predict_d14c(s_eb_oak1), model.predict_d14c(s_std_oak), atol=1e-13
    )

    # 2. 5-year [772, 777] comb matches exact arithmetic mean of 5 annual TreeRingSeries
    annual_years = [772.0, 773.0, 774.0, 775.0, 776.0]
    for hemisphere, sw in (("north", sw_nh), ("north", sw_oak), ("south", sw_sh)):
        s_annual = TreeRingSeries(
            annual_years,
            np.zeros(5),
            np.full(5, 2.0),
            hemisphere=hemisphere,
            year_convention="schulman_start",
            seasonal_weights=sw,
        )
        s_comb = TreeRingSeries(
            [774.5],
            [0.0],
            [2.0],
            hemisphere=hemisphere,
            year_convention="explicit_bounds",
            t_starts=[772.0],
            t_ends=[777.0],
            seasonal_weights=sw,
        )
        pred_annual = model.predict_d14c(s_annual)
        pred_comb = model.predict_d14c(s_comb)
        np.testing.assert_allclose(pred_comb[0], jnp.mean(pred_annual), atol=1e-13)
        np.testing.assert_allclose(s_comb.t_starts, [772.0], atol=0.0)
        np.testing.assert_allclose(s_comb.t_ends, [777.0], atol=0.0)
        np.testing.assert_allclose(s_comb.t_midpoints[0], jnp.mean(s_annual.t_midpoints), atol=1e-13)

    # 3. Physics check: 5-yr oak comb differs > 0.3 permil from naive boxcar on 774.4 CE burst
    s_boxcar = TreeRingSeries(
        [774.5],
        [0.0],
        [2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[772.0],
        t_ends=[777.0],
    )
    s_oak_comb = TreeRingSeries(
        [774.5],
        [0.0],
        [2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[772.0],
        t_ends=[777.0],
        seasonal_weights=sw_oak,
    )
    diff_permil = abs(float(model.predict_d14c(s_oak_comb)[0] - model.predict_d14c(s_boxcar)[0]))
    assert diff_permil > 0.3


def test_subannual_microslice_string_seasons_and_roundtrip_idempotency() -> None:
    sw_nh = SeasonalWeights.from_string("april-september")

    # Sub-annual micro-slices stay verbatim even with SeasonalWeights supplied
    s_micro = TreeRingSeries(
        [774.425, 1963.45, 774.375],
        [10.0, 800.0, 5.0],
        [2.0, 5.0, 1.5],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[774.35, 1963.40, 774.25],
        t_ends=[774.50, 1963.50, 774.50],
        seasonal_weights=sw_nh,
    )
    assert s_micro.sub_t_starts.shape == (3, 1)
    assert s_micro.sub_weights.shape == (3, 1)
    np.testing.assert_allclose(s_micro.sub_t_starts[:, 0], [774.35, 1963.40, 774.25], atol=0.0)
    np.testing.assert_allclose(s_micro.sub_t_ends[:, 0], [774.50, 1963.50, 774.50], atol=0.0)
    np.testing.assert_allclose(s_micro.sub_weights[:, 0], [1.0, 1.0, 1.0], atol=0.0)

    # Mixed multi-year + sub-annual in the same explicit_bounds series
    s_mixed = TreeRingSeries(
        [772.5, 774.425],
        [1.0, 12.0],
        [2.0, 2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[770.0, 774.35],
        t_ends=[775.0, 774.50],
        seasonal_weights=sw_nh,
    )
    assert s_mixed.sub_t_starts.shape == (2, 5)
    np.testing.assert_allclose(s_mixed.sub_t_starts[1, 0], 774.35, atol=0.0)
    np.testing.assert_allclose(s_mixed.sub_t_ends[1, 0], 774.50, atol=0.0)
    np.testing.assert_allclose(s_mixed.sub_weights[1], [1.0, 0.0, 0.0, 0.0, 0.0], atol=0.0)

    # String Boreal season expands identically to SeasonalWeights.from_string(...)
    s_str = TreeRingSeries(
        [772.5, 774.425],
        [1.0, 12.0],
        [2.0, 2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[770.0, 774.35],
        t_ends=[775.0, 774.50],
        seasonal_weights="april-september",
    )
    np.testing.assert_allclose(s_str.sub_t_starts, s_mixed.sub_t_starts, atol=0.0)
    np.testing.assert_allclose(s_str.sub_t_ends, s_mixed.sub_t_ends, atol=0.0)
    np.testing.assert_allclose(s_str.sub_weights, s_mixed.sub_weights, atol=0.0)
    assert s_str.seasonal_weights.label == "april-september"

    # Ambiguous cross-New-Year string raises ValueError instead of silently discarding
    with pytest.raises(ValueError, match="Cross-New-Year"):
        TreeRingSeries(
            [772.5],
            [1.0],
            [2.0],
            hemisphere="south",
            year_convention="explicit_bounds",
            t_starts=[770.0],
            t_ends=[775.0],
            seasonal_weights="october-march",
        )

    # Omitting seasonal_weights preserves 1-bin legacy boxcar AND is idempotent on round-trip
    s_legacy = TreeRingSeries(
        [772.5, 777.5],
        [0.0, 5.0],
        [2.0, 2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[770.0, 775.0],
        t_ends=[775.0, 780.0],
    )
    assert s_legacy.sub_t_starts.shape == (2, 1)
    assert s_legacy.seasonal_weights.label == "explicit_bounds"
    for original in (s_legacy, s_mixed):
        rebuilt = TreeRingSeries(
            original.raw_years,
            original.d14c,
            original.sigma_d14c,
            hemisphere=original.hemisphere,
            calendar=original.calendar,
            year_convention=original.year_convention,
            seasonal_weights=original.seasonal_weights,
            t_starts=original.t_starts,
            t_ends=original.t_ends,
        )
        np.testing.assert_allclose(rebuilt.sub_t_starts, original.sub_t_starts, atol=0.0)
        np.testing.assert_allclose(rebuilt.sub_t_ends, original.sub_t_ends, atol=0.0)
        np.testing.assert_allclose(rebuilt.sub_weights, original.sub_weights, atol=0.0)
        assert rebuilt.seasonal_weights.label == original.seasonal_weights.label


def test_from_csv_sort_by_time_retains_explicit_bounds_comb_and_legacy(tmp_path: Path) -> None:
    csv_path = tmp_path / "descending_blocks.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "d14c", "sig_d14c", "t_start", "t_end"])
        writer.writerow([777.5, 11.0, 2.5, 775.0, 780.0])
        writer.writerow([774.425, 14.0, 1.8, 774.35, 774.50])
        writer.writerow([772.5, 1.0, 2.0, 770.0, 775.0])

    sw_oak = _ring_porous_oak_weights()
    s_sorted = TreeRingSeries.from_csv(
        csv_path,
        hemisphere="north",
        year_convention="explicit_bounds",
        growth_season=sw_oak,
        sort_by_time=True,
    )
    np.testing.assert_allclose(s_sorted.t_starts, [770.0, 774.35, 775.0], atol=0.0)
    np.testing.assert_allclose(s_sorted.d14c, [1.0, 14.0, 11.0], atol=0.0)
    assert s_sorted.seasonal_weights.label == "ring_porous_oak"
    assert s_sorted.sub_t_starts.shape == (3, 15)
    assert s_sorted.sub_weights.shape == (3, 15)
    np.testing.assert_allclose(s_sorted.sub_t_starts[1, 0], 774.35, atol=0.0)
    np.testing.assert_allclose(s_sorted.sub_weights[1, 0], 1.0, atol=0.0)
    np.testing.assert_allclose(s_sorted.sub_weights[1, 1:], 0.0, atol=0.0)
    assert float(jnp.min(s_sorted.sub_t_starts[0])) == pytest.approx(770.0 - 5.0 / 12.0, abs=1e-13)

    # Descending CSV with growth_season=None preserves legacy 1-bin boxcar after sorting
    s_legacy_sorted = TreeRingSeries.from_csv(
        csv_path,
        hemisphere="north",
        year_convention="explicit_bounds",
        sort_by_time=True,
    )
    np.testing.assert_allclose(s_legacy_sorted.t_starts, [770.0, 774.35, 775.0], atol=0.0)
    assert s_legacy_sorted.sub_t_starts.shape == (3, 1)
    assert s_legacy_sorted.seasonal_weights.label == "explicit_bounds"


def test_heterogeneous_dataset_time_span_solvers_likelihood_ift_and_grads() -> None:
    cbm = tt.load_preset("Brehm21")
    sw_oak = _ring_porous_oak_weights()
    sw_sh = SeasonalWeights.from_string("october-march", year_convention="schulman_start")

    s_annual = TreeRingSeries(
        [771.0, 772.0, 774.0, 775.0],
        [0.5, 0.2, 8.5, 11.2],
        [1.8, 1.8, 1.8, 1.8],
        hemisphere="north",
        seasonal_weights="april-september",
        name="nh_annual",
    )
    s_oak_eb = TreeRingSeries(
        [772.5, 774.425],
        [3.1, 10.4],
        [2.2, 2.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[770.0, 774.35],
        t_ends=[775.0, 774.50],
        seasonal_weights=sw_oak,
        name="nh_oak_eb",
    )
    s_sh_eb = TreeRingSeries(
        [774.5],
        [4.0],
        [2.4],
        hemisphere="south",
        year_convention="explicit_bounds",
        t_starts=[772.0],
        t_ends=[777.0],
        seasonal_weights=sw_sh,
        name="sh_eb",
    )
    ds = Dataset([s_annual, s_oak_eb, s_sh_eb], name="hetero_comb")

    # Dataset.time_span covers prior-autumn oak NSC (< 770.0) and SH last ring (> 777.0)
    t_min, t_max = ds.time_span
    assert t_min == pytest.approx(770.0 - 5.0 / 12.0, abs=1e-13)
    assert t_max == pytest.approx(776.0 + 1.25, abs=1e-13)

    all_ts, all_te, all_w = ds.padded_subwindows()
    assert all_ts.shape == (7, 15)
    assert all_te.shape == (7, 15)
    assert all_w.shape == (7, 15)
    np.testing.assert_allclose(jnp.sum(all_w, axis=1), 1.0, atol=1e-14)

    # 1. ExactLinearSolver, DiffraxSolver, and ModaxSolver agree across single-series and Dataset
    prod = ProductionSum(
        {
            "steady": SteadyProduction(tt.DEFAULT_Q_STD),
            "spike": MiyakeSpike(
                t_start=774.4, duration=0.25, fluence=7.5, profile="supergaussian"
            ),
            "trend": LinearTrend(slope=0.02, t_ref=770.0),
        }
    )
    dfx = DiffraxSolver("Tsit5", rtol=1e-10, atol=1e-10)
    mdx = ModaxSolver("Tsit5", backend_fn=dfx.solve_delta_trajectory)
    m_exact = RadiocarbonModel(cbm, prod, solver=ExactLinearSolver())
    m_diffrax = RadiocarbonModel(cbm, prod, solver=dfx)
    m_modax = RadiocarbonModel(cbm, prod, solver=mdx)

    pred_exact = m_exact.predict_d14c(ds)
    pred_diffrax = m_diffrax.predict_d14c(ds)
    pred_modax = m_modax.predict_d14c(ds)
    pred_exact_per = jnp.concatenate([m_exact.predict_d14c(s) for s in ds.series], axis=0)
    pred_modax_per = jnp.concatenate([m_modax.predict_d14c(s) for s in ds.series], axis=0)
    pred_modax_tuple = m_modax.predict_d14c(ds, concat=False)

    np.testing.assert_allclose(pred_exact, pred_exact_per, atol=1e-12)
    np.testing.assert_allclose(pred_diffrax, pred_exact, atol=1e-4)
    np.testing.assert_allclose(pred_modax, pred_modax_per, atol=1e-12)
    np.testing.assert_allclose(pred_modax, pred_exact, atol=1e-2)
    np.testing.assert_allclose(jnp.concatenate(pred_modax_tuple, axis=0), pred_modax, atol=1e-12)

    # 2. marginal_log_likelihood with HarmonicSolar + LinearTrend + GPProduction (ExactLinear & Modax)
    prod_marg = ProductionSum(
        {
            "steady": SteadyProduction(tt.DEFAULT_Q_STD),
            "solar": HarmonicSolar.from_polar(periods=11.0, amplitudes=0.1, phases=0.2),
            "trend": LinearTrend(slope=0.0, t_ref=770.0),
            "gp": GPProduction(
                kernel=0.08**2 * tk.Matern32(scale=6.0),
                n_modes=12,
                pad_years=25.0,
            ),
        }
    )
    cfg = LinearMarginalConfig(
        offset_mode="hierarchical",
        marginalize_solar=True,
        marginalize_trend=True,
        marginalize_gp=True,
    )
    ll_exact = marginal_log_likelihood(RadiocarbonModel(cbm, prod_marg, solver=ExactLinearSolver()), ds, cfg)
    ll_modax = marginal_log_likelihood(RadiocarbonModel(cbm, prod_marg, solver=mdx), ds, cfg)
    assert jnp.isfinite(ll_exact)
    np.testing.assert_allclose(ll_modax, ll_exact, rtol=1e-5, atol=1e-5)

    # 3. IFT: build_dct_response_matrix (modal + Van Loan fallback) & fit_ift_field dense SciPy parity
    t_start, t_end, n_grid = 762.0, 780.0, 48
    op_modal = build_dct_response_matrix(cbm, ds, t_start, t_end, n_grid, return_operator=True)

    guttler = tt.load_preset("Guttler15")
    op_vl_traced = jax.jit(
        lambda c: build_dct_response_matrix(c, ds, t_start, t_end, n_grid, return_operator=True)
    )(guttler)
    op_vl_modal = build_dct_response_matrix(guttler, ds, t_start, t_end, n_grid, return_operator=True)
    np.testing.assert_allclose(op_vl_traced.w_grid, op_vl_modal.w_grid, rtol=1e-10, atol=1e-10)

    z = jax.random.normal(jax.random.PRNGKey(7), (n_grid,), dtype=jnp.float64)
    gf_rand = GaussianField(z, t_start, t_end, sigma=0.35, length_yr=4.0, order=2.0)
    pred_dct = op_modal.ss_d14c + op_modal.w_dct @ (jnp.sqrt(gf_rand.power_spectrum()) * z)
    pred_exact_gf = RadiocarbonModel(cbm, gf_rand.to_gridded(), solver=ExactLinearSolver()).predict_d14c(ds)
    np.testing.assert_allclose(pred_dct, pred_exact_gf, rtol=1e-11, atol=1e-11)

    # fit_ift_field with extra MiyakeSpike vs marginal_log_likelihood and independent SciPy MVN oracle
    gf_zero = GaussianField(
        jnp.zeros((n_grid,), dtype=jnp.float64),
        t_start,
        t_end,
        sigma=0.35,
        length_yr=4.0,
        order=2.0,
    )
    spike_ift = MiyakeSpike(t_start=774.4, duration=0.25, fluence=5.0, profile="supergaussian")
    prod_ift = ProductionSum({"field": gf_zero, "spike": spike_ift})
    model_ift = RadiocarbonModel(cbm, prod_ift, solver=ExactLinearSolver())
    ift_res = fit_ift_field(
        model_ift,
        ds,
        offset_mode="hierarchical",
        global_offset_prior_sd=200.0,
        lab_offset_prior_sd=1.5,
        include_field_initial_cov=False,
    )
    assert ift_res.converged

    cfg_ift = LinearMarginalConfig(
        offset_mode="hierarchical",
        global_prior_sd=200.0,
        lab_prior_sd=1.5,
        marginalize_field=True,
        include_field_initial_cov=False,
    )
    ll_marg_ift = marginal_log_likelihood(model_ift, ds, cfg_ift)
    np.testing.assert_allclose(ift_res.log_evidence, ll_marg_ift, rtol=1e-11, atol=1e-10)

    # Independent dense NumPy/SciPy Gaussian marginal log-likelihood & Wiener posterior mean
    mu_det = np.asarray(
        RadiocarbonModel(
            cbm,
            ProductionSum({"steady": SteadyProduction(tt.DEFAULT_Q_STD), "spike": spike_ift}),
            solver=ExactLinearSolver(),
        ).predict_d14c(ds),
        dtype=np.float64,
    )
    h_off, mu_off, sd_off = hierarchical_offset_design(
        ds.series_indices,
        ds.n_series,
        box_activity_ratios=op_modal.box_activity_ratios,
        global_prior_mean=0.0,
        global_prior_sd=200.0,
        lab_prior_sd=1.5,
    )
    w_grid_np = np.asarray(op_modal.w_grid, dtype=np.float64)
    cov_eta_np = np.asarray(gf_zero.prior_covariance(), dtype=np.float64)
    h_off_np = np.asarray(h_off, dtype=np.float64)
    sd_off_np = np.asarray(sd_off, dtype=np.float64)
    d_obs_np = np.asarray(ds.d14c_flat, dtype=np.float64)
    sig_np = np.asarray(ds.sigma_flat, dtype=np.float64)

    cov_sig = w_grid_np @ cov_eta_np @ w_grid_np.T + h_off_np @ np.diag(sd_off_np**2) @ h_off_np.T
    cov_d = cov_sig + np.diag(sig_np**2)
    mean_d = mu_det + h_off_np @ np.asarray(mu_off, dtype=np.float64)
    scipy_lnz = float(multivariate_normal.logpdf(d_obs_np, mean=mean_d, cov=cov_d))
    wiener_pred = mean_d + cov_sig @ np.linalg.solve(cov_d, d_obs_np - mean_d)

    np.testing.assert_allclose(ift_res.log_evidence, scipy_lnz, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(ift_res.d14c_pred, wiener_pred, rtol=1e-11, atol=1e-10)

    # 4. Central finite-difference jax.grad check across 2D zero-padded sub_weights
    def _loss_fn(params: jax.Array) -> jax.Array:
        fl, ts_sp = params[0], params[1]
        p_eval = ProductionSum(
            {
                "steady": SteadyProduction(tt.DEFAULT_Q_STD),
                "spike": MiyakeSpike(
                    t_start=ts_sp, duration=0.25, fluence=fl, profile="supergaussian"
                ),
            }
        )
        m_eval = RadiocarbonModel(cbm, p_eval, solver=ExactLinearSolver())
        return marginal_log_likelihood(
            m_eval, ds, LinearMarginalConfig(offset_mode="hierarchical")
        )

    theta0 = jnp.array([6.2, 774.35], dtype=jnp.float64)
    grad_ad = np.asarray(jax.grad(_loss_fn)(theta0), dtype=np.float64)
    eps = 1e-5
    grad_fd = np.zeros(2, dtype=np.float64)
    for k in range(2):
        step = np.zeros(2, dtype=np.float64)
        step[k] = eps
        grad_fd[k] = float(_loss_fn(theta0 + step) - _loss_fn(theta0 - step)) / (2.0 * eps)
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-6, atol=1e-7)


def test_docs_api_data_example_executes_cleanly() -> None:
    doc_text = (_REPO_ROOT / "docs" / "api" / "data.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", doc_text, flags=re.DOTALL)
    assert blocks, "Expected a Python code example in docs/api/data.md."
    ns: dict[str, object] = {}
    exec(blocks[0], ns)  # noqa: S102
    assert isinstance(ns["series"], TreeRingSeries)
    assert ns["series"].sub_t_starts.shape == (2, 5)
    assert ns["series"].sub_weights.shape == (2, 5)


def test_validation_errors_expand_and_resolve_windows() -> None:
    sw_nh = SeasonalWeights.from_string("april-september")

    with pytest.raises(TypeError, match="SeasonalWeights"):
        expand_explicit_bounds_seasonal_comb([770.0], [775.0], "april-september")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_annual_span"):
        expand_explicit_bounds_seasonal_comb([770.0], [775.0], sw_nh, min_annual_span=0.0)
    with pytest.raises(ValueError, match="non-empty"):
        expand_explicit_bounds_seasonal_comb([], [], sw_nh)
    with pytest.raises(ValueError, match="equal length"):
        expand_explicit_bounds_seasonal_comb([770.0, 775.0], [775.0], sw_nh)
    with pytest.raises(ValueError, match="1D arrays"):
        expand_explicit_bounds_seasonal_comb([[770.0]], [[775.0]], sw_nh)
    with pytest.raises(ValueError, match="finite"):
        expand_explicit_bounds_seasonal_comb([770.0], [np.nan], sw_nh)
    with pytest.raises(ValueError, match="t_ends > t_starts"):
        expand_explicit_bounds_seasonal_comb([775.0], [770.0], sw_nh)

    # NaN, Inf, and 2D bounds rejected in TreeRingSeries even when seasonal_weights=None
    for bad_s, bad_e, pat in (
        ([770.0], [np.nan], "finite"),
        ([770.0], [np.inf], "finite"),
        ([[770.0]], [[775.0]], "1D arrays"),
    ):
        with pytest.raises(ValueError, match=pat):
            TreeRingSeries(
                [772.5],
                [0.0],
                [2.0],
                hemisphere="north",
                year_convention="explicit_bounds",
                t_starts=bad_s,  # type: ignore[arg-type]
                t_ends=bad_e,  # type: ignore[arg-type]
            )

    with pytest.raises(TypeError, match="SeasonalWeights"):
        _resolve_series_windows(
            jnp.array([772.5]),
            1,
            "north",
            "explicit_bounds",
            123,  # type: ignore[arg-type]
            [770.0],
            [775.0],
        )


def test_kalman_dataset_path_uses_per_observation_comb_weights() -> None:
    """Dataset Kalman windows must use per-row ``sub_weights``, not the 1D template."""
    from tinygp.kernels import quasisep as tgq

    from ticktack import kalman as tk_kalman

    sw_oak = _ring_porous_oak_weights()
    s_eb = TreeRingSeries(
        [774.5],
        [4.0],
        [2.4],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[772.0],
        t_ends=[777.0],
        seasonal_weights=sw_oak,
        name="oak_eb",
    )
    s_ann = TreeRingSeries(
        [771.0, 772.0], [0.5, 0.2], [1.8, 1.8], hemisphere="north",
        seasonal_weights="april-september", name="nh_annual",
    )
    ds = Dataset([s_ann, s_eb], name="kalman_comb")
    ts, te, w = tk_kalman._concat_concrete_windows(ds)
    p_ts, p_te, p_w = ds.padded_subwindows()
    np.testing.assert_allclose(ts, np.asarray(p_ts), atol=1e-13)
    np.testing.assert_allclose(te, np.asarray(p_te), atol=1e-13)
    np.testing.assert_allclose(w, np.asarray(p_w), atol=1e-13)

    cbm = tt.load_preset("Brehm21")
    model = RadiocarbonModel(cbm, SteadyProduction(tt.DEFAULT_Q_STD), solver=ExactLinearSolver())
    ll = tk_kalman.kalman_gp_dataset_loglike(
        model, ds, tgq.Matern52(scale=12.0, sigma=0.75), dt=1.0 / 12.0, offset_mode="none"
    )
    assert np.isfinite(float(ll))
