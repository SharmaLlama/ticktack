"""Tests for multi-year explicit_bounds seasonal comb expansion and 2D sub_weights."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tinygp.kernels as tk

jax.config.update("jax_enable_x64", True)

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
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
from ticktack.likelihood import LinearMarginalConfig, marginal_log_likelihood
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
    """Six equal 1-month bins spanning April-September."""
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
    sw_bard = SeasonalWeights.from_string("may-august")  # s_core=4/12, d_core=4/12

    # Branch 1: integer & centred half-integer calendar blocks
    sub_s, sub_e, sub_w = expand_explicit_bounds_seasonal_comb(
        [770.0, 770.0, -9722.5, -819.5, 1669.5],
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

    # Branch 2: enclosed seasonal blocks (Erdil26 1.50 yr, Kuitems20 9.50 yr, Bard23 9.333 yr)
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

    # Branch 3: arbitrary non-integer, non-enclosed multi-year span centres symmetrically on 0.5*(a+b)
    s_arb, e_arb, w_arb = expand_explicit_bounds_seasonal_comb([770.0], [773.3], sw_nh)
    assert s_arb.shape == (1, 3)
    mid = float(np.sum(0.5 * (s_arb[0] + e_arb[0]) * w_arb[0]))
    assert mid == pytest.approx(0.5 * (770.0 + 773.3), abs=1e-12)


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

    # 1. Single-year [770, 771] explicit_bounds comb matches standard schulman_start TreeRingSeries([770])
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

    # 2. 5-year [772, 777] comb matches exact arithmetic mean of 5 annual TreeRingSeries for NH conifer, NH oak, and SH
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
        # Outer bounds stay verbatim [772.0, 777.0]
        np.testing.assert_allclose(s_comb.t_starts, [772.0], atol=0.0)
        np.testing.assert_allclose(s_comb.t_ends, [777.0], atol=0.0)
        # Weighted midpoint matches mean of annual midpoints
        np.testing.assert_allclose(s_comb.t_midpoints[0], jnp.mean(s_annual.t_midpoints), atol=1e-13)

    # 3. Physics check: 5-yr seasonal comb differs materially (> 0.3 permil) from naive continuous boxcar on 774.4 CE burst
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


def test_subannual_microslice_and_legacy_boxcar_negative_controls() -> None:
    sw_nh = SeasonalWeights.from_string("april-september")

    # Sub-annual micro-slices stay verbatim even with SeasonalWeights supplied
    s_micro = TreeRingSeries(
        [774.425, 1963.45],
        [10.0, 800.0],
        [2.0, 5.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[774.35, 1963.40],
        t_ends=[774.50, 1963.50],
        seasonal_weights=sw_nh,
    )
    assert s_micro.sub_t_starts.shape == (2, 1)
    assert s_micro.sub_weights.shape == (2, 1)
    np.testing.assert_allclose(s_micro.sub_t_starts[:, 0], [774.35, 1963.40], atol=0.0)
    np.testing.assert_allclose(s_micro.sub_t_ends[:, 0], [774.50, 1963.50], atol=0.0)
    np.testing.assert_allclose(s_micro.sub_weights[:, 0], [1.0, 1.0], atol=0.0)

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

    # Omitting seasonal_weights or passing string preserves exact 1-bin legacy boxcar
    for sw_arg in (None, "april-september"):
        s_legacy = TreeRingSeries(
            [772.5, 777.5],
            [0.0, 5.0],
            [2.0, 2.0],
            hemisphere="north",
            year_convention="explicit_bounds",
            t_starts=[770.0, 775.0],
            t_ends=[775.0, 780.0],
            seasonal_weights=sw_arg,
        )
        assert s_legacy.sub_t_starts.shape == (2, 1)
        assert s_legacy.sub_weights.shape == (2, 1)
        assert s_legacy.seasonal_weights.label == "explicit_bounds"
        np.testing.assert_allclose(s_legacy.sub_t_starts[:, 0], [770.0, 775.0], atol=0.0)
        np.testing.assert_allclose(s_legacy.sub_t_ends[:, 0], [775.0, 780.0], atol=0.0)
        np.testing.assert_allclose(s_legacy.sub_weights[:, 0], [1.0, 1.0], atol=0.0)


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
    # Row 1 is the sub-annual micro-slice preserved at index 1 after sorting
    np.testing.assert_allclose(s_sorted.sub_t_starts[1, 0], 774.35, atol=0.0)
    np.testing.assert_allclose(s_sorted.sub_weights[1, 0], 1.0, atol=0.0)
    np.testing.assert_allclose(s_sorted.sub_weights[1, 1:], 0.0, atol=0.0)
    # Row 0 begins at prior-autumn NSC lobe 770 - 5/12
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


def test_heterogeneous_dataset_time_span_solvers_likelihood_and_ift() -> None:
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

    # 3. IFT: build_dct_response_matrix (modal + Van Loan fallback) & fit_ift_field with extra term
    t_start, t_end, n_grid = 762.0, 780.0, 48
    op_modal = build_dct_response_matrix(cbm, ds, t_start, t_end, n_grid, return_operator=True)

    # Force Van Loan fallback via traced non-symmetric CBM inside jax.jit
    guttler = tt.load_preset("Guttler15")
    op_vl_traced = jax.jit(
        lambda c: build_dct_response_matrix(c, ds, t_start, t_end, n_grid, return_operator=True)
    )(guttler)
    op_vl_modal = build_dct_response_matrix(guttler, ds, t_start, t_end, n_grid, return_operator=True)
    np.testing.assert_allclose(op_vl_traced.w_grid, op_vl_modal.w_grid, rtol=1e-10, atol=1e-10)

    z = jax.random.normal(jax.random.PRNGKey(7), (n_grid,), dtype=jnp.float64)
    gf = GaussianField(z, t_start, t_end, sigma=0.35, length_yr=4.0, order=2.0)
    pred_dct = op_modal.ss_d14c + op_modal.w_dct @ (jnp.sqrt(gf.power_spectrum()) * z)
    pred_exact_gf = RadiocarbonModel(cbm, gf.to_gridded(), solver=ExactLinearSolver()).predict_d14c(ds)
    np.testing.assert_allclose(pred_dct, pred_exact_gf, rtol=1e-11, atol=1e-11)

    # fit_ift_field with extra MiyakeSpike exercises _eval_packed_term_d14c (fields.py 2D w_sub)
    prod_ift = ProductionSum(
        {
            "field": GaussianField(
                jnp.zeros((n_grid,), dtype=jnp.float64),
                t_start,
                t_end,
                sigma=0.35,
                length_yr=4.0,
                order=2.0,
            ),
            "spike": MiyakeSpike(
                t_start=774.4, duration=0.25, fluence=5.0, profile="supergaussian"
            ),
        }
    )
    ift_res = fit_ift_field(
        RadiocarbonModel(cbm, prod_ift, solver=ExactLinearSolver()),
        ds,
        offset_mode="hierarchical",
        include_field_initial_cov=False,
    )
    assert ift_res.converged
    assert jnp.isfinite(ift_res.log_evidence)
    assert ift_res.d14c_pred.shape == (ds.n_obs,)
    assert jnp.all(jnp.isfinite(ift_res.d14c_pred))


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
    with pytest.raises(ValueError, match="t_ends > t_starts"):
        expand_explicit_bounds_seasonal_comb([775.0], [770.0], sw_nh)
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
