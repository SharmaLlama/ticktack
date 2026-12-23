"""Tests for cross-module deduplication across data, model, solvers, and production."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import tinygp.kernels as tk

jax.config.update("jax_enable_x64", True)

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import ticktack as tt
from ticktack.constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
from ticktack.data import Dataset, SeasonalWeights, TreeRingSeries
from ticktack.model import RadiocarbonModel
from ticktack.production import (
    GPProduction,
    GriddedProduction,
    HarmonicSolar,
    LinearTrend,
    LogGPProduction,
    MiyakeSpike,
    ProductionSum,
    SteadyProduction,
)
from ticktack.solvers import (
    AbstractSolver,
    DiffraxSolver,
    ExactLinearSolver,
    ModaxSolver,
    _AdaptiveODESolver,
    _collect_initial_time_and_events,
)


def _heterogeneous_dataset(base_years: np.ndarray | None = None) -> Dataset:
    """Build a 3-series Dataset with heterogeneous M_sub = (1, 3, 2) and overlapping windows."""
    sw_nh1 = SeasonalWeights.from_string("april-september")
    sw_sh3 = SeasonalWeights(
        offset_starts=[0.75, 0.90, 1.05],
        offset_ends=[0.90, 1.05, 1.25],
        weights=[0.2, 0.5, 0.3],
        label="sh_3bin",
    )
    sw_nh2 = SeasonalWeights(
        offset_starts=[0.25, 0.50],
        offset_ends=[0.50, 0.75],
        weights=[0.35, 0.65],
        label="nh_2bin",
    )
    years = (
        np.array([773.0, 774.0, 775.0, 776.0, 777.0])
        if base_years is None
        else np.asarray(base_years, dtype=np.float64)
    )
    s1 = TreeRingSeries(
        years, np.zeros_like(years), np.full_like(years, 2.0),
        hemisphere="north", seasonal_weights=sw_nh1, name="nh_1",
    )
    s2 = TreeRingSeries(
        years, np.zeros_like(years), np.full_like(years, 2.5),
        hemisphere="south", year_convention="schulman_start",
        seasonal_weights=sw_sh3, name="sh_3",
    )
    s3 = TreeRingSeries(
        years, np.zeros_like(years), np.full_like(years, 1.8),
        hemisphere="north", seasonal_weights=sw_nh2, name="nh_2",
    )
    return Dataset([s1, s2, s3], name="hetero")


def test_dataset_padded_subwindows_shapes_edge_bounds_and_zero_weights() -> None:
    ds = _heterogeneous_dataset()
    all_ts, all_te, all_w = ds.padded_subwindows()

    assert all_ts.shape == (15, 3)
    assert all_te.shape == (15, 3)
    assert all_w.shape == (15, 3)
    assert all_ts.dtype == jnp.float64
    assert all_te.dtype == jnp.float64
    assert all_w.dtype == jnp.float64

    # Series 0 (M_sub = 1): columns 1, 2 repeat column 0 bounds with zero weight
    np.testing.assert_allclose(all_ts[:5, 1], all_ts[:5, 0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(all_ts[:5, 2], all_ts[:5, 0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(all_te[:5, 1], all_te[:5, 0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(all_te[:5, 2], all_te[:5, 0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(all_w[:5, 0], 1.0, atol=1e-15)
    np.testing.assert_allclose(all_w[:5, 1:], 0.0, atol=0.0)

    # Series 1 (M_sub = 3): unpadded
    np.testing.assert_allclose(all_w[5:10], np.broadcast_to([0.2, 0.5, 0.3], (5, 3)), atol=1e-15)

    # Series 2 (M_sub = 2): column 2 repeats column 1 bounds with zero weight
    np.testing.assert_allclose(all_ts[10:, 2], all_ts[10:, 1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(all_te[10:, 2], all_te[10:, 1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(all_w[10:, :2], np.broadcast_to([0.35, 0.65], (5, 2)), atol=1e-15)
    np.testing.assert_allclose(all_w[10:, 2], 0.0, atol=0.0)

    # Row weights sum to unity across all observations
    np.testing.assert_allclose(jnp.sum(all_w, axis=1), 1.0, atol=1e-15)
    # Repeated padded bounds trigger the deduplication cache
    assert ds._shared_subwindows() is not None


def test_predict_d14c_heterogeneous_dataset_matches_per_series_all_solvers() -> None:
    cbm = tt.load_preset("Brehm21")
    prod = ProductionSum(
        steady=SteadyProduction(),
        solar=HarmonicSolar.from_polar(periods=11.0, amplitudes=0.25, phases=0.4),
        spike=MiyakeSpike(t_start=774.6, duration=0.22, fluence=6.4, profile="supergaussian"),
    )
    ds = _heterogeneous_dataset()
    offsets = jnp.array([1.2, -0.7, 0.4], dtype=jnp.float64)
    delta_global = -3.5

    dfx = DiffraxSolver("Tsit5", rtol=1e-10, atol=1e-10)
    mdx = ModaxSolver("Tsit5", backend_fn=dfx.solve_delta_trajectory)

    for solver, tol in ((ExactLinearSolver(), 1e-12), (dfx, 1e-7), (mdx, 1e-7)):
        model = RadiocarbonModel(cbm, prod, solver)
        pred_flat = model.predict_d14c(ds, offsets=offsets, delta_global=delta_global, concat=True)
        pred_tuple = model.predict_d14c(ds, offsets=offsets, delta_global=delta_global, concat=False)
        assert isinstance(pred_tuple, tuple) and len(pred_tuple) == 3

        ref_parts = [
            model.predict_d14c(s, offsets=offsets[i : i + 1], delta_global=delta_global)
            for i, s in enumerate(ds.series)
        ]
        ref_flat = jnp.concatenate(ref_parts, axis=0)
        np.testing.assert_allclose(pred_flat, ref_flat, rtol=0.0, atol=tol)
        for p_s, r_s in zip(pred_tuple, ref_parts):
            np.testing.assert_allclose(p_s, r_s, rtol=0.0, atol=tol)


def test_adaptive_ode_solver_hierarchy_and_relative_to_validation() -> None:
    assert issubclass(_AdaptiveODESolver, AbstractSolver)
    assert issubclass(DiffraxSolver, _AdaptiveODESolver)
    assert issubclass(ModaxSolver, _AdaptiveODESolver)

    cbm = tt.load_preset("Brehm21")
    prod = SteadyProduction()
    t_s = jnp.array([774.0, 775.0])
    t_e = jnp.array([775.0, 776.0])

    dfx_base = DiffraxSolver("Tsit5")
    mdx_base = ModaxSolver("Tsit5", backend_fn=dfx_base.solve_delta_trajectory)
    assert not dfx_base.has_time_varying_masses
    assert not mdx_base.has_time_varying_masses
    np.testing.assert_allclose(dfx_base._A_at(cbm, jnp.asarray(775.0)), cbm.matrix_A(), atol=0.0)
    np.testing.assert_allclose(mdx_base._masses_at(cbm, jnp.asarray(775.0)), cbm.reservoir_masses(), atol=0.0)

    # Single validation point in AbstractSolver.predict_d14c rejects bad relative_to on all solvers
    for solver in (ExactLinearSolver(), dfx_base, mdx_base):
        with pytest.raises(ValueError, match="relative_to"):
            solver.predict_d14c(cbm, prod, t_s, t_e, relative_to="bogus")  # type: ignore[arg-type]


@pytest.mark.parametrize("relative_to", ["standard", "ambient"])
def test_suess_dilution_diffrax_modax_and_scipy_oracle(relative_to: str) -> None:
    cbm = tt.load_preset("Brehm21")
    m0 = cbm.reservoir_masses()
    K0 = cbm.rate_matrix_K()
    decay_rate = float(cbm.decay_rate)
    decay_eye = decay_rate * jnp.eye(cbm.n_boxes, dtype=jnp.float64)
    trop_idx = int(cbm.topology.trop_box_indices[0])

    def masses_at(t: jax.Array) -> jax.Array:
        frac = 1.0 + 0.08 * jax.nn.sigmoid((t - 1900.0) / 12.0)
        return m0.at[trop_idx].set(m0[trop_idx] * frac)

    # Scale only conservative transport K0 by M0 / M(t); radioactive decay -lambda*I is invariant
    def matrix_A_at(t: jax.Array) -> jax.Array:
        return K0 * (m0 / masses_at(t))[None, :] - decay_eye

    # Verify conservation: 1^T A(t) == -lambda * 1^T
    np.testing.assert_allclose(
        jnp.sum(matrix_A_at(jnp.asarray(1908.0)), axis=0),
        -decay_rate * jnp.ones(cbm.n_boxes, dtype=jnp.float64),
        rtol=0.0,
        atol=1e-14,
    )

    t_spike, dur_spike, fluence_spike, p_exp = 1905.3, 0.4, 5.0, 16.0
    prod = ProductionSum(
        steady=SteadyProduction(),
        spike=MiyakeSpike(
            t_start=t_spike, duration=dur_spike, fluence=fluence_spike,
            profile="supergaussian", exponent=p_exp,
        ),
    )
    dfx = DiffraxSolver(
        "Tsit5", rtol=1e-11, atol=1e-11, masses_fn=masses_at, matrix_A_fn=matrix_A_at
    )
    mdx = ModaxSolver(
        "Tsit5",
        masses_fn=masses_at,
        matrix_A_fn=matrix_A_at,
        backend_fn=dfx.solve_delta_trajectory,
    )
    assert dfx.has_time_varying_masses
    assert mdx.has_time_varying_masses

    t_starts = jnp.array([[1898.25, 1898.5], [1905.25, 1905.5], [1912.25, 1912.5]])
    t_ends = jnp.array([[1898.5, 1898.75], [1905.5, 1905.75], [1912.5, 1912.75]])
    sub_w = jnp.array([0.3, 0.7])
    delta_global = -12.4
    delta_lab = 1.75
    t0_init = 1880.0

    pred_dfx = dfx.predict_d14c(
        cbm, prod, t_starts, t_ends,
        sub_weights=sub_w, box_indices=trop_idx,
        delta_global=delta_global, delta_lab=delta_lab,
        relative_to=relative_to, t0=t0_init,  # type: ignore[arg-type]
    )
    pred_mdx = mdx.predict_d14c(
        cbm, prod, t_starts, t_ends,
        sub_weights=sub_w, box_indices=trop_idx,
        delta_global=delta_global, delta_lab=delta_lab,
        relative_to=relative_to, t0=t0_init,  # type: ignore[arg-type]
    )

    # Independent external SciPy DOP853 total-inventory ODE oracle + raw 32-pt Gauss-Legendre
    m0_np = np.asarray(m0, dtype=np.float64)
    K0_np = np.asarray(K0, dtype=np.float64)
    b_np = np.asarray(cbm.production_vector(), dtype=np.float64)
    A0_np = K0_np - decay_rate * np.eye(cbm.n_boxes, dtype=np.float64)
    y_ss_np = np.linalg.solve(-A0_np, ALPHA_ATOMS_CM2_S_TO_KG_YR * DEFAULT_Q_STD * b_np)
    trop_indices_np = np.asarray(cbm.topology.trop_box_indices, dtype=np.int64)
    r_ref_np = float(np.sum(y_ss_np[trop_indices_np]) / np.sum(m0_np[trop_indices_np]))

    ln2 = math.log(2.0)
    sg_norm = (ln2 ** (1.0 / p_exp)) / math.gamma(1.0 + 1.0 / p_exp)

    def masses_np(t_val: float) -> np.ndarray:
        m = m0_np.copy()
        sig = 1.0 / (1.0 + math.exp(-(t_val - 1900.0) / 12.0))
        m[trop_idx] *= 1.0 + 0.08 * sig
        return m

    def rhs_total(t_val: float, y_tot: np.ndarray) -> np.ndarray:
        m_t = masses_np(t_val)
        A_t = K0_np * (m0_np / m_t)[None, :] - decay_rate * np.eye(cbm.n_boxes)
        x = 2.0 * (t_val - t_spike) / dur_spike - 1.0
        arg = ln2 * (x ** 16)
        dq_t = (fluence_spike / dur_spike) * sg_norm * math.exp(-arg) if arg < 700.0 else 0.0
        return A_t @ y_tot + ALPHA_ATOMS_CM2_S_TO_KG_YR * (DEFAULT_Q_STD + dq_t) * b_np

    sol = solve_ivp(
        rhs_total,
        (t0_init, 1913.0),
        y_ss_np,
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
        max_step=0.05,
        dense_output=True,
    )
    assert sol.success
    gl_x, gl_w = leggauss(32)
    xi_32, w_32 = 0.5 * (gl_x + 1.0), 0.5 * gl_w
    scale_amb = 1.0 + delta_global / 1000.0
    exc = scale_amb if relative_to == "ambient" else 1.0

    ref_win = np.zeros(t_starts.shape[0], dtype=np.float64)
    ts_np, te_np, sw_np = np.asarray(t_starts), np.asarray(t_ends), np.asarray(sub_w)
    for row in range(ts_np.shape[0]):
        win_val = 0.0
        for col in range(ts_np.shape[1]):
            a_c, b_c = float(ts_np[row, col]), float(te_np[row, col])
            nodes = a_c + (b_c - a_c) * xi_32
            y_nodes = sol.sol(nodes).T  # (32, n_boxes)
            m_nodes = np.stack([masses_np(float(tv)) for tv in nodes], axis=0)
            y_eff = y_ss_np[None, :] * scale_amb + exc * (y_nodes - y_ss_np[None, :])
            inst = 1000.0 * (((y_eff[:, trop_idx] / m_nodes[:, trop_idx]) / r_ref_np) - 1.0)
            win_val += float(sw_np[col]) * float(np.dot(w_32, inst))
        ref_win[row] = win_val + delta_lab

    np.testing.assert_allclose(pred_dfx, ref_win, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pred_mdx, ref_win, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pred_dfx, pred_mdx, rtol=0.0, atol=1e-6)

    # Guard against uniq_cache bypassing Suess dilution in RadiocarbonModel.predict_d14c
    if relative_to == "standard":
        ds_suess = _heterogeneous_dataset(np.array([1904.0, 1905.0, 1906.0]))
        assert ds_suess._shared_subwindows() is not None
        # Ramp starts after the dataset's earliest observation so dataset and per-series share t0
        def late_masses(t: jax.Array) -> jax.Array:
            ramp = jnp.maximum(t - 1905.0, 0.0)
            return m0.at[trop_idx].set(m0[trop_idx] * (1.0 + 0.04 * ramp))

        def late_A(t: jax.Array) -> jax.Array:
            return K0 * (m0 / late_masses(t))[None, :] - decay_eye

        dfx_late = DiffraxSolver(
            "Tsit5", rtol=1e-10, atol=1e-10, masses_fn=late_masses, matrix_A_fn=late_A
        )
        model_suess = RadiocarbonModel(cbm, prod, dfx_late)
        offsets = jnp.array([1.1, -0.5, 0.3], dtype=jnp.float64)
        pred_ds = model_suess.predict_d14c(ds_suess, offsets=offsets, delta_global=delta_global)
        ref_ds = jnp.concatenate(
            [
                model_suess.predict_d14c(s, offsets=offsets[i : i + 1], delta_global=delta_global)
                for i, s in enumerate(ds_suess.series)
            ],
            axis=0,
        )
        np.testing.assert_allclose(pred_ds, ref_ds, rtol=0.0, atol=1e-6)
        # Confirm Suess dilution is actually active (far from static-mass prediction)
        model_static = RadiocarbonModel(cbm, prod, ExactLinearSolver())
        pred_static = model_static.predict_d14c(ds_suess, offsets=offsets, delta_global=delta_global)
        assert float(jnp.max(jnp.abs(pred_ds - pred_static))) > 20.0


def test_foh_grid_builder_and_event_collection_branches() -> None:
    cbm = tt.load_preset("Brehm21")
    solver = ExactLinearSolver(oversample=16)

    # Non-uniform GriddedProduction triggers oversampling fallback; verify against an
    # independent closed-form scipy.linalg.expm augmented-state piecewise-linear oracle
    t_nonunif = jnp.array([770.0, 771.0, 773.5, 776.0, 780.0])
    v_nonunif = jnp.array([0.0, 0.2, 0.8, 0.3, 0.0])
    gridded_nu = GriddedProduction(t_nonunif, v_nonunif, is_delta=True)
    t_eval = jnp.array([772.0, 775.0, 778.0])
    dy_nu = solver.solve_delta_trajectory(cbm, gridded_nu, t_eval)

    A_np = np.asarray(cbm.matrix_A(), dtype=np.float64)
    b_sc_np = ALPHA_ATOMS_CM2_S_TO_KG_YR * np.asarray(cbm.production_vector(), dtype=np.float64)
    n_b = A_np.shape[0]
    knots_np = np.asarray(t_nonunif, dtype=np.float64)
    vals_np = np.asarray(v_nonunif, dtype=np.float64)
    eval_np = np.asarray(t_eval, dtype=np.float64)

    def _expm_foh_step(y_in: np.ndarray, q0: float, slope: float, dt: float) -> np.ndarray:
        M = np.zeros((n_b + 2, n_b + 2), dtype=np.float64)
        M[:n_b, :n_b] = A_np
        M[:n_b, n_b] = b_sc_np
        M[n_b, n_b + 1] = slope
        state = np.concatenate([y_in, [q0, 1.0]])
        return (expm(M * dt) @ state)[:n_b]

    # Walk exact piecewise-linear segments from t=770.0 to each evaluation epoch
    dy_oracle = np.zeros((eval_np.shape[0], n_b), dtype=np.float64)
    y_curr = np.zeros(n_b, dtype=np.float64)
    t_curr = float(knots_np[0])
    eval_idx = 0
    for seg in range(len(knots_np) - 1):
        t_a, t_b = float(knots_np[seg]), float(knots_np[seg + 1])
        q_a, q_b = float(vals_np[seg]), float(vals_np[seg + 1])
        slope = (q_b - q_a) / (t_b - t_a)
        while eval_idx < len(eval_np) and eval_np[eval_idx] <= t_b:
            t_q = float(eval_np[eval_idx])
            q_curr = q_a + slope * (t_curr - t_a)
            y_curr = _expm_foh_step(y_curr, q_curr, slope, t_q - t_curr)
            dy_oracle[eval_idx] = y_curr
            t_curr = t_q
            eval_idx += 1
        if t_curr < t_b:
            q_curr = q_a + slope * (t_curr - t_a)
            y_curr = _expm_foh_step(y_curr, q_curr, slope, t_b - t_curr)
            t_curr = t_b
    np.testing.assert_allclose(dy_nu, dy_oracle, rtol=1e-12, atol=1e-12)

    # LogGPProduction with explicit domain works inside jax.jit
    kernel = tk.quasisep.Matern32(scale=4.0, sigma=0.15)
    lgp = LogGPProduction(kernel, jnp.linspace(-0.2, 0.2, 8), domain=(768.0, 782.0))
    dy_jit = jax.jit(lambda ts: solver.solve_delta_trajectory(cbm, lgp, ts))(t_eval)
    dy_eager = solver.solve_delta_trajectory(cbm, lgp, t_eval)
    np.testing.assert_allclose(dy_jit, dy_eager, rtol=0.0, atol=1e-13)

    # Traced t_eval on GriddedProduction without static grid bounds raises clearly
    with pytest.raises(ValueError, match="FOH grid propagation under JIT"):
        jax.jit(lambda ts: solver.solve_delta_trajectory(cbm, gridded_nu, ts))(t_eval)

    # Traced GriddedProduction.t_grid (e.g. eager jax.grad w.r.t. t_grid) at concrete t_eval
    with pytest.raises(ValueError, match="concrete GriddedProduction.t_grid"):
        jax.grad(
            lambda tg: jnp.sum(
                solver.solve_delta_trajectory(
                    cbm, GriddedProduction(tg, v_nonunif, is_delta=True), t_eval
                )
            )
        )(t_nonunif)

    # Event collection across boxcar, gamma (k=2 and k=3), supergaussian, switched trend, gridded
    box_spike = MiyakeSpike(t_start=774.2, duration=0.25, fluence=5.0, profile="boxcar")
    g2_spike = MiyakeSpike(t_start=774.4, duration=0.2, fluence=5.0, profile="gamma", gamma_shape=2.0)
    g3_spike = MiyakeSpike(t_start=774.6, duration=0.2, fluence=5.0, profile="gamma", gamma_shape=3.0)
    sg_spike = MiyakeSpike(t_start=774.8, duration=0.2, fluence=5.0, profile="supergaussian")
    trend = LinearTrend(slope=0.01, t_ref=773.5, switched_on=True)
    gp_dom = GPProduction(kernel, n_modes=4, coefficients=jnp.zeros(4), domain=(769.0, 781.0))
    terms = (box_spike, g2_spike, g3_spike, sg_spike, trend, gridded_nu, gp_dom)

    t0, step_ts, jump_ts = _collect_initial_time_and_events(
        terms, jnp.asarray(772.0), jnp.asarray(779.0), None
    )
    assert float(t0) == pytest.approx(769.0, abs=1e-14)
    assert step_ts is not None
    assert jump_ts is not None

    # Exact expected jump knots: boxcar edges, gamma(k=2) onset, and gridded_nu knots in (769, 779)
    raw_jumps = np.concatenate([
        np.array([774.2, 774.2 + 0.25, 774.4], dtype=np.float64),
        np.asarray(t_nonunif, dtype=np.float64),
    ])
    expected_jumps = np.unique(raw_jumps[(raw_jumps > 769.0) & (raw_jumps < 779.0)])
    np.testing.assert_allclose(jump_ts, expected_jumps, rtol=0.0, atol=1e-14)

    # Exact expected step knots: gamma(k=2) interior panels, gamma(k=3) onset + interior panels,
    # supergaussian panel knots, and switched LinearTrend t_ref in (769, 779)
    g2_panels = np.asarray(g2_spike.unit_support_panels(), dtype=np.float64)
    g3_panels = np.asarray(g3_spike.unit_support_panels(), dtype=np.float64)
    sg_panels = np.asarray(sg_spike.unit_support_panels(), dtype=np.float64)
    sg_knots = np.concatenate([sg_panels[:, 0], sg_panels[-1:, 1]])
    raw_steps = np.concatenate([
        774.4 + 0.2 * g2_panels[:-1, 1],
        np.array([774.6], dtype=np.float64),
        774.6 + 0.2 * g3_panels[:-1, 1],
        774.8 + 0.2 * sg_knots,
        np.array([773.5], dtype=np.float64),
    ])
    expected_steps = np.unique(raw_steps[(raw_steps > 769.0) & (raw_steps < 779.0)])
    np.testing.assert_allclose(step_ts, expected_steps, rtol=0.0, atol=1e-14)
