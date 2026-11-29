"""Tests for cross-module deduplication across data, model, solvers, and production."""

from __future__ import annotations

import ast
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
    _gl16_reduce_windows,
    _gl16_window_nodes,
)


def _heterogeneous_dataset() -> Dataset:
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
    years = np.array([773.0, 774.0, 775.0, 776.0, 777.0])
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
    assert ds._uniq_subwindows is not None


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
def test_suess_dilution_diffrax_modax_and_independent_quadrature(relative_to: str) -> None:
    cbm = tt.load_preset("Brehm21")
    m0 = cbm.reservoir_masses()
    A0 = cbm.matrix_A()
    trop_idx = int(cbm.topology.trop_box_indices[0])

    def masses_at(t: jax.Array) -> jax.Array:
        frac = 1.0 + 0.08 * jax.nn.sigmoid((t - 1900.0) / 12.0)
        return m0.at[trop_idx].set(m0[trop_idx] * frac)

    def matrix_A_at(t: jax.Array) -> jax.Array:
        return A0 * (m0 / masses_at(t))[None, :]

    prod = ProductionSum(
        steady=SteadyProduction(),
        spike=MiyakeSpike(t_start=1905.3, duration=0.4, fluence=5.0, profile="supergaussian"),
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

    # Independent GL16 quadrature reference computed directly from instantaneous formula
    a_flat, b_flat = t_starts.reshape(-1), t_ends.reshape(-1)
    q_nodes = _gl16_window_nodes(a_flat, b_flat)
    dy_q = dfx.solve_delta_trajectory(cbm, prod, q_nodes, t0=t0_init)
    m_q = jax.vmap(masses_at)(q_nodes)
    y_ss = cbm.steady_state_c14()
    r_ref = cbm.reference_specific_activity()
    scale_amb = 1.0 + delta_global / 1000.0
    exc = scale_amb if relative_to == "ambient" else 1.0
    inst_ref = 1000.0 * (((y_ss * scale_amb + exc * dy_q) / m_q) / r_ref - 1.0)
    w_2d = jnp.broadcast_to(sub_w, t_starts.shape)
    ref_win = _gl16_reduce_windows(inst_ref, a_flat.shape[0], w_2d)[:, trop_idx] + delta_lab

    np.testing.assert_allclose(pred_dfx, ref_win, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(pred_mdx, ref_win, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pred_dfx, pred_mdx, rtol=0.0, atol=1e-6)


def test_foh_grid_builder_and_event_collection_branches() -> None:
    cbm = tt.load_preset("Brehm21")
    solver = ExactLinearSolver(oversample=16)

    # Non-uniform GriddedProduction triggers oversampling fallback
    t_nonunif = jnp.array([770.0, 771.0, 773.5, 776.0, 780.0])
    v_nonunif = jnp.array([0.0, 0.2, 0.8, 0.3, 0.0])
    gridded_nu = GriddedProduction(t_nonunif, v_nonunif, is_delta=True)
    t_eval = jnp.array([772.0, 775.0, 778.0])
    dy_nu = solver.solve_delta_trajectory(cbm, gridded_nu, t_eval)
    dy_dfx = DiffraxSolver("Tsit5", rtol=1e-9, atol=1e-9).solve_delta_trajectory(
        cbm, gridded_nu, t_eval
    )
    np.testing.assert_allclose(dy_nu, dy_dfx, rtol=1e-4, atol=1e-5)

    # LogGPProduction with explicit domain works inside jax.jit
    kernel = tk.quasisep.Matern32(scale=4.0, sigma=0.15)
    lgp = LogGPProduction(kernel, jnp.linspace(-0.2, 0.2, 8), domain=(768.0, 782.0))
    dy_jit = jax.jit(lambda ts: solver.solve_delta_trajectory(cbm, lgp, ts))(t_eval)
    dy_eager = solver.solve_delta_trajectory(cbm, lgp, t_eval)
    np.testing.assert_allclose(dy_jit, dy_eager, rtol=0.0, atol=1e-13)

    # Traced t_eval on GriddedProduction without static grid bounds raises clearly
    with pytest.raises(ValueError, match="FOH grid propagation under JIT"):
        jax.jit(lambda ts: solver.solve_delta_trajectory(cbm, gridded_nu, ts))(t_eval)

    # Event collection across boxcar, gamma (k=2 and k=3), supergaussian, switched trend, gridded
    terms = (
        MiyakeSpike(t_start=774.2, duration=0.2, fluence=5.0, profile="boxcar"),
        MiyakeSpike(t_start=774.4, duration=0.2, fluence=5.0, profile="gamma", gamma_shape=2.0),
        MiyakeSpike(t_start=774.6, duration=0.2, fluence=5.0, profile="gamma", gamma_shape=3.0),
        MiyakeSpike(t_start=774.8, duration=0.2, fluence=5.0, profile="supergaussian"),
        LinearTrend(slope=0.01, t_ref=773.5, switched_on=True),
        gridded_nu,
        GPProduction(kernel, n_modes=4, coefficients=jnp.zeros(4), domain=(769.0, 781.0)),
    )
    t0, step_ts, jump_ts = _collect_initial_time_and_events(
        terms, jnp.asarray(772.0), jnp.asarray(779.0), None
    )
    assert float(t0) <= 769.0
    assert step_ts is not None and step_ts.size > 0
    assert jump_ts is not None and jump_ts.size > 0
    assert jnp.all((step_ts > t0) & (step_ts < 779.0))
    assert jnp.all((jump_ts > t0) & (jump_ts < 779.0))


def test_no_any_annotations_or_provenance_notes_in_tightened_modules() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("src/ticktack/solvers.py", "src/ticktack/production.py"):
        src = (repo_root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        any_names = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == "Any"
        ]
        assert any_names == [], f"Unexpected Any annotation in {rel} at lines {any_names}"

    prod_src = (repo_root / "src/ticktack/production.py").read_text(encoding="utf-8")
    assert "virgil" not in prod_src.lower()
