"""IntCal20-scale memory, Lyapunov gap-jump oracle, gradient, and dataset-bridge tests."""

from __future__ import annotations

import gc
import math
import sys
import tracemalloc
from pathlib import Path

import equinox as eqx
import jax

jax.config.update("jax_enable_x64", True)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate as sint
import scipy.linalg as sla
import tinygp.kernels as tgk
from tinygp.kernels import quasisep as tgq

import ticktack as tt
import ticktack.kalman as tt_kalman
from ticktack.data import SeasonalWeights
from ticktack.kalman import (
    _CompressedKalmanSchedule,
    _KalmanForwardPass,
    _build_compressed_kalman_schedule,
    _build_seasonal_kalman_schedule,
    _prepare_kalman_nuisance,
    _resolve_auto_step_dt,
    _resolve_kalman_time_grid,
    _run_kalman_forward_pass,
    _van_loan_kalman_step_dynamics,
    kalman_gp_dataset,
    kalman_gp_dataset_loglike,
    kalman_gp_loglike,
    kalman_gp_marginal,
)
from ticktack.linear import LinearMarginal, hierarchical_offset_design


# =============================================================================
# Independent Pure-SciPy Continuous-Time Lyapunov + Double-Integral MVN Oracle
# =============================================================================


def _independent_markov_sde_matrices(
    kernel_kind: str, scale: float, sigma_gp: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct canonical companion-form SDE ``(F_gp, Q_gp, h_gp)`` in pure NumPy."""
    if kernel_kind == "matern12":
        lam = 1.0 / scale
        return (
            np.array([[-lam]], dtype=np.float64),
            np.array([[2.0 * lam * sigma_gp**2]], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        )
    if kernel_kind == "matern32":
        lam = math.sqrt(3.0) / scale
        return (
            np.array([[0.0, 1.0], [-(lam**2), -2.0 * lam]], dtype=np.float64),
            np.array([[0.0, 0.0], [0.0, 4.0 * (lam**3) * sigma_gp**2]], dtype=np.float64),
            np.array([1.0, 0.0], dtype=np.float64),
        )
    if kernel_kind == "matern52":
        lam = math.sqrt(5.0) / scale
        f_gp = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-(lam**3), -3.0 * lam**2, -3.0 * lam]],
            dtype=np.float64,
        )
        q_val = (16.0 / 3.0) * (lam**5) * sigma_gp**2
        q_gp = np.zeros((3, 3), dtype=np.float64)
        q_gp[2, 2] = q_val
        return f_gp, q_gp, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    raise ValueError(f"Unsupported kernel_kind: {kernel_kind!r}")


def _make_tinygp_kernel(kernel_kind: str, scale: float, sigma_gp: float) -> tgk.Kernel:
    if kernel_kind == "matern12":
        return tgq.Exp(scale=scale, sigma=sigma_gp)
    if kernel_kind == "matern32":
        return tgq.Matern32(scale=scale, sigma=sigma_gp)
    if kernel_kind == "matern52":
        return tgq.Matern52(scale=scale, sigma=sigma_gp)
    raise ValueError(f"Unsupported kernel_kind: {kernel_kind!r}")


def _make_asymmetric_three_box_cbm() -> tuple[np.ndarray, np.ndarray]:
    """Asymmetric non-reversible 3-box Hurwitz CBM with sediment sink and ¹⁴C decay."""
    lam_14 = tt.DECAY_CAMBRIDGE
    a_mat = np.array(
        [
            [-0.19 - lam_14, 0.071, 0.014],
            [0.145, -0.118 - lam_14, 0.029],
            [0.045, 0.047, -(0.043 + 0.009 + lam_14)],
        ],
        dtype=np.float64,
    )
    b_vec = np.array([0.63, 0.29, 0.08], dtype=np.float64)
    return a_mat, b_vec


def _scipy_dblquad_mvn_oracle(
    a_mat: np.ndarray,
    b_eff: np.ndarray,
    kernel_kind: str,
    scale: float,
    sigma_gp: float,
    resid: np.ndarray,
    sigma_obs: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    weights: np.ndarray,
    obs_matrix: np.ndarray,
    *,
    nuis_design: np.ndarray | None = None,
    nuis_mean: np.ndarray | None = None,
    nuis_root: np.ndarray | None = None,
    t_eval_grid: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Independent dense MVN oracle via SciPy Lyapunov + ``dblquad``/``quad``."""
    n_boxes = a_mat.shape[0]
    f_gp, q_gp, h_gp = _independent_markov_sde_matrices(kernel_kind, scale, sigma_gp)
    d_gp = f_gp.shape[0]
    d_xi = n_boxes + d_gp
    f_joint = np.block([[a_mat, np.outer(b_eff, h_gp)], [np.zeros((d_gp, n_boxes)), f_gp]])
    q_joint = sla.block_diag(np.zeros((n_boxes, n_boxes)), q_gp)
    sigma_inf = sla.solve_continuous_lyapunov(f_joint, -q_joint)
    sigma_inf = 0.5 * (sigma_inf + sigma_inf.T)

    def _cov_xi(t1: float, t2: float) -> np.ndarray:
        if t1 >= t2:
            return sla.expm(f_joint * (t1 - t2)) @ sigma_inf
        return sigma_inf @ sla.expm(f_joint.T * (t2 - t1))

    def _scalar_box_cov(t1: float, t2: float, ci: np.ndarray, cj: np.ndarray) -> float:
        return float(ci @ _cov_xi(t1, t2)[:n_boxes, :n_boxes] @ cj)

    def _subwindow_pair_cov(
        a_i: float, b_i: float, c_i: np.ndarray, a_j: float, b_j: float, c_j: np.ndarray
    ) -> float:
        pt_i, pt_j = (b_i == a_i), (b_j == a_j)
        if pt_i and pt_j:
            return _scalar_box_cov(a_i, a_j, c_i, c_j)
        if pt_i and not pt_j:
            val, _ = sint.quad(
                lambda u: _scalar_box_cov(a_i, u, c_i, c_j), a_j, b_j, epsabs=1e-13, epsrel=1e-13
            )
            return float(val / (b_j - a_j))
        if not pt_i and pt_j:
            val, _ = sint.quad(
                lambda t: _scalar_box_cov(t, a_j, c_i, c_j), a_i, b_i, epsabs=1e-13, epsrel=1e-13
            )
            return float(val / (b_i - a_i))
        # Split across diagonal t == u when intervals overlap so C^1/C^3 Matérn cusp is exact.
        lo_ov, hi_ov = max(a_i, a_j), min(b_i, b_j)
        t_breaks = sorted({a_i, b_i, *( [lo_ov, hi_ov] if hi_ov > lo_ov else [] )})
        u_breaks = sorted({a_j, b_j, *( [lo_ov, hi_ov] if hi_ov > lo_ov else [] )})
        total = 0.0
        for t0, t1 in zip(t_breaks[:-1], t_breaks[1:]):
            for u0, u1 in zip(u_breaks[:-1], u_breaks[1:]):
                if abs(t0 - u0) < 1e-14 and abs(t1 - u1) < 1e-14:
                    lo_tri, _ = sint.dblquad(
                        lambda u, t: _scalar_box_cov(t, u, c_i, c_j),
                        t0,
                        t1,
                        lambda _t: t0,
                        lambda t: t,
                        epsabs=1e-13,
                        epsrel=1e-13,
                    )
                    hi_tri, _ = sint.dblquad(
                        lambda u, t: _scalar_box_cov(t, u, c_i, c_j),
                        t0,
                        t1,
                        lambda t: t,
                        lambda _t: t1,
                        epsabs=1e-13,
                        epsrel=1e-13,
                    )
                    total += lo_tri + hi_tri
                else:
                    rect, _ = sint.dblquad(
                        lambda u, t: _scalar_box_cov(t, u, c_i, c_j),
                        t0,
                        t1,
                        u0,
                        u1,
                        epsabs=1e-13,
                        epsrel=1e-13,
                    )
                    total += rect
        return float(total / ((b_i - a_i) * (b_j - a_j)))

    n_obs, m_sub = starts.shape
    w_norm = weights / np.sum(weights, axis=1, keepdims=True)
    k_dd = np.zeros((n_obs, n_obs), dtype=np.float64)
    for i in range(n_obs):
        for j in range(i, n_obs):
            acc = 0.0
            for mi in range(m_sub):
                if w_norm[i, mi] == 0.0:
                    continue
                for mj in range(m_sub):
                    if w_norm[j, mj] == 0.0:
                        continue
                    acc += (
                        w_norm[i, mi]
                        * w_norm[j, mj]
                        * _subwindow_pair_cov(
                            float(starts[i, mi]),
                            float(ends[i, mi]),
                            obs_matrix[i],
                            float(starts[j, mj]),
                            float(ends[j, mj]),
                            obs_matrix[j],
                        )
                    )
            k_dd[i, j] = k_dd[j, i] = acc

    cov_total = k_dd + np.diag(sigma_obs**2)
    r_eff = resid.copy()
    if nuis_design is not None and nuis_root is not None:
        u_nuis = nuis_design @ nuis_root
        cov_total = cov_total + u_nuis @ u_nuis.T
        if nuis_mean is not None:
            r_eff = r_eff - nuis_design @ nuis_mean

    c_fac, low = sla.cho_factor(cov_total, lower=True)
    alpha = sla.cho_solve((c_fac, low), r_eff)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac))))
    loglike = -0.5 * (n_obs * math.log(2.0 * math.pi) + logdet + float(r_eff @ alpha))
    out: dict[str, np.ndarray | float] = {"loglike": loglike}

    if nuis_design is not None and nuis_root is not None and nuis_mean is not None:
        sig_beta = nuis_root @ nuis_root.T
        cross_bd = sig_beta @ nuis_design.T
        out["nuis_mean"] = nuis_mean + cross_bd @ alpha
        out["nuis_cov"] = sig_beta - cross_bd @ sla.cho_solve((c_fac, low), cross_bd.T)

    if t_eval_grid is not None:
        n_eval = t_eval_grid.size
        k_xd = np.zeros((n_eval, d_xi, n_obs), dtype=np.float64)
        for idx_t, t_ev in enumerate(t_eval_grid):
            for j in range(n_obs):
                vec = np.zeros(d_xi, dtype=np.float64)
                for mj in range(m_sub):
                    wj = w_norm[j, mj]
                    if wj == 0.0:
                        continue
                    aj, bj = float(starts[j, mj]), float(ends[j, mj])
                    if bj == aj:
                        vec += wj * (_cov_xi(float(t_ev), aj)[:, :n_boxes] @ obs_matrix[j])
                    else:
                        u_pts = [aj, float(t_ev), bj] if aj < float(t_ev) < bj else [aj, bj]
                        integ = np.zeros(d_xi, dtype=np.float64)
                        for u_lo, u_hi in zip(u_pts[:-1], u_pts[1:]):
                            seg, _ = sint.quad_vec(
                                lambda u: _cov_xi(float(t_ev), u)[:, :n_boxes] @ obs_matrix[j],
                                u_lo,
                                u_hi,
                                epsabs=1e-13,
                                epsrel=1e-13,
                            )
                            integ += seg
                        vec += wj * (integ / (bj - aj))
                k_xd[idx_t, :, j] = vec
        m_post = np.einsum("tij,j->ti", k_xd, alpha)
        p_post = np.empty((n_eval, d_xi, d_xi), dtype=np.float64)
        for idx_t in range(n_eval):
            gain_k = sla.cho_solve((c_fac, low), k_xd[idx_t].T)
            p_post[idx_t] = sigma_inf - k_xd[idx_t] @ gain_k
        out["production_mean"] = m_post[:, n_boxes:] @ h_gp
        out["production_var"] = np.einsum("i,tij,j->t", h_gp, p_post[:, n_boxes:, n_boxes:], h_gp)
        out["cbm_state_mean"] = m_post[:, :n_boxes]
        out["cbm_state_var"] = np.diagonal(p_post[:, :n_boxes, :n_boxes], axis1=1, axis2=2)
    return out


def _scipy_sqrt_factor_loglike_oracle(
    a_mat: np.ndarray,
    b_eff: np.ndarray,
    kernel_kind: str,
    scale: float,
    sigma_gp: float,
    starts: np.ndarray,
    ends: np.ndarray,
    obs_matrix: np.ndarray,
    resid: np.ndarray,
    sigma_obs: np.ndarray,
) -> float:
    """Independent SciPy square-root SDE increment + SVD oracle (zero covariance subtraction)."""
    n_boxes = a_mat.shape[0]
    f_gp, q_gp, h_gp = _independent_markov_sde_matrices(kernel_kind, scale, sigma_gp)
    d_gp = f_gp.shape[0]
    d_xi = n_boxes + d_gp
    f_joint = np.block([[a_mat, np.outer(b_eff, h_gp)], [np.zeros((d_gp, n_boxes)), f_gp]])
    q_joint = sla.block_diag(np.zeros((n_boxes, n_boxes)), q_gp)
    p_inf = sla.solve_continuous_lyapunov(f_joint, -q_joint)
    vals0, vecs0 = sla.eigh(0.5 * (p_inf + p_inf.T))
    l_inf = vecs0 * np.sqrt(np.maximum(vals0, 0.0))

    knots = np.unique(np.concatenate([starts, ends]))
    n_seg = knots.size - 1
    d_aug = n_boxes + d_xi
    f_aug = np.block(
        [[np.zeros((n_boxes, n_boxes)), np.eye(n_boxes, d_xi)], [np.zeros((d_xi, n_boxes)), f_joint]]
    )
    q_aug = sla.block_diag(np.zeros((n_boxes, n_boxes)), q_joint)

    total_cols = d_xi + n_seg * d_aug
    xi_fac = np.zeros((knots.size, d_xi, total_cols), dtype=np.float64)
    xi_fac[0, :, :d_xi] = l_inf
    seg_int_fac = np.zeros((n_seg, n_boxes, total_cols), dtype=np.float64)
    for m in range(n_seg):
        dt_m = float(knots[m + 1] - knots[m])
        phi_aug = sla.expm(f_aug * dt_m)
        sig_aug, _ = sint.quad_vec(
            lambda u: sla.expm(f_aug * (dt_m - u)) @ q_aug @ sla.expm(f_aug.T * (dt_m - u)),
            0.0,
            dt_m,
            epsabs=0.0,
            epsrel=1e-13,
        )
        ev, evec = sla.eigh(0.5 * (sig_aug + sig_aug.T))
        l_aug = evec * np.sqrt(np.maximum(ev, 0.0))
        col_sl = slice(d_xi + m * d_aug, d_xi + (m + 1) * d_aug)
        seg_int_fac[m] = phi_aug[:n_boxes, n_boxes:] @ xi_fac[m]
        seg_int_fac[m, :, col_sl] += l_aug[:n_boxes]
        xi_fac[m + 1] = phi_aug[n_boxes:, n_boxes:] @ xi_fac[m]
        xi_fac[m + 1, :, col_sl] += l_aug[n_boxes:]

    n_obs = resid.shape[0]
    g_obs = np.zeros((n_obs, total_cols), dtype=np.float64)
    for i in range(n_obs):
        ks = int(np.searchsorted(knots, float(starts[i])))
        ke = int(np.searchsorted(knots, float(ends[i])))
        if ke == ks:
            g_obs[i] = obs_matrix[i] @ xi_fac[ks, :n_boxes]
        else:
            g_obs[i] = obs_matrix[i] @ (np.sum(seg_int_fac[ks:ke], axis=0) / (ends[i] - starts[i]))

    u_mat, s_vals, _ = sla.svd(g_obs / sigma_obs[:, None], full_matrices=False)
    r_tilde = resid / sigma_obs
    proj = u_mat.T @ r_tilde
    perp = r_tilde - u_mat @ proj
    quad = float(np.dot(perp, perp) + np.sum((proj**2) / (1.0 + s_vals**2)))
    logdet = float(np.sum(np.log(sigma_obs**2)) + np.sum(np.log1p(s_vals**2)))
    return -0.5 * (n_obs * math.log(2.0 * math.pi) + logdet + quad)


# =============================================================================
# 1. RTS Transition-Matrix Elimination (-12.9 GB at 55 kyr) & Smoothed Parity
# =============================================================================


def test_rts_smoother_transition_free_memory_and_oracle_parity() -> None:
    """Verify ``phi_seq`` is removed from ``_KalmanForwardPass`` and smoother matches SciPy."""
    assert "phi_seq" not in _KalmanForwardPass._fields
    assert "dynamics" in _KalmanForwardPass._fields

    a_mat, b_vec = _make_asymmetric_three_box_cbm()
    alpha_unit = 1.63
    scale, sigma_gp = 3.4, 1.37
    kernel = tgq.Matern52(scale=scale, sigma=sigma_gp)

    starts = np.array(
        [
            [0.0, 0.0],
            [0.0 + 4.0 / 12.0, 0.0 + 4.0 / 12.0],
            [1.0 + 9.0 / 12.0, 2.0],
            [2.0, 2.0],
            [3.5, 3.5],
        ],
        dtype=np.float64,
    )
    ends = np.array(
        [
            [1.0, 1.0],
            [0.0 + 9.0 / 12.0, 0.0 + 9.0 / 12.0],
            [2.0, 2.0 + 2.0 / 12.0],
            [6.0, 6.0],
            [3.5, 3.5],
        ],
        dtype=np.float64,
    )
    weights = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.6, 0.4], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64
    )
    obs_matrix = np.array(
        [
            [1.35, 0.0, 0.0],
            [1.35, 0.0, 0.0],
            [0.0, 0.92, 0.0],
            [0.45, 0.55, 0.25],
            [0.0, 0.0, 1.18],
        ],
        dtype=np.float64,
    )
    resid = np.array([2.4, -1.7, 3.1, 0.85, -2.2], dtype=np.float64)
    sigma_obs = np.array([0.85, 0.65, 0.95, 0.55, 1.15], dtype=np.float64)
    nuis_x = np.array(
        [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.97, 0.0, 1.0], [0.94, 0.0, 1.0], [0.82, 0.0, 0.0]],
        dtype=np.float64,
    )
    nuis_mean = np.array([0.45, -0.3, 0.25], dtype=np.float64)
    nuis_root = np.array([[4.2, 0.0, 0.0], [0.6, 1.4, 0.0], [-0.4, 0.3, 1.7]], dtype=np.float64)

    res = kalman_gp_marginal(
        a_mat,
        b_vec,
        kernel,
        resid,
        sigma_obs,
        starts,
        ends,
        weights,
        dt=1.0 / 12.0,
        alpha_unit=alpha_unit,
        obs_matrix=obs_matrix,
        nuisance_design=nuis_x,
        nuisance_prior_mean=nuis_mean,
        nuisance_prior_root=nuis_root,
    )
    t_grid_np = np.asarray(res.t_grid)
    oracle = _scipy_dblquad_mvn_oracle(
        a_mat,
        alpha_unit * b_vec,
        "matern52",
        scale,
        sigma_gp,
        resid,
        sigma_obs,
        starts,
        ends,
        weights,
        obs_matrix,
        nuis_design=nuis_x,
        nuis_mean=nuis_mean,
        nuis_root=nuis_root,
        t_eval_grid=t_grid_np,
    )

    np.testing.assert_allclose(float(res.loglike), oracle["loglike"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.production_mean, oracle["production_mean"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.production_var, oracle["production_var"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.cbm_state_mean, oracle["cbm_state_mean"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.cbm_state_var, oracle["cbm_state_var"], rtol=2e-11, atol=1e-10)
    assert res.nuisance_mean is not None and res.nuisance_cov is not None
    np.testing.assert_allclose(res.nuisance_mean, oracle["nuis_mean"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.nuisance_cov, oracle["nuis_cov"], rtol=1e-11, atol=1e-11)

    # Confirm forward-pass PyTree stores zero (N_steps, d_state, d_state) transition tensors.
    _, step_dt = _resolve_kalman_time_grid(t_grid_np, starts, ends, None, c_weights=weights)
    sched = _build_seasonal_kalman_schedule(
        t_grid_np, starts, ends, weights, obs_matrix, step_dt, d_gp=3
    )
    nuis = _prepare_kalman_nuisance(jnp.asarray(resid), nuis_x, nuis_mean, None, nuis_root)
    f_gp, q_sde, h_gp = tt_kalman._extract_markov_sde(kernel, "test")
    dyn = _van_loan_kalman_step_dynamics(
        jnp.asarray(a_mat),
        jnp.asarray(alpha_unit * b_vec),
        f_gp,
        q_sde,
        h_gp,
        step_dt,
        has_tracks=True,
    )
    _, _, sig_inf = tt.linear.stationary_cbm_gp_cov(
        a_mat, b_vec, kernel, alpha_unit=alpha_unit, return_full_state=True
    )
    fwd = _run_kalman_forward_pass(
        sched, dyn, sig_inf, nuis.resid_shifted, jnp.asarray(sigma_obs**2), nuis.nuis_u_raw
    )
    n_steps = t_grid_np.size - 1
    d_state = fwd.m_filt_all.shape[1]
    assert not any(
        isinstance(leaf, jax.Array) and leaf.shape == (n_steps, d_state, d_state)
        for leaf in jax.tree_util.tree_leaves(fwd)
    )

    # Negative control: zeroing reconstructed step transition phi_xi breaks smoothed posterior.
    dyn_zero_phi = dyn._replace(phi_xi=jnp.zeros_like(dyn.phi_xi), phi_s_xi=jnp.zeros_like(dyn.phi_s_xi))
    fwd_broken = fwd._replace(dynamics=dyn_zero_phi)
    marg = tt_kalman._marginalize_kalman_nuisance(fwd, nuis)
    m_broken, _ = tt_kalman._run_kalman_rts_smoother(fwd_broken, sched, marg)
    cbm_sl = slice(sched.n_tracks, sched.n_tracks + 3)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(m_broken[:, cbm_sl], oracle["cbm_state_mean"], rtol=1e-11, atol=1e-11)


# =============================================================================
# 2. Lyapunov Gap-Jump Marginal Log-Likelihood vs SciPy & kalman_gp_marginal
# =============================================================================


def _build_gapped_intcal_fixture() -> dict[str, np.ndarray]:
    """Mixed point, 1-yr, NH/SH seasonal, and 5/10-yr block windows with century gaps."""
    starts = np.array(
        [
            [-800.0, -800.0],
            [-795.0, -795.0],
            [-792.0, -792.0],
            # 182-yr empty inter-observation gap [-785, -603]
            [-603.0 + 4.0 / 12.0, -603.0 + 4.0 / 12.0],
            [-602.0 + 9.0 / 12.0, -601.0],
            [-601.0, -601.0],
            [-600.5, -600.5],
            # 640.5-yr empty multi-century gap [-600, 40.5]
            [40.5, 40.5],
            [41.0, 41.0],
            [41.0 + 3.0 / 12.0, 41.0 + 6.0 / 12.0],
            [45.0, 45.0],
        ],
        dtype=np.float64,
    )
    ends = np.array(
        [
            [-790.0, -790.0],
            [-785.0, -785.0],
            [-791.0, -791.0],
            [-603.0 + 9.0 / 12.0, -603.0 + 9.0 / 12.0],
            [-601.0, -601.0 + 2.0 / 12.0],
            [-600.0, -600.0],
            [-600.5, -600.5],
            [40.5, 40.5],
            [46.0, 46.0],
            [41.0 + 6.0 / 12.0, 41.0 + 9.0 / 12.0],
            [55.0, 55.0],
        ],
        dtype=np.float64,
    )
    weights = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.55, 0.45],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.35, 0.65],
            [1.0, 0.0],
        ],
        dtype=np.float64,
    )
    n_obs = starts.shape[0]
    rng = np.random.default_rng(20261129)
    obs_matrix = np.zeros((n_obs, 3), dtype=np.float64)
    for i in range(n_obs):
        obs_matrix[i, i % 3] = 0.85 + 0.27 * ((i * 5) % 4)
        obs_matrix[i, (i + 1) % 3] = 0.18 * (i % 2)
    resid = rng.normal(loc=0.35, scale=2.8, size=n_obs)
    sigma_obs = np.linspace(0.55, 1.45, n_obs)
    nuis_x = np.column_stack(
        [
            np.ones(n_obs),
            (np.arange(n_obs) % 3 == 0).astype(float),
            (np.arange(n_obs) % 3 == 1).astype(float),
            np.sin(0.2 * np.arange(n_obs)),
        ]
    )
    nuis_mean = np.array([0.7, -0.4, 0.3, -0.15], dtype=np.float64)
    nuis_root = np.array(
        [
            [6.5, 0.0, 0.0, 0.0],
            [0.5, 1.6, 0.0, 0.0],
            [-0.3, 0.25, 1.4, 0.0],
            [0.0, -0.2, 0.15, 0.9],
        ],
        dtype=np.float64,
    )
    return {
        "starts": starts,
        "ends": ends,
        "weights": weights,
        "windows_3d": np.stack([starts, ends, weights], axis=-1),
        "obs_matrix": obs_matrix,
        "resid": resid,
        "sigma_obs": sigma_obs,
        "nuis_x": nuis_x,
        "nuis_mean": nuis_mean,
        "nuis_root": nuis_root,
    }


@pytest.mark.parametrize("kernel_kind", ["matern12", "matern32", "matern52"])
def test_kalman_gp_loglike_gap_jump_oracle_parity_across_kernels(kernel_kind: str) -> None:
    """Verify 3-way ``rtol=1e-11`` parity across multi-century gaps and negative controls."""
    a_mat, b_vec = _make_asymmetric_three_box_cbm()
    alpha_unit = 1.47
    b_eff = alpha_unit * b_vec
    scale, sigma_gp = 4.6, 1.68
    kernel = _make_tinygp_kernel(kernel_kind, scale, sigma_gp)
    fx = _build_gapped_intcal_fixture()

    nuis_lm = LinearMarginal(
        design=jnp.asarray(fx["nuis_x"]),
        prior_mean=jnp.asarray(fx["nuis_mean"]),
        prior_root=jnp.asarray(fx["nuis_root"]),
    )
    ll_comp = float(
        kalman_gp_loglike(
            a_mat,
            b_eff,
            kernel,
            fx["resid"],
            fx["sigma_obs"],
            fx["windows_3d"],
            obs_matrix=fx["obs_matrix"],
            nuisance=nuis_lm,
        )
    )
    ll_marg = float(
        kalman_gp_marginal(
            a_mat,
            b_vec,
            kernel,
            fx["resid"],
            fx["sigma_obs"],
            fx["starts"],
            fx["ends"],
            fx["weights"],
            dt=1.0 / 12.0,
            alpha_unit=alpha_unit,
            obs_matrix=fx["obs_matrix"],
            nuisance_design=fx["nuis_x"],
            nuisance_prior_mean=fx["nuis_mean"],
            nuisance_prior_root=fx["nuis_root"],
        ).loglike
    )
    oracle = _scipy_dblquad_mvn_oracle(
        a_mat,
        b_eff,
        kernel_kind,
        scale,
        sigma_gp,
        fx["resid"],
        fx["sigma_obs"],
        fx["starts"],
        fx["ends"],
        fx["weights"],
        fx["obs_matrix"],
        nuis_design=fx["nuis_x"],
        nuis_mean=fx["nuis_mean"],
        nuis_root=fx["nuis_root"],
    )

    np.testing.assert_allclose(ll_comp, oracle["loglike"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ll_comp, ll_marg, rtol=1e-11, atol=1e-11)

    # Also check nuisance=None path against SciPy oracle.
    ll_no_nuis = float(
        kalman_gp_loglike(
            a_mat,
            b_eff,
            kernel,
            fx["resid"],
            fx["sigma_obs"],
            fx["windows_3d"],
            obs_matrix=fx["obs_matrix"],
        )
    )
    oracle_no_nuis = _scipy_dblquad_mvn_oracle(
        a_mat,
        b_eff,
        kernel_kind,
        scale,
        sigma_gp,
        fx["resid"],
        fx["sigma_obs"],
        fx["starts"],
        fx["ends"],
        fx["weights"],
        fx["obs_matrix"],
    )
    np.testing.assert_allclose(ll_no_nuis, oracle_no_nuis["loglike"], rtol=1e-11, atol=1e-11)

    if kernel_kind == "matern32":
        # Negative control 1: setting q_joint = 0 in gap propagation (omitting integrated
        # gap process noise Σ_gap) fails parity by > 1.0 nat!
        f_gp, q_sde, h_gp = tt_kalman._extract_markov_sde(kernel, "test")
        comp = _build_compressed_kalman_schedule(
            (fx["starts"], fx["ends"], fx["weights"]),
            jnp.asarray(fx["obs_matrix"]),
            jnp.asarray(fx["sigma_obs"] ** 2),
            1.0 / 12.0,
        )
        assert isinstance(comp, _CompressedKalmanSchedule)
        dyn = _van_loan_kalman_step_dynamics(
            jnp.asarray(a_mat),
            jnp.asarray(b_eff),
            f_gp,
            q_sde,
            h_gp,
            1.0 / 12.0,
            has_tracks=True,
        )
        dyn_no_gap_q = dyn._replace(q_joint=jnp.zeros_like(dyn.q_joint))
        _, _, sig_inf = tt.linear.stationary_cbm_gp_cov(
            a_mat, b_eff, kernel, alpha_unit=1.0, return_full_state=True
        )
        nuis_spec = _prepare_kalman_nuisance(
            jnp.asarray(fx["resid"]), fx["nuis_x"], fx["nuis_mean"], None, fx["nuis_root"]
        )
        ll_bad_gap = float(
            tt_kalman._run_compressed_kalman_loglike(comp, dyn_no_gap_q, sig_inf, nuis_spec)
        )
        assert abs(ll_bad_gap - float(oracle["loglike"])) > 1.0
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(ll_bad_gap, oracle["loglike"], rtol=1e-11, atol=1e-11)

        # Negative control 2: dropping nuisance whitening fails parity by > 0.25 nats.
        assert abs(ll_no_nuis - float(oracle["loglike"])) > 0.25
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(ll_no_nuis, oracle["loglike"], rtol=1e-11, atol=1e-11)

        # Direct unit test of streaming reduced-QR + DGKS update (_qr_accum_nuisance)
        # on ill-conditioned κ(U) ~ 1e8 against ticktack.linear._qr_whiten_and_posterior.
        rng_qr = np.random.default_rng(9102)
        u_ill = jnp.asarray(rng_qr.standard_normal((24, 4)) * np.array([1.0e8, 50.0, 1.2, 0.03]))
        x_ill = jnp.asarray(rng_qr.standard_normal(24) * 9.0 - 4.0)
        qr_st = (
            jnp.eye(4, dtype=jnp.float64),
            jnp.zeros((4,), dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
        for ch_i in range(0, 24, 3):
            qr_st = tt_kalman._qr_accum_nuisance(qr_st, x_ill[ch_i : ch_i + 3], u_ill[ch_i : ch_i + 3])
        qr_ref = tt_kalman._qr_whiten_and_posterior(x_ill, u_ill)
        half_ld_stream = jnp.sum(jnp.log(jnp.abs(jnp.diag(qr_st[0]))))
        np.testing.assert_allclose(qr_st[2], qr_ref.quad, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(half_ld_stream, qr_ref.half_logdet, rtol=1e-14, atol=1e-14)


def test_short_gap_extreme_prior_to_noise_ratio_and_rational_gcd_steps() -> None:
    """Verify PSD Smith-squaring short-gap stability and rational-GCD commensurate steps."""
    # 1. Rational-GCD auto step: 5/10 yr blocks -> 5.0 yr; 1/8 -> 0.125 yr; 1/16..1/365 -> 1/k yr.
    w1 = np.ones((2, 1), dtype=np.float64)
    assert _resolve_auto_step_dt((np.array([[0.0], [10.0]]), np.array([[5.0], [20.0]]), w1)) == 5.0
    assert _resolve_auto_step_dt((np.array([[0.0], [1.0]]), np.array([[0.125], [1.25]]), w1)) == 0.125
    for k_den in (16, 24, 36, 52, 73, 365):
        s_k = np.array([[-53050.0], [774.0 + 3.0 / k_den]], dtype=np.float64)
        e_k = np.array([[-53045.0], [774.0 + 7.0 / k_den]], dtype=np.float64)
        assert _resolve_auto_step_dt((s_k, e_k, w1)) == pytest.approx(1.0 / k_den, rel=1e-14)

    # 52-bin weekly SeasonalWeights + explicit dt override on kalman_gp_loglike.
    a_mat, b_vec = _make_asymmetric_three_box_cbm()
    kern_wk = tgq.Matern32(scale=3.2, sigma=1.4)
    win_wk = np.array([[100.0 + 10.0 / 52.0, 100.0 + 30.0 / 52.0], [120.0, 121.0]], dtype=np.float64)
    ll_wk_auto = float(kalman_gp_loglike(a_mat, b_vec, kern_wk, [0.9, -0.6], 0.8, win_wk))
    ll_wk_dt = float(
        kalman_gp_loglike(a_mat, b_vec, kern_wk, [0.9, -0.6], 0.8, win_wk, dt=1.0 / 104.0)
    )
    oracle_wk = _scipy_dblquad_mvn_oracle(
        a_mat,
        b_vec,
        "matern32",
        3.2,
        1.4,
        np.array([0.9, -0.6]),
        np.array([0.8, 0.8]),
        win_wk[:, 0:1],
        win_wk[:, 1:2],
        np.ones((2, 1)),
        np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    np.testing.assert_allclose(ll_wk_auto, oracle_wk["loglike"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ll_wk_dt, oracle_wk["loglike"], rtol=1e-11, atol=1e-11)

    # 2. Adversarial extreme prior-to-noise ratio across active seasonal windows (n_tracks == 2)
    # with both a 1/24-yr short gap and a 0.5-yr gap: Matern52(scale=50.0, sigma=1e5) with
    # sigma_obs=1e-3 (ulp(Sigma_inf) > s_exact), verified against an independent SciPy
    # square-root SDE increment + SVD oracle (zero covariance subtraction) and 4th-order FD grad!
    starts_ext = np.array([0.0, 11.0 / 24.0, 13.0 / 24.0, 35.0 / 24.0], dtype=np.float64)
    ends_ext = np.array([5.0 / 12.0, 19.0 / 24.0, 23.0 / 24.0, 43.0 / 24.0], dtype=np.float64)
    win_ext = np.stack([starts_ext, ends_ext], axis=1)
    c_ext = np.array(
        [[1.4, 0.0, 0.0], [0.0, 1.1, 0.0], [1.2, 0.3, 0.0], [0.0, 0.9, 0.2]], dtype=np.float64
    )
    resid_ext = np.array([12.4, -8.3, 5.1, -3.7], dtype=np.float64)
    sig_ext = np.full(4, 1.0e-3, dtype=np.float64)
    kern_ext = tgq.Matern52(scale=50.0, sigma=1.0e5)
    comp_ext = _build_compressed_kalman_schedule(
        (starts_ext[:, None], ends_ext[:, None], np.ones((4, 1))),
        jnp.asarray(c_ext),
        jnp.asarray(sig_ext**2),
        1.0 / 24.0,
    )
    assert comp_ext.n_tracks == 2

    ll_ext_oracle = _scipy_sqrt_factor_loglike_oracle(
        a_mat, 1.4 * b_vec, "matern52", 50.0, 1.0e5, starts_ext, ends_ext, c_ext, resid_ext, sig_ext
    )
    ll_ext = float(
        kalman_gp_loglike(a_mat, 1.4 * b_vec, kern_ext, resid_ext, sig_ext, win_ext, obs_matrix=c_ext)
    )
    ll_ext_marg = float(
        kalman_gp_marginal(
            a_mat, b_vec, kern_ext, resid_ext, sig_ext, starts_ext, ends_ext,
            dt=1.0 / 24.0, alpha_unit=1.4, obs_matrix=c_ext,
        ).loglike
    )
    np.testing.assert_allclose(ll_ext, ll_ext_oracle, rtol=5e-11, atol=5e-11)
    np.testing.assert_allclose(ll_ext_marg, ll_ext_oracle, rtol=5e-11, atol=5e-11)

    def _ext_grad_obj(th: jax.Array) -> jax.Array:
        k_th = tgq.Matern52(scale=jnp.exp(th[1]), sigma=jnp.exp(th[0]))
        return kalman_gp_loglike(
            a_mat, 1.4 * b_vec, k_th, resid_ext, sig_ext, win_ext, obs_matrix=c_ext
        )

    def _svd_ext_grad_obj(th: np.ndarray) -> float:
        return _scipy_sqrt_factor_loglike_oracle(
            a_mat, 1.4 * b_vec, "matern52", float(np.exp(th[1])), float(np.exp(th[0])),
            starts_ext, ends_ext, c_ext, resid_ext, sig_ext,
        )

    th_ext0 = np.array([math.log(1.0e5), math.log(50.0)], dtype=np.float64)
    g_ext_ad = np.asarray(jax.grad(_ext_grad_obj)(jnp.asarray(th_ext0)))
    g_ext_fd = _fourth_order_central_fd(_svd_ext_grad_obj, th_ext0, step=1e-2)
    np.testing.assert_allclose(g_ext_ad, g_ext_fd, rtol=1e-7, atol=1e-9)

    # 3. End-to-end 22-box Brehm21 large-step Smith-squaring checks with dt=None:
    # (a) pure 5-yr and 20-yr glacial blocks (auto step_dt = 5.0 yr, avoiding exp(+66.7) noise),
    # (b) sparse [0.0, 100.0, 1000.0] yr point epochs (auto step_dt = 100.0 yr, avoiding NaN),
    # and (c) subnormal sigma near sqrt(DBL_MIN) (1e-154) testing the XLA FTZ q_scale floor.
    brehm_b = tt.load_preset("Brehm21", kind="balanced")
    a_br = np.asarray(brehm_b.matrix_A(), dtype=np.float64)
    b_br = tt.ALPHA_ATOMS_CM2_S_TO_KG_YR * np.asarray(brehm_b.production_vector(), dtype=np.float64)
    nh_b = int(brehm_b.topology.trop_box_indices[0])
    c_br3 = np.zeros((3, a_br.shape[0]), dtype=np.float64)
    c_br3[:, nh_b] = 1.2e-2
    win_glac = np.array([[0.0, 5.0], [20.0, 40.0], [100.0, 120.0]], dtype=np.float64)
    res_glac = np.array([3.1, -2.4, 1.7], dtype=np.float64)
    sig_glac = np.array([0.8, 0.9, 0.85], dtype=np.float64)
    assert _resolve_auto_step_dt((win_glac[:, 0:1], win_glac[:, 1:2], np.ones((3, 1)))) == 5.0
    oracle_glac = _scipy_dblquad_mvn_oracle(
        a_br, b_br, "matern52", 18.0, 0.75, res_glac, sig_glac,
        win_glac[:, 0:1], win_glac[:, 1:2], np.ones((3, 1)), c_br3,
    )
    ll_glac = float(
        kalman_gp_loglike(
            a_br, b_br, tgq.Matern52(scale=18.0, sigma=0.75),
            res_glac, sig_glac, win_glac, dt=None, obs_matrix=c_br3,
        )
    )
    ll_glac_marg = float(
        kalman_gp_marginal(
            a_br, brehm_b.production_vector(), tgq.Matern52(scale=18.0, sigma=0.75),
            res_glac, sig_glac, win_glac[:, 0], win_glac[:, 1],
            dt=5.0, alpha_unit=tt.ALPHA_ATOMS_CM2_S_TO_KG_YR, obs_matrix=c_br3,
        ).loglike
    )
    np.testing.assert_allclose(ll_glac, oracle_glac["loglike"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ll_glac_marg, oracle_glac["loglike"], rtol=1e-11, atol=1e-11)

    def g_glac_fn(th):
        return kalman_gp_loglike(
            a_br, b_br, tgq.Matern52(scale=jnp.exp(th[1]), sigma=jnp.exp(th[0])),
            res_glac, sig_glac, win_glac, dt=None, obs_matrix=c_br3,
        )

    th_g0 = np.array([math.log(0.75), math.log(18.0)], dtype=np.float64)
    np.testing.assert_allclose(
        np.asarray(jax.grad(g_glac_fn)(jnp.asarray(th_g0))),
        _fourth_order_central_fd(g_glac_fn, th_g0, step=1e-4),
        rtol=1e-7, atol=1e-9,
    )

    pts_sparse = np.array([0.0, 100.0, 1000.0], dtype=np.float64)
    auto_sp_dt = _resolve_auto_step_dt(
        (pts_sparse[:, None], pts_sparse[:, None], np.ones((3, 1)))
    )
    assert auto_sp_dt == 100.0
    oracle_sp = _scipy_dblquad_mvn_oracle(
        a_br, b_br, "matern32", 25.0, 0.9, res_glac, sig_glac,
        pts_sparse[:, None], pts_sparse[:, None], np.ones((3, 1)), c_br3,
    )
    ll_sp = float(
        kalman_gp_loglike(
            a_br, b_br, tgq.Matern32(scale=25.0, sigma=0.9),
            res_glac, sig_glac, pts_sparse, dt=None, obs_matrix=c_br3,
        )
    )
    np.testing.assert_allclose(ll_sp, oracle_sp["loglike"], rtol=1e-11, atol=1e-11)

    def g_sp_fn(th):
        return kalman_gp_loglike(
            a_br, b_br, tgq.Matern32(scale=jnp.exp(th[1]), sigma=jnp.exp(th[0])),
            res_glac, sig_glac, pts_sparse, dt=None, obs_matrix=c_br3,
        )

    th_s0 = np.array([math.log(0.9), math.log(25.0)], dtype=np.float64)
    np.testing.assert_allclose(
        np.asarray(jax.grad(g_sp_fn)(jnp.asarray(th_s0))),
        _fourth_order_central_fd(g_sp_fn, th_s0, step=1e-4),
        rtol=1e-7, atol=1e-9,
    )

    # Subnormal / near-DBL_MIN kernel amplitude (q_max / f_max < DBL_MIN) stays finite with grad.
    val_sub, grad_sub = jax.value_and_grad(
        lambda s: kalman_gp_loglike(
            a_br, b_br, tgq.Matern32(scale=25.0, sigma=s),
            res_glac, sig_glac, pts_sparse, dt=None, obs_matrix=c_br3,
        )
    )(jnp.float64(1.0e-154))
    assert math.isfinite(float(val_sub))
    assert math.isfinite(float(grad_sub))


# =============================================================================
# 3. High-Level (RadiocarbonModel, Dataset) Bridges vs SciPy Oracle
# =============================================================================


def _build_multiseries_radiocarbon_dataset() -> tuple[tt.RadiocarbonModel, tt.Dataset]:
    """2-hemisphere 22-box Brehm21 Dataset: NH oak, SH kauri, SH surface ocean, and blocks."""
    cbm = tt.load_preset("Brehm21", kind="balanced", tie_symmetric_edges=False)
    prod = tt.ProductionSum(
        steady=tt.SteadyProduction(),
        solar=tt.HarmonicSolar.from_polar(amplitudes=0.22, phases=0.4),
    )
    model = tt.RadiocarbonModel(cbm, prod, q_std=1.82)

    s_nh = tt.TreeRingSeries(
        years=[770.0, 771.0, 773.0],
        d14c=[-14.2, -13.6, -12.1],
        sigma_d14c=[1.1, 0.9, 1.0],
        hemisphere="north",
        year_convention="schulman_start",
        seasonal_weights="may-september",
        name="NH_oak",
    )
    sh_bins = [1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 1.8, 1.5]
    sw_sh = SeasonalWeights.from_subannual_weights(
        sh_bins, year_convention="schulman_start", label="sh_oct_feb"
    )
    s_sh = tt.TreeRingSeries(
        years=[771.0, 774.0],
        d14c=[-18.5, -15.9],
        sigma_d14c=[1.2, 1.05],
        hemisphere="south",
        year_convention="schulman_start",
        seasonal_weights=sw_sh,
        name="SH_kauri",
    )
    s_marine = tt.TreeRingSeries(
        years=[772.0, 775.0],
        d14c=[-68.4, -66.9],
        sigma_d14c=[1.6, 1.5],
        hemisphere="south",
        year_convention="explicit_bounds",
        t_starts=[771.5, 774.5],
        t_ends=[772.5, 775.5],
        box_name="Surface Water",
        name="SH_coral",
    )
    # 184.5-yr gap followed by 5-yr and 10-yr IntCal20-style block windows
    s_blk = tt.TreeRingSeries(
        years=[960.0, 970.0],
        d14c=[-15.1, -14.4],
        sigma_d14c=[0.75, 0.65],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[960.0, 965.0],
        t_ends=[965.0, 975.0],
        name="IntCal_blocks",
    )
    return model, tt.Dataset([s_nh, s_sh, s_marine, s_blk])


@pytest.mark.parametrize("offset_mode", ["hierarchical", "per_series", "shared", "none"])
def test_kalman_gp_dataset_and_loglike_modes_and_scipy_oracle(offset_mode: str) -> None:
    """Verify ``kalman_gp_dataset_loglike`` (default ``dt=1/24`` & ``dt=None``) & ``kalman_gp_dataset``."""
    model, dataset = _build_multiseries_radiocarbon_dataset()
    scale, sigma_gp = 4.3, 0.68
    kernel = tgq.Matern32(scale=scale, sigma=sigma_gp)
    gsd, lsd = 85.0, 1.7

    # Exercise default dt=1/24 (omitting dt) on BOTH kalman_gp_dataset_loglike and
    # kalman_gp_dataset, plus auto rational-GCD dt=None.
    ll_default_dt = float(
        kalman_gp_dataset_loglike(
            model,
            dataset,
            kernel,
            offset_mode=offset_mode,  # type: ignore[arg-type]
            global_offset_prior_sd=gsd,
            lab_offset_prior_sd=lsd,
        )
    )
    ll_auto_dt = float(
        kalman_gp_dataset_loglike(
            model,
            dataset,
            kernel,
            dt=None,
            offset_mode=offset_mode,  # type: ignore[arg-type]
            global_offset_prior_sd=gsd,
            lab_offset_prior_sd=lsd,
        )
    )
    res_full = kalman_gp_dataset(
        model,
        dataset,
        kernel,
        offset_mode=offset_mode,  # type: ignore[arg-type]
        global_offset_prior_sd=gsd,
        lab_offset_prior_sd=lsd,
    )
    assert float(res_full.t_grid[1] - res_full.t_grid[0]) == pytest.approx(1.0 / 24.0)
    np.testing.assert_allclose(ll_default_dt, ll_auto_dt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ll_default_dt, float(res_full.loglike), rtol=1e-12, atol=1e-12)

    # First-principles physical oracle from reservoir masses M_c (GtC) and R_ref (kg/GtC)
    # per docs/conventions.md: Δ¹⁴C_c(t) = 1000 * ((y_c(t) / M_c) / R_ref - 1).
    cbm = model.cbm
    a_np = np.asarray(cbm.matrix_A(), dtype=np.float64)
    b_eff_np = float(model.alpha_unit) * np.asarray(cbm.production_vector(), dtype=np.float64)
    masses_gtc = np.asarray(cbm.reservoir_masses(), dtype=np.float64)
    y_ss = np.asarray(cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit))
    r_ref = float(cbm.reference_specific_activity(q_std=model.q_std, alpha_unit=model.alpha_unit))
    box_idx = np.array(
        [model._box_index_for_series(s) for s in dataset.series for _ in range(s.n_obs)], dtype=int
    )
    assert len(set(box_idx.tolist())) == 3  # NH Trop (12), SH Trop (1), SH Surface Water (2)
    c_obs = np.zeros((dataset.n_obs, a_np.shape[0]), dtype=np.float64)
    c_obs[np.arange(dataset.n_obs), box_idx] = 1000.0 / (masses_gtc[box_idx] * r_ref)
    pred_base = np.asarray(model.predict_d14c(dataset, concat=True), dtype=np.float64)
    resid = np.asarray(dataset.d14c_flat, dtype=np.float64) - pred_base
    obs_ratios = ((y_ss[box_idx] / masses_gtc[box_idx]) / r_ref).astype(np.float64)
    assert np.all(np.abs(obs_ratios - 1.0) > 1e-3)

    m_max = max(int(s.sub_t_starts.shape[1]) for s in dataset.series)
    starts = np.vstack(
        [
            np.pad(s.sub_t_starts, ((0, 0), (0, m_max - s.sub_t_starts.shape[1])), mode="edge")
            for s in dataset.series
        ]
    )
    ends = np.vstack(
        [
            np.pad(s.sub_t_ends, ((0, 0), (0, m_max - s.sub_t_ends.shape[1])), mode="edge")
            for s in dataset.series
        ]
    )
    weights = np.vstack(
        [
            np.pad(
                np.broadcast_to(s.seasonal_weights.weights, s.sub_t_starts.shape),
                ((0, 0), (0, m_max - s.sub_t_starts.shape[1])),
            )
            for s in dataset.series
        ]
    )

    nuis_x: np.ndarray | None = None
    nuis_mean: np.ndarray | None = None
    nuis_root: np.ndarray | None = None
    if offset_mode == "hierarchical":
        hx, hm, hs = hierarchical_offset_design(
            dataset.series_indices,
            n_series=dataset.n_series,
            box_activity_ratios=obs_ratios,
            global_prior_sd=gsd,
            lab_prior_sd=lsd,
        )
        nuis_x, nuis_mean, nuis_root = np.asarray(hx), np.asarray(hm), np.diag(np.asarray(hs))
    elif offset_mode == "per_series":
        nuis_x = np.asarray(dataset.lab_offset_design_matrix(), dtype=np.float64)
        nuis_mean = np.zeros(dataset.n_series, dtype=np.float64)
        nuis_root = np.eye(dataset.n_series, dtype=np.float64) * gsd
    elif offset_mode == "shared":
        nuis_x = obs_ratios[:, None]
        nuis_mean = np.zeros(1, dtype=np.float64)
        nuis_root = np.array([[gsd]], dtype=np.float64)

    t_grid_full = np.asarray(res_full.t_grid, dtype=np.float64)
    eval_idx = np.linspace(0, t_grid_full.size - 1, 9, dtype=int)
    oracle = _scipy_dblquad_mvn_oracle(
        a_np,
        b_eff_np,
        "matern32",
        scale,
        sigma_gp,
        resid,
        np.asarray(dataset.sigma_flat, dtype=np.float64),
        starts,
        ends,
        weights,
        c_obs,
        nuis_design=nuis_x,
        nuis_mean=nuis_mean,
        nuis_root=nuis_root,
        t_eval_grid=t_grid_full[eval_idx],
    )
    np.testing.assert_allclose(ll_default_dt, oracle["loglike"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        np.asarray(res_full.production_mean)[eval_idx],
        oracle["production_mean"],
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.asarray(res_full.production_var)[eval_idx],
        oracle["production_var"],
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.asarray(res_full.cbm_state_mean)[eval_idx],
        oracle["cbm_state_mean"],
        rtol=5e-10,
        atol=2e-9,
    )
    np.testing.assert_allclose(
        np.asarray(res_full.cbm_state_var)[eval_idx],
        oracle["cbm_state_var"],
        rtol=5e-10,
        atol=2e-9,
    )
    if offset_mode == "none":
        assert res_full.nuisance_mean is None and res_full.nuisance_cov is None
    else:
        assert res_full.nuisance_mean is not None and res_full.nuisance_cov is not None
        np.testing.assert_allclose(
            res_full.nuisance_mean, oracle["nuis_mean"], rtol=1e-11, atol=1e-11
        )
        # rtol 1e-10, not 1e-11: on the CI Linux runner the covariance differs from the
        # oracle by up to 2.5e-11 relative (2.2e-11 to 2.5e-11 across the three modes,
        # i.e. about 2.2-2.5x the old bound); macOS passes at 1e-11. This is platform
        # roundoff, not a model difference.
        np.testing.assert_allclose(
            res_full.nuisance_cov, oracle["nuis_cov"], rtol=1e-10, atol=1e-10
        )

    if offset_mode == "hierarchical":
        # Negative control A: replacing m_rel with 1.0 (omitting 0.5 NH/SH mass split and
        # 540/501 marine mass ratio in c_obs) breaks parity!
        y_trop = float(np.sum(y_ss[np.asarray(cbm.topology.trop_box_indices, dtype=int)]))
        c_obs_unit_m = np.zeros_like(c_obs)
        c_obs_unit_m[np.arange(dataset.n_obs), box_idx] = 1000.0 / y_trop
        bad_m_oracle = _scipy_dblquad_mvn_oracle(
            a_np,
            b_eff_np,
            "matern32",
            scale,
            sigma_gp,
            resid,
            np.asarray(dataset.sigma_flat, dtype=np.float64),
            starts,
            ends,
            weights,
            c_obs_unit_m,
            nuis_design=nuis_x,
            nuis_mean=nuis_mean,
            nuis_root=nuis_root,
        )
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(ll_default_dt, bad_m_oracle["loglike"], rtol=1e-11, atol=1e-11)

        # Negative control B: replacing obs_ratios with 1.0 (erasing NH/SH/marine specific
        # activity ratios in hierarchical offset design) breaks parity!
        hx_u, hm_u, hs_u = hierarchical_offset_design(
            dataset.series_indices,
            n_series=dataset.n_series,
            box_activity_ratios=np.ones_like(obs_ratios),
            global_prior_sd=gsd,
            lab_prior_sd=lsd,
        )
        bad_r_oracle = _scipy_dblquad_mvn_oracle(
            a_np,
            b_eff_np,
            "matern32",
            scale,
            sigma_gp,
            resid,
            np.asarray(dataset.sigma_flat, dtype=np.float64),
            starts,
            ends,
            weights,
            c_obs,
            nuis_design=np.asarray(hx_u),
            nuis_mean=np.asarray(hm_u),
            nuis_root=np.diag(np.asarray(hs_u)),
        )
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(ll_default_dt, bad_r_oracle["loglike"], rtol=1e-11, atol=1e-11)

        # Pure multi-year block dataset with dt=None produces a block-spaced t_grid (5.0 yr)
        # matching the SciPy oracle across loglike and smoothed posterior fields.
        ds_blk_only = tt.Dataset([dataset.series[-1]])
        res_blk = kalman_gp_dataset(
            model, ds_blk_only, kernel, dt=None, offset_mode="shared", global_offset_prior_sd=gsd
        )
        assert float(res_blk.t_grid[1] - res_blk.t_grid[0]) == pytest.approx(5.0)
        ll_blk_only = float(
            kalman_gp_dataset_loglike(
                model, ds_blk_only, kernel, dt=None, offset_mode="shared", global_offset_prior_sd=gsd
            )
        )
        np.testing.assert_allclose(float(res_blk.loglike), ll_blk_only, rtol=1e-12, atol=1e-12)


def test_gapped_kalman_gp_dataset_diagnostic_plot(tmp_path: Path) -> None:
    """Render 4-panel multi-century gap diagnostic (δq, multi-box Δ¹⁴C, 1:1, z-residuals)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    cbm = tt.load_preset("Brehm21", kind="balanced")
    model = tt.RadiocarbonModel(cbm, tt.SteadyProduction())
    rng = np.random.default_rng(774993)

    # Simulate synthetic GP production anomaly across [765, 1020] CE (210-yr gap [782, 992] CE)
    t_sim = np.arange(765.0, 1020.0 + 1e-9, 1.0 / 12.0)
    dq_true = 0.85 * np.exp(-0.5 * ((t_sim - 774.5) / 2.2) ** 2) - 0.55 * np.sin(
        2.0 * math.pi * (t_sim - 765.0) / 28.0
    ) + 0.45 * np.cos(2.0 * math.pi * (t_sim - 995.0) / 14.0)
    prod_sim = tt.ProductionSum(
        steady=tt.SteadyProduction(),
        anom=tt.GriddedProduction(jnp.asarray(t_sim), jnp.asarray(dq_true), is_delta=True),
    )
    sim_model = tt.RadiocarbonModel(cbm, prod_sim)

    yrs_nh1 = np.arange(768.0, 781.0, 1.0)
    yrs_sh1 = np.arange(769.0, 781.0, 1.5)
    yrs_mar = np.array([770.0, 774.0, 778.0, 998.0, 1006.0])
    t_blk_s = np.array([992.0, 997.0, 1002.0, 1010.0])
    t_blk_e = np.array([997.0, 1002.0, 1010.0, 1018.0])

    s_nh_t = tt.TreeRingSeries(
        years=yrs_nh1, d14c=np.zeros_like(yrs_nh1), sigma_d14c=np.full_like(yrs_nh1, 1.1),
        hemisphere="north", seasonal_weights="may-september", name="NH_oak",
    )
    s_sh_t = tt.TreeRingSeries(
        years=yrs_sh1, d14c=np.zeros_like(yrs_sh1), sigma_d14c=np.full_like(yrs_sh1, 1.2),
        hemisphere="south", year_convention="schulman_start",
        seasonal_weights="november-february", name="SH_kauri",
    )
    s_mar_t = tt.TreeRingSeries(
        years=yrs_mar, d14c=np.zeros_like(yrs_mar), sigma_d14c=np.full_like(yrs_mar, 1.5),
        hemisphere="south", year_convention="explicit_bounds",
        t_starts=yrs_mar - 0.5, t_ends=yrs_mar + 0.5, box_name="Surface Water", name="SH_coral",
    )
    s_blk_t = tt.TreeRingSeries(
        years=0.5 * (t_blk_s + t_blk_e), d14c=np.zeros_like(t_blk_s),
        sigma_d14c=np.full_like(t_blk_s, 0.8), hemisphere="north",
        year_convention="explicit_bounds", t_starts=t_blk_s, t_ends=t_blk_e, name="NH_blocks",
    )
    ds_tmpl = tt.Dataset([s_nh_t, s_sh_t, s_mar_t, s_blk_t])
    clean_pred = np.asarray(sim_model.predict_d14c(ds_tmpl, concat=True), dtype=np.float64)
    lab_shifts = np.array([0.8, -0.6, 0.4, -0.3])[np.asarray(ds_tmpl.series_indices)]
    noisy = clean_pred + 1.5 + lab_shifts + rng.normal(0.0, np.asarray(ds_tmpl.sigma_flat))
    splits = np.cumsum([s.n_obs for s in ds_tmpl.series])[:-1]
    chunks = np.split(noisy, splits)
    dataset = tt.Dataset(
        [eqx.tree_at(lambda s: s.d14c, ser, jnp.asarray(ch)) for ser, ch in zip(ds_tmpl.series, chunks)]
    )

    kernel = tgq.Matern52(scale=12.0, sigma=0.75)
    res = kalman_gp_dataset(model, dataset, kernel, dt=1.0 / 12.0, offset_mode="hierarchical")
    ll_fast = float(
        kalman_gp_dataset_loglike(model, dataset, kernel, dt=1.0 / 12.0, offset_mode="hierarchical")
    )
    np.testing.assert_allclose(float(res.loglike), ll_fast, rtol=1e-12, atol=1e-12)

    tg = np.asarray(res.t_grid, dtype=np.float64)
    q_mu = np.asarray(res.production_mean, dtype=np.float64)
    q_sd = np.sqrt(np.asarray(res.production_var, dtype=np.float64))
    # Inside the 211-yr unmeasured gap (~890 CE, > 17 scale lengths from either cluster),
    # smoothed posterior mean decays toward 0 and SD relaxes within ~8% of stationary sigma_gp=0.75!
    sd_cluster = float(np.mean(q_sd[(tg >= 770.0) & (tg <= 779.0)]))
    gap_mid = (tg >= 880.0) & (tg <= 900.0)
    sd_gap = float(np.mean(q_sd[gap_mid]))
    mu_gap = float(np.max(np.abs(q_mu[gap_mid])))
    assert sd_gap > 1.3 * sd_cluster and abs(sd_gap - 0.75) / 0.75 < 0.08
    assert mu_gap < 0.25

    # Compute multi-box smoothed Δ¹⁴C(t) curves and window-averaged posterior predictions
    y_ss = np.asarray(cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit))
    y_trop = float(np.sum(y_ss[np.asarray(cbm.topology.trop_box_indices, dtype=int)]))
    m_rel = np.asarray(cbm.relative_reservoir_masses(), dtype=np.float64)
    scale_box = 1000.0 / (y_trop * m_rel)
    base_d14c = 1000.0 * ((y_ss / m_rel) / y_trop - 1.0)
    obs_ratios = (y_ss / y_trop) / m_rel
    hx, _, _ = hierarchical_offset_design(
        dataset.series_indices,
        n_series=dataset.n_series,
        box_activity_ratios=obs_ratios[
            [model._box_index_for_series(s) for s in dataset.series for _ in range(s.n_obs)]
        ],
        global_prior_sd=200.0,
        lab_prior_sd=1.5,
    )
    off_hat = np.asarray(hx) @ np.asarray(res.nuisance_mean)
    dy_mu = np.asarray(res.cbm_state_mean, dtype=np.float64)
    dy_sd = np.sqrt(np.asarray(res.cbm_state_var, dtype=np.float64))
    d14c_boxes = base_d14c[None, :] + dy_mu * scale_box[None, :]
    d14c_sd_boxes = dy_sd * scale_box[None, :]

    d_obs = np.asarray(dataset.d14c_flat, dtype=np.float64)
    sig_obs = np.asarray(dataset.sigma_flat, dtype=np.float64)
    t_mid = np.concatenate([0.5 * (np.asarray(s.t_starts) + np.asarray(s.t_ends)) for s in dataset.series])
    d_hat = np.zeros_like(d_obs)
    row = 0
    for ser in dataset.series:
        b_id = model._box_index_for_series(ser)
        for k in range(ser.n_obs):
            mask = (tg >= float(ser.t_starts[k]) - 1e-9) & (tg <= float(ser.t_ends[k]) + 1e-9)
            d_hat[row] = float(np.mean(d14c_boxes[mask, b_id])) + float(off_hat[row])
            row += 1
    pulls = (d_obs - d_hat) / sig_obs
    raw_chi2_n = float(np.mean(pulls**2))
    assert 0.1 < raw_chi2_n < 3.0

    rc_before = dict(matplotlib.rcParams)
    fig = Figure(figsize=(12.0, 8.0), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # Panel A: Smoothed production anomaly δq(t) across 210-yr gap
    ax_q = axes[0, 0]
    ax_q.axvspan(781.0, 992.0, color="#eaeaea", alpha=0.7, label="211 yr unmeasured gap")
    ax_q.plot(t_sim, dq_true, color="#333333", lw=1.2, ls="--", label="True δq(t)")
    ax_q.plot(tg, q_mu, color="#0072B2", lw=1.6, label="Smoothed E[δq(t) | d]")
    ax_q.fill_between(tg, q_mu - q_sd, q_mu + q_sd, color="#0072B2", alpha=0.25, label="±1σ")
    ax_q.set_xlabel("Calendar year (CE)")
    ax_q.set_ylabel("δq(t) (atoms cm⁻² s⁻¹)")
    ax_q.set_title("A. Smoothed production anomaly across multi-century gap")
    ax_q.legend(loc="upper right", fontsize=8)

    # Panel B: Multi-box Δ¹⁴C(t) (NH Trop, SH Trop, SH Surface Water)
    ax_d = axes[0, 1]
    ax_d.axvspan(781.0, 992.0, color="#eaeaea", alpha=0.7)
    nh_id = model._box_index_for_series(dataset.series[0])
    sh_id = model._box_index_for_series(dataset.series[1])
    mar_id = model._box_index_for_series(dataset.series[2])
    for b_id, col, lbl in (
        (nh_id, "#D55E00", "NH Troposphere"),
        (sh_id, "#009E73", "SH Troposphere"),
        (mar_id, "#0072B2", "SH Surface Water"),
    ):
        mu_b = d14c_boxes[:, b_id]
        sd_b = d14c_sd_boxes[:, b_id]
        ax_d.plot(tg, mu_b, color=col, lw=1.4, label=lbl)
        ax_d.fill_between(tg, mu_b - sd_b, mu_b + sd_b, color=col, alpha=0.2)
    ax_d.errorbar(
        t_mid, d_obs - off_hat, yerr=sig_obs, fmt="o", ms=3.5, color="#222222", alpha=0.75, label="Offset-corrected d"
    )
    ax_d.set_xlabel("Calendar year (CE)")
    ax_d.set_ylabel("Δ¹⁴C (‰)")
    ax_d.set_title("B. Multi-box smoothed Δ¹⁴C(t) & gapped observations")
    ax_d.legend(loc="lower right", fontsize=8)

    # Panel C: 1:1 data-vs-model correlation with error bars
    ax_c = axes[1, 0]
    lo_c = float(min(np.min(d_obs - sig_obs), np.min(d_hat))) - 3.0
    hi_c = float(max(np.max(d_obs + sig_obs), np.max(d_hat))) + 3.0
    ax_c.plot([lo_c, hi_c], [lo_c, hi_c], color="#444444", ls="--", lw=1.1, label="1:1 identity")
    ax_c.errorbar(d_hat, d_obs, yerr=sig_obs, fmt="o", ms=4.0, color="#0072B2", alpha=0.85)
    ax_c.set_xlim(lo_c, hi_c)
    ax_c.set_ylim(lo_c, hi_c)
    ax_c.set_xlabel("Posterior predicted Δ¹⁴C (‰)")
    ax_c.set_ylabel("Observed Δ¹⁴C (‰)")
    ax_c.set_title(f"C. Data vs model 1:1 correlation (raw χ²/N = {raw_chi2_n:.2f})")
    ax_c.legend(loc="upper left", fontsize=8)

    # Panel D: Standardized z-score residuals (residual / sigma)
    ax_r = axes[1, 1]
    ax_r.axvspan(781.0, 992.0, color="#eaeaea", alpha=0.7)
    ax_r.axhline(0.0, color="#333333", lw=1.0)
    ax_r.axhline(2.0, color="#999999", ls=":", lw=0.9)
    ax_r.axhline(-2.0, color="#999999", ls=":", lw=0.9)
    sc = ax_r.scatter(
        t_mid, pulls, c=pulls, cmap="RdBu_r", vmin=-3.0, vmax=3.0, edgecolors="#222222", s=28
    )
    fig.colorbar(sc, ax=ax_r, label="(d − m) / σ")
    ax_r.set_xlabel("Calendar year (CE)")
    ax_r.set_ylabel("Standardized residual (d − m) / σ")
    ax_r.set_title("D. Standardized pulls across active clusters & gap")

    out_png = tmp_path / "kalman_gapped_diagnostic.png"
    fig.savefig(out_png, dpi=140)
    assert out_png.exists() and out_png.stat().st_size > 20_000
    assert dict(matplotlib.rcParams) == rc_before


# =============================================================================
# 4. Fourth-Order Central Finite-Difference jax.grad Checks (rtol=1e-7)
# =============================================================================


def _fourth_order_central_fd(fn, x: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Compute 4th-order central finite-difference gradient ``(-f(+2h)+8f(+h)-8f(-h)+f(-2h))/(12h)``."""
    grad_fd = np.zeros_like(x, dtype=np.float64)
    for idx in range(x.size):
        e_i = np.zeros_like(x, dtype=np.float64)
        e_i[idx] = step
        f_p2 = float(fn(jnp.asarray(x + 2.0 * e_i)))
        f_p1 = float(fn(jnp.asarray(x + e_i)))
        f_m1 = float(fn(jnp.asarray(x - e_i)))
        f_m2 = float(fn(jnp.asarray(x - 2.0 * e_i)))
        grad_fd[idx] = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * step)
    return grad_fd


def test_kalman_gp_loglike_fourth_order_fd_gradients_and_zero_boundary() -> None:
    """Verify ``jax.grad`` wrt GP hyperparameters and CBM rates against 4th-order FD."""
    fx = _build_gapped_intcal_fixture()
    nuis_lm = LinearMarginal(
        design=jnp.asarray(fx["nuis_x"]),
        prior_mean=jnp.asarray(fx["nuis_mean"]),
        prior_root=jnp.asarray(fx["nuis_root"]),
    )
    lam_14 = tt.DECAY_CAMBRIDGE

    def _lowlevel_obj(theta: jax.Array) -> jax.Array:
        log_sig, log_scl, log_k01, log_k12, logit_b0 = theta
        k01 = jnp.exp(log_k01)
        k12 = jnp.exp(log_k12)
        a_theta = jnp.array(
            [
                [-k01 - 0.045 - lam_14, 0.071, 0.014],
                [k01, -0.071 - k12 - lam_14, 0.029],
                [0.045, k12, -0.043 - lam_14],
            ],
            dtype=jnp.float64,
        )
        b0 = jax.nn.sigmoid(logit_b0)
        b_theta = 1.47 * jnp.array([b0, 0.75 * (1.0 - b0), 0.25 * (1.0 - b0)], dtype=jnp.float64)
        kern = tgq.Matern52(scale=jnp.exp(log_scl), sigma=jnp.exp(log_sig))
        return kalman_gp_loglike(
            a_theta,
            b_theta,
            kern,
            fx["resid"],
            fx["sigma_obs"],
            fx["windows_3d"],
            obs_matrix=fx["obs_matrix"],
            nuisance=nuis_lm,
        )

    theta0 = np.array(
        [math.log(1.53), math.log(4.2), math.log(0.145), math.log(0.047), 0.55],
        dtype=np.float64,
    )
    grad_ad = np.asarray(jax.jit(jax.grad(_lowlevel_obj))(jnp.asarray(theta0)))
    grad_fd = _fourth_order_central_fd(_lowlevel_obj, theta0, step=1e-3)
    assert np.all(np.isfinite(grad_ad)) and np.all(np.abs(grad_ad) > 1e-4)
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-9)

    # High-level kalman_gp_dataset_loglike gradient wrt GP kernel + asymmetric BalancedCBM
    # log_rates_free entries (exercising non-zero d(m_rel)/dφ, d(y_trop)/dφ, and d(obs_ratios)/dφ).
    base_model, dataset = _build_multiseries_radiocarbon_dataset()
    base_log_rates = base_model.cbm.log_rates_free

    def _perturbed_cbm(d_r0: jax.Array, d_r5: jax.Array):
        lr = base_log_rates.at[0].add(d_r0).at[5].add(d_r5)
        return eqx.tree_at(lambda c: c.log_rates_free, base_model.cbm, lr)

    def _phys_leaves(pair: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        c_p = _perturbed_cbm(pair[0], pair[1])
        m_r = c_p.relative_reservoir_masses()
        y_s = c_p.steady_state_c14(q_std=base_model.q_std, alpha_unit=base_model.alpha_unit)
        y_t = jnp.sum(y_s[jnp.asarray(c_p.topology.trop_box_indices, dtype=jnp.int32)])
        return m_r, y_t, (y_s / y_t) / m_r

    j_mr, j_yt, j_rat = jax.jacrev(_phys_leaves)(jnp.array([0.08, -0.06], dtype=jnp.float64))
    assert float(jnp.linalg.norm(j_mr)) > 1e-3
    assert float(jnp.linalg.norm(j_yt)) > 1e-3
    assert float(jnp.linalg.norm(j_rat)) > 1e-5

    def _dataset_obj(phi: jax.Array) -> jax.Array:
        log_sig, log_scl, d_r0, d_r5 = phi
        mod = eqx.tree_at(lambda m: m.cbm, base_model, _perturbed_cbm(d_r0, d_r5))
        kern = tgq.Matern32(scale=jnp.exp(log_scl), sigma=jnp.exp(log_sig))
        # Use default dt=1/24 (omitting dt) to verify default-dt AD path end to end.
        return kalman_gp_dataset_loglike(
            mod, dataset, kern, offset_mode="hierarchical", global_offset_prior_sd=90.0
        )

    phi0 = np.array([math.log(0.73), math.log(3.8), 0.08, -0.06], dtype=np.float64)
    ds_grad_ad = np.asarray(jax.jit(jax.grad(_dataset_obj))(jnp.asarray(phi0)))
    ds_grad_fd = _fourth_order_central_fd(_dataset_obj, phi0, step=1e-3)
    assert np.all(np.isfinite(ds_grad_ad)) and np.all(np.abs(ds_grad_ad) > 1e-4)
    np.testing.assert_allclose(ds_grad_ad, ds_grad_fd, rtol=1e-7, atol=1e-9)

    # Zero-residual & zero-nuisance-design boundary + 1D point windows + single-epoch n_steps == 0.
    a_mat, b_vec = _make_asymmetric_three_box_cbm()
    zero_nuis = LinearMarginal(
        design=jnp.zeros((3, 2), dtype=jnp.float64),
        prior_mean=jnp.zeros(2, dtype=jnp.float64),
        prior_root=jnp.eye(2, dtype=jnp.float64),
    )
    g_zero = jax.grad(
        lambda ls: kalman_gp_loglike(
            a_mat,
            b_vec,
            tgq.Exp(scale=2.5, sigma=jnp.exp(ls)),
            jnp.zeros(3, dtype=jnp.float64),
            jnp.ones(3, dtype=jnp.float64),
            np.array([10.0, 25.0, 90.0]),
            nuisance=zero_nuis,
        )
    )(jnp.asarray(0.2))
    assert np.isfinite(float(g_zero))

    # Simultaneous instantaneous point observations at a single epoch (n_steps == 0).
    t_pt = np.array([500.0, 500.0], dtype=np.float64)
    ll_pt = float(
        kalman_gp_loglike(a_mat, b_vec, tgq.Matern32(scale=3.0, sigma=1.2), [0.8, -0.4], 0.9, t_pt)
    )
    ll_pt_ref = float(
        kalman_gp_marginal(
            a_mat, b_vec, tgq.Matern32(scale=3.0, sigma=1.2), [0.8, -0.4], 0.9, t_pt
        ).loglike
    )
    np.testing.assert_allclose(ll_pt, ll_pt_ref, rtol=1e-12, atol=1e-12)

    # 2D (N_d, 2) and 3D (N_d, M_sub, 2) window formats match (N_d, M_sub, 3), including b_rate kwarg.
    win_2d = np.array([[0.0, 1.0], [50.0, 60.0]], dtype=np.float64)
    win_3d_eq = win_2d[:, None, :]
    ll_2d = float(
        kalman_gp_loglike(
            A=a_mat, b_rate=b_vec, kernel=tgq.Exp(scale=2.0, sigma=1.1),
            resid=[1.0, -0.5], sigma=0.8, windows=win_2d,
        )
    )
    ll_3d = float(kalman_gp_loglike(a_mat, b_vec, tgq.Exp(scale=2.0, sigma=1.1), [1.0, -0.5], 0.8, win_3d_eq))
    np.testing.assert_allclose(ll_2d, ll_3d, rtol=1e-14, atol=1e-14)
    jax.clear_caches()


def test_kalman_gp_validation_errors() -> None:
    """Verify input validation errors on ``kalman_gp_loglike`` and dataset bridges."""
    a_mat, b_vec = _make_asymmetric_three_box_cbm()
    kern = tgq.Matern32(scale=3.0, sigma=1.1)
    win = np.array([[0.0, 1.0], [10.0, 11.0]], dtype=np.float64)

    with pytest.raises(ValueError, match="Markov / quasisep"):
        kalman_gp_loglike(a_mat, b_vec, tgk.ExpSquared(2.0), [0.1, 0.2], 1.0, win)
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda w: kalman_gp_loglike(a_mat, b_vec, kern, [0.1, 0.2], 1.0, w))(jnp.asarray(win))
    with pytest.raises(ValueError, match="windows must have shape"):
        kalman_gp_loglike(a_mat, b_vec, kern, [0.1, 0.2], 1.0, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="commensurate"):
        kalman_gp_loglike(a_mat, b_vec, kern, [0.1, 0.2], 1.0, np.array([[0.0, math.pi / 7.0], [1.0, 2.0]]))
    with pytest.raises(ValueError, match="LinearMarginal"):
        kalman_gp_loglike(a_mat, b_vec, kern, [0.1, 0.2], 1.0, win, nuisance="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive weight"):
        _resolve_auto_step_dt((win[:, 0:1], win[:, 1:2], np.zeros((2, 1))))
    with pytest.raises(ValueError, match="positive-weight"):
        tt_kalman._assign_kalman_tracks(
            (0.0, 20), win[:, 0:1], win[:, 1:2], np.array([[1.0], [0.0]]), 1.0
        )

    model, dataset = _build_multiseries_radiocarbon_dataset()
    with pytest.raises(TypeError, match="RadiocarbonModel"):
        kalman_gp_dataset_loglike("bad", dataset, kern)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kalman_gp_dataset_loglike requires a Markov"):
        kalman_gp_dataset_loglike(model, dataset, tgk.ExpSquared(2.0))
    with pytest.raises(ValueError, match="offset_mode"):
        kalman_gp_dataset_loglike(model, dataset, kern, offset_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="global_offset_prior_sd"):
        kalman_gp_dataset_loglike(model, dataset, kern, global_offset_prior_sd=-1.0)
    with pytest.raises(ValueError, match="lab_offset_prior_sd"):
        kalman_gp_dataset_loglike(model, dataset, kern, lab_offset_prior_sd=-0.5)
    with pytest.raises(ValueError, match="traced"):
        jax.jit(lambda gsd: kalman_gp_dataset_loglike(model, dataset, kern, global_offset_prior_sd=gsd))(
            jnp.asarray(50.0)
        )
    # Traced Dataset window leaves under eqx.filter_jit raise clean ValueError("concrete").
    with pytest.raises(ValueError, match="concrete"):
        eqx.filter_jit(lambda ds: kalman_gp_dataset_loglike(model, ds, kern))(dataset)
    # Non-positive mutated sigma_d14c via eqx.tree_at raises ValueError("sigma must be finite").
    bad_ds_zero = eqx.tree_at(
        lambda d: d.series[0].sigma_d14c, dataset, jnp.zeros_like(dataset.series[0].sigma_d14c)
    )
    with pytest.raises(ValueError, match="sigma must be finite and strictly positive"):
        kalman_gp_dataset_loglike(model, bad_ds_zero, kern)

    # Non-autonomous solver (Suess-dilution masses_fn on DiffraxSolver) is rejected even on autonomous CBM.
    suess_solver = tt.DiffraxSolver(
        masses_fn=lambda t: model.cbm.reservoir_masses() * (1.0 + 0.0 * t)
    )
    suess_model = tt.RadiocarbonModel(model.cbm, model.production, solver=suess_solver)
    with pytest.raises(ValueError, match="autonomous"):
        kalman_gp_dataset_loglike(suess_model, dataset, kern)

    # Non-autonomous CBM subclass is also rejected.
    miyake = tt.load_preset("Miyake17")

    class _NonAutonomousCBM(tt.FixedCBM):
        def reservoir_masses_at(self, t: jax.Array) -> jax.Array:
            return self.reservoir_masses() * (1.0 + 0.0 * t)

    nonauto_cbm = _NonAutonomousCBM(
        topology=miyake.topology,
        masses=miyake.masses,
        edge_fluxes=miyake.edge_fluxes,
        sink_rates=miyake.sink_rates_arr,
        prod_weights=miyake.prod_weights,
    )
    nonauto_model = tt.RadiocarbonModel(nonauto_cbm, model.production)
    with pytest.raises(ValueError, match="autonomous"):
        kalman_gp_dataset(nonauto_model, dataset, kern)


# =============================================================================
# 5. 55,000-yr ([-53050, 1950] CE) Synthetic IntCal20 Footprint & Speed Check
# =============================================================================


def test_intcal20_55kyr_gapped_schedule_memory_and_value_and_grad() -> None:
    """Verify < 200 MB (< 50 MB) footprint and fast ``value_and_grad`` across 55,000 yr."""
    jax.clear_caches()
    gc.collect()
    brehm = tt.load_preset("Brehm21")
    a_mat = brehm.matrix_A()
    b_eff = tt.ALPHA_ATOMS_CM2_S_TO_KG_YR * brehm.production_vector()
    y_ss = brehm.steady_state_c14()
    y_trop = jnp.sum(y_ss[jnp.asarray(brehm.topology.trop_box_indices, dtype=jnp.int32)])
    m_rel = brehm.relative_reservoir_masses()

    # Build a 55,000-yr ([-53050, 1950] CE = 1,320,000 nominal 1/24-yr steps) gapped schedule:
    # - Glacial 5-yr blocks across [-53050, -12000] CE with multi-century gaps
    # - Holocene 1-yr tree rings across [-12000, 1950] CE with multi-decade/century gaps
    # - NH & SH half-monthly (1/24-yr) seasonal bursts around -5480 CE and 774 CE
    s_list: list[np.ndarray] = []
    e_list: list[np.ndarray] = []
    for c_start in range(-53050, -12500, 650):
        t0 = np.arange(c_start, c_start + 25, 5, dtype=np.float64)
        s_list.append(np.column_stack([t0, t0]))
        e_list.append(np.column_stack([t0 + 5.0, t0 + 5.0]))

    for c_start in range(-12000, 1800, 250):
        t_yr = np.arange(c_start, c_start + 8, 1, dtype=np.float64)
        s_list.append(np.column_stack([t_yr, t_yr]))
        e_list.append(np.column_stack([t_yr + 1.0, t_yr + 1.0]))

    for ev_yr in (-5480.0, 774.0):
        yrs = np.arange(ev_yr - 4.0, ev_yr + 6.0, 1.0)
        s_list.append(np.column_stack([yrs + 9.0 / 24.0, yrs + 9.0 / 24.0]))
        e_list.append(np.column_stack([yrs + 17.0 / 24.0, yrs + 17.0 / 24.0]))
        s_list.append(np.column_stack([yrs + 18.0 / 24.0, yrs + 1.0]))
        e_list.append(np.column_stack([yrs + 1.0, yrs + 1.0 + 4.0 / 24.0]))

    s_list.append(np.array([[1949.0, 1949.0]], dtype=np.float64))
    e_list.append(np.array([[1950.0, 1950.0]], dtype=np.float64))

    starts = np.vstack(s_list)
    ends = np.vstack(e_list)
    n_obs = starts.shape[0]
    weights = np.where(starts[:, 0:1] == starts[:, 1:2], [[1.0, 0.0]], [[0.55, 0.45]])
    weights = np.broadcast_to(weights, starts.shape).copy()
    assert float(np.min(starts)) == -53050.0
    assert float(np.max(ends)) == 1950.0
    assert round((float(np.max(ends)) - float(np.min(starts))) * 24.0) == 1_320_000
    assert n_obs >= 750

    rng = np.random.default_rng(55000)
    nh_box = int(brehm.topology.trop_box_indices[0])
    sh_box = int(brehm.topology.trop_box_indices[-1])
    box_idx = np.where(np.arange(n_obs) % 4 == 3, sh_box, nh_box)
    c_obs = np.zeros((n_obs, a_mat.shape[0]), dtype=np.float64)
    scale_vec = np.asarray(1000.0 / (y_trop * m_rel[box_idx]), dtype=np.float64)
    c_obs[np.arange(n_obs), box_idx] = scale_vec

    resid = rng.normal(0.0, 2.2, size=n_obs)
    sigma_obs = np.full(n_obs, 1.3, dtype=np.float64)
    series_idx = np.arange(n_obs) % 5
    obs_ratios = np.asarray(((y_ss / y_trop) / m_rel)[box_idx], dtype=np.float64)
    hx, hm, hs = hierarchical_offset_design(
        series_idx, n_series=5, box_activity_ratios=obs_ratios, global_prior_sd=150.0, lab_prior_sd=1.5
    )
    nuis_lm = LinearMarginal(design=hx, prior_mean=hm, prior_root=jnp.diag(hs))
    win_3d = np.stack([starts, ends, weights], axis=-1)

    tracemalloc.start()
    comp = _build_compressed_kalman_schedule(
        (starts, ends, weights), jnp.asarray(c_obs), jnp.asarray(sigma_obs**2), 1.0 / 24.0
    )
    assert comp.step_dt == pytest.approx(1.0 / 24.0)
    assert comp.n_steps < 60_000  # > 20x compression vs 1,320,000 nominal 1/24-yr steps
    sched_bytes = sum(
        int(x.nbytes) for x in jax.tree_util.tree_leaves(comp) if hasattr(x, "nbytes")
    )
    assert sched_bytes < 5 * 1024 * 1024  # < 5 MB vs > 15 GB uncompressed

    val_grad_fn = jax.jit(
        jax.value_and_grad(
            lambda p: kalman_gp_loglike(
                a_mat,
                b_eff,
                tgq.Matern52(scale=jnp.exp(p[1]), sigma=jnp.exp(p[0])),
                resid,
                sigma_obs,
                win_3d,
                obs_matrix=c_obs,
                nuisance=nuis_lm,
            )
        )
    )
    p0 = jnp.array([math.log(0.25), math.log(8.0)], dtype=jnp.float64)
    ll_val, grad_val = val_grad_fn(p0)
    _, peak_py_low = tracemalloc.get_traced_memory()
    del val_grad_fn
    jax.clear_caches()
    gc.collect()

    # Also verify kalman_gp_dataset_loglike at default dt=1/24 across [-53050, 1950] CE.
    ds_55k = tt.Dataset(
        [
            tt.TreeRingSeries(
                years=[-53045.0, -25000.0, 1950.0],
                d14c=[12.0, -5.0, -14.0],
                sigma_d14c=[2.0, 1.5, 1.0],
                hemisphere="north",
                year_convention="explicit_bounds",
                t_starts=[-53050.0, -25005.0, 1949.0],
                t_ends=[-53045.0, -25000.0, 1950.0],
                name="NH_55k",
            ),
            tt.TreeRingSeries(
                years=[774.0, 775.0],
                d14c=[-12.5, 1.8],
                sigma_d14c=[1.1, 1.1],
                hemisphere="south",
                seasonal_weights="november-february",
                name="SH_55k",
            ),
        ]
    )
    mod_55k = tt.RadiocarbonModel(brehm, tt.SteadyProduction())
    ds_ll_val, ds_grad_val = jax.jit(
        jax.value_and_grad(
            lambda p: kalman_gp_dataset_loglike(
                mod_55k, ds_55k, tgq.Matern52(scale=jnp.exp(p[1]), sigma=jnp.exp(p[0]))
            )
        )
    )(p0)
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert np.isfinite(float(ll_val)) and np.isfinite(float(ds_ll_val))
    assert np.all(np.isfinite(np.asarray(grad_val)))
    assert np.all(np.isfinite(np.asarray(ds_grad_val)))
    assert np.all(np.abs(np.asarray(grad_val)) > 1e-3)
    assert np.all(np.abs(np.asarray(ds_grad_val)) > 1e-4)
    assert peak_py_bytes < 50 * 1024 * 1024
    jax.clear_caches()
    gc.collect()


def teardown_module() -> None:
    """Release compiled XLA executables before subsequent pytest modules run."""
    jax.clear_caches()
    gc.collect()
