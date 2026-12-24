"""Verification suite for factored channel/track compression and associative-scan Kalman GP.

Covers:
1. Channel direction compression (``_compress_obs_channels``), signature track
   deduplication (``_assign_kalman_tracks`` / ``_assign_tracks_from_ragged``),
   compressed-channel Van Loan dynamics, block-triangular forward/adjoint
   propagators (``_block_predict``, ``_block_adjoint_pullback``), rank-2
   Joseph updates, and auto-projection compatibility (including ``r_ch == n_boxes``).
2. 3-way parity (``rtol <= 1e-11``) across ``kalman_gp_marginal``,
   ``kalman_gp_loglike``, ``kalman_gp_associative_loglike``, and an independent
   SciPy double-integral MVN oracle on 22-box ``Brehm21`` with negative/positive
   channel scales, shared footprints with distinct ``(sigma, nuisance)``,
   zero-row and traced ``obs_matrix`` fallbacks, and Smith-squared gaps
   (13 yr and 55,000 yr).
3. ``kalman_gp_associative_loglike`` edge cases (``p_nuis == 0`` and ``> 0``,
   ``n_steps == 0`` point-only, ``n_tracks == 0`` and ``> 0`` with padded chunks,
   4-decade scale invariance, and 4th-order central FD ``jax.grad`` parity).
4. Unpadded ragged Python sequence windows parity vs dense padded 3D windows
   and ``sub_weights`` compatibility in ``_dataset_ragged_windows``.
"""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax

jax.config.update("jax_enable_x64", True)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
import tinygp.kernels as tgk
from tinygp.kernels import quasisep as tgq

import ticktack as tt
import ticktack.kalman as tt_kalman
from ticktack.kalman import (
    _RaggedWindows,
    _assign_kalman_tracks,
    _block_adjoint_pullback,
    _block_predict,
    _build_compressed_kalman_schedule,
    _build_kalman_step_matrices,
    _build_seasonal_kalman_schedule,
    _compress_obs_channels,
    _dataset_ragged_windows,
    _joseph_scalar_update,
    _prepare_kalman_nuisance,
    _project_dynamics_channels,
    _run_compressed_associative_loglike,
    _run_compressed_kalman_loglike,
    _van_loan_kalman_step_dynamics,
    kalman_gp_associative_loglike,
    kalman_gp_dataset_loglike,
    kalman_gp_loglike,
    kalman_gp_marginal,
)
from ticktack.linear import LinearMarginal, stationary_cbm_gp_cov


def _fourth_order_central_fd(fn, x0: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """4th-order central finite difference gradient ``(-f+2 + 8f+1 - 8f-1 + f-2) / (12 h)``."""
    grad = np.zeros_like(x0, dtype=np.float64)
    for j in range(x0.size):
        e = np.zeros_like(x0, dtype=np.float64)
        e[j] = step
        grad[j] = (
            -fn(x0 + 2.0 * e) + 8.0 * fn(x0 + e) - 8.0 * fn(x0 - e) + fn(x0 - 2.0 * e)
        ) / (12.0 * step)
    return grad


def _brehm21_operators() -> dict[str, object]:
    """Return 22-box ``Brehm21`` operators, hemisphere indices, and linear ``‰/kg`` scales."""
    cbm = tt.load_preset("Brehm21")
    a_mat = np.asarray(cbm.matrix_A(), dtype=np.float64)
    b_vec = np.asarray(cbm.production_vector(), dtype=np.float64)
    alpha_u = float(tt.ALPHA_ATOMS_CM2_S_TO_KG_YR)
    b_rate = alpha_u * b_vec
    y_ss = np.asarray(cbm.steady_state_c14(q_std=1.76, alpha_unit=alpha_u), dtype=np.float64)
    trop_idx = np.asarray(cbm.topology.trop_box_indices, dtype=int)
    y_trop = float(np.sum(y_ss[trop_idx]))
    m_rel = np.asarray(cbm.relative_reservoir_masses(), dtype=np.float64)
    scale = 1000.0 / (y_trop * m_rel)
    nh_tp = cbm.box_index("Troposphere", hemisphere="north")
    sh_tp = cbm.box_index("Troposphere", hemisphere="south")
    surf_n = cbm.box_index("Surface Water", hemisphere="north")
    return {
        "cbm": cbm,
        "A": a_mat,
        "b": b_vec,
        "b_rate": b_rate,
        "alpha_u": alpha_u,
        "scale": scale,
        "nh_tp": nh_tp,
        "sh_tp": sh_tp,
        "surf_n": surf_n,
    }


def _scipy_mvn_oracle_loglike(
    a_mat: np.ndarray,
    b_rate: np.ndarray,
    kernel: tgk.Kernel,
    resid: np.ndarray,
    sigma: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    weights: np.ndarray,
    c_obs: np.ndarray,
    nuis_x: np.ndarray | None = None,
    nuis_mean: np.ndarray | None = None,
    nuis_root: np.ndarray | None = None,
) -> float:
    """Independent dense SciPy exact analytical double-integral Gaussian MVN oracle."""
    f_gp, q_sde, h_gp = tt_kalman._extract_markov_sde(kernel, "oracle")
    f_gp_np = np.asarray(f_gp, dtype=np.float64)
    q_sde_np = np.asarray(q_sde, dtype=np.float64)
    h_gp_np = np.asarray(h_gp, dtype=np.float64)
    n_boxes, d_gp = a_mat.shape[0], f_gp_np.shape[0]
    d_xi = n_boxes + d_gp
    f_joint = np.block(
        [[a_mat, np.outer(b_rate, h_gp_np)], [np.zeros((d_gp, n_boxes)), f_gp_np]]
    )
    q_joint = sla.block_diag(np.zeros((n_boxes, n_boxes)), q_sde_np)
    sig_inf = sla.solve_continuous_lyapunov(f_joint, -q_joint)
    sig_inf = 0.5 * (sig_inf + sig_inf.T)

    # Exact Phi_0(h) = exp(F h), Phi_1(h) = int_0^h exp(F t) dt,
    # Phi_2(h) = int_0^h int_0^u exp(F (u - v)) dv du via 3d x 3d block expm.
    eye_d = np.eye(d_xi, dtype=np.float64)
    z_d = np.zeros((d_xi, d_xi), dtype=np.float64)
    m_blk = np.block([[z_d, eye_d, z_d], [z_d, z_d, eye_d], [z_d, z_d, f_joint]])
    cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _phi(h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = round(h, 12)
        if key not in cache:
            em = sla.expm(m_blk * h)
            cache[key] = (em[2 * d_xi :, 2 * d_xi :], em[d_xi : 2 * d_xi, 2 * d_xi :], em[:d_xi, 2 * d_xi :])
        return cache[key]

    def _disjoint_int(a: float, b: float, c: float, d: float) -> np.ndarray:
        """Exact int_a^b int_c^d Cov(xi(u), xi(v)) dv du when a >= d (u >= v)."""
        _, p1_ab, _ = _phi(b - a)
        p0_gap, _, _ = _phi(a - d)
        _, p1_cd, _ = _phi(d - c)
        return p1_ab @ p0_gap @ p1_cd @ sig_inf

    def _sub_cov(c1: np.ndarray, s1: float, e1: float, c2: np.ndarray, s2: float, e2: float) -> float:
        p1, p2 = (e1 == s1), (e2 == s2)
        if p1 and p2:
            dt = s1 - s2
            cov_b = (_phi(dt)[0] @ sig_inf) if dt >= 0.0 else (sig_inf @ _phi(-dt)[0].T)
            return float(c1 @ cov_b[:n_boxes, :n_boxes] @ c2)
        if p1:
            pts = sorted({s2, e2} | ({s1} if s2 < s1 < e2 else set()))
            acc_m = np.zeros((d_xi, d_xi), dtype=np.float64)
            for a, b in zip(pts[:-1], pts[1:]):
                _, phi1, _ = _phi(b - a)
                if s1 >= b:
                    acc_m += _phi(s1 - b)[0] @ phi1 @ sig_inf
                else:
                    acc_m += sig_inf @ (_phi(a - s1)[0] @ phi1).T
            return float(c1 @ acc_m[:n_boxes, :n_boxes] @ c2) / (e2 - s2)
        if p2:
            return _sub_cov(c2, s2, e2, c1, s1, e1)
        pts = sorted({s1, e1, s2, e2})
        i1 = [(a, b) for a, b in zip(pts[:-1], pts[1:]) if a >= s1 - 1e-12 and b <= e1 + 1e-12]
        i2 = [(c, d) for c, d in zip(pts[:-1], pts[1:]) if c >= s2 - 1e-12 and d <= e2 + 1e-12]
        acc_m = np.zeros((d_xi, d_xi), dtype=np.float64)
        for a, b in i1:
            for c, d in i2:
                if abs(a - c) <= 1e-12 and abs(b - d) <= 1e-12:
                    t_sq = _phi(b - a)[2] @ sig_inf
                    acc_m += t_sq + t_sq.T
                elif a >= d - 1e-12:
                    acc_m += _disjoint_int(a, b, c, d)
                else:
                    acc_m += _disjoint_int(c, d, a, b).T
        return float(c1 @ acc_m[:n_boxes, :n_boxes] @ c2) / ((e1 - s1) * (e2 - s2))

    n_obs = starts.shape[0]
    k_mat = np.zeros((n_obs, n_obs), dtype=np.float64)
    for i in range(n_obs):
        mi = np.flatnonzero(weights[i] > 0.0)
        for j in range(i, n_obs):
            mj = np.flatnonzero(weights[j] > 0.0)
            acc = 0.0
            for a_i in mi:
                for b_j in mj:
                    acc += (
                        weights[i, a_i]
                        * weights[j, b_j]
                        * _sub_cov(
                            c_obs[i],
                            float(starts[i, a_i]),
                            float(ends[i, a_i]),
                            c_obs[j],
                            float(starts[j, b_j]),
                            float(ends[j, b_j]),
                        )
                    )
            k_mat[i, j] = k_mat[j, i] = acc

    cov = k_mat + np.diag(sigma**2)
    r_eff = resid.copy()
    if nuis_x is not None and nuis_root is not None:
        u_mat = nuis_x @ nuis_root
        cov = cov + u_mat @ u_mat.T
        if nuis_mean is not None:
            r_eff = r_eff - nuis_x @ nuis_mean
    chol = sla.cholesky(0.5 * (cov + cov.T), lower=True)
    alpha = sla.solve_triangular(chol, r_eff, lower=True)
    return float(
        -0.5 * (n_obs * math.log(2.0 * math.pi) + 2.0 * np.sum(np.log(np.diag(chol))) + np.dot(alpha, alpha))
    )


def _build_brehm21_dedup_fixture() -> dict[str, object]:
    """22-box ``Brehm21`` fixture with 3 channels, shared footprints, negative scales, and 13 yr gap."""
    op = _brehm21_operators()
    scale = op["scale"]
    nh_tp, sh_tp, surf_n = op["nh_tp"], op["sh_tp"], op["surf_n"]

    # Obs 0, 1, 2 share identical footprint [0.25, 0.50] + [0.75, 1.00]:
    # obs 0 & 1 share NH channel (positive & negative scales -> 1 shared track!);
    # obs 2 uses SH channel (separate track); obs 3 is multi-year; obs 4 is point;
    # obs 5 & 6 sit after a 13-yr gap [5.0, 18.0] on a shared ocean+NH channel;
    # obs 7 is an all-zero readout row sharing obs 0's footprint.
    starts = np.array(
        [
            [0.25, 0.75],
            [0.25, 0.75],
            [0.25, 0.75],
            [0.25, 4.25],
            [1.00, 1.00],
            [18.00, 18.25],
            [18.00, 18.25],
            [0.25, 0.75],
        ],
        dtype=np.float64,
    )
    ends = np.array(
        [
            [0.50, 1.00],
            [0.50, 1.00],
            [0.50, 1.00],
            [1.00, 5.00],
            [1.00, 1.00],
            [18.25, 19.00],
            [18.25, 19.00],
            [0.50, 1.00],
        ],
        dtype=np.float64,
    )
    weights = np.array(
        [
            [0.35, 0.65],
            [0.35, 0.65],
            [0.35, 0.65],
            [0.40, 0.60],
            [1.00, 0.00],
            [0.25, 0.75],
            [0.25, 0.75],
            [0.35, 0.65],
        ],
        dtype=np.float64,
    )
    n_obs = starts.shape[0]
    c_obs = np.zeros((n_obs, 22), dtype=np.float64)
    c_obs[0, nh_tp] = 1.0 * scale[nh_tp]
    c_obs[1, nh_tp] = -0.8 * scale[nh_tp]
    c_obs[2, sh_tp] = 1.15 * scale[sh_tp]
    c_obs[3, nh_tp] = 0.9 * scale[nh_tp]
    c_obs[4, nh_tp] = 1.0 * scale[nh_tp]
    c_obs[5, surf_n] = 0.75 * scale[surf_n]
    c_obs[5, nh_tp] = 0.25 * scale[nh_tp]
    c_obs[6, surf_n] = -0.9 * scale[surf_n]
    c_obs[6, nh_tp] = -0.3 * scale[nh_tp]
    # c_obs[7] stays all-zero!

    rng = np.random.default_rng(20261129)
    resid = rng.normal(1.8, 2.3, size=n_obs)
    sigma = np.array([0.8, 1.4, 1.1, 0.9, 0.6, 1.2, 0.7, 1.3], dtype=np.float64)
    nuis_x = np.column_stack(
        [
            np.ones(n_obs, dtype=np.float64),
            np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5], dtype=np.float64),
            np.array([0.0, 1.0, 0.0, -0.5, 0.2, 1.0, -0.3, 0.0], dtype=np.float64),
        ]
    )
    nuis_mean = np.array([-4.5, 0.6, -0.25], dtype=np.float64)
    nuis_root = np.array(
        [[90.0, 0.0, 0.0], [1.4, 1.7, 0.0], [-0.4, 0.3, 1.1]], dtype=np.float64
    )
    return {
        **op,
        "dt": 0.25,
        "starts": starts,
        "ends": ends,
        "weights": weights,
        "windows_3d": np.stack([starts, ends, weights], axis=-1),
        "c_obs": c_obs,
        "resid": resid,
        "sigma": sigma,
        "nuis_x": nuis_x,
        "nuis_mean": nuis_mean,
        "nuis_root": nuis_root,
    }


# =============================================================================
# 1. Surface, Zero-"Any" Invariant, & Block-Triangular / Rank-2 Algebra Parity
# =============================================================================


def test_public_export_zero_any_and_block_algebra_parity() -> None:
    """Verify ``__all__``, zero ``Any`` invariant, and exact block-triangular / rank-2 algebra."""
    assert "kalman_gp_associative_loglike" in tt_kalman.__all__
    assert "Any" not in inspect.getsource(tt_kalman)

    rng = np.random.default_rng(42)
    n_tr, d_xi, r_ch, p_nuis = 4, 24, 3, 3
    kp = jnp.asarray([1.0, 0.0, 1.0, 1.0], dtype=jnp.float64)
    w_ch = jnp.asarray(rng.normal(0.0, 0.4, size=(n_tr, r_ch)), dtype=jnp.float64)
    phi_xi = jnp.asarray(rng.normal(0.0, 0.35, size=(d_xi, d_xi)), dtype=jnp.float64)
    sig_xi_r = rng.normal(0.0, 0.2, size=(d_xi, d_xi))
    sig_xi = jnp.asarray(sig_xi_r @ sig_xi_r.T + 1e-2 * np.eye(d_xi), dtype=jnp.float64)
    phi_s_xi = jnp.asarray(rng.normal(0.0, 0.25, size=(r_ch, d_xi)), dtype=jnp.float64)
    sig_ss_r = rng.normal(0.0, 0.15, size=(r_ch, r_ch))
    sig_ss = jnp.asarray(sig_ss_r @ sig_ss_r.T + 1e-2 * np.eye(r_ch), dtype=jnp.float64)
    sig_s_xi = jnp.asarray(rng.normal(0.0, 0.1, size=(r_ch, d_xi)), dtype=jnp.float64)
    dyn = tt_kalman._KalmanStepDynamics(
        phi_xi=phi_xi, sig_xi=sig_xi, phi_s_xi=phi_s_xi, sig_ss=sig_ss,
        sig_s_xi=sig_s_xi, f_joint=jnp.zeros((d_xi, d_xi)), q_joint=jnp.zeros((d_xi, d_xi)),
        obs_channels=jnp.eye(r_ch, d_xi, dtype=jnp.float64),
    )
    phi_dense, sig_dense = tt_kalman._assemble_step_matrices(n_tr, kp, w_ch, dyn)

    d_st = n_tr + d_xi
    mean = jnp.asarray(rng.normal(size=(d_st,)), dtype=jnp.float64)
    cov_r = rng.normal(size=(d_st, d_st))
    cov = jnp.asarray(cov_r @ cov_r.T, dtype=jnp.float64)
    m_extra = jnp.asarray(rng.normal(size=(d_st, p_nuis)), dtype=jnp.float64)

    m_blk, p_blk, mx_blk = _block_predict((mean, cov, m_extra), kp, w_ch, dyn)
    p_ref = phi_dense @ cov @ phi_dense.T + sig_dense
    np.testing.assert_allclose(m_blk, phi_dense @ mean, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(p_blk, 0.5 * (p_ref + p_ref.T), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(mx_blk, phi_dense @ m_extra, rtol=1e-13, atol=1e-13)

    lam = jnp.asarray(rng.normal(size=(d_st,)), dtype=jnp.float64)
    cap_r = rng.normal(size=(d_st, d_st))
    cap = jnp.asarray(0.5 * (cap_r + cap_r.T), dtype=jnp.float64)
    lam_x = jnp.asarray(rng.normal(size=(d_st, p_nuis)), dtype=jnp.float64)
    lam_p, cap_p, lx_p = _block_adjoint_pullback((lam, cap, lam_x), kp, w_ch, dyn)
    cap_ref = phi_dense.T @ cap @ phi_dense
    np.testing.assert_allclose(lam_p, phi_dense.T @ lam, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(cap_p, 0.5 * (cap_ref + cap_ref.T), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(lx_p, phi_dense.T @ lam_x, rtol=1e-13, atol=1e-13)

    # Rank-2 Joseph scalar update vs dense (I - k h^T) P (I - k h^T)^T + r k k^T
    h_vec = jnp.asarray(rng.normal(size=(d_st,)), dtype=jnp.float64)
    r_var = jnp.asarray(1.37, dtype=jnp.float64)
    extra_cols = jnp.asarray(rng.normal(size=(d_st + 1, p_nuis)), dtype=jnp.float64)
    upd = _joseph_scalar_update(
        mean, cov, h_vec, jnp.asarray(-2.4), r_var, jnp.asarray(True), extra_cols
    )
    ph = cov @ h_vec
    k_ref = ph / (jnp.dot(h_vec, ph) + r_var)
    i_kh = jnp.eye(d_st, dtype=jnp.float64) - jnp.outer(k_ref, h_vec)
    cov_ref = i_kh @ cov @ i_kh.T + r_var * jnp.outer(k_ref, k_ref)
    np.testing.assert_allclose(upd.cov, 0.5 * (cov_ref + cov_ref.T), rtol=1e-13, atol=1e-13)


# =============================================================================
# 2. Channel Compression, Track Dedup, Auto-Projection, & 22-Box Oracle Parity
# =============================================================================


def test_brehm21_channel_compression_dedup_and_three_way_oracle_parity() -> None:
    """Verify 3-channel compression, track deduplication, and 3-way parity on 22-box Brehm21."""
    fx = _build_brehm21_dedup_fixture()
    kernel = tgq.Matern32(scale=12.0, sigma=0.4) + tgq.SHO(
        omega=2.0 * math.pi / 11.0, quality=3.5, sigma=0.2
    )
    ch = _compress_obs_channels(fx["c_obs"].shape[0], 22, obs_matrix=fx["c_obs"])
    assert ch.c_chan.shape == (3, 22)
    assert ch.obs_chan is not None
    # Obs 0 and 1 share channel with opposite signs; obs 5 and 6 share mixed channel; obs 7 has 0 scale
    assert ch.obs_chan[0] == ch.obs_chan[1]
    assert float(ch.c_scales[0]) > 0.0 and float(ch.c_scales[1]) < 0.0
    assert ch.obs_chan[5] == ch.obs_chan[6]
    assert float(ch.c_scales[7]) == 0.0

    # Signature deduplication strictly reduces track count:
    # At [0.25, 1.0]: obs 0, 1, 7 (chan 0 = NH, identical footprint; obs 7 has scale 0) share 1 track,
    # obs 2 (chan SH) and obs 3 (multi-year) take 2 tracks -> 3 tracks instead of 5;
    # obs 5 & 6 also share 1 track at [18, 19].
    comp = _build_compressed_kalman_schedule(
        (fx["starts"], fx["ends"], fx["weights"]),
        ch,
        jnp.square(jnp.asarray(fx["sigma"])),
        fx["dt"],
    )
    raw_tracks = _assign_kalman_tracks(
        (0.25, round((19.0 - 0.25) / 0.25) + 1),
        fx["starts"],
        fx["ends"],
        fx["weights"],
        fx["dt"],
        obs_chan=None,
    )
    dedup_tracks = _assign_kalman_tracks(
        (0.25, round((19.0 - 0.25) / 0.25) + 1),
        fx["starts"],
        fx["ends"],
        fx["weights"],
        fx["dt"],
        obs_chan=ch.obs_chan,
    )
    assert raw_tracks.n_tracks == 5
    assert comp.n_tracks == dedup_tracks.n_tracks == 3
    assert dedup_tracks.obs_track[0] == dedup_tracks.obs_track[1]
    assert dedup_tracks.obs_track[5] == dedup_tracks.obs_track[6]

    # Verify scale-free channel deduplication (1e-200 without underflow, 1e-12 kept separate, 1e-16 merged)
    c_tiny = np.array([[1e-200, 0.0, 0.0], [-2e-200, 0.0, 0.0], [0.0, 3e-200, 0.0]], dtype=np.float64)
    ch_tiny = _compress_obs_channels(3, 3, obs_matrix=c_tiny)
    assert ch_tiny.c_chan.shape == (2, 3)
    np.testing.assert_allclose(np.asarray(ch_tiny.c_scales), [1e-200, -2e-200, 3e-200], rtol=1e-14)
    c_near = np.array(
        [[1.0, 0.0, 0.0], [1.0, 1e-16, 0.0], [1.0, 1e-12, 0.0]], dtype=np.float64
    )
    ch_near = _compress_obs_channels(3, 3, obs_matrix=c_near)
    assert ch_near.obs_chan is not None
    assert ch_near.obs_chan[0] == ch_near.obs_chan[1]
    assert ch_near.obs_chan[2] != ch_near.obs_chan[0]

    nuis_lm = LinearMarginal(
        design=jnp.asarray(fx["nuis_x"]),
        prior_mean=jnp.asarray(fx["nuis_mean"]),
        prior_root=jnp.asarray(fx["nuis_root"]),
    )
    res_marg = kalman_gp_marginal(
        fx["A"], fx["b"], kernel, fx["resid"], fx["sigma"],
        fx["starts"], fx["ends"], fx["weights"],
        dt=fx["dt"], alpha_unit=fx["alpha_u"], obs_matrix=fx["c_obs"],
        nuisance_design=fx["nuis_x"], nuisance_prior_mean=fx["nuis_mean"],
        nuisance_prior_root=fx["nuis_root"],
    )
    ll_seq = float(
        kalman_gp_loglike(
            fx["A"], fx["b_rate"], kernel, fx["resid"], fx["sigma"],
            fx["windows_3d"], dt=fx["dt"], obs_matrix=fx["c_obs"], nuisance=nuis_lm,
        )
    )
    ll_assoc = float(
        kalman_gp_associative_loglike(
            fx["A"], fx["b_rate"], kernel, fx["resid"], fx["sigma"],
            fx["windows_3d"], dt=fx["dt"], obs_matrix=fx["c_obs"], nuisance=nuis_lm,
        )
    )
    ll_oracle = _scipy_mvn_oracle_loglike(
        fx["A"], fx["b_rate"], kernel, fx["resid"], fx["sigma"],
        fx["starts"], fx["ends"], fx["weights"], fx["c_obs"],
        fx["nuis_x"], fx["nuis_mean"], fx["nuis_root"],
    )
    np.testing.assert_allclose(float(res_marg.loglike), ll_oracle, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(ll_seq, ll_oracle, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(ll_assoc, ll_oracle, rtol=1e-11, atol=1e-10)
    assert abs(ll_assoc - ll_seq) < 1e-10

    # Verify compressed Van Loan shape (3 channels, not 22 boxes) and auto-projection from raw dynamics
    f_gp, q_sde, h_gp = tt_kalman._extract_markov_sde(kernel, "test")
    dyn_comp = _van_loan_kalman_step_dynamics(
        jnp.asarray(fx["A"]), jnp.asarray(fx["b_rate"]), f_gp, q_sde, h_gp,
        fx["dt"], has_tracks=True, obs_channels=ch.c_chan,
    )
    assert dyn_comp.phi_s_xi.shape == (3, 22 + f_gp.shape[0])
    dyn_raw = _van_loan_kalman_step_dynamics(
        jnp.asarray(fx["A"]), jnp.asarray(fx["b_rate"]), f_gp, q_sde, h_gp,
        fx["dt"], has_tracks=True, obs_channels=None,
    )
    assert dyn_raw.phi_s_xi.shape == (22, 22 + f_gp.shape[0])
    _, _, sig_inf = stationary_cbm_gp_cov(
        fx["A"], fx["b_rate"], kernel, return_full_state=True
    )
    nuis_spec = _prepare_kalman_nuisance(
        jnp.asarray(fx["resid"]), fx["nuis_x"], fx["nuis_mean"], None, fx["nuis_root"]
    )
    ll_seq_raw = float(_run_compressed_kalman_loglike(comp, dyn_raw, sig_inf, nuis_spec))
    ll_assoc_raw = float(_run_compressed_associative_loglike(comp, dyn_raw, sig_inf, nuis_spec))
    np.testing.assert_allclose(ll_seq_raw, ll_seq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ll_assoc_raw, ll_assoc, rtol=1e-12, atol=1e-12)


def test_auto_projection_when_r_ch_equals_n_boxes_and_traced_obs_matrix() -> None:
    """Verify ``_project_dynamics_channels`` projects non-identity ``r_ch == n_boxes`` and traced ``C_obs``."""
    a_mat = np.array(
        [[-0.22, 0.06, 0.01], [0.09, -0.17, 0.02], [0.01, 0.04, -0.05]], dtype=np.float64
    )
    b_rate = np.array([1.2, 0.3, 0.0], dtype=np.float64)
    kernel = tgq.Matern32(scale=5.0, sigma=0.7)
    # 3 distinct non-axis-aligned directions (r_ch == 3 == n_boxes)
    c_obs = np.array(
        [[1.0, 0.3, 0.0], [0.0, 1.0, -0.4], [0.2, 0.0, 0.9], [1.0, 0.3, 0.0]], dtype=np.float64
    )
    starts = np.array([[0.0], [0.5], [1.0], [2.0]], dtype=np.float64)
    ends = np.array([[1.0], [1.5], [2.0], [3.0]], dtype=np.float64)
    weights = np.ones((4, 1), dtype=np.float64)
    resid = np.array([0.8, -1.2, 0.5, -0.4], dtype=np.float64)
    sigma = np.array([0.7, 0.9, 0.6, 0.8], dtype=np.float64)

    t_grid = np.arange(0.0, 3.0 + 1e-9, 0.5)
    sched = _build_seasonal_kalman_schedule(t_grid, starts, ends, weights, c_obs, 0.5)
    assert sched.c_chan.shape == (3, 3)
    f_gp, q_sde, h_gp = tt_kalman._extract_markov_sde(kernel, "test")
    dyn_raw = _van_loan_kalman_step_dynamics(
        jnp.asarray(a_mat), jnp.asarray(b_rate), f_gp, q_sde, h_gp, 0.5, has_tracks=True
    )
    dyn_proj = _project_dynamics_channels(dyn_raw, sched.c_chan)
    assert dyn_proj.obs_channels is not None
    np.testing.assert_allclose(
        dyn_proj.phi_s_xi, sched.c_chan @ dyn_raw.phi_s_xi, rtol=1e-14, atol=1e-14
    )
    phi_0, _ = _build_kalman_step_matrices(jnp.int32(0), sched, dyn_raw)
    assert phi_0.shape == (sched.n_tracks + 5, sched.n_tracks + 5)

    # Guard: already-projected dynamics with mismatched channel direction or rank must raise ValueError
    c_alt_same_rank = jnp.array([[0.0, 1.0, 0.0]], dtype=jnp.float64)
    c_nh_only = jnp.array([[1.0, 0.0, 0.0]], dtype=jnp.float64)
    dyn_nh = _van_loan_kalman_step_dynamics(
        jnp.asarray(a_mat), jnp.asarray(b_rate), f_gp, q_sde, h_gp,
        0.5, has_tracks=True, obs_channels=c_nh_only,
    )
    with pytest.raises(ValueError, match="does not match"):
        _project_dynamics_channels(dyn_nh, c_alt_same_rank)
    with pytest.raises(ValueError, match="does not match"):
        _project_dynamics_channels(dyn_nh, sched.c_chan)

    # Traced obs_matrix fallback inside jax.grad must produce exact finite gradients
    win_2d = np.column_stack([starts[:, 0], ends[:, 0]])

    def _traced_c_obj(scale_val: jax.Array) -> jax.Array:
        return kalman_gp_associative_loglike(
            a_mat, b_rate, kernel, resid, sigma, win_2d,
            dt=0.5, obs_matrix=jnp.asarray(c_obs) * scale_val,
        )

    v_tr, g_tr = jax.value_and_grad(_traced_c_obj)(jnp.asarray(1.3, dtype=jnp.float64))
    g_fd = _fourth_order_central_fd(lambda s: float(_traced_c_obj(jnp.asarray(s[0]))), np.array([1.3]))
    assert math.isfinite(float(v_tr))
    np.testing.assert_allclose(float(g_tr), float(g_fd[0]), rtol=1e-7, atol=1e-8)


def test_kalman_gp_dataset_loglike_cbm_grad_keeps_channel_compression() -> None:
    """Verify ``kalman_gp_dataset_loglike`` compresses ``r_ch <= 2`` even under CBM ``jax.grad``."""
    cbm = tt.load_preset("Brehm21", kind="balanced")
    model = tt.RadiocarbonModel(cbm, tt.SteadyProduction(1.76))
    s_nh = tt.TreeRingSeries(
        years=[770.0, 771.0, 772.0],
        d14c=[-14.0, -13.5, -1.2],
        sigma_d14c=[1.0, 1.1, 0.9],
        hemisphere="north",
        seasonal_weights="may-september",
    )
    s_sh = tt.TreeRingSeries(
        years=[770.0, 771.0, 772.0],
        d14c=[-17.5, -17.0, -5.8],
        sigma_d14c=[1.2, 1.0, 1.1],
        hemisphere="south",
        seasonal_weights="november-march",
    )
    ds = tt.Dataset([s_nh, s_sh])
    kern = tgq.Matern32(scale=4.0, sigma=0.5)

    def _loss(log_rates_free: jax.Array) -> jax.Array:
        cbm_new = eqx.tree_at(lambda c: c.log_rates_free, cbm, log_rates_free)
        mod_new = eqx.tree_at(lambda m: m.cbm, model, cbm_new)
        inp = tt_kalman._prepare_dataset_kalman_inputs(mod_new, ds, 1.0 / 12.0, "hierarchical", 200.0, 1.5)
        assert inp.channels.c_chan.shape == (2, 22)
        return kalman_gp_dataset_loglike(mod_new, ds, kern, dt=1.0 / 12.0)

    val, grad = jax.value_and_grad(_loss)(cbm.log_rates_free)
    assert math.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grad)))
    # Verify exact AD vs 4th-order central FD along a non-zero directional perturbation of log_rates_free
    rng_dir = np.random.default_rng(20261130)
    v_dir = rng_dir.standard_normal(cbm.log_rates_free.shape)
    v_dir = v_dir / np.linalg.norm(v_dir)
    dir_ad = float(np.dot(np.asarray(grad), v_dir))
    assert abs(dir_ad) > 1e-3
    dir_fd = float(
        _fourth_order_central_fd(
            lambda eps: float(_loss(cbm.log_rates_free + eps[0] * jnp.asarray(v_dir))),
            np.array([0.0], dtype=np.float64),
            step=1e-3,
        )[0]
    )
    np.testing.assert_allclose(dir_ad, dir_fd, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("function", [kalman_gp_dataset_loglike, tt_kalman.kalman_gp_dataset])
def test_dataset_functions_keep_channel_compression_under_jit(function, monkeypatch) -> None:
    """``jax.jit`` uses the eager number of readout channels, with the same values and gradients."""
    cbm = tt.load_preset("Brehm21", chart="balanced")
    model = tt.RadiocarbonModel(cbm, tt.SteadyProduction(1.76))
    ds = tt.Dataset([
        tt.TreeRingSeries(
            years=[770.0, 771.0, 772.0], d14c=[-14.0, -13.5, -1.2], sigma_d14c=[1.0, 1.1, 0.9],
            hemisphere=hemisphere, seasonal_weights=season,
        )
        for hemisphere, season in (("north", "may-september"), ("south", "november-march"))
    ])
    rng = np.random.default_rng(20261223)
    direction = rng.standard_normal(cbm.log_rates_free.shape)
    direction = jnp.asarray(direction / np.linalg.norm(direction))

    def loglike(x: jax.Array) -> jax.Array:
        """``x`` is (kernel sigma, kernel scale, step along ``direction`` in the box rates)."""
        rates = cbm.log_rates_free + x[2] * direction
        varied = eqx.tree_at(lambda m: m.cbm.log_rates_free, model, rates)
        out = function(varied, ds, tgq.Matern32(sigma=x[0], scale=x[1]), dt=1.0 / 12.0)
        return out if function is kalman_gp_dataset_loglike else out.loglike

    channels = []
    compress = tt_kalman._compress_obs_channels

    def spy(*args, **kwargs):
        out = compress(*args, **kwargs)
        channels.append(out.c_chan.shape[0])
        return out

    monkeypatch.setattr(tt_kalman, "_compress_obs_channels", spy)
    x0 = jnp.asarray([0.5, 4.0, 0.0])
    eager_value = loglike(x0)
    jit_value, jit_grad = jax.jit(jax.value_and_grad(loglike))(x0)

    assert channels == [2, 2]  # one per hemisphere, eagerly and under jit
    np.testing.assert_allclose(jit_value, eager_value, rtol=1e-11)
    fd = _fourth_order_central_fd(lambda x: float(jax.jit(loglike)(jnp.asarray(x))), np.asarray(x0))
    assert np.all(np.abs(fd) > 1e-3)
    np.testing.assert_allclose(jit_grad, fd, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize(
    ("function", "readout"),
    [
        (kalman_gp_loglike, "obs_matrix"),
        (kalman_gp_associative_loglike, "obs_matrix"),
        (kalman_gp_marginal, "obs_matrix"),
        (kalman_gp_marginal, "box_indices"),
    ],
)
def test_array_functions_keep_channel_compression_under_jit(function, readout, monkeypatch) -> None:
    """A concrete readout stays compressed under ``jax.jit``; a traced ``obs_matrix`` does not."""
    a_mat = np.array([[-0.3, 0.2], [0.3, -0.2001]])
    b_rate = np.array([0.7, 0.3])
    times = np.arange(1.0, 7.0)
    resid = np.array([0.4, -0.2, 0.1, 0.5, -0.3, 0.2])
    matrix = np.tile([0.0, 2.0], (times.size, 1))
    fixed = {"obs_matrix": matrix} if readout == "obs_matrix" else {"box_indices": [1] * 6}

    def loglike(x: jax.Array, **kwargs) -> jax.Array:
        kernel = tgq.Matern32(sigma=x[0], scale=x[1])
        out = function(a_mat, b_rate, kernel, resid, 0.5, times, dt=0.5, **kwargs)
        return out.loglike if function is kalman_gp_marginal else out

    channels = []
    compress = tt_kalman._compress_obs_channels

    def spy(*args, **kwargs):
        out = compress(*args, **kwargs)
        channels.append(out.c_chan.shape[0])
        return out

    monkeypatch.setattr(tt_kalman, "_compress_obs_channels", spy)
    x0 = jnp.asarray([0.5, 4.0])
    jitted = jax.jit(jax.value_and_grad(lambda x: loglike(x, **fixed)))
    eager_value = loglike(x0, **fixed)
    jit_value, jit_grad = jitted(x0)

    assert channels == [1, 1]  # identical rows, eagerly and under jit
    np.testing.assert_allclose(jit_value, eager_value, rtol=1e-11)
    fd = _fourth_order_central_fd(lambda x: float(jitted(jnp.asarray(x))[0]), np.asarray(x0))
    assert np.all(np.abs(fd) > 1e-3)
    np.testing.assert_allclose(jit_grad, fd, rtol=1e-7, atol=1e-8)

    if readout == "box_indices":
        return
    channels.clear()
    scaled = jax.jit(jax.value_and_grad(lambda g: loglike(x0, obs_matrix=g * jnp.asarray(matrix))))
    value, grad = scaled(1.0)
    assert channels == [times.size]  # traced values cannot be compared, so no compression
    np.testing.assert_allclose(value, eager_value, rtol=1e-11)
    fd_gain = _fourth_order_central_fd(lambda g: float(scaled(g[0])[0]), np.ones(1))
    assert abs(fd_gain[0]) > 1e-3
    np.testing.assert_allclose(grad, fd_gain[0], rtol=1e-7, atol=1e-8)


# =============================================================================
# 3. Associative Scan Edge Cases, 55,000-yr Gap, Scale Invariance, & FD4 Grad
# =============================================================================


def test_associative_loglike_edge_cases_gaps_scale_invariance_and_fd4_grad() -> None:
    """Verify ``kalman_gp_associative_loglike`` across all edge cases, 55 kyr gaps, and AD."""
    fx = _build_brehm21_dedup_fixture()
    kern = tgq.Matern32(scale=12.0, sigma=0.4) + tgq.SHO(
        omega=2.0 * math.pi / 11.0, quality=3.5, sigma=0.2
    )
    nuis_lm = LinearMarginal(
        design=jnp.asarray(fx["nuis_x"]),
        prior_mean=jnp.asarray(fx["nuis_mean"]),
        prior_root=jnp.asarray(fx["nuis_root"]),
    )

    # 3a. p_nuis == 0 on 22-box Brehm21 (with tracks + 13 yr gap + padded chunk)
    ll_seq_0 = float(
        kalman_gp_loglike(
            fx["A"], fx["b_rate"], kern, fx["resid"], fx["sigma"],
            fx["windows_3d"], dt=fx["dt"], obs_matrix=fx["c_obs"],
        )
    )
    ll_ass_0 = float(
        kalman_gp_associative_loglike(
            fx["A"], fx["b_rate"], kern, fx["resid"], fx["sigma"],
            fx["windows_3d"], dt=fx["dt"], obs_matrix=fx["c_obs"],
        )
    )
    assert abs(ll_ass_0 - ll_seq_0) < 1e-10

    # 3b. n_steps == 0 (simultaneous point observations at a single epoch, p_nuis == 0 and > 0)
    win_pt0 = np.array([774.5, 774.5, 774.5], dtype=np.float64)
    c_pt0 = fx["c_obs"][:3]
    r_pt0, s_pt0 = fx["resid"][:3], fx["sigma"][:3]
    nuis_pt0 = LinearMarginal(
        design=jnp.asarray(fx["nuis_x"][:3, :2]),
        prior_mean=jnp.asarray(fx["nuis_mean"][:2]),
        prior_root=jnp.asarray(fx["nuis_root"][:2, :2]),
    )
    for n_opt in (None, nuis_pt0):
        v_s = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, r_pt0, s_pt0, win_pt0, obs_matrix=c_pt0, nuisance=n_opt))
        v_a = float(kalman_gp_associative_loglike(fx["A"], fx["b_rate"], kern, r_pt0, s_pt0, win_pt0, obs_matrix=c_pt0, nuisance=n_opt))
        assert abs(v_a - v_s) < 1e-11

    # 3c. n_tracks == 0 (point-only across a 55,000 yr Smith-squared gap!)
    win_55k = np.array([-53050.0, -53049.0, 1950.0, 1950.5], dtype=np.float64)
    c_55k = fx["c_obs"][:4]
    r_55k, s_55k = fx["resid"][:4], fx["sigma"][:4]
    v_55k_seq = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, r_55k, s_55k, win_55k, obs_matrix=c_55k))
    v_55k_ass = float(kalman_gp_associative_loglike(fx["A"], fx["b_rate"], kern, r_55k, s_55k, win_55k, obs_matrix=c_55k))
    assert abs(v_55k_ass - v_55k_seq) < 1e-10

    # 3d. n_tracks > 0 with 55,000 yr gap + multi-chunk (> 256 active steps)
    win_blk_55k = np.array(
        [[-53050.0, -53040.0], [-53040.0, -53030.0], [1900.0, 1910.0], [1910.0, 1920.0]],
        dtype=np.float64,
    )
    v_b55_seq = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, r_55k, s_55k, win_blk_55k, dt=1.0, obs_matrix=c_55k))
    v_b55_ass = float(kalman_gp_associative_loglike(fx["A"], fx["b_rate"], kern, r_55k, s_55k, win_blk_55k, dt=1.0, obs_matrix=c_55k))
    assert abs(v_b55_ass - v_b55_seq) < 1e-10

    # Multi-chunk (> 256 steps) active seasonal span
    s_mc = np.arange(0.0, 70.0, 5.0)
    win_mc = np.column_stack([s_mc, s_mc + 5.0])
    r_mc = np.sin(np.arange(s_mc.size) * 0.7) * 2.0
    sig_mc = np.full(s_mc.size, 0.9, dtype=np.float64)
    c_mc = np.tile(fx["c_obs"][0:1], (s_mc.size, 1))
    v_mc_seq = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, r_mc, sig_mc, win_mc, dt=0.25, obs_matrix=c_mc))
    v_mc_ass = float(kalman_gp_associative_loglike(fx["A"], fx["b_rate"], kern, r_mc, sig_mc, win_mc, dt=0.25, obs_matrix=c_mc))
    assert abs(v_mc_ass - v_mc_seq) < 1e-10

    # 3e. 16-decade (1e-12 to 1e4) scale invariance (b_rate * s, c_obs / s) + FD4 jax.grad parity
    def _eval_assoc(theta: jax.Array, extra_scale: float = 1.0) -> jax.Array:
        k_th = tgq.Matern32(scale=jnp.exp(theta[1]), sigma=jnp.exp(theta[0])) + tgq.SHO(
            omega=2.0 * math.pi / 11.0, quality=3.5, sigma=0.2
        )
        return kalman_gp_associative_loglike(
            fx["A"], fx["b_rate"] * extra_scale, k_th, fx["resid"], fx["sigma"],
            fx["windows_3d"], dt=fx["dt"], obs_matrix=fx["c_obs"] / extra_scale, nuisance=nuis_lm,
        )

    th0 = jnp.array([math.log(0.4), math.log(12.0)], dtype=jnp.float64)
    v_base, g_base = jax.value_and_grad(_eval_assoc)(th0, 1.0)
    for sc in (1.0e-12, 1.0e-4, 1.0e4):
        v_sc, g_sc = jax.value_and_grad(_eval_assoc)(th0, sc)
        np.testing.assert_allclose(float(v_sc), float(v_base), rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(np.asarray(g_sc), np.asarray(g_base), rtol=1e-8, atol=1e-8)

    g_fd4 = _fourth_order_central_fd(lambda t: float(_eval_assoc(jnp.asarray(t), 1.0)), np.asarray(th0))
    np.testing.assert_allclose(np.asarray(g_base), g_fd4, rtol=1e-7, atol=1e-8)

    # 3f. Validation guards on kalman_gp_associative_loglike
    with pytest.raises(ValueError, match="Markov / quasisep"):
        kalman_gp_associative_loglike(
            fx["A"], fx["b_rate"], tgk.ExpSquared(3.0), fx["resid"][:2], 1.0, np.array([[0.0, 1.0], [2.0, 3.0]])
        )
    with pytest.raises(ValueError, match="windows must have shape"):
        kalman_gp_associative_loglike(
            fx["A"], fx["b_rate"], kern, fx["resid"][:2], 1.0, np.zeros((2, 3))
        )
    with pytest.raises(ValueError, match="LinearMarginal"):
        kalman_gp_associative_loglike(
            fx["A"], fx["b_rate"], kern, fx["resid"][:2], 1.0, np.array([[0.0, 1.0], [2.0, 3.0]]),
            nuisance="bad",  # type: ignore[arg-type]
        )


# =============================================================================
# 4. Ragged Unpadded Sequence Windows Parity & ``sub_weights`` Support
# =============================================================================


def test_ragged_unpadded_windows_parity_and_dataset_sub_weights() -> None:
    """Verify ragged Python sequence windows match padded 3D arrays without padding overhead."""
    fx = _build_brehm21_dedup_fixture()
    kern = tgq.Matern32(scale=9.0, sigma=0.45)

    # Heterogeneous row lengths: m_i = 3, 1 (1D [s, e]), 2 (equal weights), 4, 1 (point)
    ragged_seq = [
        np.array([[0.0, 0.25, 0.2], [0.25, 0.5, 0.5], [0.75, 1.0, 0.3]], dtype=np.float64),
        np.array([1.0, 2.0], dtype=np.float64),
        np.array([[2.0, 2.5], [2.5, 3.0]], dtype=np.float64),
        np.array(
            [[10.0, 10.5, 0.25], [11.0, 11.5, 0.25], [12.0, 12.5, 0.25], [13.0, 13.5, 0.25]],
            dtype=np.float64,
        ),
        np.array([[14.0, 14.0, 1.0]], dtype=np.float64),
    ]
    # Construct equivalent rectangular padded (5, 4, 3) array
    padded = np.zeros((5, 4, 3), dtype=np.float64)
    padded[0, :3] = ragged_seq[0]
    padded[0, 3] = [0.75, 1.0, 0.0]
    padded[1, 0] = [1.0, 2.0, 1.0]
    padded[1, 1:] = [1.0, 2.0, 0.0]
    padded[2, :2] = [[2.0, 2.5, 0.5], [2.5, 3.0, 0.5]]
    padded[2, 2:] = [2.5, 3.0, 0.0]
    padded[3] = ragged_seq[3]
    padded[4, 0] = [14.0, 14.0, 1.0]
    padded[4, 1:] = [14.0, 14.0, 0.0]

    resid, sigma, c_obs = fx["resid"][:5], fx["sigma"][:5], fx["c_obs"][:5]
    nuis_lm = LinearMarginal(
        design=jnp.asarray(fx["nuis_x"][:5]),
        prior_mean=jnp.asarray(fx["nuis_mean"]),
        prior_root=jnp.asarray(fx["nuis_root"]),
    )
    ll_pad_seq = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, resid, sigma, padded, obs_matrix=c_obs, nuisance=nuis_lm))
    ll_rag_seq = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, resid, sigma, ragged_seq, obs_matrix=c_obs, nuisance=nuis_lm))
    ll_rag_ass = float(kalman_gp_associative_loglike(fx["A"], fx["b_rate"], kern, resid, sigma, ragged_seq, obs_matrix=c_obs, nuisance=nuis_lm))

    np.testing.assert_allclose(ll_rag_seq, ll_pad_seq, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ll_rag_ass, ll_pad_seq, rtol=1e-11, atol=1e-11)

    # Documented 1D sequence inputs: [(3,), (3,)] and mixed [(2,), (3,)] must normalize cleanly
    seq_1d_3 = [np.array([0.0, 1.0, 1.0]), np.array([1.0, 2.0, 1.0])]
    seq_1d_mix = [np.array([0.0, 1.0]), np.array([1.0, 2.0, 1.0])]
    arr_2d_ref = np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    ll_ref_2 = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, resid[:2], sigma[:2], arr_2d_ref, obs_matrix=c_obs[:2]))
    ll_1d_3 = float(kalman_gp_loglike(fx["A"], fx["b_rate"], kern, resid[:2], sigma[:2], seq_1d_3, obs_matrix=c_obs[:2]))
    ll_1d_mix = float(kalman_gp_associative_loglike(fx["A"], fx["b_rate"], kern, resid[:2], sigma[:2], seq_1d_mix, obs_matrix=c_obs[:2]))
    np.testing.assert_allclose(ll_1d_3, ll_ref_2, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ll_1d_mix, ll_ref_2, rtol=1e-11, atol=1e-11)

    # Verify _dataset_ragged_windows reads per-row ``sub_weights`` when present without global padding
    s_mock_1 = SimpleNamespace(
        sub_t_starts=np.array([[0.0, 0.5, 0.5]], dtype=np.float64),
        sub_t_ends=np.array([[0.5, 1.0, 1.0]], dtype=np.float64),
        sub_weights=np.array([[0.4, 0.6, 0.0]], dtype=np.float64),
        seasonal_weights=SimpleNamespace(weights=np.array([1.0, 0.0, 0.0])),
    )
    s_mock_2 = SimpleNamespace(
        sub_t_starts=np.array([[2.0]], dtype=np.float64),
        sub_t_ends=np.array([[3.0]], dtype=np.float64),
        sub_weights=np.array([[1.0]], dtype=np.float64),
        seasonal_weights=SimpleNamespace(weights=np.array([1.0])),
    )
    rw = _dataset_ragged_windows(SimpleNamespace(series=[s_mock_1, s_mock_2]))  # type: ignore[arg-type]
    assert isinstance(rw, _RaggedWindows)
    np.testing.assert_array_equal(rw.lengths, np.array([2, 1], dtype=np.int32))
    np.testing.assert_allclose(rw.weights_flat, np.array([0.4, 0.6, 1.0]))
