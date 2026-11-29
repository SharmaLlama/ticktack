"""Independent mathematical and numerical equivalence tests for Package 8 (`fields.py` split)."""

from __future__ import annotations

from collections.abc import Callable
import math
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize as scipy_minimize

from ticktack import fields as tt_fields
from ticktack.cbm import BalancedCBM, CarbonBoxModel, SubspaceCBM
from ticktack.constants import ALPHA_ATOMS_CM2_S_TO_KG_YR
from ticktack.data import Dataset, TreeRingSeries
from ticktack.fields import (
    GaussianField,
    LinearizedDCTOperator,
    LogGaussianField,
    MaternSpectrum,
    _FieldNuisanceConfig,
    _GPSetupConfig,
    _KernelCandidate,
    _build_field_cov_columns,
    _build_field_fit_workspace,
    _build_gaussian_gram_stats,
    _build_log_gaussian_hyper_fns,
    _build_optimized_kernel_result,
    _build_varpro_qr_projector,
    _cbm_with_alpha,
    _compute_subspace_basis_digest,
    _fit_gaussian_wiener_field,
    _fit_log_gaussian_lm_field,
    _fit_varproj_spike_field,
    _gram_neg_log_evidence,
    _gram_neg_log_evidence_with_init,
    _is_subspace_cbm,
    _kernel_builders_from_spec,
    _log_gaussian_spike_schur_occam,
    _optimize_single_kernel_precomputed,
    _parse_spike_priors,
    _prepare_gp_kernel_setup,
    _run_multistart_scipy_bfgs,
    _spike_from_unconstrained,
    _spike_laplace_occam,
    _spike_to_unconstrained,
    build_dct_response_operator,
    build_linearized_dct_operator,
    fit_ift_field,
    log_evidence,
    optimize_gp_kernel,
    select_gp_kernel,
    stationary_cbm_spectral_cov,
)
from ticktack.linear import hierarchical_offset_design
from ticktack.model import RadiocarbonModel
from ticktack.presets import load_preset
from ticktack.production import MiyakeSpike, SteadyProduction


def _make_compact_dataset() -> tuple[CarbonBoxModel, Dataset]:
    """Build an asymmetric two-series radiocarbon dataset with non-unit uncertainties."""
    cbm = load_preset("Guttler15")
    rng = np.random.default_rng(8082026)

    years_a = np.arange(770.0, 781.0, 1.0, dtype=np.float64)
    sigma_a = np.linspace(1.15, 1.85, years_a.size, dtype=np.float64)
    pulse_a = 11.2 / (1.0 + np.exp(-(years_a - 774.65) / 0.22)) * np.exp(-(years_a - 774.0) / 8.5)
    d14c_a = (
        3.6
        + 2.4 * np.sin(0.48 * (years_a - 770.0))
        + pulse_a
        + rng.normal(0.0, 0.5, size=years_a.size)
    )

    years_b = np.arange(771.0, 780.0, 1.0, dtype=np.float64)
    sigma_b = np.linspace(1.45, 2.15, years_b.size, dtype=np.float64)
    pulse_b = 10.6 / (1.0 + np.exp(-(years_b - 774.65) / 0.22)) * np.exp(-(years_b - 774.0) / 8.5)
    d14c_b = (
        2.3
        + 2.2 * np.sin(0.48 * (years_b - 770.0) + 0.09)
        + pulse_b
        + rng.normal(0.0, 0.6, size=years_b.size)
    )
    ds = Dataset(
        (
            TreeRingSeries(years_a, d14c_a, sigma_a, hemisphere="north", name="ring_a"),
            TreeRingSeries(years_b, d14c_b, sigma_b, hemisphere="north", name="ring_b"),
        ),
        name="pkg8_asym",
    )
    return cbm, ds


def _init_mock_cbm_base(
    self: CarbonBoxModel,
    base_cbm: BalancedCBM,
    *,
    set_prod_weights: bool = True,
    chart: object = None,
) -> None:
    """Initialize base ``CarbonBoxModel`` fields directly without removed ``_init_common``."""
    base_cbm.topology.check_strongly_connected()
    self.topology = base_cbm.topology
    self.decay_rate = float(base_cbm.decay_rate)
    if set_prod_weights:
        self.prod_weights = tuple(float(w) for w in base_cbm.prod_weights)  # type: ignore[attr-defined]
    elif "prod_weights" in CarbonBoxModel.__dataclass_fields__:
        self.prod_weights = None  # type: ignore[attr-defined]
    if chart is not None or "chart" in CarbonBoxModel.__dataclass_fields__:
        self.chart = chart  # type: ignore[attr-defined]


class _MockOpenBaseChart(eqx.Module):
    """Mock non-subspace base chart mimicking ``OpenChart`` static metadata."""

    open_box_indices: tuple[int, ...] = eqx.field(static=True)
    base_log_total_mass: float = eqx.field(static=True)
    is_subspace: bool = eqx.field(default=False, static=True)


class _MockSubspaceChart(eqx.Module):
    """Mock ``SubspaceChart`` exposing ``_static_chart``, ``_full_theta_0``, ``_active_indices``, ``basis_rows``."""

    alpha: jax.Array
    _static_chart: _MockOpenBaseChart = eqx.field(static=True)
    _full_theta_0: tuple[float, ...] = eqx.field(static=True)
    _active_indices: tuple[int, ...] = eqx.field(static=True)
    basis_rows: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    is_subspace: bool = eqx.field(default=True, static=True)


def _make_mock_subspace_chart(
    base_cbm: BalancedCBM,
    basis_mat: np.ndarray | jax.Array,
    alpha: jax.Array,
    *,
    sink_tail: tuple[float, ...] = (),
    open_box_indices: tuple[int, ...] = (),
) -> _MockSubspaceChart:
    base_lr = np.asarray(base_cbm.log_rates_free, dtype=np.float64)
    b_arr = np.asarray(basis_mat, dtype=np.float64)
    theta0 = tuple(float(x) for x in base_lr) + tuple(float(s) for s in sink_tail)
    act_idx = tuple(range(base_lr.shape[0]))
    b_rows = tuple(tuple(float(v) for v in row) for row in b_arr)
    base_ch = _MockOpenBaseChart(
        open_box_indices=open_box_indices,
        base_log_total_mass=float(base_cbm.log_total_mass),
    )
    return _MockSubspaceChart(
        alpha=jnp.asarray(alpha, dtype=jnp.float64).reshape(-1),
        _static_chart=base_ch,
        _full_theta_0=theta0,
        _active_indices=act_idx,
        basis_rows=b_rows,
    )


class _MockSubspaceChartCBM(CarbonBoxModel):
    """``SubspaceChart``-backed test CBM exposing ``.chart``, ``.is_subspace``, ``.alpha``, ``.with_alpha``."""

    chart: _MockSubspaceChart
    base_cbm: BalancedCBM = eqx.field(static=False)
    prod_weights: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, base_cbm: BalancedCBM, basis_mat: jax.Array, alpha: jax.Array) -> None:
        chart = _make_mock_subspace_chart(base_cbm, basis_mat, alpha)
        _init_mock_cbm_base(self, base_cbm, set_prod_weights=True, chart=chart)
        self.base_cbm = base_cbm
        self.chart = chart

    @property
    def is_subspace(self) -> bool:
        return True

    @property
    def alpha(self) -> jax.Array:
        return self.chart.alpha

    def with_alpha(self, new_alpha: jax.Array) -> _MockSubspaceChartCBM:
        new_chart = eqx.tree_at(
            lambda c: c.alpha, self.chart, jnp.asarray(new_alpha, dtype=jnp.float64).reshape(-1)
        )
        return eqx.tree_at(lambda m: m.chart, self, new_chart)

    def _active_cbm(self) -> BalancedCBM:
        b_mat = jnp.asarray(self.chart.basis_rows, dtype=jnp.float64)
        lr = jnp.asarray(self.chart._full_theta_0, dtype=jnp.float64) + b_mat @ self.chart.alpha
        return eqx.tree_at(lambda b: b.log_rates_free, self.base_cbm, lr)

    def edge_rates(self) -> jax.Array:
        return self._active_cbm().edge_rates()

    def production_vector(self) -> jax.Array:
        return self._active_cbm().production_vector()

    def reservoir_masses(self) -> jax.Array:
        return self._active_cbm().reservoir_masses()


class _FieldOnlySubspaceCBM(CarbonBoxModel):
    """Minimal chart-backed subspace CBM omitting ``.n_modes``, ``.with_alpha``, and ``.prod_weights``."""

    alpha: jax.Array
    chart: _MockSubspaceChart
    base_cbm: BalancedCBM = eqx.field(static=False)

    def __init__(self, base_cbm: BalancedCBM, basis_mat: jax.Array, alpha: jax.Array) -> None:
        a_vec = jnp.asarray(alpha, dtype=jnp.float64).reshape(-1)
        chart = _make_mock_subspace_chart(base_cbm, basis_mat, a_vec)
        _init_mock_cbm_base(self, base_cbm, set_prod_weights=False, chart=chart)
        self.base_cbm = base_cbm
        self.alpha = a_vec
        self.chart = chart

    @property
    def is_subspace(self) -> bool:
        return True

    def _active_cbm(self) -> BalancedCBM:
        b_mat = jnp.asarray(self.chart.basis_rows, dtype=jnp.float64)
        lr = jnp.asarray(self.chart._full_theta_0, dtype=jnp.float64) + b_mat @ self.alpha
        return eqx.tree_at(lambda b: b.log_rates_free, self.base_cbm, lr)

    def edge_rates(self) -> jax.Array:
        return self._active_cbm().edge_rates()

    def production_vector(self) -> jax.Array:
        return self._active_cbm().production_vector()

    def reservoir_masses(self) -> jax.Array:
        return self._active_cbm().reservoir_masses()


class _MockChartBackedOpenSubspaceCBM(CarbonBoxModel):
    """Mock ``OpenChart``-backed subspace CBM whose ``base_log_rates_free`` omits trailing sink rates."""

    chart: _MockSubspaceChart
    base_cbm: BalancedCBM = eqx.field(static=False)
    prod_weights: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, base_cbm: BalancedCBM, chart: _MockSubspaceChart) -> None:
        _init_mock_cbm_base(self, base_cbm, set_prod_weights=True, chart=chart)
        self.base_cbm = base_cbm
        self.chart = chart

    @property
    def is_subspace(self) -> bool:
        return True

    @property
    def alpha(self) -> jax.Array:
        return self.chart.alpha

    @property
    def base_log_rates_free(self) -> tuple[float, ...]:
        # Intentionally omits the trailing sink-rate entry in _full_theta_0[-1]
        return self.chart._full_theta_0[:-1]

    @property
    def basis_rows(self) -> tuple[tuple[float, ...], ...]:
        return self.chart.basis_rows

    @property
    def base_log_total_mass(self) -> float:
        return self.chart._static_chart.base_log_total_mass

    def with_alpha(self, new_alpha: jax.Array) -> _MockChartBackedOpenSubspaceCBM:
        new_chart = eqx.tree_at(
            lambda c: c.alpha, self.chart, jnp.asarray(new_alpha, dtype=jnp.float64).reshape(-1)
        )
        return eqx.tree_at(lambda m: m.chart, self, new_chart)

    def _active_cbm(self) -> BalancedCBM:
        b_mat = jnp.asarray(self.chart.basis_rows, dtype=jnp.float64)
        lr = jnp.asarray(self.chart._full_theta_0[:-1], dtype=jnp.float64) + b_mat @ self.chart.alpha
        return eqx.tree_at(lambda b: b.log_rates_free, self.base_cbm, lr)

    def edge_rates(self) -> jax.Array:
        return self._active_cbm().edge_rates()

    def production_vector(self) -> jax.Array:
        return self._active_cbm().production_vector()

    def reservoir_masses(self) -> jax.Array:
        sink_scale = jnp.exp(0.05 * jnp.asarray(self.chart._full_theta_0[-1], dtype=jnp.float64))
        return self._active_cbm().reservoir_masses() * sink_scale


# =============================================================================
# 1. Wiener Fit, Golub-Pereyra Variable Projection, & LogGaussian LM Oracles
# =============================================================================


def test_wiener_fit_matches_dense_block_posterior_and_log_evidence() -> None:
    cbm, ds = _make_compact_dataset()
    q_std = 1.83
    g_sd, l_sd = 175.0, 1.9
    gf = GaussianField(
        np.linspace(-0.2, 0.3, 16, dtype=np.float64),
        762.0,
        784.0,
        sigma=0.34,
        length_yr=4.3,
        order=2.0,
    )
    extra = SteadyProduction(1.91)
    model = RadiocarbonModel(cbm=cbm, production=extra + gf, q_std=q_std)

    for inc_init in (True, False):
        prep = _build_field_fit_workspace(
            model,
            ds,
            _FieldNuisanceConfig(
                offset_mode="hierarchical",
                global_offset_prior_sd=g_sd,
                lab_offset_prior_sd=l_sd,
                include_field_initial_cov=inc_init,
            ),
        )
        res_direct = _fit_gaussian_wiener_field(prep)
        res_pub = fit_ift_field(
            model,
            ds,
            offset_mode="hierarchical",
            global_offset_prior_sd=g_sd,
            lab_offset_prior_sd=l_sd,
            include_field_initial_cov=inc_init,
        )
        np.testing.assert_allclose(res_direct.latent, res_pub.latent, rtol=1e-14, atol=1e-14)
        assert math.isclose(float(res_direct.log_evidence), float(res_pub.log_evidence), rel_tol=1e-14)

        # Independent dense joint Gaussian posterior over [w_off, w_y0, z] ~ N(0, I)
        op = res_pub.operator
        inv_sig = 1.0 / np.asarray(ds.sigma_flat, dtype=np.float64)
        x_off, mu_off, sd_off = hierarchical_offset_design(
            ds.series_indices,
            ds.n_series,
            box_activity_ratios=op.box_activity_ratios,
            global_prior_sd=g_sd,
            lab_prior_sd=l_sd,
        )
        u_off = (inv_sig[:, None] * np.asarray(x_off)) * np.asarray(sd_off)[None, :]
        j_z = inv_sig[:, None] * (
            np.asarray(op.w_dct) * np.sqrt(np.maximum(np.asarray(gf.power_spectrum()), 0.0))[None, :]
        )
        cols = [u_off]
        n_off = u_off.shape[1]
        if inc_init:
            _, root_y0 = stationary_cbm_spectral_cov(
                cbm.matrix_A(),
                cbm.production_vector(),
                gf.effective_kernel,
                alpha_unit=ALPHA_ATOMS_CM2_S_TO_KG_YR,
                omega_bounds=tt_fields._field_omega_bounds(gf.n_grid, gf.dt),
            )
            r_y0_np = np.asarray(root_y0, dtype=np.float64)
            cols.append(inv_sig[:, None] * (np.asarray(op.init_state_basis) @ r_y0_np))
        cols.append(j_z)
        u_joint = np.hstack(cols)

        dq_steady = (1.91 - q_std) * np.asarray(op.steady_unit_response)
        y_whitened = inv_sig * (
            np.asarray(ds.d14c_flat) - np.asarray(op.ss_d14c) - dq_steady - np.asarray(x_off @ mu_off)
        )
        k_tot = u_joint.shape[1]
        eye_k = np.eye(k_tot, dtype=np.float64)
        aug_a = np.vstack([u_joint, eye_k])
        aug_b = np.concatenate([y_whitened, np.zeros(k_tot, dtype=np.float64)])
        mean_joint, _, _, _ = np.linalg.lstsq(aug_a, aug_b, rcond=None)
        _, r_aug = np.linalg.qr(aug_a, mode="reduced")
        r_aug_inv = np.linalg.solve(r_aug, eye_k)
        cov_joint = r_aug_inv @ r_aug_inv.T

        z_dense = mean_joint[-gf.n_grid :]
        np.testing.assert_allclose(np.asarray(res_pub.latent), z_dense, rtol=1e-12, atol=1e-12)

        # Independent dense multivariate-normal marginal log-evidence on ds.d14c_flat
        cov_y = np.eye(ds.n_obs, dtype=np.float64) + u_joint @ u_joint.T
        _, logdet_cov_y = jnp.linalg.slogdet(jnp.asarray(cov_y))
        quad_y = float(y_whitened @ np.linalg.solve(cov_y, y_whitened))
        lnz_mvn = (
            -0.5 * (quad_y + float(logdet_cov_y) + ds.n_obs * math.log(2.0 * math.pi))
            - float(np.sum(np.log(np.asarray(ds.sigma_flat, dtype=np.float64))))
        )
        assert math.isclose(float(res_pub.log_evidence), lnz_mvn, rel_tol=1e-10, abs_tol=1e-10)

        if inc_init:
            w_y0 = mean_joint[n_off : -gf.n_grid]
            cov_y0_dense = r_y0_np @ cov_joint[n_off : -gf.n_grid, n_off : -gf.n_grid] @ r_y0_np.T
            np.testing.assert_allclose(
                np.asarray(res_pub.initial_state_mean), r_y0_np @ w_y0, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                np.asarray(res_pub.initial_state_sd),
                np.sqrt(np.diag(cov_y0_dense)),
                rtol=1e-12,
                atol=1e-12,
            )
        else:
            assert res_pub.initial_state_mean is None


def test_varproj_qr_projector_and_spike_fit_match_dense_joint_schur_oracle() -> None:
    # 1. Standalone numerical check on _build_varpro_qr_projector at ill-conditioned generic U
    rng = np.random.default_rng(1973)
    u_left, _ = np.linalg.qr(rng.normal(size=(22, 9)))
    v_right, _ = np.linalg.qr(rng.normal(size=(9, 9)))
    s_ill = np.geomspace(1e4, 1e-3, 9)
    u_mat_np = u_left @ np.diag(s_ill) @ v_right.T
    r_vec_np = rng.normal(loc=0.7, scale=2.3, size=22)

    w_mat, p_right = _build_varpro_qr_projector(jnp.asarray(u_mat_np))
    r_marg = np.asarray(jnp.asarray(r_vec_np) - w_mat @ (p_right @ jnp.asarray(r_vec_np)))
    ut_r = u_left.T @ r_vec_np
    quad_exact = float(
        (r_vec_np @ r_vec_np) - np.sum((ut_r**2) * (s_ill**2 / (1.0 + s_ill**2)))
    )
    assert math.isclose(float(r_marg @ r_marg), quad_exact, rel_tol=1e-11, abs_tol=1e-11)

    # Round-trip check on _spike_to_unconstrained / _spike_from_unconstrained
    sp0 = MiyakeSpike(t_start=774.55, duration=0.33, fluence=5.4)
    u0 = _spike_to_unconstrained(sp0)
    sp_rt = _spike_from_unconstrained(sp0, u0)
    assert math.isclose(float(sp_rt.t_start), 774.55, rel_tol=1e-14)
    assert math.isclose(float(sp_rt.duration), 0.33, rel_tol=1e-14)
    assert math.isclose(float(sp_rt.fluence), 5.4, rel_tol=1e-14)

    # 2. Full _fit_varproj_spike_field check against dense joint (n_nuis + n_grid + 3) Hessian
    cbm, ds = _make_compact_dataset()
    q_std = 1.82
    gf = GaussianField.zeros(762.0, 784.0, n_grid=16, sigma=0.3, length_yr=4.5)
    sp_priors = {"t_start": (774.6, 0.7), "log_duration": (-1.1, 0.6), "log_fluence": (1.6, 0.8)}
    model = RadiocarbonModel(cbm=cbm, production=SteadyProduction(1.86) + sp0 + gf, q_std=q_std)

    res = fit_ift_field(
        model, ds, optimize_spike=True, spike_priors=sp_priors, include_field_initial_cov=True
    )
    prep = _build_field_fit_workspace(
        model, ds, _FieldNuisanceConfig(offset_mode="hierarchical", include_field_initial_cov=True)
    )
    sp_entry = (
        "production.spike",
        sp0,
    )
    res_direct = _fit_varproj_spike_field(
        prep, sp_entry, _parse_spike_priors(sp_priors, gf.t_start, gf.t_end)
    )
    assert math.isclose(float(res.log_evidence), float(res_direct.log_evidence), rel_tol=1e-13)

    # Verify Golub-Pereyra Schur identity against independent dense (n_nuis + n_grid + 3) joint Hessian
    sp_prior_mu, sp_prior_sd = _parse_spike_priors(sp_priors, gf.t_start, gf.t_end)
    n_nuis = int(prep.u_nuis.shape[1])
    n_z = gf.n_grid
    j_raw = gf._whitened_jacobian(prep.op, prep.inv_sig, q_std=q_std)
    fixed_exc = (1.86 - q_std) * prep.op.steady_unit_response
    eval_sp = tt_fields._make_spike_d14c_evaluator(prep, sp0)
    sp_fit = res.model.production.spike
    u_sp_hat = _spike_to_unconstrained(sp_fit)
    z_hat = res.latent
    r_raw_at_map = prep.inv_sig * (
        ds.d14c_flat - (prep.op.ss_d14c + fixed_exc + eval_sp(u_sp_hat) + prep.nuis_shift)
    ) - (j_raw @ z_hat)
    v_nuis_hat = jnp.linalg.solve(
        jnp.eye(n_nuis, dtype=jnp.float64) + prep.u_nuis.T @ prep.u_nuis,
        prep.u_nuis.T @ r_raw_at_map,
    )
    theta_hat = jnp.concatenate([v_nuis_hat, z_hat, u_sp_hat], axis=0)

    def _joint_neg_log_posterior(theta: jax.Array) -> jax.Array:
        v_n = theta[:n_nuis]
        z_v = theta[n_nuis : n_nuis + n_z]
        u_s = theta[n_nuis + n_z :]
        r_j = (
            prep.inv_sig * (prep.op.ss_d14c + fixed_exc + eval_sp(u_s) + prep.nuis_shift - ds.d14c_flat)
            + prep.u_nuis @ v_n
            + j_raw @ z_v
        )
        nll_d = prep.log_norm_d + 0.5 * (r_j @ r_j)
        nlp_lin = 0.5 * (n_nuis + n_z) * math.log(2.0 * math.pi) + 0.5 * (v_n @ v_n) + 0.5 * (z_v @ z_v)
        nlp_sp = -jnp.sum(tt_fields._normal_logpdf(u_s, sp_prior_mu, sp_prior_sd))
        return nll_d + nlp_lin + nlp_sp

    grad_joint = np.asarray(jax.grad(_joint_neg_log_posterior)(theta_hat), dtype=np.float64)
    np.testing.assert_allclose(grad_joint, 0.0, atol=1e-7)
    hess_joint = jax.hessian(_joint_neg_log_posterior)(theta_hat)
    sign_j, logdet_j = jnp.linalg.slogdet(0.5 * (hess_joint + hess_joint.T))
    assert float(sign_j) > 0.0
    d_joint = int(theta_hat.shape[0])
    lnz_dense_joint = (
        -float(_joint_neg_log_posterior(theta_hat))
        + 0.5 * d_joint * math.log(2.0 * math.pi)
        - 0.5 * float(logdet_j)
    )
    assert math.isclose(float(res.log_evidence), lnz_dense_joint, rel_tol=1e-11, abs_tol=1e-11)

    # Negative control: dropping the 3D spike Laplace Occam term breaks log_evidence agreement
    lnz_no_spike_occam = float(log_evidence(res.model, ds))
    assert abs(float(res.log_evidence) - lnz_no_spike_occam) > 0.2


def test_log_gaussian_lm_and_spike_schur_occam_match_dense_block_oracle() -> None:
    # 1. Direct dense block-matrix verification of _log_gaussian_spike_schur_occam
    rng = np.random.default_rng(2028)
    j_z = jnp.asarray(rng.normal(scale=0.6, size=(20, 12)), dtype=jnp.float64)
    a_sp = jnp.asarray(rng.normal(scale=0.5, size=(20, 3)), dtype=jnp.float64)
    b_quad = jnp.asarray(rng.normal(scale=0.2, size=(20, 3, 3)), dtype=jnp.float64)
    r0 = jnp.asarray(rng.normal(scale=0.4, size=(20,)), dtype=jnp.float64)
    u_opt = jnp.array([774.62, -1.05, 1.52], dtype=jnp.float64)
    sp_prior = (
        jnp.array([774.5, -1.0, 1.5], dtype=jnp.float64),
        jnp.array([0.8, 0.6, 0.9], dtype=jnp.float64),
    )

    def _r_sp(u_in: jax.Array) -> jax.Array:
        du = u_in - u_opt
        return r0 + a_sp @ du + 0.5 * jnp.einsum("ijk,j,k->i", b_quad, du, du)

    _, s_vals, vt_svd = jnp.linalg.svd(j_z, full_matrices=False)
    occam_schur, is_pd = _log_gaussian_spike_schur_occam(
        _r_sp, u_opt, sp_prior, j_z, (s_vals, vt_svd)
    )
    assert is_pd is True

    # Independent dense (12 + 3) x (12 + 3) block Gauss-Newton matrix determinant
    h_zz_dense = np.eye(12) + np.asarray(j_z.T @ j_z)
    h_zu_dense = np.asarray(j_z.T @ a_sp)
    h_uu_dense = np.asarray(
        jax.hessian(
            lambda u_in: 0.5 * jnp.sum(jnp.square(_r_sp(u_in)))
            - jnp.sum(tt_fields._normal_logpdf(u_in, sp_prior[0], sp_prior[1]))
        )(u_opt)
    )
    h_block = np.block([[h_zz_dense, h_zu_dense], [h_zu_dense.T, h_uu_dense]])
    _, ld_block = np.linalg.slogdet(h_block)
    _, ld_zz = np.linalg.slogdet(h_zz_dense)
    lp_u = float(jnp.sum(tt_fields._normal_logpdf(u_opt, sp_prior[0], sp_prior[1])))
    occam_dense = lp_u + 1.5 * math.log(2.0 * math.pi) - 0.5 * (ld_block - ld_zz)
    assert math.isclose(float(occam_schur), occam_dense, rel_tol=1e-12, abs_tol=1e-12)

    # Negative control: dropping the -J_u^T J_z (I + J_z^T J_z)^{-1} J_z^T J_u Schur cross-term fails
    occam_no_schur, _ = _spike_laplace_occam(jnp.asarray(h_uu_dense), u_opt, sp_prior)
    assert abs(float(occam_schur) - float(occam_no_schur)) > 1e-2

    # 2. Full _fit_log_gaussian_lm_field check (without and with MiyakeSpike)
    cbm, ds = _make_compact_dataset()
    q_std = 1.82
    lgf = LogGaussianField.zeros(762.0, 784.0, n_grid=16, sigma=0.28, length_yr=4.5, q_mean=q_std)
    sp0 = MiyakeSpike(t_start=774.55, duration=0.35, fluence=5.0)
    sp_priors = {"t_start": (774.6, 0.8), "log_duration": (-1.0, 0.7), "log_fluence": (1.6, 0.8)}

    res_lg = fit_ift_field(RadiocarbonModel(cbm=cbm, production=lgf, q_std=q_std), ds, tol=1e-10)
    assert res_lg.converged
    assert math.isclose(float(res_lg.log_evidence), float(log_evidence(res_lg.model, ds)), rel_tol=1e-12)

    m_lg_sp = RadiocarbonModel(
        cbm=cbm, production=SteadyProduction(1.87) + sp0 + lgf, q_std=q_std
    )
    res_lg_sp = fit_ift_field(
        m_lg_sp, ds, optimize_spike=True, spike_priors=sp_priors, tol=1e-10
    )
    prep_lg = _build_field_fit_workspace(
        m_lg_sp, ds, _FieldNuisanceConfig(offset_mode="hierarchical", include_field_initial_cov=True)
    )
    sp_prior_lg = _parse_spike_priors(sp_priors, lgf.t_start, lgf.t_end)
    res_lg_direct = _fit_log_gaussian_lm_field(
        prep_lg, ("production.spike", sp0), sp_prior_lg, tol=1e-10
    )
    assert res_lg_sp.converged
    assert math.isclose(
        float(res_lg_sp.log_evidence), float(res_lg_direct.log_evidence), rel_tol=1e-13
    )

    # Independent unmarginalized (n_nuis + n_grid + 3) Gauss-Newton + spike curvature oracle
    n_nuis_lg = int(prep_lg.u_nuis.shape[1])
    n_z_lg = lgf.n_grid
    fixed_exc_lg = (1.87 - q_std) * prep_lg.op.steady_unit_response
    eval_sp_lg = tt_fields._make_spike_d14c_evaluator(prep_lg, sp0)
    u_sp_lg_hat = _spike_to_unconstrained(res_lg_sp.model.production.spike)
    z_lg_hat = res_lg_sp.latent
    f_exc_hat = lgf.with_latent(z_lg_hat).excess(prep_lg.op, q_std=q_std)
    r_no_nuis = prep_lg.inv_sig * (
        ds.d14c_flat - (prep_lg.op.ss_d14c + fixed_exc_lg + eval_sp_lg(u_sp_lg_hat) + f_exc_hat + prep_lg.nuis_shift)
    )
    v_nuis_lg_hat = jnp.linalg.solve(
        jnp.eye(n_nuis_lg, dtype=jnp.float64) + prep_lg.u_nuis.T @ prep_lg.u_nuis,
        prep_lg.u_nuis.T @ r_no_nuis,
    )
    theta_lg_hat = jnp.concatenate([v_nuis_lg_hat, z_lg_hat, u_sp_lg_hat], axis=0)

    def _lg_joint_residual(theta: jax.Array) -> jax.Array:
        v_n = theta[:n_nuis_lg]
        z_v = theta[n_nuis_lg : n_nuis_lg + n_z_lg]
        u_s = theta[n_nuis_lg + n_z_lg :]
        f_ex = lgf.with_latent(z_v).excess(prep_lg.op, q_std=q_std)
        return (
            prep_lg.inv_sig
            * (prep_lg.op.ss_d14c + fixed_exc_lg + eval_sp_lg(u_s) + f_ex + prep_lg.nuis_shift - ds.d14c_flat)
            + prep_lg.u_nuis @ v_n
        )

    def _lg_joint_neg_log_posterior(theta: jax.Array) -> jax.Array:
        v_n = theta[:n_nuis_lg]
        z_v = theta[n_nuis_lg : n_nuis_lg + n_z_lg]
        u_s = theta[n_nuis_lg + n_z_lg :]
        r_j = _lg_joint_residual(theta)
        nll_d = prep_lg.log_norm_d + 0.5 * (r_j @ r_j)
        nlp_lin = 0.5 * (n_nuis_lg + n_z_lg) * math.log(2.0 * math.pi) + 0.5 * (v_n @ v_n) + 0.5 * (z_v @ z_v)
        nlp_sp = -jnp.sum(tt_fields._normal_logpdf(u_s, sp_prior_lg[0], sp_prior_lg[1]))
        return nll_d + nlp_lin + nlp_sp

    np.testing.assert_allclose(
        np.asarray(jax.grad(_lg_joint_neg_log_posterior)(theta_lg_hat)), 0.0, atol=1e-7
    )
    j_full = jax.jacfwd(_lg_joint_residual)(theta_lg_hat)
    j_lin = j_full[:, : n_nuis_lg + n_z_lg]
    j_u = j_full[:, n_nuis_lg + n_z_lg :]
    h_uu_exact = jax.hessian(
        lambda u_s: _lg_joint_neg_log_posterior(
            jnp.concatenate([v_nuis_lg_hat, z_lg_hat, u_s], axis=0)
        )
    )(u_sp_lg_hat)
    h_gn_joint = jnp.block(
        [
            [jnp.eye(n_nuis_lg + n_z_lg, dtype=jnp.float64) + j_lin.T @ j_lin, j_lin.T @ j_u],
            [j_u.T @ j_lin, h_uu_exact],
        ]
    )
    sign_lg, logdet_lg = jnp.linalg.slogdet(0.5 * (h_gn_joint + h_gn_joint.T))
    assert float(sign_lg) > 0.0
    d_lg_joint = int(theta_lg_hat.shape[0])
    lnz_lg_oracle = (
        -float(_lg_joint_neg_log_posterior(theta_lg_hat))
        + 0.5 * d_lg_joint * math.log(2.0 * math.pi)
        - 0.5 * float(logdet_lg)
    )
    assert math.isclose(float(res_lg_sp.log_evidence), lnz_lg_oracle, rel_tol=1e-11, abs_tol=1e-11)


# =============================================================================
# 2. Implicit-Laplace IFT Gradient/Hessian & Precomputed GP Kernel Optimization
# =============================================================================


def test_implicit_laplace_two_step_newton_matches_resolved_finite_differences() -> None:
    """Verify 2-step Newton anchor gives exact IFT gradient and Hessian at off-optimum u."""
    cbm, ds = _make_compact_dataset()
    q_std = 1.82
    spike = MiyakeSpike(t_start=774.6, duration=0.35, fluence=4.8)
    cfg = _GPSetupConfig(
        field_kind="log_gaussian",
        extra_production=spike,
        optimize_spike=False,
        include_field_initial_cov=True,
        n_grid=16,
        pad_years=5.0,
        q_std=q_std,
    )
    setup = _prepare_gp_kernel_setup(cbm, ds, cfg)
    build_fn, prior_fn, _, phi0, tag = _kernel_builders_from_spec("matern32", zero_mode=True)
    cand = _KernelCandidate("matern32", tag, build_fn, prior_fn, phi0)
    solve_z, vg_lg, hess_lg = _build_log_gaussian_hyper_fns(setup, cand, q_std)

    # Off-optimum generic point (non-zero gradient in all 3 coordinates: log_sigma, log_len, log_fl)
    u_test = jnp.array([math.log(0.31), math.log(3.7), math.log(4.4)], dtype=jnp.float64)
    z0 = jnp.zeros((16,), dtype=jnp.float64)
    z_star = solve_z(u_test, z0)
    val_0, grad_ift = vg_lg(u_test, z_star)
    hess_ift = np.asarray(hess_lg(u_test, z_star), dtype=np.float64)
    assert np.linalg.norm(np.asarray(grad_ift)) > 0.1  # strictly off-optimum

    # Independent finite differences re-solving z*(u +/- eps) from scratch at every perturbation
    eps = 2e-5
    grad_fd = np.zeros(3, dtype=np.float64)
    hess_fd = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        du = jnp.zeros(3, dtype=jnp.float64).at[j].set(eps)
        up, um = u_test + du, u_test - du
        vp, gp = vg_lg(up, solve_z(up, z_star))
        vm, gm = vg_lg(um, solve_z(um, z_star))
        grad_fd[j] = (float(vp) - float(vm)) / (2.0 * eps)
        hess_fd[:, j] = (np.asarray(gp) - np.asarray(gm)) / (2.0 * eps)
    hess_fd = 0.5 * (hess_fd + hess_fd.T)

    np.testing.assert_allclose(np.asarray(grad_ift), grad_fd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(hess_ift, hess_fd, rtol=1e-5, atol=1e-5)

    # Negative control: holding z_anchor fixed (0 Newton steps) misses -dz*/du^T K_zz dz*/du in Hessian
    def _loss_fixed_z(u_vec: jax.Array) -> jax.Array:
        amp, ito_shift, x_t, wg_eff_u, half_ld_tot, lp_tot = tt_fields._eval_lg_hyper_state(
            u_vec, setup, cand, q_std
        )
        q = q_std * jnp.exp(jnp.clip(tt_fields.idct2(amp * z_star) + ito_shift, -30.0, 30.0))
        r_e = wg_eff_u @ (q - q_std) - x_t
        j_e = tt_fields.dct2(wg_eff_u * q[None, :], axis=1) * amp[None, :]
        chol = jnp.linalg.cholesky(jnp.eye(16, dtype=jnp.float64) + j_e.T @ j_e)
        ln_z_lap = (
            -0.5 * (r_e @ r_e)
            - 0.5 * (z_star @ z_star)
            - setup.whitened.log_norm_d
            - half_ld_tot
            - jnp.sum(jnp.log(jnp.diag(chol)))
        )
        return -(ln_z_lap + lp_tot)

    hess_naive = np.asarray(jax.hessian(_loss_fixed_z)(u_test), dtype=np.float64)
    assert np.max(np.abs(hess_naive - hess_fd)) > 1e-2
    assert math.isfinite(float(val_0))


def test_optimize_gp_kernel_gaussian_and_log_gaussian_schur_and_fallback() -> None:
    # 1. Verify _run_multistart_scipy_bfgs on_start reset and L-BFGS-B fallback
    starts_Count = [0]

    def _reset() -> None:
        starts_Count[0] += 1

    target = np.array([1.25, -0.75], dtype=np.float64)

    def _quad_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        diff = u - target
        return 0.5 * float(diff @ np.array([[4.0, 1.2], [1.2, 2.5]]) @ diff), np.array(
            [[4.0, 1.2], [1.2, 2.5]]
        ) @ diff

    u_best, conv = _run_multistart_scipy_bfgs(
        _quad_vg,
        jnp.array([[0.0, 0.0], [2.0, 1.0]], dtype=jnp.float64),
        gtol=1e-8,
        maxiter_bfgs=50,
        maxiter_lbfgs=50,
        ftol_lbfgs=1e-13,
        on_start=_reset,
    )
    assert conv is True and starts_Count[0] == 2
    np.testing.assert_allclose(u_best, target, rtol=1e-7, atol=1e-7)

    # Explicitly trigger early BFGS line-search failure (nit < maxiter_bfgs) to test L-BFGS-B fallback
    def _make_flaky_first_grad_vg() -> tuple[list[int], Callable[[np.ndarray], tuple[float, np.ndarray]]]:
        calls = [0]

        def _vg(u: np.ndarray) -> tuple[float, np.ndarray]:
            calls[0] += 1
            val, grad = _quad_vg(u)
            if calls[0] <= 2:
                return val, -grad  # uphill gradient aborts BFGS Wolfe line search at nit=0
            return val, grad

        return calls, _vg

    _, vg_check = _make_flaky_first_grad_vg()
    bfgs_only = scipy_minimize(
        vg_check, np.zeros(2), jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 50}
    )
    assert not bfgs_only.success and bfgs_only.nit < 50

    _, vg_fallback = _make_flaky_first_grad_vg()
    u_fb, conv_fb = _run_multistart_scipy_bfgs(
        vg_fallback,
        jnp.array([[0.0, 0.0]], dtype=jnp.float64),
        gtol=1e-8,
        maxiter_bfgs=50,
        maxiter_lbfgs=50,
        ftol_lbfgs=1e-13,
    )
    assert conv_fb is True
    np.testing.assert_allclose(u_fb, target, rtol=1e-7, atol=1e-7)

    # 2. Verify Gaussian & LogGaussian optimize_gp_kernel across init_cov and optimize_spike
    cbm, ds = _make_compact_dataset()
    q_std = 1.82
    spike = MiyakeSpike(t_start=774.55, duration=0.35, fluence=5.1)
    sp_priors = {"t_start": (774.6, 0.8), "log_duration": (-1.0, 0.7), "log_fluence": (1.6, 0.9)}
    key = jax.random.PRNGKey(13)

    cases = (
        ("gaussian", True, False),
        ("gaussian", True, True),
        ("gaussian", False, False),
        ("gaussian", False, True),
        ("log_gaussian", True, True),
        ("log_gaussian", False, False),
    )
    for fk, inc_init, opt_sp in cases:
        res = optimize_gp_kernel(
            cbm,
            ds,
            "matern32",
            field_kind=fk,
            extra_production=spike,
            optimize_spike=opt_sp,
            spike_priors=sp_priors,
            include_field_initial_cov=inc_init,
            multi_start=1,
            n_grid=16,
            pad_years=5.0,
            q_std=q_std,
            rng_key=key,
        )
        assert res.converged
        assert res.hyper_hessian.shape == (2, 2)
        assert math.isfinite(float(res.log_hyper_evidence))

        if (fk, inc_init, opt_sp) in (("gaussian", True, True), ("log_gaussian", False, False)):
            cfg = _GPSetupConfig(
                field_kind=fk,
                extra_production=spike,
                optimize_spike=opt_sp,
                spike_priors=sp_priors,
                include_field_initial_cov=inc_init,
                multi_start=1,
                n_grid=16,
                pad_years=5.0,
                q_std=q_std,
            )
            setup = _prepare_gp_kernel_setup(cbm, ds, cfg)
            b_fn, p_fn, _, p0, c_tag = _kernel_builders_from_spec(
                "matern32", zero_mode=(fk == "log_gaussian")
            )
            res_dir = _optimize_single_kernel_precomputed(
                setup, cfg, _KernelCandidate("matern32", c_tag, b_fn, p_fn, p0), key
            )
            np.testing.assert_allclose(res.phi_map, res_dir.phi_map, rtol=1e-12, atol=1e-12)
            assert math.isclose(
                float(res.log_hyper_evidence), float(res_dir.log_hyper_evidence), rel_tol=1e-12
            )
            np.testing.assert_allclose(
                res.hyper_hessian, res_dir.hyper_hessian, rtol=1e-12, atol=1e-12
            )

    # Verify LogGaussian optimize_gp_kernel preserves explicit zero_mode=False
    custom_zm_false = MaternSpectrum(sigma=0.3, length_yr=4.0, order=1.5, zero_mode=False)
    res_zm_false = optimize_gp_kernel(
        cbm,
        ds,
        custom_zm_false,
        field_kind="log_gaussian",
        multi_start=1,
        n_grid=16,
        pad_years=5.0,
        q_std=q_std,
        rng_key=key,
    )
    assert res_zm_false.converged
    assert res_zm_false.fit.model.production.zero_mode is False
    assert res_zm_false.fit.model.production.effective_kernel.zero_mode is False
    assert float(res_zm_false.fit.model.production.power_spectrum()[0]) == 0.0
    assert math.isclose(
        float(res_zm_false.log_evidence), float(log_evidence(res_zm_false.fit, ds)), rel_tol=1e-12
    )
    res_zm_str = optimize_gp_kernel(
        cbm,
        ds,
        "matern32",
        field_kind="log_gaussian",
        multi_start=1,
        n_grid=16,
        pad_years=5.0,
        q_std=q_std,
        rng_key=key,
    )
    assert res_zm_str.fit.model.production.zero_mode is True
    assert float(res_zm_str.fit.model.production.power_spectrum()[0]) > 0.0

    # 3. Direct Schur-complement precision & full-(d_phi + 1) Occam check on _build_optimized_kernel_result
    cfg_s = _GPSetupConfig(
        field_kind="gaussian", extra_production=spike, spike_priors=sp_priors, n_grid=16, pad_years=5.0
    )
    setup_s = _prepare_gp_kernel_setup(cbm, ds, cfg_s)
    b_fn, p_fn, _, p0, c_tag = _kernel_builders_from_spec("matern32", zero_mode=False)
    cand_s = _KernelCandidate("matern32", c_tag, b_fn, p_fn, p0)
    u_syn = jnp.array([-1.1, 1.4, 1.62], dtype=jnp.float64)
    h_all_syn = jnp.array(
        [[5.2, 0.7, -0.9], [0.7, 3.8, 0.5], [-0.9, 0.5, 2.6]], dtype=jnp.float64
    )
    gf_syn = GaussianField.from_operator(setup_s.op, kernel=b_fn(u_syn[:2]))
    fit_syn = fit_ift_field(RadiocarbonModel(cbm, spike + gf_syn), ds, operator=setup_s.op)
    out_syn = _build_optimized_kernel_result(
        setup_s, cand_s, tt_fields._KernelOptSolve(u_syn, h_all_syn, fit_syn, True)
    )
    # Inverse of Schur hyper_hessian equals top-left (2, 2) block of h_all_syn^{-1}
    cov_full = np.linalg.inv(np.asarray(h_all_syn))
    np.testing.assert_allclose(
        np.linalg.inv(np.asarray(out_syn.hyper_hessian)), cov_full[:2, :2], rtol=1e-13, atol=1e-13
    )
    # log_hyper_evidence uses full 3D determinant (not 2D Schur determinant)
    _, ld_3d = np.linalg.slogdet(np.asarray(h_all_syn))
    expected_hyper = float(out_syn.log_joint_hyper) + 1.5 * math.log(2.0 * math.pi) - 0.5 * ld_3d
    assert math.isclose(float(out_syn.log_hyper_evidence), expected_hyper, rel_tol=1e-13)
    _, ld_2d = np.linalg.slogdet(np.asarray(out_syn.hyper_hessian))
    wrong_2d = float(out_syn.log_joint_hyper) + 1.0 * math.log(2.0 * math.pi) - 0.5 * ld_2d
    assert abs(float(out_syn.log_hyper_evidence) - wrong_2d) > 0.05


def test_build_gaussian_gram_stats_matches_log_evidence_across_spike_and_prehistory() -> None:
    cbm, ds = _make_compact_dataset()
    q_std = 1.83
    spike = MiyakeSpike(t_start=774.55, duration=0.45, fluence=4.2)
    extra = SteadyProduction(1.91) + spike
    kern = MaternSpectrum(sigma=0.33, length_yr=4.7, order=1.5, zero_mode=False)
    fl_eval = jnp.asarray(5.7, dtype=jnp.float64)
    extra_eval = SteadyProduction(1.91) + eqx.tree_at(lambda s: s.fluence, spike, fl_eval)

    # 1. Static pre-history (with non-zero spike + non-spike extra, and without spike)
    setup_stat = _prepare_gp_kernel_setup(
        cbm,
        ds,
        _GPSetupConfig(
            field_kind="gaussian",
            extra_production=extra,
            offset_mode="hierarchical",
            q_std=q_std,
            n_grid=16,
            pad_years=5.0,
            include_field_initial_cov=False,
        ),
    )
    stats_stat, n_b_stat = _build_gaussian_gram_stats(setup_stat)
    assert n_b_stat == 0 and stats_stat.pre_resolvents is None
    assert stats_stat.gram_mat.shape == (16, 16)
    amp = jnp.sqrt(kern.spectrum(16, setup_stat.op.dt))
    nll_stat = _gram_neg_log_evidence(amp, fl_eval, stats_stat)
    gf_stat = GaussianField.from_operator(setup_stat.op, kernel=kern, zero_mode=False)
    fit_stat = fit_ift_field(
        RadiocarbonModel(cbm, extra_eval + gf_stat, q_std=q_std),
        ds,
        offset_mode="hierarchical",
        operator=setup_stat.op,
        include_field_initial_cov=False,
    )
    assert math.isclose(-float(nll_stat), float(log_evidence(fit_stat, ds)), rel_tol=1e-12)

    setup_nosp = _prepare_gp_kernel_setup(
        cbm,
        ds,
        _GPSetupConfig(
            field_kind="gaussian",
            extra_production=SteadyProduction(1.91),
            offset_mode="hierarchical",
            q_std=q_std,
            n_grid=16,
            pad_years=5.0,
            include_field_initial_cov=False,
        ),
    )
    stats_nosp, _ = _build_gaussian_gram_stats(setup_nosp)
    assert np.all(np.asarray(stats_nosp.wt_sp) == 0.0) and float(stats_nosp.sp_sq) == 0.0
    nll_nosp = _gram_neg_log_evidence(amp, jnp.asarray(0.0, dtype=jnp.float64), stats_nosp)
    fit_nosp = fit_ift_field(
        RadiocarbonModel(cbm, SteadyProduction(1.91) + gf_stat, q_std=q_std),
        ds,
        offset_mode="hierarchical",
        operator=setup_nosp.op,
        include_field_initial_cov=False,
    )
    assert math.isclose(-float(nll_nosp), float(log_evidence(fit_nosp, ds)), rel_tol=1e-12)

    # 2. Dynamic pre-history Sigma_{y,0}(phi) + finite-difference gradient check wrt off-optimum fl
    setup_dyn = _prepare_gp_kernel_setup(
        cbm,
        ds,
        _GPSetupConfig(
            field_kind="gaussian",
            extra_production=extra,
            offset_mode="hierarchical",
            q_std=q_std,
            n_grid=16,
            pad_years=5.0,
            include_field_initial_cov=True,
        ),
    )
    stats_dyn, n_b_dyn = _build_gaussian_gram_stats(setup_dyn)
    assert n_b_dyn == cbm.n_boxes and stats_dyn.pre_resolvents is not None
    assert stats_dyn.gram_mat.shape == (16 + cbm.n_boxes, 16 + cbm.n_boxes)
    om_q, dw_q, u_r, v_r = stats_dyn.pre_resolvents
    qw = tt_fields._spectral_kernel_quad_weights(
        kern, om_q, dw_q, omega_bounds=tt_fields._field_omega_bounds(16, setup_dyn.op.dt)
    )
    sig_y0 = (u_r * qw[None, :]) @ u_r.T + (v_r * qw[None, :]) @ v_r.T
    root_y0 = tt_fields._safe_psd_root(0.5 * (sig_y0 + sig_y0.T), jitter=1e-13)
    nll_dyn = _gram_neg_log_evidence_with_init(amp, root_y0, fl_eval, stats_dyn)
    gf_dyn = GaussianField.from_operator(setup_dyn.op, kernel=kern, zero_mode=False)
    fit_dyn = fit_ift_field(
        RadiocarbonModel(cbm, extra_eval + gf_dyn, q_std=q_std),
        ds,
        offset_mode="hierarchical",
        operator=setup_dyn.op,
        include_field_initial_cov=True,
    )
    assert math.isclose(-float(nll_dyn), float(log_evidence(fit_dyn, ds)), rel_tol=1e-12)

    eps_fl = 1e-6
    g_fl = float(
        jax.grad(lambda f_in: _gram_neg_log_evidence_with_init(amp, root_y0, f_in, stats_dyn))(
            fl_eval
        )
    )
    fd_fl = (
        float(_gram_neg_log_evidence_with_init(amp, root_y0, fl_eval + eps_fl, stats_dyn))
        - float(_gram_neg_log_evidence_with_init(amp, root_y0, fl_eval - eps_fl, stats_dyn))
    ) / (2.0 * eps_fl)
    assert math.isclose(g_fl, fd_fl, rel_tol=1e-8)


# =============================================================================
# 3. Universal SubspaceChart Decoupling (_is_subspace_cbm & .with_alpha)
# =============================================================================


def test_mock_universal_subspace_cbm_matches_subspace_cbm_and_guards_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ds = _make_compact_dataset()
    bal = load_preset("Guttler15", kind="balanced")
    base_lr = np.asarray(bal.log_rates_free, dtype=np.float64)
    basis_a = np.zeros((base_lr.shape[0], 1), dtype=np.float64)
    basis_a[0, 0] = 0.045
    basis_b = np.zeros((base_lr.shape[0], 1), dtype=np.float64)
    basis_b[1, 0] = 0.045
    alpha0 = jnp.array([0.11], dtype=jnp.float64)

    mock_cbm = _MockSubspaceChartCBM(bal, jnp.asarray(basis_a), alpha0)
    mock_other_basis = _MockSubspaceChartCBM(bal, jnp.asarray(basis_b), alpha0)
    sub_cbm = SubspaceCBM(
        topology=bal.topology,
        base_log_rates_free=base_lr,
        basis=basis_a,
        base_log_total_mass=float(bal.log_total_mass),
        alpha=alpha0,
        prod_weights=bal.prod_weights,
        tie_matrix=bal.tie_matrix_rows,
        decay_rate=bal.decay_rate,
    )

    assert not isinstance(mock_cbm, SubspaceCBM)
    assert not hasattr(mock_cbm, "base_log_rates_free")
    assert _is_subspace_cbm(mock_cbm) is True
    assert _is_subspace_cbm(sub_cbm) is True
    assert _is_subspace_cbm(bal) is False
    assert _is_subspace_cbm(CarbonBoxModel) is False
    assert _is_subspace_cbm(SimpleNamespace(is_subspace=True, alpha=alpha0)) is False

    # Guard against class-level descriptor returning truthy object on CarbonBoxModel class
    class _TruthyClassDescriptor:
        def __get__(self, obj: object, objtype: type | None = None) -> object:
            return self if obj is None else False

    with monkeypatch.context() as mp:
        mp.setattr(CarbonBoxModel, "is_subspace", _TruthyClassDescriptor(), raising=False)
        assert _is_subspace_cbm(CarbonBoxModel) is False
        with pytest.raises(TypeError, match="SubspaceCBM"):
            build_linearized_dct_operator(CarbonBoxModel, ds, n_grid=16)  # type: ignore[arg-type]

    # Guard against CarbonBoxModel subclass declaring is_subspace=True without .alpha or chart basis
    alphaless = eqx.tree_at(lambda b: b.log_rates_free, bal, bal.log_rates_free)
    assert _is_subspace_cbm(SimpleNamespace(is_subspace=True)) is False
    with monkeypatch.context() as mp:
        mp.setattr(BalancedCBM, "is_subspace", property(lambda _self: True), raising=False)
        assert _is_subspace_cbm(alphaless) is False
        with pytest.raises(TypeError, match="SubspaceCBM"):
            build_linearized_dct_operator(alphaless, ds, n_grid=16)
        mp.setattr(BalancedCBM, "alpha", property(lambda _self: alpha0), raising=False)
        assert _is_subspace_cbm(alphaless) is False
        with pytest.warns(UserWarning, match="SubspaceCBM"):
            res_warn = optimize_gp_kernel(
                alphaless, ds, "matern32", optimize_cbm=True, multi_start=1, n_grid=16
            )
        assert res_warn.alpha_opt is None

    # Guard n_modes-free, prod_weights-free, and with_alpha-free chart-backed subclass
    # (including under PR #75 base CarbonBoxModel.with_alpha & production_vector behavior)
    field_only_cbm = _FieldOnlySubspaceCBM(bal, jnp.asarray(basis_a), alpha0)
    assert not hasattr(field_only_cbm, "n_modes")
    assert getattr(field_only_cbm, "prod_weights", None) is None

    def _pr75_base_with_alpha(self: CarbonBoxModel, new_a: jax.Array) -> CarbonBoxModel:
        if not hasattr(getattr(self, "chart", None), "with_alpha"):
            raise TypeError("Requires SubspaceChart with .with_alpha")
        return eqx.tree_at(lambda m: m.chart, self, self.chart.with_alpha(new_a))  # type: ignore[attr-defined]

    with monkeypatch.context() as mp:
        mp.setattr(CarbonBoxModel, "with_alpha", _pr75_base_with_alpha, raising=False)
        fo_shifted = _cbm_with_alpha(field_only_cbm, jnp.array([-0.04], dtype=jnp.float64))
        np.testing.assert_allclose(fo_shifted.alpha, jnp.array([-0.04]))
        opt_fo = optimize_gp_kernel(
            field_only_cbm,
            ds,
            "matern32",
            optimize_cbm=True,
            multi_start=1,
            n_grid=16,
            pad_years=5.0,
            rng_key=jax.random.PRNGKey(31),
        )
        assert opt_fo.converged and opt_fo.alpha_opt is not None

    # Unsupported non-chart / non-SubspaceCBM objects raise TypeError in _compute_subspace_basis_digest
    with pytest.raises(TypeError, match="subspace CarbonBoxModel"):
        _compute_subspace_basis_digest(bal)

    # OpenChart-style .chart-backed CBM: differing trailing sink entries or _static_chart must not collide
    theta_sink_a = tuple(float(x) for x in base_lr) + (-2.0,)
    theta_sink_b = tuple(float(x) for x in base_lr) + (-0.5,)
    act_idx = tuple(range(base_lr.shape[0]))
    b_rows = tuple((float(basis_a[i, 0]),) for i in range(base_lr.shape[0]))
    base_ch = _MockOpenBaseChart(open_box_indices=(bal.n_boxes - 1,), base_log_total_mass=float(bal.log_total_mass))
    base_ch_alt = _MockOpenBaseChart(open_box_indices=(bal.n_boxes - 2,), base_log_total_mass=float(bal.log_total_mass))
    open_a = _MockChartBackedOpenSubspaceCBM(
        bal, _MockSubspaceChart(alpha0, base_ch, theta_sink_a, act_idx, b_rows)
    )
    open_b = _MockChartBackedOpenSubspaceCBM(
        bal, _MockSubspaceChart(alpha0, base_ch, theta_sink_b, act_idx, b_rows)
    )
    open_c = _MockChartBackedOpenSubspaceCBM(
        bal, _MockSubspaceChart(alpha0, base_ch_alt, theta_sink_a, act_idx, b_rows)
    )
    assert open_a.base_log_rates_free == open_b.base_log_rates_free
    assert "production_vector" in _MockSubspaceChartCBM.__dict__
    assert "production_vector" in _MockChartBackedOpenSubspaceCBM.__dict__
    np.testing.assert_allclose(mock_cbm.production_vector(), bal.production_vector())
    np.testing.assert_allclose(open_a.production_vector(), bal.production_vector())
    assert _compute_subspace_basis_digest(open_a) != _compute_subspace_basis_digest(open_b)
    assert _compute_subspace_basis_digest(open_a) != _compute_subspace_basis_digest(open_c)
    lin_open_a = build_linearized_dct_operator(open_a, ds, n_grid=16, pad_years=5.0)
    gf_open = GaussianField.zeros(lin_open_a.t_start, lin_open_a.t_end, n_grid=16, sigma=0.3, length_yr=4.0)
    with pytest.raises(ValueError, match="subspace_basis_digest"):
        eqx.filter_jit(lambda a_in: _build_field_cov_columns(open_b.with_alpha(a_in), ds, gf_open, lin_open_a))(
            alpha0
        )

    # Multi-mode SubspaceChart digest: orthogonal to (1, 2)^T must NOT collide and stays non-empty in JIT
    b2_one = np.zeros((base_lr.shape[0], 2), dtype=np.float64)
    b2_two = np.zeros((base_lr.shape[0], 2), dtype=np.float64)
    b2_one[0, :] = [0.04, 0.01]
    b2_two[0, :] = [0.02, 0.02]
    m2_one = _MockSubspaceChartCBM(bal, jnp.asarray(b2_one), jnp.array([0.05, -0.03]))
    m2_two = _MockSubspaceChartCBM(bal, jnp.asarray(b2_two), jnp.array([0.05, -0.03]))
    assert _compute_subspace_basis_digest(m2_one) != _compute_subspace_basis_digest(m2_two)
    expected_dig = _compute_subspace_basis_digest(mock_cbm)

    @jax.jit
    def _jit_static_digest_check(a_traced: jax.Array) -> jax.Array:
        traced_m = mock_cbm.with_alpha(a_traced)
        assert _compute_subspace_basis_digest(traced_m) == expected_dig
        return a_traced * 2.0

    _ = _jit_static_digest_check(alpha0)

    # _cbm_with_alpha updates both mock .with_alpha and SubspaceCBM cleanly
    a_shifted = jnp.array([-0.07], dtype=jnp.float64)
    mock_shifted = _cbm_with_alpha(mock_cbm, a_shifted)
    assert isinstance(mock_shifted, _MockSubspaceChartCBM)
    np.testing.assert_allclose(mock_shifted.alpha, a_shifted)
    assert _compute_subspace_basis_digest(mock_cbm) == _compute_subspace_basis_digest(mock_shifted)
    assert _compute_subspace_basis_digest(mock_cbm) != _compute_subspace_basis_digest(mock_other_basis)

    # LinearizedDCTOperator parity against SubspaceCBM and finite-difference JVP check
    lin_mock = build_linearized_dct_operator(mock_cbm, ds, n_grid=16, pad_years=5.0)
    lin_sub = build_linearized_dct_operator(sub_cbm, ds, n_grid=16, pad_years=5.0)
    assert isinstance(lin_mock, LinearizedDCTOperator)
    np.testing.assert_allclose(lin_mock.w_ref, lin_sub.w_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lin_mock.dw_dalpha, lin_sub.dw_dalpha, rtol=1e-11, atol=1e-11)
    assert lin_mock.init_basis_ref is not None and lin_sub.init_basis_ref is not None
    np.testing.assert_allclose(
        lin_mock.d_init_basis_dalpha, lin_sub.d_init_basis_dalpha, rtol=1e-11, atol=1e-11
    )

    eps = 1e-5
    op_p = build_dct_response_operator(
        mock_cbm.with_alpha(alpha0 + eps), ds, t_start=lin_mock.t_start, t_end=lin_mock.t_end, n_grid=16
    )
    op_m = build_dct_response_operator(
        mock_cbm.with_alpha(alpha0 - eps), ds, t_start=lin_mock.t_start, t_end=lin_mock.t_end, n_grid=16
    )
    np.testing.assert_allclose(
        np.asarray(lin_mock.dw_dalpha[0]),
        (np.asarray(op_p.w_dct) - np.asarray(op_m.w_dct)) / (2.0 * eps),
        rtol=1e-6,
        atol=1e-8,
    )

    # Basis-mismatch guard rejects applying lin_mock to a mock CBM with different basis
    gf = GaussianField.zeros(lin_mock.t_start, lin_mock.t_end, n_grid=16, sigma=0.3, length_yr=4.0)
    h_ok, _ = _build_field_cov_columns(mock_shifted, ds, gf, lin_mock)
    assert h_ok.shape == (ds.n_obs, 16 + bal.n_boxes)
    with pytest.raises(ValueError, match="subspace_basis_digest"):
        _build_field_cov_columns(mock_other_basis, ds, gf, lin_mock)

    # End-to-end optimize_gp_kernel & select_gp_kernel parity between mock_cbm and SubspaceCBM
    key = jax.random.PRNGKey(31)
    opt_mock = optimize_gp_kernel(
        mock_cbm, ds, "matern32", optimize_cbm=True, multi_start=1, n_grid=16, pad_years=5.0, rng_key=key
    )
    opt_sub = optimize_gp_kernel(
        sub_cbm, ds, "matern32", optimize_cbm=True, multi_start=1, n_grid=16, pad_years=5.0, rng_key=key
    )
    assert isinstance(opt_mock.cbm_opt, _MockSubspaceChartCBM)
    assert opt_mock.alpha_opt is not None and opt_sub.alpha_opt is not None
    np.testing.assert_allclose(opt_mock.alpha_opt, opt_sub.alpha_opt, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(opt_mock.phi_map, opt_sub.phi_map, rtol=1e-9, atol=1e-9)
    assert math.isclose(
        float(opt_mock.log_hyper_evidence), float(opt_sub.log_hyper_evidence), rel_tol=1e-9
    )

    sel_mock = select_gp_kernel(
        mock_cbm,
        ds,
        ["matern12", "matern32"],
        optimize_cbm=True,
        multi_start=1,
        n_grid=16,
        pad_years=5.0,
        n_posterior_samples=4,
        rng_key=key,
    )
    sel_sub = select_gp_kernel(
        sub_cbm,
        ds,
        ["matern12", "matern32"],
        optimize_cbm=True,
        multi_start=1,
        n_grid=16,
        pad_years=5.0,
        n_posterior_samples=4,
        rng_key=key,
    )
    assert sel_mock.best_result.alpha_opt is not None
    assert all(r.converged and math.isfinite(float(r.log_hyper_evidence)) for r in sel_mock.rankings)
    assert sel_mock.names == sel_sub.names
    np.testing.assert_allclose(
        sel_mock.log_hyper_evidences, sel_sub.log_hyper_evidences, rtol=1e-9, atol=1e-9
    )
    jax.clear_caches()
    tt_fields._SPEC_JIT_CACHE.clear()
