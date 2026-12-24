"""Unit tests for cross-module inference deduplication, sampler decomposition, and SubspaceCBM decoupling."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ticktack as tt
import ticktack.fitting as ttf
import ticktack.likelihood as ttl
import ticktack.sampling as tts
from ticktack.cbm import BalancedCBM, SubspaceCBM
from ticktack.data import Dataset, TreeRingSeries
from ticktack.fields import GaussianField, LogGaussianField, MaternSpectrum
from ticktack.fisher import (
    FisherPrior,
    FisherSettings,
    cbm_gp_fisher_spectrum,
    expected_fisher,
    regularized_inverse,
)
from ticktack.likelihood import (
    LinearMarginalConfig,
    ParameterSpace,
    ParamSpec,
    _eval_model_log_likelihood,
    joint_log_likelihood,
    marginal_log_likelihood,
)
from ticktack.model import RadiocarbonModel
from ticktack.plotting import plot_evidence_grid, plot_field_draws
from ticktack.production import LinearTrend, MiyakeSpike, SteadyProduction


def _make_compact_spike_problem() -> tuple[RadiocarbonModel, Dataset, ParameterSpace, LinearMarginalConfig]:
    """Build a small asymmetric synthetic 2-parameter MiyakeSpike inference problem."""
    cbm = tt.load_preset("Miyake17", kind="balanced", miyake17_closure="closed_shallow")
    spike_true = MiyakeSpike(t_start=774.4, duration=0.25, fluence=7.3)
    prod_true = SteadyProduction() + spike_true
    model_true = RadiocarbonModel(cbm, prod_true)
    t_years = np.arange(770.0, 784.0, 1.0)
    sigma = np.linspace(1.1, 2.3, t_years.size)
    series_tmpl = TreeRingSeries(
        years=t_years,
        d14c=np.zeros_like(t_years),
        sigma_d14c=sigma,
        hemisphere="north",
        name="synth_nh",
    )
    ds_tmpl = Dataset((series_tmpl,))
    y_clean = np.asarray(model_true.predict_d14c(ds_tmpl, concat=True)) + 12.5
    rng = np.random.default_rng(1234)
    y_obs = y_clean + rng.normal(0.0, sigma)
    series = TreeRingSeries(
        years=t_years,
        d14c=y_obs,
        sigma_d14c=sigma,
        hemisphere="north",
        name="synth_nh",
    )
    ds = Dataset((series,))

    spike_init = MiyakeSpike(t_start=774.2, duration=0.35, fluence=6.0)
    model = RadiocarbonModel(cbm, SteadyProduction() + spike_init)
    pspace = ParameterSpace(
        model,
        [
            ParamSpec.normal("production.spike.t_start", mean=774.5, sd=0.6),
            ParamSpec.lognormal("production.spike.fluence", median=6.5, sigma_log=0.4),
        ],
    )
    cfg = LinearMarginalConfig(offset_mode="hierarchical", global_prior_sd=50.0, lab_prior_sd=1.5)
    return model, ds, pspace, cfg


# ---------------------------------------------------------------------------
# 1. Shared log-likelihood dispatch & fitting.py deduplication
# ---------------------------------------------------------------------------


def test_eval_model_log_likelihood_shared_and_matches_direct_modes() -> None:
    """fitting & sampling share likelihood._eval_model_log_likelihood without local duplicates."""
    assert not hasattr(ttf, "_eval_log_likelihood")
    assert not hasattr(ttf, "_eval_log_posterior")
    assert not hasattr(ttf, "_eval_fast_log_lk_jit")
    assert not hasattr(ttf, "_bfgs_obj")
    assert not hasattr(tts, "_eval_single_loglike")
    assert ttf._eval_model_log_likelihood is _eval_model_log_likelihood
    assert tts._eval_model_log_likelihood is _eval_model_log_likelihood

    model, ds, pspace, cfg = _make_compact_spike_problem()
    # Marginal mode (non-unit sigma_jitter)
    ll_dispatch = _eval_model_log_likelihood(model, ds, cfg, sigma_jitter=0.45, parameter_space=pspace)
    ll_direct = marginal_log_likelihood(model, ds, cfg, sigma_jitter=0.45)
    assert np.isclose(float(ll_dispatch), float(ll_direct), rtol=0.0, atol=1e-13)

    # Joint mode (LogGaussianField with marginalize_field=False)
    lgf = LogGaussianField(
        jnp.linspace(-0.2, 0.25, 16, dtype=jnp.float64),
        t_start=766.0,
        t_end=786.0,
        kernel=MaternSpectrum(sigma=0.35, length_yr=12.0),
    )
    model_joint = RadiocarbonModel(model.cbm, lgf)
    cfg_joint = LinearMarginalConfig(
        offset_mode="hierarchical", global_prior_sd=50.0, lab_prior_sd=1.5, marginalize_field=False
    )
    ll_j_disp = _eval_model_log_likelihood(model_joint, ds, cfg_joint, sigma_jitter=0.45)
    ll_j_dir = joint_log_likelihood(model_joint, ds, cfg=cfg_joint, sigma_jitter=0.45)
    assert np.isclose(float(ll_j_disp), float(ll_j_dir), rtol=0.0, atol=1e-13)


def test_fit_map_zero_dim_and_laplace_hessian_agreement() -> None:
    """fit_map handles d=0 via shared dispatch and fwd/rev Laplace covariances match FD."""
    model, ds, pspace, cfg = _make_compact_spike_problem()

    # Zero-dimensional ParameterSpace
    pspace0 = ParameterSpace(model, [])
    for space in ("unconstrained", "constrained"):
        res0 = ttf.fit_map(model, ds, pspace0, cfg, map_space=space, compute_linear_posterior=False)
        lk_ref = float(marginal_log_likelihood(model, ds, cfg))
        assert res0.converged
        assert np.isclose(float(res0.log_likelihood), lk_ref, rtol=0.0, atol=1e-12)
        assert np.isclose(float(res0.log_posterior), lk_ref, rtol=0.0, atol=1e-12)

    # 2D BFGS MAP + exact log_likelihood consistency + fwd/rev/FD Laplace covariance agreement
    # in BOTH unconstrained and constrained spaces (ParamSpec.lognormal has non-zero exp Jacobian)
    spec = ttl._make_fast_unconstrained_loglike(model, ds, pspace, cfg, sigma_jitter=0.3)
    eps = 1e-5
    eye = jnp.eye(2, dtype=jnp.float64)
    u_maps: dict[str, np.ndarray] = {}
    for space in ("unconstrained", "constrained"):
        res = ttf.fit_map(
            model, ds, pspace, cfg, method="BFGS", map_space=space,
            sigma_jitter=0.3, compute_linear_posterior=False,
        )
        lk_at_map = float(marginal_log_likelihood(res.model, ds, cfg, sigma_jitter=0.3))
        lp_at_map = lk_at_map + float(
            pspace.log_prior_unconstrained(res.u_map, target_space=space)
        )
        assert np.isclose(float(res.log_likelihood), lk_at_map, rtol=1e-11, atol=1e-11)
        assert np.isclose(float(res.log_posterior), lp_at_map, rtol=1e-11, atol=1e-11)
        u_maps[space] = np.asarray(res.u_map)

        cov_fwd = np.asarray(ttf._laplace_cov_fwd_jit(res.u_map, spec, 1e-6, space))
        cov_rev = np.asarray(ttf._laplace_cov_rev_jit(res.u_map, spec, 1e-6, space))
        assert np.allclose(cov_fwd, cov_rev, rtol=1e-10, atol=1e-12)
        assert np.allclose(np.asarray(res.laplace_cov), cov_fwd, rtol=1e-10, atol=1e-12)

        # Independent central-FD Hessian reference at an off-MAP asymmetric point
        u_test = res.u_map + jnp.array([0.12, -0.09], dtype=jnp.float64)
        cols = [
            (
                ttf._neg_log_post_grad_jit(u_test + eps * eye[i], spec, space)
                - ttf._neg_log_post_grad_jit(u_test - eps * eye[i], spec, space)
            )
            / (2.0 * eps)
            for i in range(2)
        ]
        h_fd = jnp.column_stack(cols)
        cov_fd = np.asarray(ttf._regularize_hessian_to_cov(h_fd, pspace.prior_sds, 1e-6))
        cov_ad = np.asarray(ttf._laplace_cov_fwd_jit(u_test, spec, 1e-6, space))
        assert np.allclose(cov_ad, cov_fd, rtol=1e-6, atol=1e-8)

    # Non-trivial exp bijector shifts the constrained MAP away from the unconstrained MAP
    assert not np.allclose(u_maps["unconstrained"], u_maps["constrained"], rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Decomposed sample_nuts helpers & end-to-end execution
# ---------------------------------------------------------------------------


def test_precondition_nuts_mass_matrix_asymmetric_dense_and_diag() -> None:
    """_precondition_nuts_mass_matrix rescales cov_u to z-space and clips eigenspectrum."""
    cov_u = jnp.array([[0.36, -0.18], [-0.18, 25.0]], dtype=jnp.float64)
    prior_sds = jnp.array([0.5, 2.0], dtype=jnp.float64)
    expected_z = np.array([[1.44, -0.18], [-0.18, 6.25]], dtype=np.float64)

    l_z, inv_dense = tts._precondition_nuts_mass_matrix(cov_u, prior_sds, dense_mass=True)
    assert l_z is not None and inv_dense is not None
    mat = np.asarray(inv_dense[("z",)])
    assert np.allclose(mat, expected_z, rtol=1e-12, atol=1e-12)
    assert np.allclose(mat, np.asarray(l_z @ l_z.T), rtol=1e-12, atol=1e-12)

    # Diagonal mode returns 1D diagonal of the exact same regularized z-space covariance
    _, inv_diag = tts._precondition_nuts_mass_matrix(cov_u, prior_sds, dense_mass=False)
    assert inv_diag is not None
    assert np.allclose(np.asarray(inv_diag[("z",)]), np.diag(expected_z), rtol=1e-12, atol=1e-12)

    # Matrix whose z-space eigenvalues (1e-9, 50.0) cross both 1e-6 and 10.0 clip bounds
    c, s = math.cos(0.6), math.sin(0.6)
    q_rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    cov_z_extreme = q_rot @ np.diag([1e-9, 50.0]) @ q_rot.T
    cov_u_extreme = jnp.asarray(
        cov_z_extreme * np.outer(np.asarray(prior_sds), np.asarray(prior_sds)),
        dtype=jnp.float64,
    )
    l_z_clip, inv_clip = tts._precondition_nuts_mass_matrix(
        cov_u_extreme, prior_sds, dense_mass=True
    )
    assert l_z_clip is not None and inv_clip is not None
    expected_clip = q_rot @ np.diag([1e-6, 10.0]) @ q_rot.T
    mat_clip = np.asarray(inv_clip[("z",)])
    assert np.allclose(mat_clip, expected_clip, rtol=1e-10, atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(mat_clip), [1e-6, 10.0], rtol=1e-10, atol=1e-12)
    assert np.allclose(mat_clip, np.asarray(l_z_clip @ l_z_clip.T), rtol=1e-10, atol=1e-12)


def test_resolve_nuts_center_and_cov_handles_nonfinite_and_laplace_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite init_u skips Laplace evaluation, and Laplace errors warn and fall back cleanly."""
    model, ds, pspace, cfg = _make_compact_spike_problem()
    spec = ttl._make_fast_unconstrained_loglike(model, ds, pspace, cfg, None)

    called = False

    def _boom(*_args: object, **_kwargs: object) -> jax.Array:
        nonlocal called
        called = True
        raise RuntimeError("synthetic Hessian failure")

    monkeypatch.setattr(tts, "_laplace_covariance", _boom)

    # Non-finite init_u must NOT invoke _laplace_covariance at NaN/inf coordinates
    z_nan, cov_nan, _ = tts._resolve_nuts_center_and_cov(
        spec, jax.random.PRNGKey(0), init_map=False,
        init_u=jnp.array([jnp.nan, 0.0], dtype=jnp.float64), init_cov_u=None,
    )
    assert z_nan is None and cov_nan is None and not called

    # Valid init_map=False path catches _laplace_covariance errors and emits RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        z_ok, cov_fb, _ = tts._resolve_nuts_center_and_cov(
            spec, jax.random.PRNGKey(0), init_map=False, init_u=None, init_cov_u=None
        )
    assert called and z_ok is not None and cov_fb is None
    assert any("Laplace covariance warm-start fallback" in str(w.message) for w in caught)


def test_sample_nuts_decomposed_end_to_end() -> None:
    """Decomposed sample_nuts matches exact log_likelihood and recovers synthetic parameters."""
    model, ds, pspace, cfg = _make_compact_spike_problem()
    t_fine = np.linspace(772.0, 780.0, 9)
    idata = tts.sample_nuts(
        model,
        ds,
        pspace,
        cfg,
        num_warmup=24,
        num_samples=32,
        num_chains=2,
        reconstruct_linear=True,
        t_fine=t_fine,
        hemisphere="north",
        rng_key=jax.random.PRNGKey(7),
    )
    t_draws = idata.posterior["production__spike__t_start"].values
    f_draws = idata.posterior["production__spike__fluence"].values
    off_draws = idata.posterior["offset_global"].values
    assert off_draws.shape == (2, 32)
    assert idata.posterior_predictive["q_fine"].shape == (2, 32, 9)
    assert idata.posterior_predictive["d14c_fine"].shape == (2, 32, 9)
    assert np.all(np.isfinite(idata.sample_stats["lp"].values))

    # Pointwise check: stored log_likelihood["obs"] matches direct marginal_log_likelihood at draw (0, 0)
    m0 = model.set("production.spike.t_start", float(t_draws[0, 0])).set(
        "production.spike.fluence", float(f_draws[0, 0])
    )
    ll_ref = float(marginal_log_likelihood(m0, ds, cfg))
    assert np.isclose(float(idata.log_likelihood["obs"].values[0, 0, 0]), ll_ref, rtol=1e-11, atol=1e-11)

    # Posterior means recover synthetic truth (t_start=774.4, fluence=7.3, offset_global=12.5)
    assert abs(float(np.mean(t_draws)) - 774.4) < 0.8
    assert abs(float(np.mean(f_draws)) - 7.3) < 2.5
    assert abs(float(np.mean(off_draws)) - 12.5) < 4.0
    assert float(np.max(idata.posterior_predictive["q_fine"].values)) > float(model.q_std)
    assert float(np.mean(idata.posterior_predictive["d14c_fine"].values)) > 5.0


# ---------------------------------------------------------------------------
# 3. Decomposed sample_smc helpers & end-to-end execution
# ---------------------------------------------------------------------------


def test_select_next_smc_beta_and_lee_whiteley_variance() -> None:
    """Verify exact ESS bisection and Lee-Whiteley single-run ancestor variance formula."""
    rng = np.random.default_rng(99)
    lk_np = rng.normal(-40.0, 12.0, size=200)
    target_ess = 0.75 * 200
    beta_next = tts._select_next_smc_beta(0.1, lk_np, target_ess)
    assert 0.1 < beta_next < 1.0
    lw = (beta_next - 0.1) * lk_np
    w = np.exp(lw - np.max(lw))
    w /= np.sum(w)
    ess_hit = float(1.0 / np.sum(w * w))
    assert abs(ess_hit - target_ess) / target_ess < 1e-3

    # When ESS at beta=1 already exceeds target, snaps immediately to 1.0
    assert tts._select_next_smc_beta(0.0, np.zeros(50), 37.5) == 1.0

    # Lee & Whiteley (2018) diverse vs partially coalesced vs severely depleted
    n_p = 40
    unif = jnp.ones((n_p,), dtype=jnp.float64) / n_p
    var_div, ress_div = tts._lee_whiteley_log_evidence_var(
        jnp.arange(n_p, dtype=jnp.int32), unif, n_steps=3, step_rel_vars=[0.01, 0.02, 0.01]
    )
    assert np.isclose(ress_div, float(n_p), rtol=1e-12)
    assert np.isclose(var_div, 0.04, rtol=1e-12)

    # 4 equal surviving root ancestors across 2 bridges: sum B_r^2 = 4 * (0.25)^2 = 0.25
    eve_coal = jnp.repeat(jnp.arange(4, dtype=jnp.int32), n_p // 4)
    var_coal, ress_coal = tts._lee_whiteley_log_evidence_var(
        eve_coal, unif, n_steps=2, step_rel_vars=[0.01, 0.01]
    )
    expected_ratio = ((n_p / (n_p - 1)) ** 2) * (1.0 - 0.25)
    assert np.isclose(ress_coal, 4.0, rtol=1e-12)
    assert np.isclose(var_coal, -math.log(expected_ratio), rtol=1e-12)

    # Complete collapse onto 1 root ancestor emits RuntimeWarning
    eve_collapse = jnp.zeros((n_p,), dtype=jnp.int32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        var_col, ress_col = tts._lee_whiteley_log_evidence_var(
            eve_collapse, unif, n_steps=2, step_rel_vars=[0.01, 0.01]
        )
    assert np.isclose(ress_col, 1.0, rtol=1e-12)
    assert np.isclose(var_col, math.log(n_p), rtol=1e-12)
    assert any("root-ancestor depletion" in str(w.message) for w in caught)


def test_sample_smc_decomposed_zero_dim_and_modes() -> None:
    """Decomposed sample_smc matches d=0 likelihood and 2D Gauss-Hermite log-evidence across modes."""
    model, ds, pspace, cfg = _make_compact_spike_problem()
    pspace0 = ParameterSpace(model, [])
    smc0 = tts.sample_smc(model, ds, pspace0, cfg, num_particles=12, rng_key=jax.random.PRNGKey(3))
    lk_ref = float(marginal_log_likelihood(model, ds, cfg))
    assert np.isclose(float(smc0.log_evidence), lk_ref, rtol=0.0, atol=1e-12)
    assert float(smc0.log_evidence_err) == 0.0

    # Independent 2D Gauss-Hermite quadrature reference for ln Z = ln E_{z ~ N(0, I_2)}[L(mu + sd * z)]
    gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
    z_1d = math.sqrt(2.0) * gh_x
    log_w_1d = np.log(gh_w) - 0.5 * math.log(math.pi)
    z0, z1 = np.meshgrid(z_1d, z_1d, indexing="ij")
    lw_grid = (log_w_1d[:, None] + log_w_1d[None, :]).reshape(-1)
    z_grid = np.stack([z0.reshape(-1), z1.reshape(-1)], axis=-1)
    u_grid = (
        np.asarray(pspace.prior_means)[None, :]
        + np.asarray(pspace.prior_sds)[None, :] * z_grid
    )
    fast_spec = ttl._make_fast_unconstrained_loglike(model, ds, pspace, cfg, None)
    ll_grid = np.asarray(tts._vmap_fast_lk_jit(fast_spec, jnp.asarray(u_grid, dtype=jnp.float64)))
    terms = lw_grid + ll_grid
    t_max = float(np.max(terms))
    ln_z_quad = t_max + math.log(float(np.sum(np.exp(terms - t_max))))

    for mode, n_part in (("laplace_tempered", 128), ("prior", 96), ("ensemble", 96)):
        res = tts.sample_smc(
            model,
            ds,
            pspace,
            cfg,
            num_particles=n_part,
            num_mcmc_steps=4,
            proposal_mode=mode,
            rng_key=jax.random.PRNGKey(11),
        )
        assert float(res.log_evidence_err) >= 0.0
        assert abs(float(res.log_evidence) - ln_z_quad) <= 4.0 * float(res.log_evidence_err) + 0.15
        assert float(res.tempering_betas[0]) == 0.0
        assert float(res.tempering_betas[-1]) == 1.0
        assert res.particles.shape == (n_part, 2)
        assert np.isclose(float(jnp.sum(res.weights)), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. SubspaceCBM decoupling, Rule-10 docstrings, REML Fisher, & AST shape
# ---------------------------------------------------------------------------


def test_is_subspace_cbm_and_entry_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_is_subspace_cbm checks SubspaceCBM or alpha-bearing is_subspace charts; plain CBMs fail fast."""
    cbm = tt.load_preset("Miyake17", kind="balanced", miyake17_closure="closed_shallow")
    assert isinstance(cbm, BalancedCBM)
    assert not tts._is_subspace_cbm(cbm)

    sub = SubspaceCBM(
        cbm.topology,
        base_log_rates_free=cbm.log_rates_free,
        basis=jnp.eye(cbm.log_rates_free.size, 2, dtype=jnp.float64),
        base_log_total_mass=cbm.log_total_mass,
    )
    assert tts._is_subspace_cbm(sub)

    class _NoAlphaSubspaceStub(BalancedCBM):
        is_subspace: bool = True

    bad_stub = _NoAlphaSubspaceStub(
        cbm.topology,
        log_rates_free=cbm.log_rates_free,
        log_total_mass=cbm.log_total_mass,
    )
    assert not tts._is_subspace_cbm(bad_stub)

    class _ChartSubspaceStub(BalancedCBM):
        is_subspace: bool = True

        @property
        def alpha(self) -> jax.Array:
            return jnp.zeros((2,), dtype=jnp.float64)

    stub = _ChartSubspaceStub(
        cbm.topology,
        log_rates_free=cbm.log_rates_free,
        log_total_mass=cbm.log_total_mass,
    )
    assert not isinstance(stub, SubspaceCBM)
    assert tts._is_subspace_cbm(stub)

    # Plain BalancedCBM and alpha-less stubs fail immediately at entry (0 fit_map calls)
    _, ds, _, cfg = _make_compact_spike_problem()
    gf = GaussianField(
        jnp.zeros((24,), dtype=jnp.float64),
        t_start=765.0,
        t_end=786.0,
        kernel=MaternSpectrum(sigma=0.25, length_yr=8.0),
    )
    fit_map_calls = 0

    def _forbid_fit_map(*_args: object, **_kwargs: object) -> object:
        nonlocal fit_map_calls
        fit_map_calls += 1
        raise AssertionError("fit_map must not run before CBM entry validation")

    monkeypatch.setattr(tts, "_fit_map_quietly", _forbid_fit_map)
    for rejected in (cbm, bad_stub):
        rej_model = RadiocarbonModel(rejected, SteadyProduction() + gf)
        with pytest.raises(TypeError, match="to_subspace"):
            tts.fit_subspace_cbm_gp(rej_model, ds, ParameterSpace(rej_model, []), cfg)
    assert fit_map_calls == 0


def test_closed_form_gaussian_oracle_for_likelihood_map_smc_and_reml_fisher() -> None:
    """Independent dense NumPy conjugate Gaussian and REML Slepian-Bangs oracles."""
    cbm = tt.load_preset("Miyake17", kind="balanced", miyake17_closure="closed_shallow")
    t_years = np.arange(770.0, 782.0, 1.0)
    sigma = np.linspace(1.2, 2.4, t_years.size)
    slope_true = 0.08
    trend_true = LinearTrend(slope=slope_true, t_ref=775.0, switched_on=False)
    model_true = RadiocarbonModel(cbm, SteadyProduction() + trend_true)
    ds_tmpl = Dataset(
        (TreeRingSeries(years=t_years, d14c=np.zeros_like(t_years), sigma_d14c=sigma, hemisphere="north", name="s1"),)
    )
    rng = np.random.default_rng(2026)
    y_obs = np.asarray(model_true.predict_d14c(ds_tmpl, concat=True)) + 9.0 + rng.normal(0.0, sigma)
    ds = Dataset(
        (TreeRingSeries(years=t_years, d14c=y_obs, sigma_d14c=sigma, hemisphere="north", name="s1"),)
    )

    # 1. Closed-form conjugate Gaussian oracle for linear slope parameter with marginalized shared offset
    model = RadiocarbonModel(cbm, SteadyProduction() + LinearTrend(slope=0.0, t_ref=775.0, switched_on=False))
    mu_u, sd_u, sd_off = 0.02, 0.15, 25.0
    pspace = ParameterSpace(model, [ParamSpec.normal("production.trend.slope", mean=mu_u, sd=sd_u)])
    cfg = LinearMarginalConfig(
        offset_mode="shared", global_prior_sd=sd_off, marginalize_trend=False
    )

    d0 = np.asarray(model.predict_d14c(ds, concat=True), dtype=np.float64)
    d1 = np.asarray(model.set("production.trend.slope", 1.0).predict_d14c(ds, concat=True), dtype=np.float64)
    h_slope = d1 - d0
    # Shared offset column r_ss_ratio at troposphere box (= 1.0 for single-troposphere Miyake17)
    x_off = np.ones((t_years.size, 1), dtype=np.float64)
    sigma_eff = np.diag(sigma**2) + (sd_off**2) * (x_off @ x_off.T)
    r_at_u = y_obs - (d0 + slope_true * h_slope)
    sign_s, logdet_s = np.linalg.slogdet(sigma_eff)
    assert sign_s > 0.0
    ln_l_oracle = -0.5 * (
        float(r_at_u @ np.linalg.solve(sigma_eff, r_at_u))
        + float(logdet_s)
        + t_years.size * math.log(2.0 * math.pi)
    )
    ll_tt = float(_eval_model_log_likelihood(model_true, ds, cfg, sigma_jitter=None, parameter_space=pspace))
    assert np.isclose(ll_tt, ln_l_oracle, rtol=1e-12, atol=1e-12)

    # Exact conjugate Gaussian posterior mean, variance, and marginal evidence ln Z
    prec_post = (1.0 / sd_u**2) + float(h_slope @ np.linalg.solve(sigma_eff, h_slope))
    var_post = 1.0 / prec_post
    u_post = var_post * (
        mu_u / (sd_u**2) + float(h_slope @ np.linalg.solve(sigma_eff, y_obs - d0))
    )
    sigma_marg = sigma_eff + (sd_u**2) * np.outer(h_slope, h_slope)
    r_prior = y_obs - (d0 + mu_u * h_slope)
    _, logdet_m = np.linalg.slogdet(sigma_marg)
    ln_z_oracle = -0.5 * (
        float(r_prior @ np.linalg.solve(sigma_marg, r_prior))
        + float(logdet_m)
        + t_years.size * math.log(2.0 * math.pi)
    )

    map_res = ttf.fit_map(model, ds, pspace, cfg, method="BFGS", compute_linear_posterior=False)
    assert np.isclose(float(map_res.u_map[0]), u_post, rtol=1e-6, atol=1e-8)
    assert np.isclose(float(map_res.laplace_cov[0, 0]), var_post, rtol=1e-6, atol=1e-8)

    smc_res = tts.sample_smc(
        model, ds, pspace, cfg, num_particles=128, num_mcmc_steps=4, rng_key=jax.random.PRNGKey(21)
    )
    assert abs(float(smc_res.log_evidence) - ln_z_oracle) <= 4.0 * float(smc_res.log_evidence_err) + 0.15

    # 2. Independent dense NumPy REML Slepian-Bangs Fisher oracle (CBM-independent per_series X_inf)
    gf = GaussianField(
        jnp.zeros((20,), dtype=jnp.float64),
        t_start=766.0,
        t_end=785.0,
        kernel=MaternSpectrum(sigma=0.25, length_yr=8.0),
    )
    cfg_reml = LinearMarginalConfig(offset_mode="per_series", global_prior_sd=math.inf)
    spec = cbm_gp_fisher_spectrum(
        cbm,
        ds,
        gf,
        marginal_config=cfg_reml,
        prior=FisherPrior(cbm_sd=0.25),
        settings=FisherSettings(include_covariance_fisher=True),
    )

    def _mu_and_cov_np(log_rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cbm_v = cbm.set("log_rates_free", jnp.asarray(log_rates, dtype=jnp.float64))
        mod_v = RadiocarbonModel(cbm_v, gf)
        mu_v = np.asarray(RadiocarbonModel(cbm_v, SteadyProduction()).predict_d14c(ds, concat=True))
        x_v, _, ps_v = ttl._build_marginal_design(mod_v, ds, cfg_reml)
        fin = np.isfinite(np.asarray(ps_v)) & (np.asarray(ps_v) > 0.0)
        h_v = np.asarray(x_v)[:, fin] * np.asarray(ps_v)[None, fin]
        return mu_v, np.diag(sigma**2) + h_v @ h_v.T

    theta0 = np.asarray(cbm.log_rates_free, dtype=np.float64)
    _, sig0 = _mu_and_cov_np(theta0)
    x_inf = np.ones((t_years.size, 1), dtype=np.float64)
    sig0_inv = np.linalg.inv(sig0)
    s_inv_x = sig0_inv @ x_inf
    p_reml = sig0_inv - s_inv_x @ np.linalg.solve(x_inf.T @ s_inv_x, s_inv_x.T)

    p_free = theta0.size
    eps_fd = 1e-5
    d_mu = []
    d_sig = []
    for i in range(p_free):
        e_i = np.zeros(p_free, dtype=np.float64)
        e_i[i] = eps_fd
        mu_p, sig_p = _mu_and_cov_np(theta0 + e_i)
        mu_m, sig_m = _mu_and_cov_np(theta0 - e_i)
        d_mu.append((mu_p - mu_m) / (2.0 * eps_fd))
        d_sig.append((sig_p - sig_m) / (2.0 * eps_fd))

    f_ref = np.zeros((p_free, p_free), dtype=np.float64)
    for i in range(p_free):
        for j in range(p_free):
            mean_term = float(d_mu[i] @ (p_reml @ d_mu[j]))
            cov_term = 0.5 * float(np.trace(p_reml @ d_sig[i] @ p_reml @ d_sig[j]))
            f_ref[i, j] = mean_term + cov_term

    active = np.asarray(spec.active_mask, dtype=bool)
    f_tt_act = np.asarray(spec.marginal_fisher, dtype=np.float64)[np.ix_(active, active)]
    assert np.allclose(f_tt_act, f_ref, rtol=1e-4, atol=1e-6)


def test_rule10_docstrings_reml_fisher_and_function_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No virgil provenance notes remain; REML Fisher works; sample_nuts/smc < 80 AST code lines."""
    for fn in (expected_fisher, regularized_inverse, plot_field_draws, plot_evidence_grid):
        doc = inspect.getdoc(fn) or ""
        assert "virgil" not in doc.lower(), f"Found virgil provenance note in {fn.__name__}"

    # Quick smoke check of REML Slepian-Bangs path with inf global_prior_sd
    cbm = tt.load_preset("Miyake17", kind="balanced", miyake17_closure="closed_shallow")
    _, ds, _, _ = _make_compact_spike_problem()
    gf = GaussianField(
        jnp.zeros((24,), dtype=jnp.float64),
        t_start=765.0,
        t_end=786.0,
        kernel=MaternSpectrum(sigma=0.25, length_yr=8.0),
    )
    cfg_reml = LinearMarginalConfig(offset_mode="shared", global_prior_sd=math.inf)
    spec = cbm_gp_fisher_spectrum(
        cbm,
        ds,
        gf,
        marginal_config=cfg_reml,
        prior=FisherPrior(cbm_sd=0.25),
        settings=FisherSettings(include_covariance_fisher=True),
    )
    assert np.all(np.isfinite(np.asarray(spec.eigenvalues)))
    assert float(spec.d_eff) >= 0.0

    # Verify sample_nuts and sample_smc AST code line counts are strictly < 80
    # without mutating global sys.path
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / ".github" / "scripts" / "check_ratchets.py"
    mod_spec = importlib.util.spec_from_file_location("_check_ratchets_local", script_path)
    assert mod_spec is not None and mod_spec.loader is not None
    ratchets_mod = importlib.util.module_from_spec(mod_spec)
    monkeypatch.setitem(sys.modules, mod_spec.name, ratchets_mod)
    mod_spec.loader.exec_module(ratchets_mod)

    src = Path(tts.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    code_lines = ratchets_mod.code_line_numbers(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("sample_nuts", "sample_smc"):
            end_ln = node.end_lineno or node.lineno
            n_code = sum(1 for ln in range(node.lineno, end_ln + 1) if ln in code_lines)
            assert n_code < 80, f"{node.name} has {n_code} AST code lines (expected < 80)"
