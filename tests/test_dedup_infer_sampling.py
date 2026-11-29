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
from ticktack.fisher import cbm_gp_fisher_spectrum, expected_fisher, regularized_inverse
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
from ticktack.production import MiyakeSpike, SteadyProduction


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

    l_z, inv_dense = tts._precondition_nuts_mass_matrix(cov_u, prior_sds, dense_mass=True)
    assert l_z is not None and inv_dense is not None
    mat = np.asarray(inv_dense[("z",)])
    assert np.allclose(mat, np.asarray(l_z @ l_z.T), rtol=1e-12, atol=1e-12)
    evals = np.linalg.eigvalsh(mat)
    assert np.all(evals >= 1e-6 - 1e-12)
    assert np.all(evals <= 10.0 + 1e-12)

    # Diagonal mode returns 1D diagonal of the exact same regularized z-space covariance
    _, inv_diag = tts._precondition_nuts_mass_matrix(cov_u, prior_sds, dense_mass=False)
    assert inv_diag is not None
    assert np.allclose(np.asarray(inv_diag[("z",)]), np.diag(mat), rtol=1e-12, atol=1e-12)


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
    """Decomposed sample_nuts runs cleanly with linear + fine-grid reconstruction."""
    model, ds, pspace, cfg = _make_compact_spike_problem()
    t_fine = np.linspace(772.0, 780.0, 9)
    idata = tts.sample_nuts(
        model,
        ds,
        pspace,
        cfg,
        num_warmup=12,
        num_samples=16,
        num_chains=2,
        reconstruct_linear=True,
        t_fine=t_fine,
        rng_key=jax.random.PRNGKey(7),
    )
    assert "production__spike__t_start" in idata.posterior
    assert "production__spike__fluence" in idata.posterior
    assert "offset_global" in idata.posterior
    assert "offset_lab" in idata.posterior
    assert idata.posterior["offset_global"].shape == (2, 16)
    assert idata.posterior_predictive["q_fine"].shape == (2, 16, 9)
    assert idata.posterior_predictive["d14c_fine"].shape == (2, 16, 9)
    assert np.all(np.isfinite(idata.sample_stats["lp"].values))
    assert np.all(np.isfinite(idata.log_likelihood["obs"].values))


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
    """Decomposed sample_smc preserves d=0 fast path and all three proposal modes."""
    model, ds, pspace, cfg = _make_compact_spike_problem()
    pspace0 = ParameterSpace(model, [])
    smc0 = tts.sample_smc(model, ds, pspace0, cfg, num_particles=12, rng_key=jax.random.PRNGKey(3))
    lk_ref = float(marginal_log_likelihood(model, ds, cfg))
    assert np.isclose(float(smc0.log_evidence), lk_ref, rtol=0.0, atol=1e-12)
    assert float(smc0.log_evidence_err) == 0.0

    for mode in ("laplace_tempered", "prior", "ensemble"):
        res = tts.sample_smc(
            model,
            ds,
            pspace,
            cfg,
            num_particles=24,
            num_mcmc_steps=2,
            proposal_mode=mode,
            rng_key=jax.random.PRNGKey(11),
        )
        assert np.isfinite(float(res.log_evidence))
        assert float(res.log_evidence_err) >= 0.0
        assert float(res.tempering_betas[0]) == 0.0
        assert float(res.tempering_betas[-1]) == 1.0
        assert res.particles.shape == (24, 2)
        assert np.isclose(float(jnp.sum(res.weights)), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. SubspaceCBM decoupling, Rule-10 docstrings, REML Fisher, & AST shape
# ---------------------------------------------------------------------------


def test_is_subspace_cbm_decouples_from_hardcoded_subclass() -> None:
    """_is_subspace_cbm and fit_subspace_cbm_gp's CBM guard accept SubspaceCBM and alpha-bearing is_subspace CBMs."""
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

    # fit_subspace_cbm_gp rejects plain BalancedCBM and alpha-less stubs at entry with TypeError
    _, ds, _, cfg = _make_compact_spike_problem()
    for rejected in (cbm, bad_stub):
        rej_model = RadiocarbonModel(rejected, SteadyProduction())
        with pytest.raises(TypeError, match="SubspaceCBM"):
            tts.fit_subspace_cbm_gp(rej_model, ds, ParameterSpace(rej_model, []), cfg)

    # An alpha-bearing is_subspace=True CBM clears the CBM entry guard and reaches the GaussianField check
    stub_model = RadiocarbonModel(stub, SteadyProduction())
    with pytest.raises(ValueError, match="GaussianField"):
        tts.fit_subspace_cbm_gp(stub_model, ds, ParameterSpace(stub_model, []), cfg)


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
        cbm, ds, gf, marginal_config=cfg_reml, prior_sd=0.25, include_covariance_fisher=True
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
