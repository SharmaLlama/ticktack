"""Golden entries: likelihoods, linear posterior, MAP, samplers, subspace fits and Fisher tools."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import tinygp.kernels as tk

import fixtures as F
import ticktack as tt
from generate import entry


def marginal_model():
    """Brehm21 with steady + boxcar spike + 11-yr harmonic + trend + 12-mode Matern GP."""
    production = tt.ProductionSum(
        steady=tt.SteadyProduction(),
        spike=tt.MiyakeSpike(**F.SPIKE),
        solar=tt.HarmonicSolar(periods=[11.0], t_ref=775.0),
        trend=tt.LinearTrend(t_ref=775.0, switched_on=True),
        gp=tt.GPProduction(0.3**2 * tk.Matern32(4.0), n_modes=12),
    )
    return F.model("Brehm21", production)


def spike_space(model):
    """Free parameters: spike start (identity, prior 774.4 +- 0.5) and fluence (exp, prior 7)."""
    return tt.ParameterSpace(
        model,
        [
            tt.ParamSpec("production.spike.t_start", "identity", prior_mean=774.4, prior_sd=0.5),
            tt.ParamSpec("production.spike.fluence", "exp", prior_mean=math.log(7.0), prior_sd=0.5),
        ],
    )


U_TEST = np.array([774.2, math.log(6.0)])


@entry("likelihood.marginal_and_joint")
def _likelihoods():
    """Marginal and joint log-likelihood/posterior of the marginal model on the standard dataset.

    Inputs: ``marginal_model()``; ``F.dataset()``; ``LinearMarginalConfig()`` defaults;
    ``spike_space``; unconstrained point ``(774.2, ln 6)``; for the joint forms a config
    without GP/solar/trend marginalisation is not used (defaults throughout).
    """
    model, ds = marginal_model(), F.dataset()
    space = spike_space(model)
    cfg = tt.LinearMarginalConfig()
    return dict(
        marginal_ll=tt.marginal_log_likelihood(model, ds, cfg),
        joint_ll=tt.joint_log_likelihood(model, ds, cfg),
        marginal_lp=tt.marginal_log_posterior(model, ds, space, U_TEST, cfg),
        joint_lp=tt.joint_log_posterior(model, ds, space, U_TEST, cfg),
        marginal_lp_grad=jax.grad(lambda u: tt.marginal_log_posterior(model, ds, space, u, cfg))(
            jnp.asarray(U_TEST)
        ),
    )


@entry("likelihood.offset_modes")
def _offset_modes():
    """``marginal_log_likelihood`` for each ``offset_mode`` on the marginal model and dataset."""
    model, ds = marginal_model(), F.dataset()
    return {
        mode: tt.marginal_log_likelihood(model, ds, tt.LinearMarginalConfig(offset_mode=mode))
        for mode in ("hierarchical", "per_series", "shared", "none")
    }


LINEAR_POSTERIOR_DRAWS = ("coeff_draws", "d14c_fine_draws", "q_fine_draws")


@entry("likelihood.linear_posterior")
def _linear_posterior():
    """All basis-independent fields of ``linear_posterior`` on the marginal model.

    Inputs: ``marginal_model()``; ``F.dataset()``; default config; ``t_fine = linspace(768, 782, 29)``;
    ``rng_key = PRNGKey(9)`` with 6 draws.

    Not stored, because they depend on the arbitrary sign of the eigenvector basis that
    ``_safe_psd_root`` returns for the initial-state block (so they differ between platforms for the
    same key): the three ``*_draws`` arrays, and the initial-state block of ``coeff_mean`` and
    ``coeff_cov`` (the last ``n_boxes`` coordinates).  The physical content of that block is stored as
    ``initial_state_mean`` and ``initial_state_sd``.  The leading block (all other coefficients) is
    stored in full.  A deterministic sign convention in ``_utils.py`` is a separate fix.
    """
    result = tt.linear_posterior(
        marginal_model(),
        F.dataset(),
        tt.LinearMarginalConfig(),
        rng_key=jax.random.PRNGKey(9),
        n_draws=6,
        t_fine=np.linspace(768.0, 782.0, 29),
        hemisphere="north",
    )
    fields = {
        name: getattr(result, name)
        for name in result._fields
        if getattr(result, name) is not None and name not in LINEAR_POSTERIOR_DRAWS
    }
    n_head = fields["coeff_mean"].size - fields["initial_state_mean"].size
    fields["coeff_mean"] = fields["coeff_mean"][:n_head]
    fields["coeff_cov"] = fields["coeff_cov"][:n_head, :n_head]
    return fields


@entry("fitting.fit_map")
def _fit_map():
    """``fit_map`` (BFGS) of the spike parameters; start at the prior mean, defaults elsewhere."""
    model, ds = marginal_model(), F.dataset()
    result = tt.fit_map(model, ds, spike_space(model), tt.LinearMarginalConfig())
    return dict(
        u_map=result.u_map,
        log_posterior=result.log_posterior,
        log_likelihood=result.log_likelihood,
        laplace_cov=result.laplace_cov,
    )


# ---------------------------------------------------------------------------
# Samplers (small, seeded; tolerances come from the measured platform spread)
# ---------------------------------------------------------------------------


def light_model():
    """Guttler15 with steady + boxcar spike only: cheap to compile for the samplers."""
    return F.model("Guttler15")


def posterior_summary(idata, names=("production__spike__t_start", "production__spike__fluence")):
    """Mean, sd and first/last draws of the named posterior variables, pooled over chains."""
    out = {}
    for name in names:
        draws = np.asarray(idata.posterior[name]).reshape(-1)
        out[f"{name}.mean"], out[f"{name}.sd"] = draws.mean(), draws.std()
        out[f"{name}.first"], out[f"{name}.last"] = draws[0], draws[-1]
    return out


@entry("characterisation.nuts")
def _nuts():
    """``sample_nuts``: 1 chain, 25 warmup, 25 draws, ``rng_key=PRNGKey(1)``, light model, spike space."""
    model = light_model()
    idata = tt.sample_nuts(
        model,
        F.dataset(),
        spike_space(model),
        num_warmup=25,
        num_samples=25,
        num_chains=1,
        rng_key=jax.random.PRNGKey(1),
        reconstruct_linear=False,
    )
    return posterior_summary(idata)


@entry("sampling.svi")
def _svi():
    """``fit_svi``: diagonal guide, 150 Adam steps (lr 0.02), 200 draws, ``PRNGKey(2)``, light model."""
    model = light_model()
    result = tt.fit_svi(
        model,
        F.dataset(),
        spike_space(model),
        guide="diag",
        num_steps=150,
        lr=0.02,
        num_samples=200,
        rng_key=jax.random.PRNGKey(2),
    )
    out = posterior_summary(result.idata)
    out["losses_tail"] = np.asarray(result.losses)[-5:]
    return out


@entry("characterisation.smc")
def _smc():
    """``sample_smc``: 64 particles, 2 MCMC steps, ``PRNGKey(3)``, light model, spike space."""
    model = light_model()
    result = tt.sample_smc(
        model,
        F.dataset(),
        spike_space(model),
        num_particles=64,
        num_mcmc_steps=2,
        rng_key=jax.random.PRNGKey(3),
    )
    return dict(
        particle_mean=np.asarray(result.particles).mean(axis=0),
        log_evidence=result.log_evidence,
        betas=result.tempering_betas,
    )


# ---------------------------------------------------------------------------
# Fisher tools (eigenvector signs are arbitrary, so modes are sign-fixed, see fixtures.sign_fixed)
# ---------------------------------------------------------------------------

T_S = np.arange(770.0, 776.0) + 0.3
T_E = T_S + 0.4


def fisher_spectrum():
    """Guttler15 balanced chart, spike forward model on 6 windows, prior sd 0.35, sigma 1.5."""
    cbm = tt.load_preset("Guttler15", chart="balanced", **F.decay_kwargs())
    solver = tt.ExactLinearSolver()
    production = tt.SteadyProduction(1.76) + tt.MiyakeSpike(774.5, 0.3, 6.2)
    spectrum = tt.cbm_fisher_spectrum(
        lambda c: solver.predict_d14c(c, production, T_S, T_E, box_indices=1),
        cbm,
        np.full(6, 1.5),
        prior_cbm_sd=0.35,
    )
    return cbm, F.sign_fixed(spectrum)


@entry("fisher.cbm_spectrum_and_impulse")
def _cbm_spectrum():
    """``cbm_fisher_spectrum`` and ``cbm_mode_impulse_responses`` on Guttler15 (balanced chart).

    Inputs: windows ``T_S``/``T_E`` (6 annual-ish windows from 770.3), spike (774.5, 0.3, 6.2),
    box index 1, sigma 1.5, prior sd 0.35; impulse modes (0, 1) at lags 0..6 (13 points),
    north only.  Mode signs are fixed (see ``fixtures.sign_fixed``).  Only the two modes with nonzero eigenvalue are stored: the Fisher matrix has rank 2, so later eigenvectors are arbitrary rotations of the null space.
    """
    cbm, spectrum = fisher_spectrum()
    lags = np.linspace(0.0, 6.0, 13)
    impulse = tt.cbm_mode_impulse_responses(
        cbm, lags, spectrum, modes=(0, 1), hemispheres=("north",), prior_cbm_sd=0.35
    )
    out = dict(
        eigenvalues=spectrum.eigenvalues,
        d_eff=spectrum.d_eff,
        info_nats=spectrum.info_nats,
        loadings=np.asarray(spectrum.parameter_loadings)[:, :2],
        lags=impulse.t_lag,
    )
    for name, value in impulse.baseline.items():
        out[f"baseline.{name}"] = value
    for name, value in impulse.mode_contributions.items():
        out[f"contribution.{name}"] = np.asarray(value)
    return out


@entry("fisher.gp_spectrum")
def _gp_spectrum():
    """``cbm_gp_fisher_spectrum`` on Guttler15 balanced with a Matern spectral kernel.

    Inputs: ``F.dataset()``; ``MaternSpectrum(sigma=0.3, length_yr=4, order=2)``; ``n_grid=40``;
    ``prior_sd=0.35``; the standard boxcar spike; defaults elsewhere.
    """
    cbm = tt.load_preset("Guttler15", chart="balanced", **F.decay_kwargs())
    spectrum = F.sign_fixed(
        tt.cbm_gp_fisher_spectrum(
            cbm,
            F.dataset(),
            tt.MaternSpectrum(sigma=0.3, length_yr=4.0, order=2.0),
            spike=tt.MiyakeSpike(**F.SPIKE),
            prior=tt.FisherPrior(cbm_sd=0.35),
            settings=tt.FisherSettings(n_grid=40),
        )
    )
    return dict(
        eigenvalues=spectrum.eigenvalues,
        d_eff=spectrum.d_eff,
        loadings=np.asarray(spectrum.parameter_loadings)[:, :4],
    )


@entry("fisher.relaxation_modes")
def _relaxation():
    """``relaxation_fisher_modes`` with annual windows 770-778, sigma 1.5, 32 rates in 1e-3..5 /yr."""
    result = tt.relaxation_fisher_modes(
        np.arange(770.0, 778.0),
        np.arange(771.0, 779.0),
        sigma_d=1.5,
        s_min=1e-3,
        s_max=5.0,
        n_rates=32,
    )
    return dict(
        rates=result.rates,
        residence_times=result.residence_times,
        singular_values=result.singular_values,
        eigenvalues=result.eigenvalues,
    )


@entry("fisher.linear_algebra_helpers")
def _fisher_helpers():
    """``expected_fisher``, ``fisher_projection``, ``laplace_covariance``, ``regularized_inverse``.

    Inputs: forward ``f(p) = (p0 + p1^2, p0 * p1, sin p1)`` at ``p = (0.7, 1.3)``, sigma
    ``(0.5, 0.8, 0.4)``; negative log-posterior ``0.5 p^T H p`` with ``H = [[2, .3], [.3, 1]]``
    at the origin; matrix ``[[4, 1, 0], [1, 3, 0], [0, 0, 1e-3]]`` with ridge 1e-8, and the singular matrix
    ``diag(4, 3, 0)`` with ridge 1e-3 (the case the ridge exists for).
    """
    params = jnp.array([0.7, 1.3])
    fmat = tt.expected_fisher(
        lambda p: jnp.stack([p[0] + p[1] ** 2, p[0] * p[1], jnp.sin(p[1])]),
        params,
        np.array([0.5, 0.8, 0.4]),
    )
    hessian = jnp.array([[2.0, 0.3], [0.3, 1.0]])
    matrix = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 1e-3]])
    return dict(
        fisher=fmat,
        projection=tt.fisher_projection(fmat),
        laplace_cov=tt.laplace_covariance(lambda p: 0.5 * p @ hessian @ p, jnp.zeros(2)),
        inverse=tt.regularized_inverse(matrix, ridge=1e-8),
        singular_inverse=tt.regularized_inverse(np.diag([4.0, 3.0, 0.0]), ridge=1e-3),
    )


@entry("sampling.log_density_kernels")
def _log_density_kernels():
    """The deterministic functions the samplers call: log posterior and its gradient at three points.

    NUTS and SMC decide on the last bit of these numbers (U-turns, resampling), so a pure refactor
    may legitimately change their short runs (see ``characterisation.*``); it must not change
    these.  Inputs: ``light_model()``, ``F.dataset()``, ``spike_space``, default config; unconstrained
    points ``(774.2, ln 6)``, ``(774.6, ln 8)`` and ``(774.4, ln 7)``.
    """
    model, ds = light_model(), F.dataset()
    space, cfg = spike_space(model), tt.LinearMarginalConfig()
    points = np.array([[774.2, math.log(6.0)], [774.6, math.log(8.0)], [774.4, math.log(7.0)]])
    value_and_grad = jax.value_and_grad(
        lambda u: tt.marginal_log_posterior(model, ds, space, u, cfg)
    )
    values, grads = zip(*(value_and_grad(jnp.asarray(u)) for u in points))
    return dict(points=points, log_posterior=jnp.stack(values), gradient=jnp.stack(grads))


@entry("sampling.reweight_exact_marginal")
def _reweight_exact():
    """``reweight_exact_marginal`` on 30 fixed spike-parameter draws.

    Inputs: ``light_model()``, ``F.dataset()``, ``spike_space``; one chain of 30 draws with
    ``t_start = 774.4 + 0.2 cos(i)`` and ``fluence = 7 exp(0.2 sin(i))``; the exact configuration is
    the default ``LinearMarginalConfig()`` and the stand-in surrogate is the same with
    ``offset_mode="shared"``; every draw is evaluated.
    """
    import arviz as az

    model = light_model()
    i = np.arange(30)
    idata = az.from_dict(
        {
            "posterior": {
                "production__spike__t_start": (774.4 + 0.2 * np.cos(i))[None, :],
                "production__spike__fluence": (7.0 * np.exp(0.2 * np.sin(i)))[None, :],
            }
        }
    )
    reweighted, diagnostics = tt.reweight_exact_marginal(
        idata,
        model,
        F.dataset(),
        spike_space(model),
        tt.LinearMarginalConfig(),
        tt.LinearMarginalConfig(offset_mode="shared"),
    )
    out = {"log_weight_is": np.asarray(reweighted.sample_stats["log_weight_is"])}
    for key, value in diagnostics.items():
        array = np.asarray(value)
        if array.dtype.kind in "fiu" and np.all(np.isfinite(array)):
            out[f"diagnostics.{key}"] = array
    return out
