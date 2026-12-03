"""Golden entries: spectral kernels, DCT operators, IFT field fits, evidence and kernel selection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import fixtures as F
import ticktack as tt
from entries_linear import A_MAT, B_VEC
from generate import entry

N_GRID = 48
SIGNAL = np.array([0.3, -1.2, 0.8, 2.0, -0.5, 0.1, 1.1, -0.9])


def field_dataset():
    """The north-hemisphere series of the standard dataset, as a one-series ``Dataset``."""
    return tt.Dataset([F.dataset().series[0]])


def guttler():
    return tt.load_preset("Guttler15", **F.decay_kwargs())


def gaussian_model(cbm=None, ds=None):
    """``RadiocarbonModel`` whose production is a zero-latent ``GaussianField`` on a 48-point grid.

    Field: ``sigma=0.35``, ``length_yr=5``, ``order=2``, grid from ``build_dct_response_operator``.
    """
    cbm, ds = cbm or guttler(), ds or field_dataset()
    op = tt.build_dct_response_operator(cbm, ds, n_grid=N_GRID)
    field = tt.GaussianField(
        jnp.zeros(N_GRID), op.t_start, op.t_end, sigma=0.35, length_yr=5.0, order=2.0
    )
    return tt.RadiocarbonModel(cbm, field), op


@entry("fields.dct_helpers")
def _dct_helpers():
    """``dct2``, ``idct2``, ``dct_knot_variance``, ``dct_laplacian_eigenvalues``, ``field_spectrum``.

    Inputs: ``SIGNAL`` (8 values); Laplacian ``n_grid=8, dt=0.5``; spectrum ``n_grid=16, dt=1,
    sigma=0.3, length=5, order=2``.
    """
    spectrum = tt.field_spectrum(16, 1.0, 0.3, 5.0, 2.0)
    return dict(
        dct=tt.dct2(SIGNAL),
        roundtrip=tt.idct2(tt.dct2(SIGNAL)),
        knot_variance=tt.dct_knot_variance(spectrum),
        laplacian=tt.dct_laplacian_eigenvalues(8, 0.5),
        spectrum=spectrum,
    )


@entry("fields.kernel_spectra")
def _kernel_spectra():
    """``spectrum(16, 1.0)`` of each spectral kernel class.

    Inputs: Matern(0.3, 5 yr, order 2); SquaredExp(0.3, 5 yr); QuasiPeriodic(0.2, 11 yr, Q=4);
    their sum; CorrelatedFieldSpectrum(sigma 0.3, slope -2, 4 modes).
    """
    kernels = dict(
        matern=tt.MaternSpectrum(0.3, 5.0, 2.0),
        squared_exp=tt.SquaredExpSpectrum(0.3, 5.0),
        quasi_periodic=tt.QuasiPeriodicSpectrum(0.2, 11.0, 4.0),
        correlated=tt.CorrelatedFieldSpectrum(0.3, -2.0, n_modes=4),
    )
    kernels["sum"] = kernels["matern"] + kernels["quasi_periodic"]
    return {name: kernel.spectrum(16, 1.0) for name, kernel in kernels.items()}


@entry("fields.stationary_spectral_cov")
def _stationary_spectral():
    """``stationary_cbm_spectral_cov(A_MAT, B_VEC, MaternSpectrum(0.3, 5, 2))`` (defaults)."""
    cov, root = tt.stationary_cbm_spectral_cov(A_MAT, B_VEC, tt.MaternSpectrum(0.3, 5.0, 2.0))[:2]
    # The root is an eigenvector basis whose signs are arbitrary; its product with itself is not.
    return dict(cov=cov, root_gram=np.asarray(root) @ np.asarray(root).T)


@entry("fields.operators")
def _operators():
    """DCT response matrix, operator and linearised operator.

    Inputs: Guttler15; NH series of the standard dataset; ``n_grid=48``; then Brehm21 with the
    two-series (NH + SH) standard dataset.  The linearised operator
    uses ``to_subspace`` of the balanced Guttler15 chart with the 2-column
    ``fixtures.fixed_basis`` and ``dt_target=1``.
    """

    cbm, ds = guttler(), field_dataset()
    op = tt.build_dct_response_operator(cbm, ds, n_grid=N_GRID)
    matrix = tt.build_dct_response_matrix(cbm, ds, op.t_start, op.t_end, N_GRID)
    balanced = tt.load_preset("Guttler15", chart="balanced", **F.decay_kwargs())
    lin = tt.build_linearized_dct_operator(balanced.to_subspace(F.fixed_basis(balanced, 2)), ds)
    # Brehm21 with both hemispheres: the southern series must be routed to its own response.
    both = F.dataset()
    brehm = tt.load_preset("Brehm21", **F.decay_kwargs())
    op_both = tt.build_dct_response_operator(brehm, both, n_grid=N_GRID)
    return dict(
        matrix=matrix,
        w_dct=op.w_dct,
        ss_d14c=op.ss_d14c,
        steady_unit_response=op.steady_unit_response,
        lin_w_ref=lin.w_ref,
        lin_dw_dalpha=lin.dw_dalpha,
        two_series_w_dct=op_both.w_dct,
        two_series_matrix=tt.build_dct_response_matrix(
            brehm, both, op_both.t_start, op_both.t_end, N_GRID
        ),
    )


@entry("fields.fit_gaussian")
def _fit_gaussian():
    """``fit_ift_field`` and friends on the zero-latent Gaussian field model.

    Inputs: ``gaussian_model()``; NH series; defaults (hierarchical offsets).  Also
    ``log_evidence``, ``error_scale``, ``laplace_samples`` (10 draws, ``PRNGKey(4)``),
    ``predict_field_d14c`` on ``linspace(768, 782, 15)`` and ``apply_error_scale(ds, 0.8)``.
    """
    model, _ = gaussian_model()
    ds = field_dataset()
    fit = tt.fit_ift_field(model, ds)
    samples = tt.laplace_samples(fit, ds, n_samples=10, rng_key=jax.random.PRNGKey(4))
    out = dict(
        latent=fit.latent,
        field_grid=fit.field_grid,
        q_grid=fit.q_grid,
        d14c_pred=fit.d14c_pred,
        global_offset=fit.global_offset,
        lab_offsets=fit.lab_offsets,
        chi2=fit.chi2,
        log_evidence=tt.log_evidence(fit, ds),
        error_scale=tt.error_scale(fit, ds),
        predicted=tt.predict_field_d14c(fit, ds, t_fine=np.linspace(768.0, 782.0, 15), hemisphere="north"),
        scaled_sigma=tt.apply_error_scale(ds, 0.8).sigma_flat,
    )
    out.update({f"laplace.{name}": value for name, value in samples.items()})
    return out


@entry("fields.fit_field_alias")
def _fit_field():
    """``fit_field`` on ``gaussian_model()`` and the NH series (same call as ``fit_ift_field``)."""
    model, _ = gaussian_model()
    fit = tt.fit_field(model, field_dataset())
    return dict(latent=fit.latent, log_evidence=fit.log_evidence, chi2=fit.chi2)


@entry("fields.fit_log_gaussian")
def _fit_log_gaussian():
    """``fit_ift_field`` for a ``LogGaussianField`` (``sigma=0.35, length=5``), ``max_steps=12``."""
    cbm, ds = guttler(), field_dataset()
    op = tt.build_dct_response_operator(cbm, ds, n_grid=N_GRID)
    field = tt.LogGaussianField(
        jnp.zeros(N_GRID), op.t_start, op.t_end, sigma=0.35, length_yr=5.0, order=2.0
    )
    fit = tt.fit_ift_field(tt.RadiocarbonModel(cbm, field), ds, max_steps=12)
    return dict(
        q_grid=fit.q_grid, d14c_pred=fit.d14c_pred, chi2=fit.chi2, log_evidence=fit.log_evidence
    )


@entry("fields.evidence_grid")
def _evidence_grid():
    """``evidence_grid`` on Guttler15 and the NH series: 3 sigmas x 3 lengths, ``n_grid=48``.

    Inputs: sigmas (0.1, 0.3, 0.8); lengths (2, 5, 12) yr; the standard boxcar spike as extra production.
    """
    grid = tt.evidence_grid(
        guttler(),
        field_dataset(),
        [0.1, 0.3, 0.8],
        [2.0, 5.0, 12.0],
        extra_production=tt.MiyakeSpike(**F.SPIKE),
        n_grid=N_GRID,
    )
    return dict(
        log_evidence=grid.log_evidence, best_sigma=grid.best_sigma, best_length=grid.best_length_yr
    )


@entry("fields.optimize_gp_kernel")
def _optimize_kernel():
    """``optimize_gp_kernel("matern32")``: 2 starts, ``n_grid=48``, ``PRNGKey(5)``, NH series."""
    result = tt.optimize_gp_kernel(
        guttler(),
        field_dataset(),
        "matern32",
        multi_start=2,
        n_grid=N_GRID,
        rng_key=jax.random.PRNGKey(5),
    )
    return dict(
        phi_map=result.phi_map,
        log_evidence=result.log_evidence,
        log_hyper_evidence=result.log_hyper_evidence,
    )


@entry("characterisation.select_gp_kernel")
def _select_kernel():
    """``select_gp_kernel`` over ``matern12``, ``matern32``, ``squared_exp``: 2 starts, ``n_grid=48``.

    Inputs: Guttler15; NH series; ``PRNGKey(6)``; 20 posterior samples.
    """
    selection = tt.select_gp_kernel(
        guttler(),
        field_dataset(),
        ("matern12", "matern32", "squared_exp"),
        multi_start=2,
        n_grid=N_GRID,
        n_posterior_samples=20,
        rng_key=jax.random.PRNGKey(6),
    )
    return dict(
        best_index=selection.names.index(selection.best_name),
        log_hyper_evidences=selection.log_hyper_evidences,
        log_evidences=selection.log_evidences,
        model_weights=selection.model_weights,
        aics=selection.aics,
        bics=selection.bics,
        posterior_spectrum=selection.posterior_spectrum,
        error_scale_global=selection.error_scale_global,
    )


@entry("fields.subspace_gp_fit_laplace")
def _subspace_fit():
    """``fit_subspace_cbm_gp(sampler="laplace")`` with exact importance reweighting.

    Inputs: Guttler15 balanced chart projected onto ``fixtures.fixed_basis(.., 2)``; standard
    two-series dataset; production steady + zero-latent ``GaussianField`` (Matern 0.3 / 5 yr, 32-point grid)
    + the standard boxcar spike; free parameters ``cbm.alpha`` (sd 1), spike start (774.5 +- 2) and
    log fluence (ln 6 +- 1); ``PRNGKey(11)``, 30 Laplace draws (none thinned), ``map_tol=1e-5``.
    """
    import math

    balanced = tt.load_preset("Guttler15", chart="balanced", **F.decay_kwargs())
    subspace = balanced.to_subspace(F.fixed_basis(balanced, 2))
    ds = F.dataset()
    op = tt.build_dct_response_operator(subspace, ds, n_grid=32)
    field = tt.GaussianField(
        jnp.zeros(32), op.t_start, op.t_end, kernel=tt.MaternSpectrum(0.3, 5.0, 2.0)
    )
    model = tt.RadiocarbonModel(subspace, tt.SteadyProduction() + field + tt.MiyakeSpike(**F.SPIKE))
    space = tt.ParameterSpace(
        model,
        [
            tt.ParamSpec("cbm.alpha", "identity", prior_mean=0.0, prior_sd=1.0),
            tt.ParamSpec("production.spike.t_start", "identity", prior_mean=774.5, prior_sd=2.0),
            tt.ParamSpec("production.spike.fluence", "exp", prior_mean=math.log(6.0), prior_sd=1.0),
        ],
    )
    config = tt.LinearMarginalConfig(marginalize_field=True, offset_mode="hierarchical")
    fit = tt.fit_subspace_cbm_gp(
        model,
        ds,
        space,
        config,
        sampler="laplace",
        reweight_exact=True,
        is_max_draws=30,
        rng_key=jax.random.PRNGKey(11),
        num_samples=30,
        map_tol=1e-5,
        reconstruct_linear=False,
    )
    return dict(
        u_map=fit.map_result.u_map,
        laplace_cov=fit.map_result.laplace_cov,
        weights_is=fit.diagnostics["weights_is"],
        log_evidence_exact=fit.diagnostics["log_evidence_exact"],
        # The unweighted proposal draws, as before F2: the returned ``fit.idata`` is now the
        # weight-resampled posterior, which is covered by tests/test_subspace_reweight.py.
        alpha_draws=np.asarray(fit.diagnostics["idata_proposal"].posterior["cbm__alpha"]).reshape(
            -1, 2
        ),
    )
