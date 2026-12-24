"""``cbm_gp_fisher_spectrum`` against a dense NumPy calculation.

The reference builds the data covariance column by column from forward-model
predictions (one unit background coefficient, solar amplitude or trend slope at a
time), takes finite-difference derivatives with respect to the box-model rates and
the event parameters, and forms the Gaussian Fisher matrix with dense NumPy. It
does not call the design-matrix or Fisher code under test.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ticktack as tt

YEARS = np.arange(770.0, 784.0)
SIGMA = 1.5
N_MODES = 12
PRIOR_SD = 0.35
# Widths differ from the defaults, to check that the caller's are used. The default
# trend width also makes the dense reference itself lose precision.
CFG = tt.LinearMarginalConfig(
    offset_mode="none",
    include_field_initial_cov=False,
    solar_prior_sd=0.4,
    trend_prior_sd=0.02,
)
SPIKE = tt.MiyakeSpike(t_start=774.3, duration=0.7, fluence=5.5, profile="boxcar")
SOLAR = tt.HarmonicSolar(periods=11.0, c_cos=0.2, c_sin=-0.1, t_ref=774.0)
TREND = tt.LinearTrend(slope=0.02, t_ref=774.0)


def _dataset() -> tt.Dataset:
    series = tt.TreeRingSeries(
        years=YEARS,
        d14c=np.zeros(YEARS.size),
        sigma_d14c=np.full(YEARS.size, SIGMA),
        hemisphere="north",
        seasonal_weights="april-september",
        name="a",
    )
    return tt.Dataset((series,))


def _background() -> tt.GaussianField:
    return tt.GaussianField(
        jnp.zeros(N_MODES), 758.0, 784.5, kernel=tt.MaternSpectrum(sigma=0.3, length_yr=4.0)
    )


@functools.cache
def _dense_parts(background: bool, linear: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(F_mean, F_cov)`` for the two log rates, event parameters profiled out."""
    ds, gf, base_cbm = _dataset(), _background(), tt.EffectiveCBM(K=2)
    leaves, rebuild = jax.flatten_util.ravel_pytree(base_cbm)
    theta0 = np.asarray(leaves)
    psi0 = np.array([774.3, 0.7, 5.5])

    def predict(cbm: tt.EffectiveCBM, production: object) -> jax.Array:
        return tt.RadiocarbonModel(cbm, production).predict_d14c(ds, concat=True)

    @jax.jit
    def moments(theta: jax.Array, psi: jax.Array) -> tuple[jax.Array, jax.Array]:
        cbm = rebuild(jnp.asarray(theta))
        event = tt.MiyakeSpike(
            t_start=psi[0], duration=psi[1], fluence=psi[2], profile="boxcar"
        )
        steady = predict(cbm, tt.SteadyProduction())
        units: list[tuple[object, float]] = []
        if background:
            for k in range(N_MODES):
                units.append((gf.set("latent", jnp.zeros(N_MODES).at[k].set(1.0)), 1.0))
        if linear:
            units.append((tt.HarmonicSolar(11.0, 1.0, 0.0, t_ref=774.0), CFG.solar_prior_sd))
            units.append((tt.HarmonicSolar(11.0, 0.0, 1.0, t_ref=774.0), CFG.solar_prior_sd))
            units.append((tt.LinearTrend(1.0, t_ref=774.0), CFG.trend_prior_sd))
        cov = SIGMA**2 * jnp.eye(ds.n_obs)
        for term, width in units:
            column = width * (predict(cbm, tt.SteadyProduction() + term) - steady)
            cov += jnp.outer(column, column)
        return predict(cbm, tt.SteadyProduction() + event), cov

    z0 = np.concatenate([theta0, psi0])
    step = 1e-5
    d_mu, d_cov = [], []
    for i in range(z0.size):
        e = np.zeros(z0.size)
        e[i] = step
        mu_p, cov_p = moments((z0 + e)[: theta0.size], (z0 + e)[theta0.size :])
        mu_m, cov_m = moments((z0 - e)[: theta0.size], (z0 - e)[theta0.size :])
        d_mu.append(np.asarray(mu_p - mu_m) / (2 * step))
        d_cov.append(np.asarray(cov_p - cov_m) / (2 * step))
    inv = np.linalg.inv(moments(theta0, psi0)[1])
    jac = np.array(d_mu).T
    mean = jac.T @ inv @ jac
    p = theta0.size
    mean_theta = mean[:p, :p] - mean[:p, p:] @ np.linalg.solve(mean[p:, p:], mean[p:, :p])
    whitened = [inv @ d for d in d_cov[:p]]
    cov_theta = np.array([[0.5 * np.trace(a @ b) for b in whitened] for a in whitened])
    return mean_theta, cov_theta


def _spectrum(background: bool, linear: bool, **kwargs: object) -> tt.FisherSpectrumResult:
    spike = SPIKE + SOLAR + TREND if linear else SPIKE
    options: dict = {"spike": spike, "marginal_config": CFG}
    prior: dict = {"cbm_sd": PRIOR_SD}
    settings: dict = {}
    for key, value in kwargs.items():
        if key in ("cbm_cov", "spike_precision", "per_series_sd"):
            prior[key] = value
        elif key == "include_covariance_fisher":
            settings[key] = value
        else:
            options[key] = value
    if "cbm_cov" in prior:
        del prior["cbm_sd"]
    options["prior"] = tt.FisherPrior(**prior)
    options["settings"] = tt.FisherSettings(**settings)
    return tt.cbm_gp_fisher_spectrum(
        options.pop("cbm", tt.EffectiveCBM(K=2)),
        _dataset(),
        _background() if background else None,
        **options,
    )


def _close(got: object, want: np.ndarray, scale: np.ndarray, rtol: float = 1e-6) -> None:
    np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=rtol * np.abs(scale).max())


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("linear", [False, True])
def test_total_and_parts_match_dense_calculation(background: bool, linear: bool) -> None:
    mean, cov = _dense_parts(background, linear)
    total = mean + cov
    full = _spectrum(background, linear)
    mean_only = _spectrum(background, linear, include_covariance_fisher=False)
    _close(full.marginal_fisher, total, total)
    _close(mean_only.marginal_fisher, mean, total)
    _close(full.marginal_fisher - mean_only.marginal_fisher, cov, total)
    for spec, fisher in ((full, total), (mean_only, mean)):
        eigenvalues = np.linalg.eigvalsh(PRIOR_SD**2 * fisher)[::-1]
        np.testing.assert_allclose(np.asarray(spec.eigenvalues), eigenvalues, rtol=1e-6, atol=1e-9)


def test_switched_off_terms_are_profiled_like_the_event() -> None:
    """With the switches off, solar and trend values are fitted with no prior."""
    cfg = CFG.set("marginalize_solar", False).set("marginalize_trend", False)
    with pytest.warns(UserWarning, match="ProductionSum"):
        off = _spectrum(False, True, marginal_config=cfg)
    with pytest.warns(UserWarning, match="ProductionSum"):
        off_mean = _spectrum(False, True, marginal_config=cfg, include_covariance_fisher=False)
    assert float(off.d_eff) != pytest.approx(float(_spectrum(False, True).d_eff), rel=1e-3)
    _close(off.marginal_fisher, np.asarray(off_mean.marginal_fisher), off.marginal_fisher, 1e-12)


def test_mean_information_vanishes_without_an_event() -> None:
    quiet = SPIKE.set("fluence", 0.0)
    full = _spectrum(True, False, spike=quiet).marginal_fisher
    mean = _spectrum(True, False, spike=quiet, include_covariance_fisher=False).marginal_fisher
    assert np.abs(np.asarray(full)).max() > 0.0
    _close(mean, np.zeros((2, 2)), full, rtol=1e-12)


@pytest.mark.parametrize("offset_mode", ["none", "per_series"])
def test_agrees_under_jit(offset_mode: str) -> None:
    cfg = CFG.set("offset_mode", offset_mode)
    kwargs = {"marginal_config": cfg}
    if offset_mode == "per_series":
        kwargs["per_series_sd"] = None

    def parts(cbm: tt.EffectiveCBM) -> tuple[jax.Array, jax.Array]:
        full = _spectrum(True, True, cbm=cbm, **kwargs)
        mean = _spectrum(True, True, cbm=cbm, include_covariance_fisher=False, **kwargs)
        return full.marginal_fisher, mean.marginal_fisher

    eager = parts(tt.EffectiveCBM(K=2))
    jitted = jax.jit(parts)(tt.EffectiveCBM(K=2))
    for got, want in zip(jitted, eager):
        _close(got, np.asarray(want), eager[0], rtol=1e-10)


def test_unsupported_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="marginalize_field=True"):
        _spectrum(True, False, marginal_config=CFG.set("marginalize_field", False))
    fitted_period = tt.HarmonicSolar(11.0, 0.2, fit_periods=True)
    with pytest.raises(ValueError, match="fit_periods=False"):
        _spectrum(False, False, spike=SPIKE + fitted_period)
    with pytest.raises(ValueError, match="spike_precision"):
        _spectrum(False, False, spike=SOLAR, spike_precision=1.0)


def test_diagonal_covariance_equals_widths() -> None:
    by_width = _spectrum(True, True)
    n_rates = by_width.marginal_fisher.shape[0]
    by_cov = _spectrum(True, True, cbm_cov=PRIOR_SD**2 * np.eye(n_rates))
    for name in ("eigenvalues", "d_eff", "posterior_cov"):
        _close(getattr(by_cov, name), np.asarray(getattr(by_width, name)),
               np.asarray(getattr(by_width, name)), rtol=1e-10)


def test_linked_rates_match_dense_calculation() -> None:
    mean, cov = _dense_parts(True, True)
    fisher = mean + cov
    n_rates = fisher.shape[0]
    root = PRIOR_SD * (np.eye(n_rates) + 0.5 * np.tri(n_rates, k=-1))
    prior_cov = root @ root.T
    got = _spectrum(True, True, cbm_cov=prior_cov)
    posterior = np.linalg.inv(np.linalg.inv(prior_cov) + fisher)
    _close(got.posterior_cov, posterior, posterior)


@pytest.mark.parametrize(
    ("cov", "message"),
    [
        (np.ones(2), "square"),
        (np.array([[1.0, 0.5], [0.0, 1.0]]), "symmetric"),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), "positive definite"),
        (np.eye(7), "shape"),
    ],
)
def test_bad_prior_covariance_is_refused(cov: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _spectrum(False, False, cbm_cov=cov)


def test_prior_needs_exactly_one_of_widths_and_covariance() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        tt.FisherPrior()
    with pytest.raises(ValueError, match="exactly one"):
        tt.FisherPrior(cbm_sd=0.3, cbm_cov=np.eye(2))


def test_kernel_background_under_jit() -> None:
    dataset, kernel = _dataset(), tt.MaternSpectrum(sigma=0.3, length_yr=4.0)

    def d_eff(cbm: tt.EffectiveCBM) -> jax.Array:
        return tt.cbm_gp_fisher_spectrum(
            cbm,
            dataset,
            kernel,
            spike=SPIKE,
            marginal_config=CFG,
            prior=tt.FisherPrior(cbm_sd=PRIOR_SD),
            settings=tt.FisherSettings(n_grid=24),
        ).d_eff

    cbm = tt.EffectiveCBM(K=2)
    np.testing.assert_allclose(jax.jit(d_eff)(cbm), d_eff(cbm), rtol=1e-10)


def test_solar_term_built_under_jit_keeps_fixed_periods() -> None:
    @jax.jit
    def build(amplitude: jax.Array) -> tt.HarmonicSolar:
        return tt.HarmonicSolar(11.0, amplitude)

    term = build(0.2)
    assert not term.fit_periods
    np.testing.assert_allclose(term.periods, [11.0])
