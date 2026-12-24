"""``FisherPrior`` / ``FisherSettings`` change how ``cbm_gp_fisher_spectrum`` is called, not its answers.

The numbers below were computed with the earlier signature, where each option was
its own keyword (``prior_sd``, ``n_grid`` and so on).
"""

import jax
import numpy as np
import pytest

import ticktack as tt

jax.config.update("jax_enable_x64", True)

# name: (largest eigenvalues, d_eff)
RECORDED = {
    "eff_kernel": ([0.7861054268949683, 0.11891780789406431], 0.5464019408336973),
    "eff_none_solar": ([5.2939029386910095, 0.11097141409658497], 0.9410029065819906),
    "eff_mean_only": ([0.7130215389156702, 0.08356147302420096], 0.4933536056342999),
    "eff_precision_grid": ([2.8157895879802015, 0.16498527612100475], 0.8795510949656904),
    "eff_q_alpha": ([0.6610178315987862, 0.09613940747650228], 0.485666784929053),
    "eff_per_series": ([0.7838563046446994, 0.11865347248441412], 0.545484851805656),
    "eff_per_series_sd": ([0.8255349764927985, 0.11939128855402666], 0.5588727031297835),
    "bal_maps": ([2.238222130965119, 1.0705605092683743, 0.2922894498123669], 1.448109849403979),
}


def _call(name: str) -> tt.FisherSpectrumResult:
    event = tt.MiyakeSpike(t_start=774.5, duration=0.35, fluence=6.5, profile="boxcar")
    cbm = tt.EffectiveCBM(K=2)
    background = tt.MaternSpectrum(sigma=0.3, length_yr=4.0)
    prior: dict = {"cbm_sd": 0.35}
    settings: dict = {}
    config, spike = None, event
    if name == "eff_none_solar":
        background, spike = None, event + tt.HarmonicSolar(periods=11.0)
        config = tt.LinearMarginalConfig(solar_prior_sd=0.4)
    elif name == "eff_mean_only":
        settings["include_covariance_fisher"] = False
    elif name == "eff_precision_grid":
        prior["spike_precision"] = 2.0
        settings.update(n_grid=40, pad_years=8.0)
    elif name == "eff_q_alpha":
        settings.update(q_std=2.1, alpha_unit=tt.constants.ALPHA_ATOMS_CM2_S_TO_KG_YR * 1.1)
    elif name.startswith("eff_per_series"):
        config = tt.LinearMarginalConfig(offset_mode="per_series")
        prior["per_series_sd"] = 7.0 if name.endswith("_sd") else None
    elif name == "bal_maps":
        cbm = tt.load_preset("Guttler15", chart="balanced")
        settings["n_grid"] = 40
    return tt.cbm_gp_fisher_spectrum(
        cbm,
        tt.load_bundled_event("775CE"),
        background,
        spike=spike,
        marginal_config=config,
        prior=tt.FisherPrior(**prior),
        settings=tt.FisherSettings(**settings),
    )


@pytest.mark.parametrize("name", RECORDED)
def test_same_numbers_as_the_earlier_signature(name: str) -> None:
    eigenvalues, d_eff = RECORDED[name]
    got = _call(name)
    np.testing.assert_allclose(got.eigenvalues[: len(eigenvalues)], eigenvalues, rtol=1e-8)
    np.testing.assert_allclose(got.d_eff, d_eff, rtol=1e-8)
