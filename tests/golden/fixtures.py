"""Fixed inputs shared by every golden entry.

Everything here is deterministic: synthetic ``Delta14C`` data are produced by
the shipped forward model plus numpy ``default_rng(2026)`` noise, so the inputs
are identical on every platform.  Do not change a value without following the
rules in ``README.md``.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np

import ticktack as tt

PRESETS = ("Guttler15", "Brehm21", "Buntgen18", "Miyake17")
YEARS = np.arange(770.0, 782.0)  # 12 annual rings, astronomical CE
SIGMA = 1.5  # per-ring one-sigma error (permille)
SEED = 2026
SPIKE = dict(t_start=774.4, duration=0.4, fluence=7.0, profile="boxcar")
TRUE_OFFSETS = (12.0, 13.2)  # one per series (permille)


def spike_production(**overrides):
    """Steady production plus one boxcar Miyake spike (``SPIKE`` by default)."""
    return tt.ProductionSum(
        steady=tt.SteadyProduction(),
        spike=tt.MiyakeSpike(**{**SPIKE, **overrides}),
    )


def series(d14c, *, hemisphere="north", name="s", sigma=SIGMA, years=YEARS):
    """One annual ``TreeRingSeries`` with the standard seasonal window."""
    season = "april-september" if hemisphere == "north" else "october-march"
    return tt.TreeRingSeries(
        years=years,
        d14c=np.asarray(d14c, dtype=np.float64),
        sigma_d14c=np.full(len(years), sigma),
        hemisphere=hemisphere,
        calendar="astronomical_ce",
        year_convention="schulman_start",
        seasonal_weights=season,
        name=name,
    )


def blank_dataset():
    """Two-series (NH, SH) dataset with zero data, used to build the geometry."""
    zeros = np.zeros_like(YEARS)
    return tt.Dataset(
        [series(zeros, name="nh"), series(zeros, hemisphere="south", name="sh")]
    )


def model(preset="Brehm21", production=None, **kwargs):
    """``RadiocarbonModel`` on a preset with the standard spike production."""
    cbm = tt.load_preset(preset, **kwargs)
    return tt.RadiocarbonModel(cbm, production or spike_production())


@functools.lru_cache(maxsize=None)
def dataset(preset="Brehm21"):
    """Synthetic NH+SH dataset: ``model(preset)`` forward plus seeded noise."""
    ds0 = blank_dataset()
    clean = np.asarray(
        model(preset).predict_d14c(ds0, offsets=jnp.asarray(TRUE_OFFSETS), concat=True)
    )
    noisy = clean + np.random.default_rng(SEED).normal(0.0, SIGMA, clean.shape)
    n = len(YEARS)
    return tt.Dataset(
        [
            series(noisy[:n], name="nh"),
            series(noisy[n:], hemisphere="south", name="sh"),
        ]
    )


def sign_fixed(spectrum):
    """A ``FisherSpectrumResult`` whose mode columns are signed so that each has a positive dot product with a fixed generic vector.

    Eigenvector signs are arbitrary and differ between platforms; fixing them makes the modes,
    and every plot drawn from them, comparable.  (Degenerate eigenvalues would need more.)
    """
    loadings = np.asarray(spectrum.parameter_loadings)
    reference = np.cos(1.0 + 0.7 * np.arange(loadings.shape[0]))  # generic fixed direction
    signs = np.sign(reference @ loadings)
    signs = np.where(signs == 0.0, 1.0, signs)
    flipped = {}
    for name in ("prior_whitened_modes", "parameter_loadings", "mass_loadings", "flux_loadings"):
        value = getattr(spectrum, name)
        if value is not None and value.shape[-1] == signs.size:
            flipped[name] = value * signs
    return spectrum._replace(**flipped)


def fixed_basis(cbm, n_modes):
    """A deterministic, platform-independent basis ``0.1 [cos(i j + 1), sin(i j + 1)]`` over free rates.

    ``cbm`` must have a chart with ``active_parameter_mask`` (balanced charts do).
    """
    n = int(cbm.chart.active_parameter_mask().sum())
    i, j = np.meshgrid(np.arange(n), np.arange(1, n_modes + 1), indexing="ij")
    return 0.1 * np.where(j % 2 == 1, np.cos(i * j + 1.0), np.sin(i * j + 1.0))
