"""Fixed inputs shared by every golden entry.

Everything here is deterministic: synthetic ``Delta14C`` data are produced by
the shipped forward model plus the literal standard-normal draws in ``NOISE`` scaled by the
per-ring errors, so the inputs are identical on every platform and NumPy version.  Do not change a value without following the
rules in ``README.md``.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np

import ticktack as tt

PRESETS = ("Guttler15", "Brehm21", "Buntgen18", "Miyake17")
YEARS = np.arange(770.0, 782.0)  # 12 annual rings, astronomical CE
SIGMA = 1.5  # mean per-ring one-sigma error (permille)
# 24 standard-normal draws (``default_rng(2026).normal(size=24)``), written out so that no NumPy
# release can change them.  The first 12 are the northern series, the last 12 the southern.
NOISE = np.array(
    [
        -0.7931224751578991,
        0.24057128353827487,
        -1.8963263495990657,
        1.3957717101086942,
        0.6382947409282153,
        -0.29204748521936347,
        -0.31194932819017573,
        0.30383536777881237,
        -0.2676603022043396,
        -0.2259088611632136,
        0.7200678200091131,
        0.5147052057737699,
        -0.06412793563418305,
        -0.08547656318586194,
        0.16091632266564457,
        -0.6140183945189056,
        -0.4037502646562769,
        0.5482601802064181,
        -0.1304827931408637,
        -1.3744261756767235,
        -0.47727871963320684,
        0.6566216052935377,
        -0.23228277208327797,
        -0.14873281023632337,
    ]
)
SPIKE = dict(t_start=774.4, duration=0.4, fluence=7.0, profile="boxcar")
TRUE_OFFSETS = (12.0, 13.2)  # one per series (permille)
DECAY_RATE = (
    None  # the perturbation test sets this to scale the decay constant; ``None`` is the default
)


def spike_production(**overrides):
    """Steady production plus one boxcar Miyake spike (``SPIKE`` by default)."""
    return tt.ProductionSum(
        steady=tt.SteadyProduction(),
        spike=tt.MiyakeSpike(**{**SPIKE, **overrides}),
    )


def ring_sigma(n_rings=len(YEARS)):
    """Per-ring errors ``1.2 + 0.4 cos(i)`` permille: unequal on purpose, so that confusing sigma
    with sigma squared, or permuting the errors, changes the numbers."""
    return 1.2 + 0.4 * np.cos(np.arange(n_rings))


def series(d14c, *, hemisphere="north", name="s", sigma=None, years=YEARS):
    """One annual ``TreeRingSeries`` with the standard seasonal window (errors ``ring_sigma``)."""
    sigma = ring_sigma(len(years)) if sigma is None else np.broadcast_to(sigma, len(years))
    season = "april-september" if hemisphere == "north" else "october-march"
    return tt.TreeRingSeries(
        years=years,
        d14c=np.asarray(d14c, dtype=np.float64),
        sigma_d14c=np.asarray(sigma, dtype=np.float64),
        hemisphere=hemisphere,
        calendar="astronomical_ce",
        year_convention="schulman_start",
        seasonal_weights=season,
        name=name,
    )


def blank_dataset():
    """Two-series (NH, SH) dataset with zero data, used to build the geometry."""
    zeros = np.zeros_like(YEARS)
    return tt.Dataset([series(zeros, name="nh"), series(zeros, hemisphere="south", name="sh")])


def decay_kwargs():
    """``{"decay_rate": lambda}`` when the perturbation test has set ``DECAY_RATE``, else empty.

    Every entry that builds a carbon box model passes these on, so that a scaled decay constant
    reaches it."""
    return {} if DECAY_RATE is None else {"decay_rate": DECAY_RATE}


def model(preset="Brehm21", production=None, **kwargs):
    """``RadiocarbonModel`` on a preset with the standard spike production."""
    cbm = tt.load_preset(preset, **{**decay_kwargs(), **kwargs})
    return tt.RadiocarbonModel(cbm, production or spike_production())


@functools.lru_cache(maxsize=None)
def dataset(preset="Brehm21"):
    """Synthetic NH+SH dataset: ``model(preset)`` forward plus seeded noise."""
    ds0 = blank_dataset()
    clean = np.asarray(
        model(preset).predict_d14c(ds0, offsets=jnp.asarray(TRUE_OFFSETS), concat=True)
    )
    n = len(YEARS)
    noisy = clean + NOISE * np.concatenate([ring_sigma(n), ring_sigma(n)])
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
