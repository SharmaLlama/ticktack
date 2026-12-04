"""F4: ``length_yr`` of MaternSpectrum against the standard Matérn length scale.

ticktack's ``length_yr`` is *not* the Rasmussen & Williams length scale. With
``nu = order - 1/2`` the two are related by ``length_scale = sqrt(2 nu) * length_yr``.
The standard spelling ``length_scale`` is accepted as an equivalent argument.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gamma, kv

import ticktack.fields as F

jax.config.update("jax_enable_x64", True)


def _matern_correlation(r, nu, length_scale):
    """Rasmussen & Williams (2006) eq. 4.14, unit variance."""
    a = np.sqrt(2.0 * nu) * np.abs(r) / length_scale
    out = np.ones_like(a)
    pos = a > 0
    out[pos] = 2.0 ** (1.0 - nu) / gamma(nu) * a[pos] ** nu * kv(nu, a[pos])
    return out


@pytest.mark.parametrize("order", [1.0, 1.8, 2.0, 3.0])  # nu = 1/2, 1.3, 3/2, 5/2
def test_length_yr_matches_reference_matern_via_sqrt_2nu(order):
    n, dt, length_yr = 2048, 0.25, 3.0
    nu = order - 0.5
    spec = F.field_spectrum(n, dt, 0.3, length_yr, order, zero_mode=True)
    basis = np.asarray(F.idct2(jnp.eye(n), axis=0))
    mid = n // 2
    cov = (basis[mid] * np.asarray(spec)) @ basis.T
    lags = np.arange(0, 100, 2)
    corr = cov[mid + lags] / cov[mid]
    expected = _matern_correlation(lags * dt, nu, np.sqrt(2.0 * nu) * length_yr)
    np.testing.assert_allclose(corr, expected, atol=2e-3)  # measured max abs error: 1.1e-4, 1.1e-3, 7.5e-4, 2.7e-4 (grid dt=0.25 yr)


@pytest.mark.parametrize("order", [1.0, 1.5, 2.0, 3.0])
def test_length_scale_alias_is_equivalent(order):
    nu = order - 0.5
    via_scale = F.MaternSpectrum(sigma=0.3, length_scale=7.0, order=order)
    via_yr = F.MaternSpectrum(sigma=0.3, length_yr=7.0 / np.sqrt(2.0 * nu), order=order)
    np.testing.assert_allclose(float(via_scale.length_yr), float(via_yr.length_yr), rtol=1e-14)
    np.testing.assert_allclose(
        np.asarray(via_scale.spectrum(64, 0.5)), np.asarray(via_yr.spectrum(64, 0.5)), rtol=1e-12
    )


def test_matern_default_unchanged():
    assert float(F.MaternSpectrum().length_yr) == 5.0


def test_both_names_raise():
    with pytest.raises(ValueError, match="length_yr.*length_scale"):
        F.MaternSpectrum(length_yr=5.0, length_scale=5.0)


def test_length_scale_must_be_positive():
    with pytest.raises(ValueError):
        F.MaternSpectrum(length_scale=-1.0)


def test_length_scale_with_learned_order_is_rejected():
    with pytest.raises(ValueError, match="learn_order"):
        F.MaternSpectrum(length_scale=5.0, learn_order=True)


def test_squared_exp_has_no_alias():
    with pytest.raises(TypeError):
        F.SquaredExpSpectrum(length_scale=4.0)


def test_length_scale_property_round_trips():
    k = F.MaternSpectrum(length_scale=7.0, order=2.0)
    np.testing.assert_allclose(float(k.length_scale), 7.0, rtol=1e-14)


def test_order_inf_is_squared_exponential_limit():
    k = F.MaternSpectrum(length_scale=5.0, order=np.inf)
    assert float(k.length_yr) == 5.0
    assert float(k.length_scale) == 5.0
    np.testing.assert_allclose(
        np.asarray(k.spectrum(64, 0.5)),
        np.asarray(F.SquaredExpSpectrum(length_yr=5.0).spectrum(64, 0.5)),
        rtol=1e-12,
    )
