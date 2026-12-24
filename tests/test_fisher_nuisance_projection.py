"""Nuisance marginalization in ``cbm_fisher_spectrum`` when nuisances are degenerate.

A nuisance with no effect on the data, or one that repeats another, tells us
nothing and so must not change what the data say about the box model.  The
reference is the Schur complement written with a dense pseudo-inverse.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ticktack.fisher import cbm_fisher_spectrum

jax.config.update("jax_enable_x64", True)

RNG = np.random.default_rng(0)
W_THETA = RNG.normal(size=(8, 2))
U, V = RNG.normal(size=(2, 8))
ZERO = np.zeros(8)
SIGMA = np.ones(8)

NUISANCE_SETS = {
    "no_effect_first": [ZERO, U, V],
    "no_effect_middle": [U, ZERO, V],
    "no_effect_last": [U, V, ZERO],
    "dependent": [U, 2.0 * U, V],
}


def _spectrum(columns, tilt=0.0):
    """Spectrum for data ``W_theta @ theta + columns @ psi``; ``tilt`` moves ``columns``."""
    w_theta = jnp.asarray(W_THETA)
    w_psi = jnp.stack([jnp.asarray(c) for c in columns], axis=1)
    w_psi = w_psi * (1.0 + tilt * jnp.arange(8.0))[:, None]
    return cbm_fisher_spectrum(
        lambda theta, psi: w_theta @ theta + w_psi @ psi,
        jnp.zeros(2),
        jnp.asarray(SIGMA),
        psi_nuisance=jnp.zeros(w_psi.shape[1]),
        exclude_total_mass=False,
    )


def _dense(columns, tilt=0.0):
    """Schur complement ``F_tt - F_tp pinv(F_pp) F_pt`` and its eigenvalues."""
    w_psi = np.stack(columns, axis=1) * (1.0 + tilt * np.arange(8.0))[:, None]
    projected = W_THETA - w_psi @ (np.linalg.pinv(w_psi) @ W_THETA)
    fisher = projected.T @ projected
    return fisher, np.linalg.eigvalsh(fisher)[::-1]


def _d_eff(eigenvalues):
    return (eigenvalues / (1.0 + eigenvalues)).sum()


@pytest.mark.parametrize("name", NUISANCE_SETS)
@pytest.mark.parametrize("jit", [False, True])
def test_degenerate_nuisances_match_dense_schur_complement(name, jit):
    columns = NUISANCE_SETS[name]
    run = jax.jit(lambda: _spectrum(columns)) if jit else lambda: _spectrum(columns)
    result = run()
    fisher, eigenvalues = _dense(columns)
    np.testing.assert_allclose(result.marginal_fisher, fisher, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(result.eigenvalues, eigenvalues, rtol=1e-10)
    # The same answer as never listing the useless nuisance at all.
    np.testing.assert_allclose(
        result.marginal_fisher, _spectrum([U, V]).marginal_fisher, rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("name", NUISANCE_SETS)
def test_gradient_through_degenerate_nuisances(name):
    columns = NUISANCE_SETS[name]
    grad = jax.jit(jax.grad(lambda t: _spectrum(columns, t).d_eff))(0.1)
    step = 1e-5
    reference = (
        _d_eff(_dense(columns, 0.1 + step)[1]) - _d_eff(_dense(columns, 0.1 - step)[1])
    ) / (2.0 * step)
    assert np.isfinite(grad)
    np.testing.assert_allclose(grad, reference, rtol=1e-6)
