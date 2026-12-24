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


# Two offsets on separate halves of the data (equal singular values), and the same
# with a nuisance that does nothing.
HALVES = [np.repeat([1.0, 0.0], 4), np.repeat([0.0, 1.0], 4)]
CURVATURE_SETS = {"equal_offsets": HALVES, "offsets_and_no_effect": [ZERO, *HALVES]}


def _d_eff_of(columns, x):
    """``d_eff`` when the box-model sensitivities (not the nuisances) depend on ``x``."""
    w_theta = jnp.asarray(W_THETA) * (1.0 + x * jnp.arange(8.0))[:, None]
    w_psi = jnp.stack([jnp.asarray(c) for c in columns], axis=1)
    return cbm_fisher_spectrum(
        lambda theta, psi: w_theta @ theta + w_psi @ psi,
        jnp.zeros(2),
        jnp.asarray(SIGMA),
        psi_nuisance=jnp.zeros(w_psi.shape[1]),
        exclude_total_mass=False,
    ).d_eff


@pytest.mark.parametrize("name", CURVATURE_SETS)
def test_second_derivatives_are_finite_and_correct(name):
    columns = CURVATURE_SETS[name]

    def value(x):
        return _d_eff_of(columns, x)

    step = 1e-4
    reference = (value(0.1 + step) - 2.0 * value(0.1) + value(0.1 - step)) / step**2
    for hessian in (jax.hessian(value), jax.jacrev(jax.grad(value))):
        np.testing.assert_allclose(hessian(0.1), reference, rtol=1e-5)


def test_vmap_matches_one_at_a_time():
    xs = jnp.array([0.0, 0.1, 0.2])

    def value(x):
        return _d_eff_of(CURVATURE_SETS["offsets_and_no_effect"], x)

    np.testing.assert_allclose(jax.vmap(value)(xs), [value(x) for x in xs], rtol=1e-12)
    np.testing.assert_allclose(
        jax.vmap(jax.grad(value))(xs), [jax.grad(value)(x) for x in xs], rtol=1e-10
    )


def test_a_tight_prior_on_one_nuisance_does_not_drop_the_others():
    w_theta = jnp.asarray(W_THETA)
    w_psi = jnp.stack([jnp.asarray(U), jnp.asarray(V)], axis=1)

    def marginal(precision):
        return cbm_fisher_spectrum(
            lambda theta, psi: w_theta @ theta + w_psi @ psi,
            jnp.zeros(2),
            jnp.asarray(SIGMA),
            psi_nuisance=jnp.zeros(2),
            prior_psi_prec=jnp.diag(jnp.array([0.0, precision])),
            exclude_total_mass=False,
        ).marginal_fisher

    # A very tight prior pins V, so only U is left to marginalize.
    np.testing.assert_allclose(marginal(1e28), _dense([U])[0], rtol=1e-8)
