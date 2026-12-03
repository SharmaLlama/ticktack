"""F8: ``jax.grad`` versus central finite differences for the CBM coordinate charts.

Covers :class:`BalancedChart`, :class:`OpenChart`, :class:`ReversibleChart` and
:class:`EffectiveChart` (K=3 calibrated deep sink, K=4 explicit deep sink, which also
exercises the softplus timescale ordering). Each test differentiates a scalar functional
of every derived quantity the solvers consume (rate matrix, reservoir masses, sink rates,
production vector) with respect to *all* inexact leaves of the chart.

Tolerances. Float64 throughout. Central difference with step h=1e-5 has truncation error
~h^2 f'''/6 ~ 1e-10 relative and rounding error ~eps/h ~ 1e-11, so the FD gradient is good
to ~1e-9. We assert rtol=1e-6, atol=1e-9 (relative to the largest gradient component),
three orders of magnitude of slack, tight enough to catch a dropped or mis-scaled term.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from ticktack.cbm import BalancedChart, EffectiveChart, OpenChart, ReversibleChart, Topology

jax.config.update("jax_enable_x64", True)

H = 1e-5
RTOL = 1e-6
ATOL = 1e-9


def _asym_topo() -> Topology:
    return Topology(
        box_names=("Stratosphere", "Troposphere", "DeepOcean"),
        edges_src=(0, 1, 1, 2, 2), edges_dst=(1, 0, 2, 1, 0),
        prod_box_indices=(0, 1), trop_box_indices=(1,))


def _sym_topo() -> Topology:
    return Topology(
        box_names=("Stratosphere", "Troposphere", "Ocean"),
        edges_src=(0, 1, 1, 2), edges_dst=(1, 0, 2, 1),
        prod_box_indices=(0, 1), trop_box_indices=(1,))


def _check_grad(chart, topo, *, perturb: bool = True) -> None:
    # Note: ``production_vector`` depends only on static ``prod_weights`` so its gradient is
    # structurally zero (the term guards that it stays constant); ``sink_rates`` is non-trivial
    # only for Open, Effective(calibrated or explicit deep sink).
    dyn, static = eqx.partition(chart, eqx.is_inexact_array)
    theta_nom, unravel = ravel_pytree(dyn)
    assert theta_nom.dtype == jnp.float64
    assert theta_nom.size > 0
    # Evaluate at the nominal point and at a small deterministic perturbation of it.
    pts = [theta_nom]
    if perturb:
        pts.append(theta_nom + 0.05 * jnp.asarray(np.random.default_rng(1).normal(size=theta_nom.size)))
    for theta0 in pts:
        _check_point(theta0, unravel, static, topo)


def _check_point(theta0, unravel, static, topo) -> None:
    rng = np.random.default_rng(0)
    n = topo.n_boxes
    w_k = jnp.asarray(rng.normal(size=(n, n)))
    w_m = jnp.asarray(rng.normal(size=n))
    w_s = jnp.asarray(rng.normal(size=n))
    w_p = jnp.asarray(rng.normal(size=n))

    def f(theta):
        c = eqx.combine(unravel(theta), static)
        return (jnp.sum(w_k * c.rate_matrix_K(topo)) + jnp.sum(w_m * jnp.log(c.reservoir_masses(topo)))
                + jnp.sum(w_s * c.sink_rates(topo)) + jnp.sum(w_p * c.production_vector(topo)))

    g = np.asarray(jax.grad(f)(theta0))
    assert np.all(np.isfinite(g)) and np.all(g != 0.0)  # every leaf component is live
    fd = np.empty_like(g)
    for i in range(theta0.size):
        e = jnp.zeros_like(theta0).at[i].set(H)
        fd[i] = (f(theta0 + e) - f(theta0 - e)) / (2 * H)
    np.testing.assert_allclose(g, fd, rtol=RTOL, atol=ATOL * max(1.0, np.abs(g).max()))


def test_balanced_chart_grad_matches_fd() -> None:
    topo = _asym_topo()
    _check_grad(BalancedChart(topo, [-0.62, -2.55, -1.84, -3.72, -5.91], 8.31,
                              prod_weights=(0.69, 0.31)), topo)


def test_open_chart_grad_matches_fd() -> None:
    topo = _asym_topo()
    _check_grad(OpenChart(topo, [-0.62, -2.55, -1.84, -3.72, -5.91], 8.31, [-8.15],
                          open_box_indices=(2,), prod_weights=(0.69, 0.31)), topo)


def test_reversible_chart_grad_matches_fd() -> None:
    topo = _sym_topo()
    _check_grad(ReversibleChart(topo, np.log([93.0, 515.0, 2950.0]), np.log([46.5, 92.0]),
                                prod_weights=(0.71, 0.29)), topo)


@pytest.mark.parametrize("K,deep", [(3, None), (4, 5e-4)])
def test_effective_chart_grad_matches_fd(K: int, deep) -> None:
    topo = Topology.mammillary(K)
    _check_grad(EffectiveChart(K=K, deep_sink_rate=deep), topo)


def test_effective_chart_k2_grad_matches_fd() -> None:
    topo = Topology.mammillary(2)
    _check_grad(EffectiveChart(K=2), topo)


def test_effective_chart_frozen_zero_deep_sink_grad_matches_fd() -> None:
    topo = Topology.mammillary(4)
    _check_grad(EffectiveChart(K=4, deep_sink_rate=0.0), topo)


def test_balanced_chart_tied_edges_grad_matches_fd() -> None:
    topo = _asym_topo()
    _check_grad(BalancedChart(topo, [-0.62, -1.84, -3.72, -5.91], 8.31,
                              symmetric_edge_groups=[[0, 1]], prod_weights=(0.69, 0.31)), topo)
