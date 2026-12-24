"""ErrorModel against independently written dense references (``error_model_oracle``).

All data are synthetic. Each case compares ln p to
``|difference| <= 1e-9 * max(1, |ln p|)``.
"""

from __future__ import annotations

import equinox as eqx
import error_model_oracle as oracle
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ticktack as tt

LABS = np.array([0, 0, 0, 1, 2, 2])  # one laboratory with three series, one with one
SOUTH = (2, 5)
TAU, SIGMA_LAB, SIGMA_SER, NU = 0.002, 1.5, 2.0, 4.0

# name: (spike year in astronomical CE, baseline offset in permil, rings, block length)
CASES = {
    "774CE": (775, -20.0, 40, 1),
    "5259BCE_blocks": (-5258, 60.0, 36, 5),
    "7176BCE": (-7175, 80.0, 60, 1),
    "12351BCE": (-12350, 200.0, 80, 1),
}


def _case(name):
    """A synthetic data set, its box model, and the arrays the references need."""
    epoch, baseline, n, block = CASES[name]
    rng = np.random.default_rng(abs(epoch))
    series = np.sort(np.concatenate([np.arange(6), rng.integers(0, 6, n - 6)]))
    start = (epoch - 8 + rng.integers(0, 24, n)).astype(float)
    year = start + 0.5 * block
    sigma = rng.uniform(2.0, 3.0, n)

    def dataset(d14c):
        return tt.Dataset(
            [
                tt.TreeRingSeries(
                    year[series == s],
                    d14c[series == s],
                    sigma[series == s],
                    hemisphere="south" if s in SOUTH else "north",
                    year_convention="explicit_bounds",
                    t_starts=start[series == s],
                    t_ends=start[series == s] + block,
                    name=f"s{s}",
                )
                for s in range(6)
            ]
        )

    model = tt.RadiocarbonModel(tt.load_preset("Brehm21", chart="balanced"), tt.SteadyProduction())
    m = np.asarray(model.predict_d14c(dataset(np.zeros(n)), concat=True))
    # A box's response to the common baseline is its steady-state activity ratio.
    rc = 1.0 + m / 1000.0
    y = m + rc * baseline + rng.normal(0.0, 4.0, n)
    arrays = dict(y=y, m=m, sigma=sigma, g=oracle.overdispersion_scale(y, year=year))
    return model, dataset(y), arrays, rc, series


def _with(model, **kwargs):
    error_model = tt.ErrorModel([f"lab{i}" for i in LABS], **kwargs)
    return tt.RadiocarbonModel(model.cbm, model.production, error_model=error_model)


def _check(got, want):
    assert abs(float(got) - want) <= 1e-9 * max(1.0, abs(want)), (float(got), want)


@pytest.mark.parametrize("name", list(CASES))
def test_o1_scatter_only(name):
    model, data, a, _, _ = _case(name)
    cfg = tt.LinearMarginalConfig(offset_mode="none")
    want = oracle.o1_tau_only(**a, tau=TAU)["logp"]
    _check(tt.marginal_log_likelihood(_with(model, tau=TAU), data, cfg), want)


@pytest.mark.parametrize("name", list(CASES))
def test_o2_series_offsets(name):
    model, data, a, rc, series = _case(name)
    want = oracle.o2_series(**a, tau=TAU, rc=rc, series=series, n_series=6, sigma_ser=SIGMA_SER)
    got = tt.marginal_log_likelihood(_with(model, tau=TAU, series_sd=SIGMA_SER), data)
    _check(got, want["logp"])


@pytest.mark.parametrize("name", list(CASES))
def test_o3_laboratory_and_series_offsets(name):
    model, data, a, rc, series = _case(name)
    want = oracle.o3_lab_series(
        **a, tau=TAU, rc=rc, series=series, lab_of_series=LABS,
        sigma_lab=SIGMA_LAB, sigma_ser=SIGMA_SER,
    )
    em = dict(tau=TAU, lab_sd=SIGMA_LAB, series_sd=SIGMA_SER)
    _check(tt.marginal_log_likelihood(_with(model, **em), data), want["logp"])


@pytest.mark.parametrize("name", list(CASES))
def test_o4_scatter_per_laboratory(name):
    model, data, a, rc, series = _case(name)
    z = np.array([0.8, -1.1, 0.3])
    want = oracle.o4_tau_per_lab(
        **a, tau=TAU, z=z, rc=rc, series=series, lab_of_series=LABS,
        sigma_lab=SIGMA_LAB, sigma_ser=SIGMA_SER,
    )
    em = dict(tau=TAU, lab_scatter_z=z, lab_sd=SIGMA_LAB, series_sd=SIGMA_SER)
    _check(tt.marginal_log_likelihood(_with(model, **em), data), want["logp"])


@pytest.mark.parametrize("name", list(CASES))
def test_o5_student_t_with_sampled_offsets(name):
    model, data, a, rc, series = _case(name)
    rng = np.random.default_rng(7)
    baseline = CASES[name][1] + rng.normal()
    u, v = SIGMA_LAB * rng.normal(size=3), SIGMA_SER * rng.normal(size=6)
    want = oracle.o5_student_t_explicit(
        **a, tau=TAU, nu=NU, G=baseline, u=u, v=v, rc=rc, series=series,
        lab_of_series=LABS, sigma_lab=SIGMA_LAB, sigma_ser=SIGMA_SER,
    )
    z = np.concatenate([[baseline / 200.0], v / SIGMA_SER, u / SIGMA_LAB])
    heavy = _with(
        model, tau=TAU, lab_sd=SIGMA_LAB, series_sd=SIGMA_SER, student_t_dof=NU, offset_z=z
    )
    loglike = tt.joint_log_likelihood(heavy, data, tt.LinearMarginalConfig())
    _check(loglike, want["loglike"])
    # The priors on offset_z are standard normals; rescale them to permil densities.
    space = tt.ParameterSpace(heavy, [tt.ParamSpec.normal("error_model.offset_z", 0.0, 1.0)])
    jacobian = np.log(200.0) + 6 * np.log(SIGMA_SER) + 3 * np.log(SIGMA_LAB)
    _check(loglike + space.log_prior_unconstrained(z) - jacobian, want["logjoint"])


@pytest.mark.parametrize("name", list(CASES))
def test_o6_student_t_given_kappa(name):
    model, data, a, rc, series = _case(name)
    kappa = np.random.default_rng(3).gamma(NU / 2.0, 2.0 / NU, data.n_obs)
    want = oracle.o6_given_kappa(
        **a, tau=TAU, kappa=kappa, rc=rc, series=series, lab_of_series=LABS,
        sigma_lab=SIGMA_LAB, sigma_ser=SIGMA_SER,
    )
    heavy = _with(
        model, tau=TAU, lab_sd=SIGMA_LAB, series_sd=SIGMA_SER, student_t_dof=NU, kappa=kappa
    )
    _check(tt.marginal_log_likelihood(heavy, data), want["logp"])


def test_o6_kappa_draw():
    model, data, a, _, _ = _case("774CE")
    errors = _with(model, tau=TAU, student_t_dof=NU).error_model
    resid = a["y"] - a["m"]
    shape, rate = oracle.kappa_conditional(resid, oracle.noise_scale(a["sigma"], a["g"], TAU), NU)
    key = jax.random.PRNGKey(5)
    want = jax.random.gamma(key, jnp.asarray(shape)) / rate
    np.testing.assert_allclose(errors.draw_kappa(key, data, resid), want, rtol=1e-9)


def test_o7_both_student_t_forms_agree():
    """Two measurements and one offset, integrated over the offset and over kappa."""
    years = np.array([774.0, 775.0])
    base = tt.RadiocarbonModel(tt.load_preset("Brehm21", chart="balanced"), tt.SteadyProduction())

    def dataset(d14c):
        return tt.Dataset(
            tt.TreeRingSeries(years, d14c, np.array([1.5, 2.0]), hemisphere="north")
        )

    m = np.asarray(base.predict_d14c(dataset(np.zeros(2)), concat=True))
    y = m + np.array([3.0, -1.0])
    data, rc, offset_sd = dataset(y), 1.0 + m / 1000.0, 2.5
    cfg = tt.LinearMarginalConfig(global_prior_sd=offset_sd)
    errors = tt.ErrorModel(["lab"], student_t_dof=NU, series_sd=0.0)
    model = tt.RadiocarbonModel(
        base.cbm, base.production, error_model=errors.with_sampled_offsets()
    )
    s = oracle.noise_scale(np.array([1.5, 2.0]), 0.0, 0.0)
    via_t_want, via_kappa_want = oracle.o7_both_marginals(y - m, rc, offset_sd, s, NU)

    @jax.jit
    def given_offset(z):
        at = eqx.tree_at(lambda q: q.error_model.offset_z, model, jnp.array([z, 0.0, 0.0]))
        return tt.joint_log_likelihood(at, data, cfg) + jax.scipy.stats.norm.logpdf(z)

    z = jnp.linspace(-14.0, 14.0, 5601)
    via_t = jax.scipy.special.logsumexp(jax.vmap(given_offset)(z)) + np.log(z[1] - z[0])

    @jax.jit
    def given_kappa(w):
        at = tt.RadiocarbonModel(
            base.cbm, base.production, error_model=errors.with_kappa(jnp.exp(w))
        )
        prior = jax.scipy.stats.gamma.logpdf(jnp.exp(w), NU / 2.0, scale=2.0 / NU)
        return tt.marginal_log_likelihood(at, data, cfg) + jnp.sum(prior + w)

    panels = [-30, -12, -6, -3, -1, 0, 1, 2, 4]
    nodes, weights = np.polynomial.legendre.leggauss(16)
    w = np.concatenate([0.5 * (lo + hi) + 0.5 * (hi - lo) * nodes
                        for lo, hi in zip(panels[:-1], panels[1:])])
    q = np.concatenate([0.5 * (hi - lo) * weights for lo, hi in zip(panels[:-1], panels[1:])])
    grid = jnp.stack(jnp.meshgrid(w, w, indexing="ij"), axis=-1).reshape(-1, 2)
    log_q = jnp.log(jnp.outer(q, q)).reshape(-1)
    via_kappa = jax.scipy.special.logsumexp(jax.lax.map(given_kappa, grid, batch_size=512) + log_q)
    _check(via_t, via_t_want)
    _check(via_kappa, via_kappa_want)
    _check(via_t, float(via_kappa))


@pytest.mark.parametrize("name", ["774CE", "7176BCE"])
def test_o8_timing_shifts(name):
    model, data, a, rc, series = _case(name)
    spike = tt.MiyakeSpike(
        t_start=CASES[name][0] - 0.7, fluence=30.0, duration=0.5, profile="supergaussian"
    )
    errors = tt.ErrorModel(
        [f"lab{i}" for i in LABS], tau=TAU, lab_sd=SIGMA_LAB, series_sd=SIGMA_SER
    )
    model = tt.RadiocarbonModel(model.cbm, spike, error_model=errors)
    groups = [0, 0, 1, 1, 1, 2]
    values = [[0.0], [-1.0, 0.0, 1.0], [-0.5, 0.5]]
    probs = [[1.0], [0.25, 0.5, 0.25], [0.3, 0.7]]
    states, log_prob = oracle.joint_states(values, probs)
    predictions = []
    for state in states:
        moved = []
        for k, s in enumerate(data.series):
            start, end = oracle.shift_windows(
                s.t_starts, s.t_ends, np.full(s.n_obs, k), groups, state
            )
            moved.append(
                tt.TreeRingSeries(
                    s.years_ce, s.d14c, s.sigma_d14c, hemisphere=s.hemisphere,
                    year_convention="explicit_bounds", t_starts=start, t_ends=end, name=s.name,
                )
            )
        predictions.append(np.asarray(model.predict_d14c(tt.Dataset(moved), concat=True)))
    want = oracle.o8_mixture(
        a["y"], np.stack(predictions), log_prob, a["sigma"], a["g"], TAU, rc, series, LABS,
        SIGMA_LAB, SIGMA_SER,
    )
    _check(tt.timing_mixture_log_likelihood(model, data, groups, values, probs), want["logp"])
