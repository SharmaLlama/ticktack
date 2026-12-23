"""Timing shifts and Student-t errors given kappa, on synthetic data."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tinygp

import ticktack as tt
from ticktack.error_model import observation_sigma
from ticktack.kalman import kalman_gp_dataset_loglike

GROUPS = [0, 0, 1]
LABS = ["ETH", "ETH", "Nagoya"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    return tt.Dataset(
        [
            tt.TreeRingSeries(
                year0 + np.arange(5.0),
                -15.0 + rng.normal(0.0, 2.0, 5),
                rng.uniform(1.0, 2.0, 5),
                hemisphere="north",
                name=name,
            )
            for name, year0 in (("a", 772.0), ("b", 773.0), ("c", 774.0))
        ]
    )


@pytest.fixture(scope="module")
def cbm():
    return tt.load_preset("Brehm21", chart="balanced")


def _model(cbm, **errors):
    spike = tt.MiyakeSpike(t_start=774.3, fluence=30.0, duration=0.5, profile="supergaussian")
    error_model = tt.ErrorModel(LABS, **errors) if errors else None
    return tt.RadiocarbonModel(cbm, spike, error_model=error_model)


def _heavy(cbm, data, **errors):
    kappa = np.random.default_rng(2).gamma(2.0, 0.5, data.n_obs)
    return _model(cbm, student_t_dof=4.0, kappa=kappa, **errors)


def _predict(model, data):
    return np.asarray(model.predict_d14c(data, concat=True))


def test_shift_moves_the_prediction_like_a_rebuilt_data_set(cbm, data):
    model = _model(cbm)
    moved = tt.shift_timing(data, GROUPS, [0.0, 1.0])
    rebuilt = tt.Dataset(
        [*data.series[:2], tt.TreeRingSeries(
            data.series[2].years_ce, data.series[2].d14c, data.series[2].sigma_d14c,
            hemisphere="north", year_convention="explicit_bounds",
            t_starts=data.series[2].t_starts + 1.0, t_ends=data.series[2].t_ends + 1.0,
        )]
    )
    np.testing.assert_allclose(_predict(model, moved), _predict(model, rebuilt), rtol=1e-12)
    assert np.abs(_predict(model, moved) - _predict(model, data)).max() > 0.1


def test_replacing_only_the_outer_window_edges_changes_nothing(cbm, data):
    """The failure shift_timing prevents: the model is solved on the sub-windows."""
    model = _model(cbm)
    stale = eqx.tree_at(
        lambda d: (d.series[2].t_starts, d.series[2].t_ends),
        data,
        (data.series[2].t_starts + 1.0, data.series[2].t_ends + 1.0),
    )
    np.testing.assert_array_equal(_predict(model, stale), _predict(model, data))


def test_shift_leaves_the_extra_scatter_unchanged(data):
    errors = tt.ErrorModel(LABS, tau=0.002)
    moved = tt.shift_timing(data, GROUPS, [40.0, -25.0])
    np.testing.assert_allclose(
        observation_sigma(errors, moved), observation_sigma(errors, data), rtol=1e-12
    )


def test_gradient_in_the_shift_matches_finite_differences(cbm, data):
    model = _model(cbm, tau=0.001, lab_sd=1.0)

    value_and_grad = jax.jit(
        jax.value_and_grad(
            lambda d: tt.marginal_log_likelihood(model, tt.shift_timing(data, GROUPS, d))
        )
    )
    delta, step = jnp.array([0.3, -0.7]), 3e-5
    numeric = [
        (value_and_grad(delta + step * e)[0] - value_and_grad(delta - step * e)[0]) / (2 * step)
        for e in jnp.eye(2)
    ]
    np.testing.assert_allclose(value_and_grad(delta)[1], numeric, rtol=1e-6, atol=1e-8)


def test_timing_mixture_runs_under_jit(cbm, data):
    def mixture(fluence):
        model = eqx.tree_at(lambda m: m.production.fluence, _model(cbm), fluence)
        return tt.timing_mixture_log_likelihood(
            model, data, GROUPS, [[0.0], [-1.0, 1.0]], [[1.0], [0.5, 0.5]]
        )

    assert float(jax.jit(mixture)(30.0)) == pytest.approx(float(mixture(30.0)), rel=1e-12)


@pytest.mark.parametrize(
    "groups, delta, message",
    [([0, 1], [0.0, 0.0], "one group number per series"), (GROUPS, [0.0], "one delta per group")],
)
def test_bad_timing_groups_are_refused(data, groups, delta, message):
    with pytest.raises(ValueError, match=message):
        tt.shift_timing(data, groups, delta)


@pytest.mark.parametrize("heavy", [False, True])
def test_fit_map_and_sample_nuts_on_shifted_and_weighted_data(cbm, data, heavy):
    """A fit that leaves the noise alone, so its factorization is prepared once."""
    model = _heavy(cbm, data, tau=0.001, lab_sd=1.0) if heavy else _model(cbm, tau=0.001)
    moved = tt.shift_timing(data, GROUPS, [0.2, -0.4])
    space = tt.ParameterSpace(model, [tt.ParamSpec.lognormal("production.fluence", 30.0, 0.5)])
    fit = tt.fit_map(model, moved, space, max_steps=50)
    assert np.all(np.isfinite(np.asarray(fit.u_map)))
    idata = tt.sample_nuts(
        model, moved, space, num_warmup=5, num_samples=3, num_chains=1,
        init_map=False, max_tree_depth=3, rng_key=jax.random.PRNGKey(0),
    )
    assert np.all(np.isfinite(np.asarray(idata.posterior["offset_global"])))


def test_fit_map_and_sample_nuts_fit_the_scatter_with_kappa(cbm, data):
    model = _heavy(cbm, data, tau=0.001, lab_sd=1.0)
    space = tt.ParameterSpace(model, [tt.ParamSpec.lognormal("error_model.tau", 0.001, 0.5)])
    fit = tt.fit_map(model, data, space, max_steps=50)
    assert float(fit.model.error_model.tau) > 0.0
    idata = tt.sample_nuts(
        model, data, space, num_warmup=5, num_samples=3, num_chains=1,
        init_map=False, max_tree_depth=3, rng_key=jax.random.PRNGKey(0),
    )
    assert np.all(np.isfinite(np.asarray(idata.posterior["offset_global"])))


def test_kappa_draw_runs_under_jit(cbm, data):
    errors = _heavy(cbm, data, tau=0.001).error_model
    resid = jnp.ones(data.n_obs)
    draw = eqx.filter_jit(lambda e, k: e.draw_kappa(k, data, resid))(errors, jax.random.PRNGKey(1))
    np.testing.assert_allclose(draw, errors.draw_kappa(jax.random.PRNGKey(1), data, resid))


def test_kalman_likelihood_refuses_student_t_errors(cbm, data):
    kernel = tinygp.kernels.quasisep.Matern32(scale=5.0)
    for model in (_model(cbm, student_t_dof=4.0), _heavy(cbm, data)):
        with pytest.raises(ValueError, match="Student-t"):
            kalman_gp_dataset_loglike(model, data, kernel)


def test_ignored_widths_are_refused_when_only_predictions_are_returned(cbm, data):
    cfg = tt.LinearMarginalConfig(offset_mode="none")

    @jax.jit
    def predictions(lab_sd):
        model = eqx.tree_at(lambda m: m.error_model.lab_sd, _model(cbm, tau=0.001), lab_sd)
        return tt.linear_posterior(model, data, cfg).ring_pred_mean

    assert np.all(np.isfinite(np.asarray(predictions(0.0))))
    with pytest.raises(Exception, match="hierarchical"):
        np.asarray(predictions(1.0))


@pytest.mark.parametrize("cfg", [None, tt.LinearMarginalConfig(offset_mode="none")])
def test_a_series_width_of_zero_leaves_nothing_out(cbm, data, cfg):
    want = float(tt.joint_log_likelihood(_model(cbm, tau=0.001), data, cfg))
    zero = _model(cbm, tau=0.001, series_sd=0.0)
    assert float(tt.joint_log_likelihood(zero, data, cfg)) == want
    jitted = eqx.filter_jit(tt.joint_log_likelihood)(zero, data, cfg)
    assert float(jitted) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize(
    "offsets, probabilities",
    [
        ([[0.0], [-1.0, 1.0]], [[1.0], [np.nan, 1.0]]),
        ([[0.0], [np.nan, 1.0]], [[1.0], [0.0, 1.0]]),
        ([[0.0], [np.inf, 1.0]], [[1.0], [0.5, 0.5]]),
    ],
)
def test_non_finite_offsets_and_probabilities_are_refused(cbm, data, offsets, probabilities):
    with pytest.raises(ValueError, match="finite"):
        tt.timing_mixture_log_likelihood(_model(cbm), data, GROUPS, offsets, probabilities)


def test_with_kappa_checks_what_the_constructor_checks():
    with pytest.raises(ValueError, match="needs student_t_dof"):
        tt.ErrorModel(LABS).with_kappa(np.ones(15))
    heavy = tt.ErrorModel(LABS, student_t_dof=4.0)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="greater than zero"):
            heavy.with_kappa(np.full(15, bad))


@pytest.mark.parametrize("count", [1, 14])
def test_kappa_draw_refuses_the_wrong_number_of_residuals(data, count):
    errors = tt.ErrorModel(LABS, student_t_dof=4.0)
    with pytest.raises(ValueError, match=rf"{count} residuals.*15 measurements"):
        errors.draw_kappa(jax.random.PRNGKey(0), data, np.zeros(count))


def test_group_numbers_must_be_integers(data):
    with pytest.raises(ValueError, match="integers"):
        tt.shift_timing(data, [0.9, 0.9, 1.2], [0.0, 0.0])


def test_shifting_a_single_series_says_what_to_pass(data):
    with pytest.raises(TypeError, match=r"Dataset\(\[series\]\)"):
        tt.shift_timing(data.series[0], [0], [1.0])
