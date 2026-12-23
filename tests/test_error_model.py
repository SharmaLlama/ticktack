"""ErrorModel: extra scatter, laboratory and series offsets, Student-t errors."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

import ticktack as tt
from ticktack.likelihood import _make_fast_unconstrained_loglike

LABS = ["ETH", "ETH", "Nagoya"]


def _series(name, year0, offset, seed):
    rng = np.random.default_rng(seed)
    years = year0 + np.arange(5.0)
    return tt.TreeRingSeries(
        years,
        -15.0 + offset + rng.normal(0.0, 2.0, years.size),
        rng.uniform(1.0, 2.0, years.size),
        hemisphere="north",
        name=name,
    )


@pytest.fixture(scope="module")
def data():
    return tt.Dataset(
        [_series("a", 772.0, 0.0, 1), _series("b", 773.0, 2.0, 2), _series("c", -7178.0, -1.0, 3)]
    )


@pytest.fixture(scope="module")
def base():
    return tt.RadiocarbonModel(tt.load_preset("Brehm21", chart="balanced"), tt.SteadyProduction())


def _with(base, error_model):
    return tt.RadiocarbonModel(base.cbm, base.production, error_model=error_model)


def _ratios(base, data):
    y = np.asarray(base.steady_state())
    trop = list(base.cbm.topology.trop_box_indices)
    ratio = (y / y[trop].sum()) / np.asarray(base.cbm.relative_reservoir_masses())
    box = base.cbm.box_index("Troposphere", hemisphere="north")
    return np.full(data.n_obs, ratio[box])


def _scale(data, tau):
    years = np.concatenate([np.asarray(s.t_starts + s.t_ends) / 2.0 for s in data.series])
    f14c = np.exp((1950.0 - years) / 8267.0) * (1.0 + np.asarray(data.d14c_flat) / 1000.0)
    return np.sqrt(np.asarray(data.sigma_flat) ** 2 + (1000.0 * tau) ** 2 * f14c)


def _dense(base, data, tau_obs, series_sd, lab_sd):
    """Gaussian log-density with the covariance written out in full."""
    resid = np.asarray(data.d14c_flat - base.predict_d14c(data, concat=True))
    s = np.asarray(data.series_indices)
    lab = np.array([LABS.index(LABS[i]) for i in s])
    r = _ratios(base, data)
    cov = (
        np.diag(_scale(data, tau_obs) ** 2)
        + 200.0**2 * np.outer(r, r)
        + series_sd**2 * (s[:, None] == s[None, :])
        + lab_sd**2 * (lab[:, None] == lab[None, :])
    )
    return stats.multivariate_normal(cov=cov).logpdf(resid)


def test_switched_off_reproduces_the_plain_likelihood(base, data):
    off = _with(base, tt.ErrorModel(LABS))
    assert float(tt.marginal_log_likelihood(off, data)) == float(
        tt.marginal_log_likelihood(base, data)
    )


@pytest.mark.parametrize(
    ("tau", "series_sd", "lab_sd"), [(0.002, 1.5, 0.0), (0.0, 2.0, 1.5), (0.001, 0.0, 1.5)]
)
def test_marginal_matches_dense_covariance(base, data, tau, series_sd, lab_sd):
    em = tt.ErrorModel(LABS, tau=tau, lab_sd=lab_sd, series_sd=series_sd)
    got = float(tt.marginal_log_likelihood(_with(base, em), data))
    assert got == pytest.approx(_dense(base, data, tau, series_sd, lab_sd), rel=1e-9)


def test_each_laboratory_can_have_its_own_scatter(base, data):
    z = np.array([0.7, -1.2])
    em = tt.ErrorModel(LABS, tau=0.001, lab_scatter_z=z)
    tau_obs = 0.001 * np.exp(0.5 * z)[np.array([0, 0, 1])][np.asarray(data.series_indices)]
    got = float(tt.marginal_log_likelihood(_with(base, em), data))
    assert got == pytest.approx(_dense(base, data, tau_obs, 1.5, 0.0), rel=1e-9)


@pytest.mark.parametrize("dof", [None, 4.0])
def test_sampled_offsets_are_a_sum_of_log_densities(base, data, dof):
    z = np.random.default_rng(5).normal(size=1 + 3 + 2)
    z[0] /= 100.0
    em = tt.ErrorModel(LABS, tau=0.001, lab_sd=1.1, series_sd=0.7, student_t_dof=dof, offset_z=z)
    s = np.asarray(data.series_indices)
    offsets = (
        _ratios(base, data) * 200.0 * z[0]
        + 0.7 * z[1:4][s]
        + 1.1 * z[4:][np.array([0, 0, 1])][s]
    )
    resid = np.asarray(data.d14c_flat - base.predict_d14c(data, concat=True)) - offsets
    dist = stats.norm if dof is None else stats.t(dof)
    scale = _scale(data, 0.001)
    want = np.sum(dist.logpdf(resid / scale) - np.log(scale))
    got = float(tt.joint_log_likelihood(_with(base, em), data, tt.LinearMarginalConfig()))
    assert got == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("name", ["tau", "lab_sd", "series_sd", "student_t_dof"])
def test_gradients_match_finite_differences(base, data, name):
    values = {"tau": 0.001, "lab_sd": 1.2, "series_sd": 1.8, "student_t_dof": 4.0}
    explicit = name == "student_t_dof"

    def loglike(x):
        kwargs = {**values, name: x}
        if not explicit:
            del kwargs["student_t_dof"]
        em = tt.ErrorModel(LABS, **kwargs)
        if explicit:
            em = em.with_sampled_offsets()
            return tt.joint_log_likelihood(_with(base, em), data, tt.LinearMarginalConfig())
        return tt.marginal_log_likelihood(_with(base, em), data)

    x0 = values[name]
    step = 1e-5 * x0
    numeric = (loglike(x0 + step) - loglike(x0 - step)) / (2.0 * step)
    assert float(jax.grad(loglike)(x0)) == pytest.approx(float(numeric), rel=1e-6)


def test_parameter_space_fits_the_scatter_without_a_stale_cache(base, data):
    model = _with(base, tt.ErrorModel(LABS, tau=0.001, lab_sd=1.0))
    space = tt.ParameterSpace(model, [tt.ParamSpec.lognormal("error_model.tau", 0.001, 1.0)])
    fast = _make_fast_unconstrained_loglike(model, data, space)
    assert not fast.is_static
    u = space.unconstrain(model) + 0.8
    want = tt.marginal_log_likelihood(space.constrain(u), data)
    assert float(fast(u)) == pytest.approx(float(want), rel=1e-12)
    assert float(fast(u)) != pytest.approx(float(tt.marginal_log_likelihood(model, data)))


def test_fit_map_with_student_t_errors(base, data):
    em = tt.ErrorModel(LABS, tau=0.001, student_t_dof=4.0).with_sampled_offsets()
    model = _with(base, em)
    space = tt.ParameterSpace(model, [tt.ParamSpec.normal("error_model.offset_z", 0.0, 1.0)])
    result = tt.fit_map(model, data, space, max_steps=200)
    assert result.linear_post is None
    assert np.all(np.isfinite(np.asarray(result.u_map)))
    assert float(jnp.abs(result.u_map).max()) > 0.0


def test_requests_without_a_closed_form_are_refused(base, data):
    heavy = _with(base, tt.ErrorModel(LABS, student_t_dof=4.0))
    with pytest.raises(ValueError, match="joint_log_likelihood"):
        tt.marginal_log_likelihood(heavy, data)
    with pytest.raises(ValueError, match="with_sampled_offsets"):
        tt.joint_log_likelihood(heavy, data, tt.LinearMarginalConfig())
    with pytest.raises(ValueError, match="closed-form posterior"):
        tt.linear_posterior(heavy, data)
    with pytest.raises(ValueError, match="one laboratory name per series"):
        tt.marginal_log_likelihood(_with(base, tt.ErrorModel(["ETH"])), data)
    with pytest.raises(ValueError, match="hierarchical"):
        tt.marginal_log_likelihood(
            _with(base, tt.ErrorModel(LABS, lab_sd=1.0)),
            data,
            tt.LinearMarginalConfig(offset_mode="shared"),
        )
    with pytest.raises(ValueError, match="tau"):
        tt.ErrorModel(LABS, tau=-1.0)


@pytest.mark.parametrize("width", ["tau", "lab_sd", "series_sd"])
def test_gradient_is_zero_at_zero_width(base, data, width):
    def log_likelihood(value):
        widths = {"tau": 0.002, "lab_sd": 1.0, "series_sd": 1.0, width: value}
        em = tt.ErrorModel(LABS, **widths)
        return tt.marginal_log_likelihood(_with(base, em), data)

    assert float(jax.grad(log_likelihood)(0.0)) == pytest.approx(0.0, abs=1e-8)
