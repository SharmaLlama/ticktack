"""ErrorModel against independently written dense references (``error_model_oracle``).

All data are synthetic. Each case compares ln p to
``|difference| <= 1e-9 * max(1, |ln p|)``.
"""

from __future__ import annotations

import error_model_oracle as oracle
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
