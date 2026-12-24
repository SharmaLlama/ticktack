"""Production reconstruction: ``ReconstructionSetup`` and ``production_log_likelihood``.

The reference is a dense Gaussian calculation written here with NumPy and SciPy. It
takes only the box model's matrices and predictions from ticktack. The covariance of
the window averages comes from carrying one running average per measurement through
time, and the likelihood from the full covariance matrix of the data.
"""

from __future__ import annotations

import doctest

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from tinygp.kernels import quasisep

import ticktack as tt
from ticktack.kalman import kalman_gp_dataset_loglike

STEP = 1.0 / 12.0
LABS = ("ETH", "ETH", "Nagoya")


def _series(years, hemisphere, name, seed, **windows):
    rng = np.random.default_rng(seed)
    return tt.TreeRingSeries(
        years=years,
        d14c=rng.normal(-15.0, 4.0, len(years)),
        sigma_d14c=rng.uniform(1.0, 2.0, len(years)),
        hemisphere=hemisphere,
        name=name,
        **windows,
    )


def _dataset() -> tt.Dataset:
    """Both hemispheres, two seasons, overlapping 5 yr blocks and a gap of 5800 yr."""
    blocks = {"t_starts": [770.0, 773.0, 778.0], "t_ends": [775.0, 778.0, 783.0]}
    return tt.Dataset(
        [
            _series(
                [771.0, 772.0, 774.0, 775.0], "north", "a", 1, seasonal_weights="may-september"
            ),
            _series([772.0, 774.0, 776.0], "south", "b", 2, seasonal_weights="november-march"),
            _series([-5050.0, -5040.0], "north", "c", 3, seasonal_weights="april-september"),
            _series([770.0, 773.0, 778.0], "north", "d", 4, **blocks),
        ]
    )


@pytest.fixture(scope="module")
def dataset() -> tt.Dataset:
    return _dataset()


@pytest.fixture(scope="module")
def cbm():
    return tt.load_preset("Brehm21", chart="balanced")


def _errors(**kwargs) -> tt.ErrorModel:
    values = {"tau": 0.0012, "lab_sd": 1.3, "series_sd": 1.7}
    values.update(kwargs)
    return tt.ErrorModel((*LABS, "Nagoya"), **values)


def _model(cbm, errors=None) -> tt.RadiocarbonModel:
    return tt.RadiocarbonModel(cbm, tt.SteadyProduction(1.76), error_model=errors)


def _kernel(pars):
    """A sum of Matern-3/2 kernels from ``[(sigma, scale), ...]``."""
    terms = [quasisep.Matern32(sigma=s, scale=ell) for s, ell in pars]
    return sum(terms[1:], terms[0])


# ---------------------------------------------------------------------------
# Dense reference
# ---------------------------------------------------------------------------


def _discretize(drift, diffusion, dt):
    """Van Loan: transition matrix and added covariance over ``dt``."""
    n = drift.shape[0]
    big = np.block([[drift, diffusion], [np.zeros((n, n)), -drift.T]])
    exp = sla.expm(big * dt)
    phi = exp[:n, :n]
    return phi, exp[:n, n:] @ phi.T


def _repeat(phi, q, times):
    """The same step taken ``times`` times over, by doubling."""
    n = phi.shape[0]
    total_phi, total_q = np.eye(n), np.zeros((n, n))
    while times:
        if times % 2:
            total_phi, total_q = phi @ total_phi, phi @ total_q @ phi.T + q
        phi, q = phi @ phi, phi @ q @ phi.T + q
        times //= 2
    return total_phi, total_q


def _boxes(model, dataset):
    """Box of each measurement, permil per kg in it, and its activity ratio."""
    y_ss = np.asarray(model.cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit))
    mass = np.asarray(model.cbm.relative_reservoir_masses())
    y_trop = y_ss[np.asarray(model.cbm.topology.trop_box_indices)].sum()
    box = np.array(
        [
            model.cbm.box_index(s.box_name, hemisphere=s.hemisphere)
            for s in dataset.series
            for _ in range(s.n_obs)
        ]
    )
    return box, 1000.0 / (y_trop * mass[box]), y_ss[box] / y_trop / mass[box]


def _gp_covariance(model, dataset, pars):
    """Covariance of the window averages of box Delta14C that the GP causes (permil^2)."""
    a_mat = np.asarray(model.cbm.matrix_A())
    b = model.alpha_unit * np.asarray(model.cbm.production_vector())
    n_box, n_obs = a_mat.shape[0], dataset.n_obs
    lams = [np.sqrt(3.0) / ell for _, ell in pars]
    f_gp = sla.block_diag(*[[[0.0, 1.0], [-(lam**2), -2.0 * lam]] for lam in lams])
    q_gp = sla.block_diag(*[np.diag([0.0, 4.0 * lam**3 * s**2]) for (s, _), lam in zip(pars, lams)])
    h_gp = np.tile([1.0, 0.0], len(pars))
    n = n_box + 2 * len(pars)
    drift = np.zeros((n, n))
    drift[:n_box, :n_box] = a_mat
    drift[:n_box, n_box:] = np.outer(b, h_gp)
    drift[n_box:, n_box:] = f_gp
    diffusion = sla.block_diag(np.zeros((n_box, n_box)), q_gp)
    stationary = sla.solve_continuous_lyapunov(drift, -diffusion)

    box, scale, _ = _boxes(model, dataset)
    windows = []  # per measurement: (first step, last step, share per step)
    for series in dataset.series:
        starts, ends, weights = map(np.asarray, series.quadrature_windows())
        for s, e, w in zip(starts, ends, weights):
            windows.append(
                [(round(a / STEP), round(z / STEP), v / (z - a)) for a, z, v in zip(s, e, w) if v]
            )
    edges = sorted({k for win in windows for first, last, _ in win for k in (first, last)})

    cov = np.zeros((n + n_obs, n + n_obs))
    cov[:n, :n] = stationary
    for first, last in zip(edges[:-1], edges[1:]):
        f_aug = np.zeros_like(cov)
        f_aug[:n, :n] = drift
        for i, win in enumerate(windows):
            for a, z, rate in win:
                if a <= first and last <= z:
                    f_aug[n + i, box[i]] += rate * scale[i]
        q_aug = sla.block_diag(diffusion, np.zeros((n_obs, n_obs)))
        phi, q = _repeat(*_discretize(f_aug, q_aug, STEP), last - first)
        cov = phi @ cov @ phi.T + q
    return cov[n:, n:]


def _noise_variance(dataset, errors, stored_d14c=None):
    var = np.asarray(dataset.sigma_flat) ** 2
    if errors is None:
        return var
    mid = np.concatenate([0.5 * (np.asarray(s.t_starts) + s.t_ends) for s in dataset.series])
    d14c = np.asarray(dataset.d14c_flat if stored_d14c is None else stored_d14c)
    f14c = np.exp((1950.0 - mid) / 8267.0) * (1.0 + d14c / 1000.0)
    tau = float(errors.tau) * np.ones(dataset.n_obs)
    if errors.lab_scatter_z is not None:
        lab = errors.lab_of_series[np.asarray(dataset.series_indices)]
        tau = tau * np.exp(0.5 * np.asarray(errors.lab_scatter_z))[lab]
    var = var + (1000.0 * tau) ** 2 * f14c
    return var if errors.kappa is None else var / np.asarray(errors.kappa)


def _dense(model, dataset, gp_cov, extra=None, d14c=None, used=None):
    """Log density of the data under the full covariance matrix."""
    errors = model.error_model
    series = np.asarray(dataset.series_indices)
    _, _, ratio = _boxes(model, dataset)
    columns, widths = [ratio], [200.0]
    series_sd = 1.5
    if errors is not None:
        series_sd = 1.5 if errors.series_sd is None else float(errors.series_sd)
        lab = errors.lab_of_series[series]
        for j in range(errors.n_labs):
            columns.append((lab == j).astype(float))
            widths.append(float(errors.lab_sd))
    for j in range(dataset.n_series):
        columns.append((series == j).astype(float))
        widths.append(series_sd)
    x = np.stack(columns, axis=1) * np.array(widths)
    mean = np.asarray(model.predict_d14c(dataset, concat=True))
    if extra is not None:
        x = np.concatenate([x, np.asarray(extra.design @ extra.prior_root)], axis=1)
        mean = mean + np.asarray(extra.design @ extra.prior_mean)
    cov = gp_cov + x @ x.T + np.diag(_noise_variance(dataset, errors))
    resid = np.asarray(dataset.d14c_flat if d14c is None else d14c) - mean
    if used is not None:
        cov, resid = cov[np.ix_(used, used)], resid[used]
    chol = np.linalg.cholesky(cov)
    white = sla.solve_triangular(chol, resid, lower=True)
    return float(
        -0.5 * white @ white - np.log(np.diag(chol)).sum() - 0.5 * resid.size * np.log(2.0 * np.pi)
    )


def _close(value, reference):
    assert abs(float(value) - reference) <= 1e-9 * max(1.0, abs(reference))


# ---------------------------------------------------------------------------
# Likelihood against a small dense calculation
# ---------------------------------------------------------------------------

ONE_TERM = [(0.3, 5.0)]
TWO_TERMS = [(0.3, 40.0), (0.2, 3.0)]

ERROR_CASES = {
    "none": (None, ONE_TERM),
    "scatter_only": ({"lab_sd": 0.0, "series_sd": None}, ONE_TERM),
    "lab_and_series": ({}, TWO_TERMS),
    "scatter_per_lab": ({"lab_scatter_z": [0.7, -0.4]}, ONE_TERM),
    "kappa": ({"student_t_dof": 4.0, "kappa": np.linspace(0.4, 1.6, 12)}, ONE_TERM),
}


@pytest.mark.parametrize("case", ERROR_CASES)
def test_log_likelihood_matches_dense(dataset, cbm, case):
    options, pars = ERROR_CASES[case]
    model = _model(cbm, None if options is None else _errors(**options))
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    value = tt.production_log_likelihood(model, _kernel(pars), setup)
    _close(value, _dense(model, dataset, _gp_covariance(model, dataset, pars)))


def test_extra_terms_new_values_and_left_out_rows(dataset, cbm):
    model = _model(cbm, _errors())
    design = np.zeros((dataset.n_obs, 1))
    design[2:5] = [[1.0], [2.0], [3.0]]
    extra = tt.LinearMarginal(design, prior_mean=1.0, prior_sd=4.0)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, extra_terms=extra)
    kernel = _kernel(ONE_TERM)
    gp_cov = _gp_covariance(model, dataset, ONE_TERM)
    _close(
        tt.production_log_likelihood(model, kernel, setup),
        _dense(model, dataset, gp_cov, extra),
    )

    # New values keep the errors of the original data (the reference does too).
    values = np.asarray(dataset.d14c_flat) + np.linspace(-30.0, 30.0, dataset.n_obs)
    _close(
        tt.production_log_likelihood(model, kernel, setup.with_d14c(values)),
        _dense(model, dataset, gp_cov, extra, d14c=values),
    )

    # Without the first series and one block; every other row stays where it was.
    used = np.arange(dataset.n_obs) >= 4
    used[-1] = False
    masked = setup.with_used(used)
    _close(
        tt.production_log_likelihood(model, kernel, masked),
        _dense(model, dataset, gp_cov, extra, used=used),
    )
    _close(
        tt.production_log_likelihood(model, kernel, masked.with_used(np.ones_like(used))),
        _dense(model, dataset, gp_cov, extra),
    )


def test_gradients_match_dense_central_differences(dataset, cbm):
    design = np.linspace(0.0, 1.0, dataset.n_obs)[:, None]
    kappa0 = np.linspace(0.5, 1.5, dataset.n_obs)
    model = _model(cbm, _errors(student_t_dof=4.0, kappa=kappa0))
    setup = tt.ReconstructionSetup(
        dataset, step_years=STEP, extra_terms=tt.LinearMarginal(design, prior_sd=3.0)
    )
    # sigma, scale, tau, lab_sd, series_sd, kappa[1], extra mean, extra width
    x0 = np.array([0.3, 5.0, 0.0012, 1.3, 1.7, kappa0[1], 0.5, 3.0])

    def parts(x):
        errors = model.error_model
        leaves = lambda e: (e.tau, e.lab_sd, e.series_sd, e.kappa)  # noqa: E731
        new = (x[2], x[3], x[4], errors.kappa.at[1].set(x[5]))
        varied = eqx.tree_at(lambda m: m.error_model, model, eqx.tree_at(leaves, errors, new))
        where = lambda s: (s.extra_terms.prior_mean, s.extra_terms.prior_root)  # noqa: E731
        return varied, eqx.tree_at(where, setup, (x[6:7], x[7:8, None]))

    def loglike(x):
        varied, moved = parts(x)
        return tt.production_log_likelihood(varied, _kernel([(x[0], x[1])]), moved)

    grad = jax.jit(jax.grad(loglike))(jnp.asarray(x0))

    cache = {}

    def reference(x):
        varied, moved = parts(jnp.asarray(x))
        key = (x[0], x[1])
        if key not in cache:
            cache[key] = _gp_covariance(varied, dataset, [key])
        return _dense(varied, dataset, cache[key], moved.extra_terms)

    for i, value in enumerate(x0):
        # Five points, well apart: the reference carries rounding noise of about 1e-11.
        h = 1e-2 * abs(value)
        step = h * np.eye(x0.size)[i]
        near = reference(x0 + step) - reference(x0 - step)
        far = reference(x0 + 2 * step) - reference(x0 - 2 * step)
        central = (8.0 * near - far) / (12.0 * h)
        assert abs(central) > 1e-4, i
        assert abs(grad[i] - central) <= max(1e-6 * abs(central), 1e-8), (i, grad[i], central)


def test_zero_widths_have_zero_gradient(dataset, cbm):
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)

    def loglike(widths):
        errors = _errors(lab_sd=widths[0], series_sd=widths[1])
        return tt.production_log_likelihood(_model(cbm, errors), _kernel(ONE_TERM), setup)

    np.testing.assert_allclose(jax.grad(loglike)(jnp.zeros(2)), 0.0, atol=1e-8)


# ---------------------------------------------------------------------------
# Agreement with the existing function, jit, and refusals
# ---------------------------------------------------------------------------


def test_equals_dataset_loglike_without_error_model(dataset, cbm):
    model, kernel = _model(cbm), _kernel(TWO_TERMS)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    old = kalman_gp_dataset_loglike(model, dataset, kernel, dt=STEP)
    np.testing.assert_allclose(tt.production_log_likelihood(model, kernel, setup), old, rtol=1e-11)


def test_jit_agrees_and_keeps_one_channel_per_hemisphere(dataset, cbm, monkeypatch):
    model = _model(cbm, _errors())
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    channels = []
    run = tt.kalman._run_compressed_kalman_loglike

    def spy(comp, *args):
        channels.append(comp.c_chan.shape[0])
        return run(comp, *args)

    monkeypatch.setattr(tt.kalman, "_run_compressed_kalman_loglike", spy)

    def loglike(scale):
        return tt.production_log_likelihood(model, _kernel([(0.3, scale)]), setup)

    np.testing.assert_allclose(jax.jit(loglike)(5.0), loglike(5.0), rtol=1e-11)
    assert channels == [2, 2]


def test_refusals(dataset, cbm):
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    kernel = _kernel(ONE_TERM)
    with pytest.raises(ValueError, match="without kappa"):
        tt.production_log_likelihood(_model(cbm, _errors(student_t_dof=4.0)), kernel, setup)
    sampled = _model(cbm, _errors().with_sampled_offsets())
    with pytest.raises(ValueError, match="offset_z"):
        tt.production_log_likelihood(sampled, kernel, setup)
    with pytest.raises(ValueError, match="largest step that fits.*0.0833"):
        tt.ReconstructionSetup(dataset, step_years=0.25)
    with pytest.raises(ValueError, match="one row per measurement"):
        tt.ReconstructionSetup(
            dataset, step_years=STEP, extra_terms=tt.LinearMarginal(np.ones((2, 1)), prior_sd=1.0)
        )
    with pytest.raises(ValueError, match="boolean"):
        setup.with_used(np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        setup.with_d14c(np.zeros(3))


def test_out_of_range_box_indices_fail_under_jit(cbm):
    def loglike(sigma):
        return tt.kalman_gp_marginal(
            cbm.matrix_A(),
            cbm.production_vector(),
            _kernel([(sigma, 5.0)]),
            np.zeros(2),
            1.0,
            np.array([0.0, 1.0]),
            dt=0.5,
            box_indices=np.array([0, 22]),
        ).loglike

    with pytest.raises(ValueError, match="box_indices entries"):
        jax.jit(loglike)(0.3)


def test_docstring_example():
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for test in finder.find(tt.production_log_likelihood, globs={}):
        runner.run(test)
    assert runner.tries > 0 and runner.failures == 0


# ---------------------------------------------------------------------------
# Memory (compiled, not run)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("crowded", [0, 1000])
def test_memory_over_the_holocene_stays_within_budget(cbm, crowded):
    """14,400 yr at 0.25 yr steps, with ``crowded`` of the measurements within 50 yr."""
    years = np.r_[np.linspace(-12400, 2000, 14608 - crowded), np.linspace(-5000, -4950, crowded)]
    edges = np.array_split(np.sort(years.round()), 250)
    series = [
        tt.TreeRingSeries(
            years=years,
            d14c=np.zeros(years.size),
            sigma_d14c=np.ones(years.size),
            hemisphere="north",
            seasonal_weights="april-september",
            name=str(i),
        )
        for i, years in enumerate(edges)
    ]
    data = tt.Dataset(series)
    setup = tt.ReconstructionSetup(data, step_years=0.25)
    model = _model(cbm, tt.ErrorModel([str(i % 1) for i in range(250)], tau=0.001))

    def loglike(scale):
        return tt.production_log_likelihood(model, _kernel([(0.3, scale)]), setup)

    for function, budget in ((loglike, 0.5e9), (jax.value_and_grad(loglike), 4e9)):
        memory = jax.jit(function).lower(100.0).compile().memory_analysis()
        peak = memory.temp_size_in_bytes + memory.argument_size_in_bytes
        print(f"peak {peak / 1e9:.3f} GB")
        assert peak < budget


# ---------------------------------------------------------------------------
# Clustered dates, jit of the public function, and refusals
# ---------------------------------------------------------------------------


def test_chunks_of_clustered_steps_are_split_and_keep_their_order():
    rows_at_step = np.zeros(2000, dtype=np.int64)
    rows_at_step[500:700] = 5
    place, n_chunks = tt.kalman._chunk_positions(rows_at_step)
    assert np.all(np.diff(place) > 0) and place[-1] < n_chunks * 256
    per_chunk = np.bincount(place // 256, weights=rows_at_step, minlength=n_chunks)
    assert per_chunk.max() <= np.ceil(1.25 * 1000 / 8) and per_chunk.sum() == 1000


def test_jit_of_the_function_itself(dataset, cbm):
    model, kernel = _model(cbm), _kernel(TWO_TERMS)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    jitted = jax.jit(tt.production_log_likelihood)
    moved = setup.with_d14c(setup.d14c + 1.0)
    for one in (setup, moved, setup.with_used(np.arange(dataset.n_obs) > 1)):
        np.testing.assert_allclose(
            jitted(model, kernel, one),
            tt.production_log_likelihood(model, kernel, one),
            rtol=1e-12,
        )


def test_clear_errors(dataset, cbm):
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    model, kernel = _model(cbm), _kernel(TWO_TERMS)
    with pytest.raises(TypeError, match="ReconstructionSetup"):
        tt.production_log_likelihood(model, kernel, dataset)
    with pytest.raises(ValueError, match="step_years"):
        tt.ReconstructionSetup(dataset, step_years=0.0)
    with pytest.raises(ValueError, match="design must be finite"):
        design = np.full((dataset.n_obs, 1), np.nan)
        extra = tt.LinearMarginal(design, prior_mean=[0.0], prior_sd=[1.0])
        tt.ReconstructionSetup(dataset, step_years=STEP, extra_terms=extra)
    odd = tt.TreeRingSeries(
        years=[774.0],
        d14c=[0.0],
        sigma_d14c=[1.0],
        hemisphere="north",
        year_convention="explicit_bounds",
        t_starts=[774.0 + np.pi / 10],
        t_ends=[775.0],
        name="odd one",
    )
    with pytest.raises(ValueError, match="'odd one'"):
        tt.ReconstructionSetup(tt.Dataset([*dataset.series, odd]), step_years=STEP)
    gp = tt.ProductionSum(steady=tt.SteadyProduction(), gp=tt.GPProduction(kernel))
    with_gp = eqx.tree_at(lambda m: m.production, model, gp)
    with pytest.raises(ValueError, match="GPProduction"):
        tt.production_log_likelihood(with_gp, kernel, setup)


def test_splitting_chunks_does_not_change_the_likelihood(cbm, monkeypatch):
    """Annual steps over 700 yr with a crowd of dates, against both filters without splits."""
    starts = np.sort(np.r_[np.arange(700.0), np.arange(300.0, 340.0, 0.25)])
    windows = [np.array([t, t + 1.0]) for t in starts]
    rng = np.random.default_rng(5)
    resid, sigma = rng.normal(0.0, 3.0, starts.size), np.full(starts.size, 2.0)
    args = (cbm.matrix_A(), cbm.production_vector(), _kernel([(0.3, 5.0)]), resid, sigma, windows)

    def both():
        return [
            f(*args, dt=0.25)
            for f in (tt.kalman.kalman_gp_loglike, tt.kalman.kalman_gp_associative_loglike)
        ]

    assert tt.kalman._chunk_positions(np.r_[np.ones(300), np.full(100, 5), np.ones(300)])[1] > 3
    split = both()
    monkeypatch.setattr(
        tt.kalman,
        "_chunk_positions",
        lambda rows: (np.arange(rows.size), max((rows.size + 255) // 256, 1)),
    )
    np.testing.assert_allclose(split, both(), rtol=1e-11)
