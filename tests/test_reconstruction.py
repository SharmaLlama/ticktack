"""Production reconstruction: the setup, the log likelihood and the reconstruction.

The reference is a dense Gaussian calculation written here with NumPy and SciPy. It
takes only the box model's matrices and predictions from ticktack. The covariance of
the window averages comes from carrying one running average per measurement through
time, and the likelihood and the posterior from the full covariance matrix of the data.
Values at single times are copied out of the state as it passes them.
"""

from __future__ import annotations

import doctest

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
import scipy.stats
import tinygp
from tinygp.kernels import quasisep

import ticktack as tt
from ticktack.kalman import kalman_gp_dataset_loglike

STEP = 1.0 / 12.0
LABS = ("ETH", "ETH", "Nagoya")


def _series(years, hemisphere, name, seed, **windows):
    rng = np.random.default_rng(seed)
    if "t_starts" in windows:  # read only under this convention
        windows["year_convention"] = "explicit_bounds"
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


def _gp_covariance(model, dataset, pars, nodes=(), boxes=(), blocks=()):
    """Covariance that the GP causes, of the window averages of box Delta14C (permil^2).

    After those come, for each time in ``nodes`` (steps from the first season), the
    production and the Delta14C of ``boxes``. ``blocks`` are ``(first step, last
    step)`` pairs: the average of production over each follows the measurements.
    """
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
    start = min(first for win in windows for first, _, _ in win)
    nodes = [start + k for k in nodes]
    blocks = [(start + a, start + z) for a, z in blocks]
    n_acc = n_obs + len(blocks)
    edges = sorted({k for win in windows for first, last, _ in win for k in (first, last)}
                   | set(nodes) | {k for block in blocks for k in block})

    # What is copied out of the state at each node: production, then the boxes.
    pick = np.zeros((1 + len(boxes), n))
    pick[0, n_box:] = h_gp
    y_ss = np.asarray(model.cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit))
    mass = np.asarray(model.cbm.relative_reservoir_masses())
    y_trop = y_ss[np.asarray(model.cbm.topology.trop_box_indices)].sum()
    for row, b_i in enumerate(boxes, start=1):
        pick[row, b_i] = 1000.0 / (y_trop * mass[b_i])

    size = n + n_acc + len(nodes) * len(pick)
    cov = np.zeros((size, size))
    cov[:n, :n] = stationary
    def copy_out(k):
        if k in nodes:
            at = n + n_acc + nodes.index(k) * len(pick)
            cross = pick @ cov[:n]
            cross[:, at : at + len(pick)] = cross[:, :n] @ pick.T
            cov[at : at + len(pick)] = cross
            cov[:, at : at + len(pick)] = cross.T

    copy_out(edges[0])
    for first, last in zip(edges[:-1], edges[1:]):
        f_aug = np.zeros((n + n_acc, n + n_acc))
        f_aug[:n, :n] = drift
        for i, win in enumerate(windows):
            for a, z, rate in win:
                if a <= first and last <= z:
                    f_aug[n + i, box[i]] += rate * scale[i]
        for j, (a, z) in enumerate(blocks):
            if a <= first and last <= z:
                f_aug[n + n_obs + j, n_box:n] = h_gp / ((z - a) * STEP)
        q_aug = sla.block_diag(diffusion, np.zeros((n_acc, n_acc)))
        phi, q = _repeat(*_discretize(f_aug, q_aug, STEP), last - first)
        live = n + n_acc
        cov[:live] = phi @ cov[:live]
        cov[:, :live] = cov[:, :live] @ phi.T
        cov[:live, :live] += q
        copy_out(last)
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


def _design(model, dataset, extra=None):
    """Offset columns times their widths, the widths, and the predicted measurements."""
    errors = model.error_model
    series = np.asarray(dataset.series_indices)
    _, _, ratio = _boxes(model, dataset)
    columns, widths = [ratio], [200.0]
    series_sd = 1.5
    if errors is not None and errors.series_sd is not None:
        series_sd = float(errors.series_sd)
    for j in range(dataset.n_series):
        columns.append((series == j).astype(float))
        widths.append(series_sd)
    if errors is not None:
        lab = errors.lab_of_series[series]
        for j in range(errors.n_labs):
            columns.append((lab == j).astype(float))
            widths.append(float(errors.lab_sd))
    x = np.stack(columns, axis=1) * np.array(widths)
    mean = np.asarray(model.predict_d14c(dataset, concat=True))
    if extra is not None:
        x = np.concatenate([x, np.asarray(extra.design @ extra.prior_root)], axis=1)
        mean = mean + np.asarray(extra.design @ extra.prior_mean)
    return x, np.array(widths), mean


def _dense(model, dataset, gp_cov, extra=None, d14c=None, used=None):
    """Log density of the data under the full covariance matrix."""
    x, _, mean = _design(model, dataset, extra)
    cov = gp_cov + x @ x.T + np.diag(_noise_variance(dataset, model.error_model))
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


@pytest.mark.parametrize("function", [tt.production_log_likelihood, tt.background_weights])
def test_docstring_example(function):
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for test in finder.find(function, globs={}):
        runner.run(test)
    assert runner.tries > 0 and runner.failures == 0


# ---------------------------------------------------------------------------
# Memory (compiled, not run)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("crowded", [0, 1000])
def test_memory_over_the_holocene_stays_within_budget(cbm, crowded):
    """14,400 yr at 0.25 yr steps, with ``crowded`` of the measurements within 50 yr."""
    years = np.r_[np.linspace(-12400, 2000, 15000 - crowded), np.linspace(-5000, -4950, crowded)]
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


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

NODES = [0, 7, 3000, 9600, 9840, 9843, 9900, 9942]
# Northern and southern troposphere and one other reservoir.
REPORTED = (12, 1, 0)


def _short_dataset() -> tt.Dataset:
    """Like ``_dataset``, with a gap of 800 yr instead of 5800."""
    early = _series([-50.0, -40.0], "north", "c", 3, seasonal_weights="april-september")
    parts = _dataset().series
    return tt.Dataset([parts[0], parts[1], early, parts[3]])


def _dense_posterior(model, dataset, pars, extra, used):
    """Means and covariances of the reported values, by the textbook Gaussian formulae."""
    n_obs, n_rep = dataset.n_obs, 1 + len(REPORTED)
    boxes = list(REPORTED)
    joint = _gp_covariance(model, dataset, pars, NODES, boxes)
    x, widths, mean = _design(model, dataset, extra)
    y_ss = np.asarray(model.cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit))
    mass = np.asarray(model.cbm.relative_reservoir_masses())
    y_trop = y_ss[np.asarray(model.cbm.topology.trop_box_indices)].sum()
    ratio = y_ss[boxes] / y_trop / mass[boxes]

    b_node = np.zeros((n_rep, x.shape[1]))
    b_node[:, 0] = widths[0] * np.r_[float(model.q_std) / 1000.0, ratio]
    b_offsets = sla.block_diag(np.diag(widths), np.asarray(extra.prior_root))
    n_off = b_offsets.shape[0]
    b = np.concatenate([np.tile(b_node, (len(NODES), 1)), x, b_offsets])
    prior = np.r_[
        np.tile(np.r_[float(model.q_std), 1000.0 * (ratio - 1.0)], len(NODES)),
        mean,
        np.zeros(widths.size),
        np.asarray(extra.prior_mean),
    ]
    # Order the GP covariance as: values at nodes, values of measurements, offsets.
    order = np.r_[np.arange(n_obs, joint.shape[0]), np.arange(n_obs)]
    k_xx = sla.block_diag(joint[np.ix_(order, order)], np.zeros((n_off, n_off)))
    k_xd = np.concatenate([joint[order, :n_obs], np.zeros((n_off, n_obs))])

    c = joint[:n_obs, :n_obs] + x @ x.T + np.diag(_noise_variance(dataset, model.error_model))
    a = k_xd + b @ x.T
    resid = np.asarray(dataset.d14c_flat) - mean
    gain = np.linalg.solve(c[np.ix_(used, used)], a[:, used].T).T
    var = np.diag(k_xx + b @ b.T - gain @ a[:, used].T)
    return prior + gain @ resid[used], var, np.sqrt(np.diag(k_xx + b @ b.T)), b_offsets


def _reported(result):
    """The same values, in the same order, from a ``ProductionReconstruction``."""
    nodes = np.array(NODES)
    at_nodes = [
        np.column_stack([getattr(result, "production_" + kind), getattr(result, "d14c_" + kind)])
        for kind in ("mean", "sd")
    ]
    mean = np.r_[at_nodes[0][nodes].ravel(), result.fitted_mean, result.offset_mean]
    sd = np.r_[at_nodes[1][nodes].ravel(), result.fitted_sd, np.sqrt(np.diag(result.offset_cov))]
    return mean, sd**2


@pytest.mark.parametrize("masked", [False, True])
def test_reconstruction_matches_dense(cbm, masked):
    dataset, model = _short_dataset(), _model(cbm, _errors())
    design = np.zeros((dataset.n_obs, 1))
    design[2:5] = [[1.0], [2.0], [3.0]]
    extra = tt.LinearMarginal(design, prior_mean=1.0, prior_sd=4.0)
    setup = tt.ReconstructionSetup(
        dataset, step_years=STEP, extra_terms=extra, report_boxes=REPORTED
    )
    used = np.ones(dataset.n_obs, dtype=bool)
    if masked:
        used[[1, 4, 5, 9]] = False
        setup = setup.with_used(used)
    result = tt.reconstruct_production(model, _kernel(TWO_TERMS), setup)
    mean, var, prior_sd, _ = _dense_posterior(model, dataset, TWO_TERMS, extra, used)
    got_mean, got_var = _reported(result)

    assert np.all(np.abs(got_mean - mean) <= 1e-8 * prior_sd)
    assert np.all(np.abs(got_var - var) <= 1e-8 * prior_sd**2)
    assert np.all(np.abs(got_var - var) <= 1e-7 * var)
    _close(result.log_likelihood, _dense(model, dataset, _gp_covariance(
        model, dataset, TWO_TERMS), extra, used=used))
    np.testing.assert_allclose(np.asarray(result.year)[[0, -1]], [-49.75, 783.0], atol=0.3)
    assert result.offset_names == (
        "level", "series:a", "series:b", "series:c", "series:d",
        "laboratory:ETH", "laboratory:Nagoya", "extra:0",
    )


def test_splitting_the_steps_does_not_change_the_reconstruction(cbm, monkeypatch):
    dataset, model = _short_dataset(), _model(cbm, _errors())
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    results = []
    # One stretch holding every step, the usual size, and many short ones.
    for size in (2**14, 256, 37):
        monkeypatch.setattr(tt.kalman, "_KALMAN_CHUNK_SIZE", size)
        results.append(tt.reconstruct_production(model, _kernel(TWO_TERMS), setup))
    for other in results[1:]:
        for one, two in zip(jax.tree.leaves(results[0]), jax.tree.leaves(other)):
            np.testing.assert_allclose(one, two, rtol=1e-10, atol=1e-10)


def test_noise_free_level_is_recovered_without_the_gp(cbm):
    dataset = _short_dataset()
    faster = tt.RadiocarbonModel(cbm, tt.SteadyProduction(1.1 * 1.76))
    setup = tt.ReconstructionSetup(dataset, step_years=STEP).with_d14c(
        faster.predict_d14c(dataset, concat=True)
    )
    result = tt.reconstruct_production(_model(cbm), _kernel([(0.0, 5.0)]), setup)
    np.testing.assert_allclose(result.production_mean, 1.1 * 1.76, atol=1e-4)


def test_level_is_counted_from_the_model_steady_rate(cbm):
    dataset = _short_dataset()
    model = tt.RadiocarbonModel(cbm, tt.SteadyProduction(1.95))
    setup = tt.ReconstructionSetup(dataset, step_years=STEP).with_d14c(
        model.predict_d14c(dataset, concat=True)
    )
    result = tt.reconstruct_production(model, _kernel([(0.3, 5.0)]), setup)
    np.testing.assert_allclose(result.production_mean, 1.95, atol=1e-8)
    np.testing.assert_allclose(result.model_production, 0.0)
    assert result.box_names == ("Troposphere (south)", "Troposphere (north)")


def test_report_boxes_takes_pairs_and_refuses_the_rest(cbm):
    dataset = _short_dataset()
    setup = tt.ReconstructionSetup(
        dataset, step_years=STEP, report_boxes=[("Troposphere", "north"), 0]
    )
    result = tt.reconstruct_production(_model(cbm), _kernel(ONE_TERM), setup)
    assert result.box_names == ("Troposphere (north)", "Stratosphere (south)")
    for wrong in ("Troposphere", [1.0], [True], [("Troposphere",)]):
        with pytest.raises(TypeError, match="report_boxes"):
            tt.ReconstructionSetup(dataset, step_years=STEP, report_boxes=wrong)
    missing = tt.ReconstructionSetup(dataset, step_years=STEP, report_boxes=["Attic"])
    with pytest.raises(ValueError, match="report_boxes"):
        tt.reconstruct_production(_model(cbm), _kernel(ONE_TERM), missing)


def test_reconstruction_under_jit_and_known_production(cbm):
    dataset = tt.Dataset([*_dataset().series[:2], _dataset().series[3]])  # 13 yr
    spike = tt.MiyakeSpike(fluence=6.5, duration=0.25, t_start=774.5)
    model = tt.RadiocarbonModel(cbm, tt.ProductionSum(steady=tt.SteadyProduction(), spike=spike))
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, level_prior_sd=1e-9)
    result = jax.jit(tt.reconstruct_production)(model, _kernel([(0.0, 5.0)]), setup)
    # The reservoirs hold the model's own spike; the reported production does not.
    np.testing.assert_allclose(result.production_mean, 1.76, atol=1e-8)
    np.testing.assert_allclose(result.model_production, spike.delta_q(result.year), atol=1e-12)
    np.testing.assert_allclose(
        result.d14c_mean[:, 1], model.predict_fine(result.year, hemisphere="north"), atol=1e-6
    )
    with pytest.raises(ValueError, match="report_boxes"):
        tt.reconstruct_production(
            model,
            _kernel(ONE_TERM),
            tt.ReconstructionSetup(dataset, step_years=STEP, report_boxes=[22]),
        )


def test_reconstruction_docstring_example():
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for test in finder.find(tt.reconstruct_production, globs={}):
        runner.run(test)
    assert runner.tries > 0 and runner.failures == 0


def test_reconstruction_memory_over_the_holocene(cbm):
    """14,400 yr at 0.25 yr steps: the default report, then with 600 blocks of 20 yr."""
    years = np.array_split(np.linspace(-12400, 2000, 15000).round(), 250)
    series = [
        tt.TreeRingSeries(
            years=part,
            d14c=np.zeros(part.size),
            sigma_d14c=np.ones(part.size),
            hemisphere="north",
            seasonal_weights="april-september",
            name=str(i),
        )
        for i, part in enumerate(years)
    ]
    setup = tt.ReconstructionSetup(tt.Dataset(series), step_years=0.25)
    spike = tt.MiyakeSpike(t_start=774.5)
    spiked = tt.RadiocarbonModel(cbm, tt.ProductionSum(steady=tt.SteadyProduction(), spike=spike))

    start = float(np.min(series[0].quadrature_windows()[0]))
    blocks = tt.ReconstructionSetup(
        setup.dataset, step_years=0.25, report_edges=start + 20.0 * np.arange(601)
    )

    for model, setup in ((_model(cbm), setup), (spiked, setup), (_model(cbm), blocks)):

        def reconstruct(scale, model=model, setup=setup):
            return tt.reconstruct_production(model, _kernel([(0.3, scale)]), setup)

        memory = jax.jit(reconstruct).lower(100.0).compile().memory_analysis()
        peak = memory.temp_size_in_bytes + memory.argument_size_in_bytes
        print(f"peak {peak / 1e9:.3f} GB")
        assert peak < 2e9


@pytest.mark.parametrize("masked", [False, True])
def test_background_weights_match_the_dense_inverse(cbm, masked):
    dataset = _dataset()
    model = _model(cbm)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    used = np.ones(dataset.n_obs, dtype=bool)
    if masked:
        used[1::3] = False
        setup = setup.with_used(used)
    columns = np.random.default_rng(3).normal(size=(dataset.n_obs, 3))
    pars = TWO_TERMS
    got = tt.background_weights(model, _kernel(pars), setup, columns)
    # C from the dense calculation, then the measurements left out are dropped.
    x = _design(model, dataset)[0]
    cov = _gp_covariance(model, dataset, pars)[: dataset.n_obs, : dataset.n_obs]
    cov = cov + x @ x.T + np.diag(_noise_variance(dataset, model.error_model))
    inverse = np.linalg.inv(cov[np.ix_(used, used)])
    weights = np.zeros_like(columns)
    weights[used] = inverse @ columns[used]
    diagonal = np.zeros(dataset.n_obs)
    diagonal[used] = np.diag(inverse)
    np.testing.assert_allclose(got.weights, weights, rtol=0, atol=1e-8 * np.abs(weights).max(axis=0).min())
    np.testing.assert_allclose(got.diagonal, diagonal, rtol=1e-8)


def test_background_weights_under_jit_and_clear_errors(cbm, dataset):
    model, kernel = _model(cbm), _kernel(ONE_TERM)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    columns = np.eye(dataset.n_obs)[:, :2]
    plain = tt.background_weights(model, kernel, setup, columns)
    jitted = jax.jit(tt.background_weights)(model, kernel, setup, columns)
    np.testing.assert_allclose(jitted.weights, plain.weights, rtol=1e-10, atol=1e-12)
    # A unit column of C⁻¹ holds its own diagonal element.
    np.testing.assert_allclose(np.diag(np.asarray(plain.weights)[:2]), plain.diagonal[:2], rtol=1e-8)
    for wrong in (columns[:, 0], columns[1:], np.full_like(columns, np.nan)):
        with pytest.raises(ValueError, match="columns"):
            tt.background_weights(model, kernel, setup, wrong)


def test_review_messages_and_numbered_series(cbm, dataset):
    model, kernel = _model(cbm), _kernel(ONE_TERM)
    with pytest.raises(TypeError, match=r"\[12\]"):
        tt.ReconstructionSetup(dataset, step_years=STEP, report_boxes=12)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, report_boxes=["Troposphere"])
    with pytest.raises(ValueError, match=r'\("Troposphere", "north"\)'):
        tt.reconstruct_production(model, kernel, setup)
    with pytest.raises(ValueError, match="reconstruct_production requires"):
        setup = tt.ReconstructionSetup(dataset, step_years=STEP)
        tt.reconstruct_production(model, tinygp.kernels.ExpSquared(1.0), setup)
    twice = tt.Dataset(
        [
            _series([772.0, 773.0], "north", name, i, seasonal_weights="may-september")
            for i, name in enumerate(["series", "oak", "series"])
        ]
    )
    setup = tt.ReconstructionSetup(twice, step_years=STEP)
    names = tt.reconstruct_production(model, kernel, setup).offset_names
    assert names == ("level", "series:series 1", "series:oak", "series:series 2")


def test_old_names_warn(cbm):
    model, kernel = _model(cbm), _kernel(ONE_TERM)
    short = tt.Dataset([_series([772.0, 773.0], "north", "a", 1, seasonal_weights="may-september")])
    with pytest.warns(DeprecationWarning, match="production_log_likelihood"):
        kalman_gp_dataset_loglike(model, short, kernel, dt=STEP)
    with pytest.warns(DeprecationWarning, match="reconstruct_production"):
        tt.kalman.kalman_gp_dataset(model, short, kernel, dt=STEP)


def test_background_weights_when_the_signal_dwarfs_the_noise(cbm, dataset):
    model, pars = _model(cbm), [(30.0, 5.0)]
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    signal = _gp_covariance(model, dataset, pars)[: dataset.n_obs, : dataset.n_obs]
    noise = _noise_variance(dataset, model.error_model)
    assert np.max(np.diag(signal) / noise) > 1e4
    x = _design(model, dataset)[0]
    inverse = np.linalg.inv(signal + x @ x.T + np.diag(noise))
    got = tt.background_weights(model, _kernel(pars), setup, np.eye(dataset.n_obs))
    scale = np.sqrt(np.outer(np.diag(inverse), np.diag(inverse)))
    np.testing.assert_allclose(got.weights / scale, inverse / scale, rtol=0, atol=1e-7)
    np.testing.assert_allclose(got.diagonal, np.diag(inverse), rtol=1e-7)


@pytest.mark.parametrize("masked", [False, True])
def test_block_averages_match_dense(cbm, masked):
    dataset, model = _short_dataset(), _model(cbm, _errors())
    used = np.ones(dataset.n_obs, dtype=bool)
    # Blocks early, across a long gap with several chunks of time steps, and late.
    nodes = [-24, 7, 30, 3000, 9600, 9840, 10032]  # both ends lie outside the measurements
    start = min(float(np.min(s.quadrature_windows()[0])) for s in dataset.series)
    edges = start + STEP * np.array(nodes)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=edges)
    if masked:
        used[[1, 4, 5, 9]] = False
        setup = setup.with_used(used)
    got = tt.reconstruct_production(model, _kernel(TWO_TERMS), setup)
    assert float(got.year[0]) == edges[0] and float(got.year[-1]) == pytest.approx(edges[-1])

    n_obs, n_block = dataset.n_obs, len(nodes) - 1
    joint = _gp_covariance(
        model, dataset, TWO_TERMS, blocks=list(zip(nodes[:-1], nodes[1:]))
    )
    x, widths, mean = _design(model, dataset)
    level = np.zeros((n_block, x.shape[1]))
    level[:, 0] = widths[0] * float(model.q_std) / 1000.0
    c = joint[:n_obs, :n_obs] + x @ x.T + np.diag(_noise_variance(dataset, model.error_model))
    a = joint[n_obs:, :n_obs] + level @ x.T
    prior = joint[n_obs:, n_obs:] + level @ level.T
    gain = np.linalg.solve(c[np.ix_(used, used)], a[:, used].T).T
    cov = prior - gain @ a[:, used].T
    resid = np.asarray(dataset.d14c_flat) - mean
    sd = np.sqrt(np.diag(prior))
    assert np.all(np.abs(got.block_mean - (model.q_std + gain @ resid[used])) <= 1e-8 * sd)
    assert np.all(np.abs(got.block_cov - cov) <= 1e-8 * np.outer(sd, sd))
    posterior = np.sqrt(np.diag(cov))
    assert np.all(np.abs(got.block_cov - cov) <= 1e-7 * np.outer(posterior, posterior))


def test_blocks_leave_the_rest_alone_and_average_exactly(cbm, dataset):
    model, kernel = _model(cbm), _kernel(TWO_TERMS)
    start = min(float(np.min(s.quadrature_windows()[0])) for s in dataset.series)
    steps = np.array([0, 12, 24, 36, 9600, 9840, 9900])
    edges = start + STEP * steps
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=edges)
    got = jax.jit(tt.reconstruct_production)(model, kernel, setup)
    base = tt.reconstruct_production(model, kernel, tt.ReconstructionSetup(dataset, STEP))
    np.testing.assert_allclose(got.d14c_mean, base.d14c_mean, rtol=1e-10)
    np.testing.assert_allclose(got.production_sd, base.production_sd, rtol=1e-10)
    assert base.block_mean is None and base.block_cov is None
    np.testing.assert_allclose(got.block_cov, got.block_cov.T, rtol=0, atol=1e-15)
    merged = tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=edges[[0, 2, 4, 6]])
    coarse = tt.reconstruct_production(model, kernel, merged)
    width = np.diff(steps).astype(float)
    join = np.zeros((3, 6))
    for row, (a, b) in enumerate([(0, 2), (2, 4), (4, 6)]):
        join[row, a:b] = width[a:b] / width[a:b].sum()
    np.testing.assert_allclose(coarse.block_mean, join @ got.block_mean, rtol=1e-10)
    np.testing.assert_allclose(coarse.block_cov, join @ got.block_cov @ join.T, rtol=0, atol=1e-9)


def test_report_edges_are_checked(cbm, dataset):
    for wrong in ([771.0], [773.0, 772.0]):
        with pytest.raises(ValueError, match="report_edges"):
            tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=wrong)
    with pytest.raises(ValueError, match="largest step that fits"):
        tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=[772.0, 772.125])
    with pytest.raises(ValueError, match=r"775\.14159 is not \(the nearest year that is: 775\.1667\)"):
        tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=[772.0, 775.14159])
    for wrong in ([772.0, np.inf], [np.nan, 775.0], ["772", "775"]):
        with pytest.raises(ValueError, match="finite numbers of years"):
            tt.ReconstructionSetup(dataset, step_years=STEP, report_edges=wrong)


def test_documented_score_allows_for_extra_terms(cbm, dataset):
    """The recipe in ``background_weights``, with an extra term of non-zero prior mean."""
    model = _model(cbm, _errors())
    design = np.linspace(0.0, 1.0, dataset.n_obs)[:, None]
    extra = tt.LinearMarginal(design, prior_mean=jnp.array([5.0]), prior_sd=jnp.array([2.0]))
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, extra_terms=extra)
    h = np.where(np.arange(dataset.n_obs) % 2, 3.0, 1.0)
    w = np.asarray(tt.background_weights(model, _kernel(TWO_TERMS), setup, h[:, None]).weights[:, 0])
    quiet = np.asarray(model.predict_d14c(dataset, concat=True))
    d = np.asarray(dataset.d14c_flat) - quiet - np.asarray(extra.design @ extra.prior_mean)

    x, _, mean = _design(model, dataset, extra)
    cov = _gp_covariance(model, dataset, TWO_TERMS) + x @ x.T
    cov += np.diag(_noise_variance(dataset, model.error_model))
    solved = np.linalg.solve(cov, h)
    expected = solved @ (np.asarray(dataset.d14c_flat) - mean) / np.sqrt(h @ solved)
    np.testing.assert_allclose(w @ d / np.sqrt(h @ w), expected, rtol=1e-8)


@pytest.mark.parametrize(("family", "scale"), [("Matern52", 0.1), ("Matern32", 0.01)])
def test_too_short_a_length_scale_is_named(cbm, dataset, family, scale):
    model, setup = _model(cbm), tt.ReconstructionSetup(dataset, step_years=STEP)
    kernel = quasisep.Matern32(scale=5.0, sigma=0.3) + getattr(quasisep, family)(
        scale=scale, sigma=0.3
    )
    column = np.ones((dataset.n_obs, 1))
    for call in (
        lambda: tt.production_log_likelihood(model, kernel, setup),
        lambda: tt.reconstruct_production(model, kernel, setup),
        lambda: tt.background_weights(model, kernel, setup, column),
    ):
        with pytest.raises(ValueError, match=f"{family} {scale} yr"):
            call()
    assert np.isnan(jax.jit(lambda: tt.production_log_likelihood(model, kernel, setup))())


def _dense_joint(model, dataset, pars, extra, used, nodes, blocks):
    """Prior and posterior of everything a draw holds, by the textbook formulae.

    The quantities are production and the reported boxes at ``nodes``, the averages
    of ``blocks``, the fitted values and the offsets.
    """
    n_obs, q = dataset.n_obs, float(model.q_std)
    joint = _gp_covariance(model, dataset, pars, nodes, list(REPORTED), blocks)
    x, widths, mean = _design(model, dataset, extra)
    y_ss = np.asarray(model.cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit))
    mass = np.asarray(model.cbm.relative_reservoir_masses())
    boxes = list(REPORTED)
    ratio = y_ss[boxes] / y_ss[np.asarray(model.cbm.topology.trop_box_indices)].sum() / mass[boxes]

    b_node = np.zeros((1 + len(boxes), x.shape[1]))
    b_node[:, 0] = widths[0] * np.r_[q / 1000.0, ratio]
    b_block = np.zeros((len(blocks), x.shape[1]))
    b_block[:, 0] = widths[0] * q / 1000.0
    b_offsets = sla.block_diag(np.diag(widths), np.asarray(extra.prior_root))
    b = np.concatenate([np.tile(b_node, (len(nodes), 1)), b_block, x, b_offsets])
    prior = np.r_[
        np.tile(np.r_[q, 1000.0 * (ratio - 1.0)], len(nodes)),
        np.full(len(blocks), q),
        mean,
        np.zeros(widths.size),
        np.asarray(extra.prior_mean),
    ]
    # ``joint`` holds the measurements, then the blocks, then the values at nodes.
    n_block = n_obs + len(blocks)
    order = np.r_[np.arange(n_block, joint.shape[0]), np.arange(n_obs, n_block), np.arange(n_obs)]
    n_off = b_offsets.shape[0]
    k_xx = sla.block_diag(joint[np.ix_(order, order)], np.zeros((n_off, n_off))) + b @ b.T
    a = np.concatenate([joint[order, :n_obs], np.zeros((n_off, n_obs))]) + b @ x.T
    c = joint[:n_obs, :n_obs] + x @ x.T + np.diag(_noise_variance(dataset, model.error_model))
    gain = np.linalg.solve(c[np.ix_(used, used)], a[:, used].T).T
    posterior = prior + gain @ (np.asarray(dataset.d14c_flat) - mean)[used]
    return (
        (posterior, k_xx - gain @ a[:, used].T),
        (np.r_[prior, mean], np.block([[k_xx, a], [a.T, c]])),
    )


# Steps from the first season. The record starts 12 steps early and runs on past one
# chunk of 256 steps.
DRAW_NODES = [0, 1, 7, 80, 150, 155]
DRAW_BLOCKS = [(-12, 30), (30, 90), (90, 270)]


def _stacked(draws, fitted, d14c):
    """The same quantities, in the same order, one row per draw."""
    nodes = np.array(DRAW_NODES) - DRAW_BLOCKS[0][0]
    at_nodes = np.concatenate(
        [np.asarray(draws.production)[:, nodes, None], np.asarray(d14c)[:, nodes]], axis=2
    )
    return np.concatenate(
        [at_nodes.reshape(len(fitted), -1), draws.block, fitted, draws.offset], axis=1
    )


def _draw_problem(cbm, masked):
    """A small problem with laboratory offsets, an extra term and three blocks."""
    dataset = tt.Dataset([*_dataset().series[:2], _dataset().series[3]])  # 13 yr
    errors = _errors()
    errors = tt.ErrorModel(LABS, tau=errors.tau, lab_sd=errors.lab_sd, series_sd=errors.series_sd)
    model = _model(cbm, errors)
    design = np.zeros((dataset.n_obs, 1))
    design[2:5] = [[1.0], [2.0], [3.0]]
    extra = tt.LinearMarginal(design, prior_mean=1.0, prior_sd=4.0)
    used = np.ones(dataset.n_obs, dtype=bool)
    if masked:
        used[[1, 4, 5]] = False
    dense = _dense_joint(model, dataset, TWO_TERMS, extra, used, DRAW_NODES, DRAW_BLOCKS)
    start = min(float(np.min(s.quadrature_windows()[0])) for s in dataset.series)
    edges = start + STEP * np.array([-12, 30, 90, 270])
    setup = tt.ReconstructionSetup(
        dataset, step_years=STEP, extra_terms=extra, report_boxes=REPORTED, report_edges=edges
    ).with_used(used)
    return model, setup, dense


def _unit_normals(monkeypatch, n_numbers):
    """Replace the random numbers so that draw ``k`` uses only the ``k``-th of them.

    A draw is then the mean plus column ``k`` of the linear map from standard
    normals to everything drawn. A key becomes the list of what made it, and each
    set of normals gets its own range of columns. ``n_numbers`` bounds the time
    steps. Returns a list that holds how many columns are in use.
    """
    starts, used = {}, [0]

    def normal(key, shape):
        batch, choices = key[1][1], key[2:]
        name = tuple(i for kind, i in choices if kind == "split")
        stepped = bool(choices) and choices[-1][0] == "fold"
        if name not in starts:
            starts[name] = used[0]
            used[0] += shape[0] * (n_numbers if stepped else 1)
        step = choices[-1][1] if stepped else 0
        index = starts[name] + step * shape[0] + jnp.arange(shape[0])[:, None]
        return (index == batch * shape[1] + jnp.arange(shape[1])).astype(jnp.float64)

    def fold_in(key, number):
        return (*(key if isinstance(key, tuple) else ()), ("fold", number))

    def split(key, num=2):
        return [(*key, ("split", i)) for i in range(num)]

    monkeypatch.setattr(jax.random, "normal", normal)
    monkeypatch.setattr(jax.random, "fold_in", fold_in)
    monkeypatch.setattr(jax.random, "split", split)
    return used


def _check_map(sample, used, mean, cov, prior_sd):
    """The last draw used no random numbers; the others give the columns of the map."""
    assert used[0] < len(sample)
    columns = sample[:-1] - sample[-1]
    assert np.all(np.abs(sample[-1] - mean) <= 1e-8 * prior_sd)
    assert np.all(np.abs(columns.T @ columns - cov) <= 1e-8 * np.outer(prior_sd, prior_sd))


@pytest.mark.parametrize("masked", [False, True])
def test_draws_match_dense(cbm, monkeypatch, masked):
    model, setup, ((mean, cov), (_, prior_cov)) = _draw_problem(cbm, masked)
    used = _unit_normals(monkeypatch, n_numbers=300)
    draws = tt.sample_production(
        model, _kernel(TWO_TERMS), setup, jax.random.PRNGKey(0), n_draws=10000
    )
    prior_sd = np.sqrt(np.diag(prior_cov))[: mean.size]
    _check_map(_stacked(draws, draws.fitted, draws.d14c), used, mean, cov, prior_sd)


def test_simulated_data_match_dense(cbm, monkeypatch):
    model, setup, (_, (mean, cov)) = _draw_problem(cbm, masked=True)
    used = _unit_normals(monkeypatch, n_numbers=300)
    fake = tt.simulate_measurements(
        model, _kernel(TWO_TERMS), setup, jax.random.PRNGKey(0), n_datasets=10000
    )
    sample = _stacked(fake, fake.fitted, fake.box_d14c)
    # Every measurement is simulated, whatever the mask.
    sample = np.concatenate([sample, fake.d14c], axis=1)
    _check_map(sample, used, mean, cov, np.sqrt(np.diag(cov)))


def test_draws_repeat_with_the_key(cbm):
    dataset = tt.Dataset([*_dataset().series[:2], _dataset().series[3]])  # 13 yr
    model, kernel = _model(cbm), _kernel(ONE_TERM)
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    key = jax.random.PRNGKey(3)
    draws = tt.sample_production(model, kernel, setup, key, n_draws=70)
    # The same key gives the same draws, however many are asked for, also under jit.
    few = jax.jit(tt.sample_production, static_argnames="n_draws")(
        model, kernel, setup, key, n_draws=3
    )
    np.testing.assert_allclose(few.production, draws.production[:3], rtol=1e-10)
    np.testing.assert_allclose(few.offset, draws.offset[:3], rtol=1e-10, atol=1e-10)
    other = tt.sample_production(model, kernel, setup, jax.random.key(4), n_draws=1)
    assert not np.allclose(other.production, draws.production[:1])
    assert draws.block is None and draws.offset_names[0] == "level"

    # One key for both functions: the draws do not follow the simulated histories.
    fake = tt.simulate_measurements(model, kernel, setup, key, n_datasets=70)
    a, b = (np.asarray(x.production - x.production.mean(0)) for x in (draws, fake))
    assert abs(np.sum(a * b) / np.sqrt(np.sum(a**2) * np.sum(b**2))) < 0.25


def test_simulating_student_t_errors(cbm):
    dof, n = 5.0, 640
    dataset = _short_dataset()
    setup = tt.ReconstructionSetup(dataset, step_years=STEP)
    model = _model(cbm, _errors(student_t_dof=dof))
    with pytest.raises(ValueError, match="sample_production has no formula"):
        tt.sample_production(model, _kernel(ONE_TERM), setup, jax.random.PRNGKey(0), n_draws=2)
    fake = tt.simulate_measurements(
        model, _kernel(ONE_TERM), setup, jax.random.PRNGKey(0), n_datasets=n
    )
    scale = np.sqrt(_noise_variance(dataset, _errors()))
    errors = np.asarray(fake.d14c - fake.fitted) / scale
    # Student-t: more in the tails than a Gaussian of the same scale.
    tail = np.mean(np.abs(errors) > 3.0)
    expected = 2.0 * scipy.stats.t.sf(3.0, dof)
    assert abs(tail - expected) <= 5.0 * np.sqrt(expected / errors.size)


def test_simulating_without_a_kernel(cbm):
    dataset = _short_dataset()
    setup = tt.ReconstructionSetup(dataset, step_years=STEP, level_prior_sd=1e-9)
    spike = tt.MiyakeSpike(fluence=6.5, duration=0.25, t_start=774.5)
    production = tt.ProductionSum(steady=tt.SteadyProduction(1.76), spike=spike)
    model = tt.RadiocarbonModel(cbm, production)
    fake = tt.simulate_measurements(model, None, setup, jax.random.PRNGKey(0), n_datasets=2)
    np.testing.assert_allclose(fake.production, 1.76, atol=1e-8)
    np.testing.assert_allclose(fake.model_production, spike.delta_q(fake.year), atol=1e-12)
    predicted = model.predict_d14c(dataset, concat=True)
    errors = np.asarray(fake.d14c) - np.asarray(predicted)
    assert np.all(np.abs(errors) < 6.0 * np.asarray(dataset.sigma_flat))
    # With no error model there are still series offsets, here what each sample holds.
    of_sample = fake.offset[:, 1 + np.asarray(dataset.series_indices)]
    np.testing.assert_allclose(fake.fitted - predicted, of_sample, atol=1e-6)


@pytest.mark.parametrize("function", [tt.sample_production, tt.simulate_measurements])
def test_number_of_draws_must_be_positive(cbm, function):
    setup = tt.ReconstructionSetup(_short_dataset(), step_years=STEP)
    key = jax.random.PRNGKey(0)
    for wrong_key, count in ((0, 2), (2, key)):  # a seed for a key; the two swapped
        with pytest.raises(TypeError, match="rng_key must be a key"):
            function(_model(cbm), _kernel(ONE_TERM), setup, wrong_key, count)
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match="whole number"):
            function(_model(cbm), _kernel(ONE_TERM), setup, jax.random.PRNGKey(0), bad)
