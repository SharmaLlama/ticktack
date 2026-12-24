# Linear Marginalization & Causal POD (`ticktack.linear`)

Shared analytical Gaussian marginalization primitives (`LinearMarginal`, `posterior`), Solin–Särkkä Hilbert-space GP projection (`solin_sarkka_basis`, `project_causal_gp`), and 24-step Smith-doubling stationary pre-history covariance (`stationary_cbm_gp_cov`). State-space Kalman GP marginalization and smoothing (`KalmanGPResult`, `kalman_gp_marginal`, `kalman_gp_loglike`, `kalman_gp_associative_loglike`, `kalman_gp_dataset`, `kalman_gp_dataset_loglike`), block-arrow solvers, and canonical POD modes live in [`ticktack.kalman`](#state-space-kalman-gp-block-arrow-solvers-and-canonical-pod-ticktackkalman); their old `ticktack.linear` names remain as temporary aliases. See [Gaussian Processes & Information Field Theory](../gp_and_ift.md).

---

::: ticktack.linear
    options:
      show_root_heading: false

---

## State-space Kalman GP, block-arrow solvers, and canonical POD (`ticktack.kalman`)

Continuous-time Joseph-form Kalman filter, gap-jump carry-only marginal likelihood (`kalman_gp_loglike`, `kalman_gp_dataset_loglike`), parallel associative-scan marginal likelihood (`kalman_gp_associative_loglike`), Rauch–Tung–Striebel / Bryson–Frazier smoother (`KalmanGPResult`, `kalman_gp_marginal`, `kalman_gp_dataset`), block-arrow linear-Gaussian solvers (`ArrowProblem`, `arrow_problem`, `arrow_at`), and canonical data- and prior-orthogonal Wiener SVD modes (`CanonicalPODResult`, `canonical_pod_modes`).

!!! warning "These five names are deprecated"
    They still work, with a `DeprecationWarning`. For new code use [`ticktack.reconstruction`](reconstruction.md): `production_log_likelihood` in place of `kalman_gp_loglike`, `kalman_gp_associative_loglike` and `kalman_gp_dataset_loglike`, and `reconstruct_production` in place of `kalman_gp_marginal` and `kalman_gp_dataset`.

### Choosing carry-only likelihood, associative scan, or dense smoothed posterior

- **Carry-only likelihood (`kalman_gp_dataset_loglike`, `kalman_gp_loglike`)**: Propagates a fixed-size state carry across channel-compressed, signature-deduplicated active observation clusters and jumps over unmeasured inter-observation gaps via PSD Van Loan + Smith-squaring propagators without allocating `(N_grid, d_state, d_state)` covariance arrays. Use this path for CPU hyperparameter optimization, `jax.grad` / NUTS loops, and multi-millennial or 55,000 yr IntCal20-scale schedules. On the low-level array entry point `kalman_gp_loglike(A, b_rate, ...)`, pass the inventory-rate forcing `b_rate = alpha_unit * b` (`kg yr^-1` per unit `δq`); `windows` also accepts an unpadded Python sequence of per-observation `(M_i, 2|3)` sub-window arrays.

- **Parallel associative-scan likelihood (`kalman_gp_associative_loglike`)**: Evaluates the identical Gaussian marginal log-likelihood as `kalman_gp_loglike` in `O(log N)` parallel depth via `D_bal`-conditioned `jax.lax.associative_scan` with Smith-squared gap jumps and parallel thin-QR nuisance marginalization. Prefer this path on GPU/TPU hardware for long timelines where sequential scan latency dominates; for smoothed state trajectories, continue using the Bryson–Frazier smoother in `kalman_gp_marginal` / `kalman_gp_dataset`. That smoother never inverts the covariance of the model state, which suits `ticktack`: a running-average (accumulator) track that no observation is using is held at exactly zero, so the covariance has rows of zeros, and the 22-box `Brehm21` model is stiff (some reservoirs respond far faster than others), which makes it hard to invert accurately.

- **Dense smoothed posterior (`kalman_gp_dataset`, `kalman_gp_marginal`)**: Constructs a uniform `t_grid` spanning `[min(t_starts), max(t_ends)]` (at `dt=1/24` yr by default, or the rational-GCD block/epoch spacing when `dt=None`) and runs both the forward Joseph filter and the backward Bryson–Frazier RTS smoother to return smoothed `δq(t)` and reservoir `δy(t)` trajectories alongside marginalized baseline offsets. Use this path on bounded event or Holocene windows once hyperparameters are fixed.

```python
import jax
from tinygp.kernels import quasisep as tgq
import ticktack as tt
import ticktack.kalman as ttk

cbm = tt.load_preset("Brehm21", chart="balanced")
model = tt.RadiocarbonModel(cbm, tt.SteadyProduction())
series = tt.TreeRingSeries(
    years=[770.0, 771.0, 774.0, 775.0, 778.0],
    d14c=[-15.2, -14.8, -2.1, -0.4, -4.3],
    sigma_d14c=[1.2, 1.1, 1.0, 1.1, 1.2],
    hemisphere="north",
    seasonal_weights="may-september",
)
dataset = tt.Dataset([series])

# Carry-only marginal log-likelihood & gradient (scales across multi-millennial gaps)
ll_val, g_log_sigma = jax.value_and_grad(
    lambda ls: ttk.kalman_gp_dataset_loglike(
        model, dataset, tgq.Matern52(scale=3.0, sigma=jax.numpy.exp(ls))
    )
)(jax.numpy.log(0.8))

# Parallel O(log N) associative-scan marginal log-likelihood on explicit operators
a_mat = cbm.matrix_A()
b_rate = model.alpha_unit * cbm.production_vector()
resid = dataset.d14c_flat - model.predict_d14c(dataset, concat=True)
windows = jax.numpy.stack([series.t_starts, series.t_ends], axis=-1)
obs_matrix = jax.nn.one_hot(
    jax.numpy.full(series.n_obs, cbm.box_index("Troposphere", hemisphere="north")),
    cbm.n_boxes,
    dtype=jax.numpy.float64,
)
nuis = tt.linear.LinearMarginal(
    design=jax.numpy.ones((series.n_obs, 1), dtype=jax.numpy.float64),
    prior_mean=jax.numpy.zeros((1,), dtype=jax.numpy.float64),
    prior_root=jax.numpy.array([[200.0]], dtype=jax.numpy.float64),
)
ll_assoc = ttk.kalman_gp_associative_loglike(
    a_mat,
    b_rate,
    tgq.Matern52(scale=3.0, sigma=0.8),
    resid,
    dataset.sigma_flat,
    windows,
    obs_matrix=obs_matrix,
    nuisance=nuis,
)

# Dense smoothed production & reservoir posterior on a bounded window
posterior = ttk.kalman_gp_dataset(model, dataset, tgq.Matern52(scale=3.0, sigma=0.8))
```

::: ticktack.kalman
    options:
      show_root_heading: false
