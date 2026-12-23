# Measurement errors (`ticktack.ErrorModel`)

Quoted radiocarbon errors are often too small, and measurements from one
laboratory or one tree often sit a little high or low together. An `ErrorModel`
describes this, and the likelihoods use it once it is attached to a model.

```python
import ticktack as tt

cbm = tt.load_preset("Brehm21", chart="balanced")
series = [
    tt.TreeRingSeries(
        years=[773.0, 774.0, 775.0, 776.0],
        d14c=[-15.0, -14.2, -2.9, -2.1],
        sigma_d14c=[1.6, 1.5, 1.7, 1.6],
        hemisphere="north",
        name=name,
    )
    for name in ("oak", "larch", "cedar")
]
dataset = tt.Dataset(series)

errors = tt.ErrorModel(
    ["ETH", "ETH", "Nagoya"],  # one laboratory name per series
    tau=0.001,                 # extra scatter, about 1.1 permil at 774 CE
    lab_sd=1.5,                # width of laboratory offsets, permil
    series_sd=2.0,             # width of series offsets, permil
)
model = tt.RadiocarbonModel(cbm, tt.SteadyProduction(), error_model=errors)
loglike = tt.marginal_log_likelihood(model, dataset)

# Fit the extra scatter along with anything else.
space = tt.ParameterSpace(model, [tt.ParamSpec.lognormal("error_model.tau", 0.001, 1.0)])

# Heavy-tailed (Student-t) errors: the offsets become parameters.
heavy = tt.RadiocarbonModel(
    cbm,
    tt.SteadyProduction(),
    error_model=tt.ErrorModel(
        ["ETH", "ETH", "Nagoya"], tau=0.001, lab_sd=1.5, student_t_dof=4.0
    ).with_sampled_offsets(),
)
loglike_heavy = tt.joint_log_likelihood(heavy, dataset, tt.LinearMarginalConfig())
heavy_space = tt.ParameterSpace(heavy, [tt.ParamSpec.normal("error_model.offset_z", 0.0, 1.0)])
```

## Student-t errors with the offsets integrated out

Given one weight `kappa` per measurement the heavy-tailed errors are Gaussian, so
`marginal_log_likelihood` and `linear_posterior` work. To sample the full
posterior, alternate draws of the offsets with draws of `kappa`. The example below
only shows the calls: its residuals are placeholder zeros and it draws no offsets.
In a real sampler the residuals are `dataset.d14c_flat` minus
`model.predict_d14c(dataset, concat=True)` minus the current draw of the offsets on
each measurement:

```python
import jax
import numpy as np

weights = np.ones(dataset.n_obs)
errors = tt.ErrorModel(["ETH", "ETH", "Nagoya"], student_t_dof=4.0, kappa=weights)
residuals = np.zeros(dataset.n_obs)  # placeholder
errors = errors.with_kappa(errors.draw_kappa(jax.random.PRNGKey(0), dataset, residuals))
```

## Series that may be mis-dated

Give each series a timing group (series that must move together). Each group has
one offset in years; positive moves the growth windows later.

```python
moved = tt.shift_timing(dataset, [0, 0, 1], [0.0, 0.5])
loglike = tt.timing_mixture_log_likelihood(
    model, dataset, [0, 0, 1],
    offsets=[[0.0], [-1.0, 0.0, 1.0]],
    probabilities=[[1.0], [0.25, 0.5, 0.25]],
)
```

The Kalman likelihoods raise for Student-t errors.

Apart from that refusal, the Kalman likelihoods in `ticktack.kalman`, the
field-fitting routines in `ticktack.fields` and the Fisher-information routines do
not read `error_model` yet: they use the quoted errors only.

---

::: ticktack.error_model
    options:
      show_root_heading: false

::: ticktack.timing
    options:
      show_root_heading: false
