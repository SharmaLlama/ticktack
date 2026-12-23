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

The Kalman likelihoods in `ticktack.kalman` and the Fisher-information routines
do not read `error_model` yet: they use the quoted errors only.

---

::: ticktack.error_model
    options:
      show_root_heading: false
