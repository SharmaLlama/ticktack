# Production reconstruction (`ticktack.ReconstructionSetup`)

Tree rings record ¹⁴C after the carbon cycle has smoothed it. To recover the
history of production, ticktack treats the unknown production rate as a Gaussian
process in time and works through the measurements with a Kalman filter. You
choose how smooth and how variable production may be with a *kernel*;
`production_log_likelihood` says how well each choice explains the data.

```python
import ticktack as tt
from tinygp.kernels import quasisep

rings = tt.TreeRingSeries(
    years=[772.0, 773.0, 774.0, 775.0, 776.0],
    d14c=[-15.3, -15.0, -14.2, -2.9, -2.1],
    sigma_d14c=[1.6, 1.6, 1.5, 1.7, 1.6],
    hemisphere="north",
    seasonal_weights="april-september",
    name="oak",
)
errors = tt.ErrorModel(["ETH"], tau=0.001, lab_sd=1.5, series_sd=2.0)
model = tt.RadiocarbonModel(
    tt.load_preset("Brehm21"), tt.SteadyProduction(), error_model=errors
)

setup = tt.ReconstructionSetup(tt.Dataset([rings]), step_years=0.25)
kernel = quasisep.Matern32(scale=5.0, sigma=0.3)  # years, atoms cm^-2 s^-1
loglike = tt.production_log_likelihood(model, kernel, setup)

history = tt.reconstruct_production(model, kernel, setup)
history.year, history.production_mean, history.production_sd
```

Once the kernel is chosen, `reconstruct_production` returns the history itself:
production and the ¹⁴C of each reported reservoir at every time step, what the
model makes of each sample, and the fitted offsets.

Every growing season must start and end on a time step. April to September fits
steps of 0.25 yr; May to September needs `1 / 12`.

For averages over blocks of years, such as 20 yr means of solar activity, give
`ReconstructionSetup` the years that bound them, for example
`report_edges=[772.5, 774.5, 776.5]` in the setup above (each year must fall on a
time step). `history.block_mean` and `history.block_cov` then hold the averages
and their covariance, which keeps track of how neighbouring blocks trade off.

`sample_production` draws whole histories that explain the measurements, and
`simulate_measurements` makes up measurements with the same dates and errors, to
test a method on. Each gives the same answer for the same key. Give the two
different keys when you use them together:

```python
import jax

key_draws, key_fake = jax.random.split(jax.random.PRNGKey(0))
draws = tt.sample_production(model, kernel, setup, key_draws, n_draws=50)
fake = tt.simulate_measurements(model, kernel, setup, key_fake, n_datasets=10)
again = tt.reconstruct_production(model, kernel, setup.with_d14c(fake.d14c[0]))
```

`background_weights` weighs a pattern of ¹⁴C, such as the step a single event
would leave, against everything else that moves the measurements. Continuing the
example above:

```python
import numpy as np

step = np.where(np.arange(5) >= 3, 10.0, 0.0)[:, None]  # permil, one column
w = tt.background_weights(model, kernel, setup, step)
residual = rings.d14c - model.predict_d14c(setup.dataset, concat=True)
score = w.weights.T @ residual / np.sqrt(np.sum(step * w.weights, axis=0))
```

::: ticktack.reconstruction
    options:
      show_root_heading: false
