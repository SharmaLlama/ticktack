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

::: ticktack.reconstruction
    options:
      show_root_heading: false
