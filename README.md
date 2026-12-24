# ticktack

[![integration](https://github.com/SharmaLlama/ticktack/actions/workflows/tests.yml/badge.svg)](https://github.com/SharmaLlama/ticktack/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://badge.fury.io/py/ticktack.svg)](https://badge.fury.io/py/ticktack)
[![DOI](https://zenodo.org/badge/386222197.svg)](https://zenodo.org/badge/latestdoi/386222197)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.05084/status.svg)](https://doi.org/10.21105/joss.05084)

Open-source carbon-box forward modelling and Bayesian inference for tree-ring radiocarbon ($\Delta^{14}\mathrm{C}$) time series in JAX.

## Contributors

[Utkarsh Sharma](https://github.com/SharmaLlama), [Qingyuan Zhang](https://github.com/qingyuanzhang3), [Jordan Dennis](https://github.com/Jordan-Dennis), [Benjamin Pope](https://github.com/benjaminpope)

## Overview (`ticktack 2.0`)

Radiocarbon ($\Delta^{14}\mathrm{C}$) measurements from annually resolved tree rings record past cosmic-ray production events (Miyake events), solar modulation cycles, and carbon-cycle dynamics. Inferring cosmic-ray production rates $Q(t)$ from $\Delta^{14}\mathrm{C}$ data requires propagating $^{14}\mathrm{C}$ through coupled atmospheric, biospheric, and oceanic carbon reservoirs while accounting for seasonal growth windows and inter-laboratory offsets.

`ticktack 2.0` is a ground-up JAX (`float64`) redesign built on [`zodiax`](https://github.com/LouisDesdoigts/zodiax) / [`equinox`](https://github.com/patrick-kidger/equinox):

- **Immutable `zodiax` Carbon Box Models (`ticktack.cbm`, `ticktack.presets`)**: Literature presets (`Guttler15`, `Brehm21`, `Buntgen18`, and unit/closure-corrected `Miyake17`) plus gauge-minimal parametrizations (`FixedCBM`, Perron–Frobenius cycle-space `BalancedCBM`, `OpenCBM`, `ReversibleCBM`, and ordered gauge-free `EffectiveCBM(K)`).
- **Exact LTI & ODE Solvers (`ticktack.solvers`)**: `ExactLinearSolver` using Van Loan block-matrix exponentials, complex solar resolvents, and exact seasonal sub-window integration (`0` time-stepping truncation error), alongside adaptive `DiffraxSolver` (supporting non-autonomous Suess $^{12}\mathrm{C}$ dilution) and optional CUDA-backed `ModaxSolver`.
- **Analytic Linear Marginalization & Spectral GPs (`ticktack.linear`, `ticktack.likelihood`)**: Exact QR-whitened Gaussian marginalization (`LinearMarginal`) over hierarchical global/lab $\Delta^{14}\mathrm{C}$ offsets, `HarmonicSolar` quadrature amplitudes, secular `LinearTrend` slopes, and causal Solin–Särkkä Hilbert-space `GPProduction` modes (with Smith-doubled stationary pre-history covariance and `canonical_pod_modes`), plus strictly positive `LogGPProduction`.
- **Bayesian Inference & Fisher Geometry (`ticktack.fitting`, `ticktack.sampling`, `ticktack.fisher`)**: Multi-start `fit_map` (`optimistix` BFGS / Levenberg–Marquardt, `optax` Adam) with Laplace covariance, `NumPyro` `sample_nuts` (returning `arviz.InferenceData` with `sample_stats` and joint linear reconstructions) and `fit_svi`, `BlackJAX` tempered `sample_smc` with calibrated Lee & Whiteley (2018) $\ln Z$ uncertainties, and Schur-marginalized `cbm_fisher_spectrum`.

## Installation

Requires Python $\ge 3.11$. Version 2 is not on PyPI yet: `pip install ticktack` currently gives version 1.1.4, which has a
different interface. Until 2.0 is released, install version 2 from GitHub (this needs
[git](https://git-scm.com/)):

```bash
pip install "git+https://github.com/SharmaLlama/ticktack.git"
```

For development (editable install with `pytest`, `ruff`, and notebook tools):

```bash
git clone https://github.com/SharmaLlama/ticktack.git
cd ticktack
pip install -e ".[dev]"
```

## Quickstart

One basic fit, from a CSV file to a dated event. It runs as written.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ticktack as tt

# 1. Example measurements, one line per tree ring: calendar year (CE), Delta14C and its
#    1-sigma error (both in permil). They are from an Austrian tree (Büntgen et al. 2018)
#    around the 774 CE event. To use your own file, delete this step and change the file
#    name in step 2.
Path("example_tree.csv").write_text(
    """year,d14c,sig_d14c
770,-18.8,2.2
771,-15.2,2.2
772,-20.3,2.3
773,-20.9,2.2
774,-12.7,2.2
775,-9.7,2.2
776,-6.5,2.2
777,-1.4,2.2
778,-4.0,2.2
779,-4.2,2.2
780,-8.9,2.2
"""
)

# 2. Load it, saying where the tree grew and in which months it laid down wood.
series = tt.TreeRingSeries.from_csv(
    "example_tree.csv", hemisphere="north", growth_season="april-september"
)
dataset = tt.Dataset([series])

# 3. Describe what made the radiocarbon: a steady background, the 11-year solar cycle
#    and one sudden event, fed into a published carbon cycle model.
production = (
    tt.SteadyProduction()
    + tt.MiyakeSpike(t_start=774.5, duration=0.25, fluence=6.5)
    + tt.HarmonicSolar.from_polar(periods=11.0, amplitudes=0.25, phases=0.0, t_ref=775.0)
)
model = tt.RadiocarbonModel(tt.load_preset("Guttler15"), production)

# 4. Fit the event's start date, duration and size. The other settings are how far the
#    start may plausibly be from the guess (years) and the allowed durations (years).
space = tt.ParameterSpace(
    model,
    model.production.spike.param_specs(t_start_sd=0.5, duration_bounds=(0.04, 1.5)),
)
years = np.linspace(series.t_starts.min(), series.t_ends.max(), 200)
result = tt.fit_map(model, dataset, space, t_fine=years, hemisphere="north")
print("converged:", result.converged)

# 5. Read each value with its 68% range.
errors = np.sqrt(np.diag(result.laplace_cov))
for spec, u, error in zip(space.specs, result.u_map, errors):
    low, best, high = (float(spec.constrain(x)) for x in (u - error, u, u + error))
    print(f"{spec.path}: {best:.2f} (68% range {low:.2f} to {high:.2f})")

# 6. Plot the data and the fitted curve, including its fitted baseline.
tt.plot_d14c_fit(dataset, t_fine=years, d14c_pred=result.linear_post.d14c_fine_mean)
plt.show()
```

Check your own file before trusting a fit, because `ticktack` cannot tell what the numbers
mean:

- The first line must name the columns (`year,d14c,sig_d14c`), with nothing above it.
- `year` is a CE calendar year. For years BP, pass `calendar="cal_bp"` to `from_csv`.
- For BC dates typed as written (660 BC as `-660`), pass `calendar="historical_bce"`, or every
  such date is [one year out](docs/conventions.md#3-mandatory-calendar--hemispheric-ring-dating-conventions).
- `d14c` is Δ¹⁴C in permil, not F¹⁴C or a radiocarbon age.
- The fit only searches near your guess for the event (`t_start=774.5`), and can report
  `converged: True` for a wrong date. To find the right peak, try guesses a year either side
  and keep the fit with the highest `result.log_likelihood`. (This is a way to search, not a
  comparison between models.)

What you get:

- `converged` should be `True`. If it is `False`, `fit_map` also warns and says what to try.
- `t_start` is the date the event began, in years CE (774.25 is a quarter of the way through
  774), and `duration` is how long it lasted, in years. With one value per year the duration
  is poorly constrained, so read it as mostly the assumption you started with.
- `fluence` is the size of the event: the extra radiocarbon production, in atoms cm⁻² s⁻¹ yr.
  Multiply by 3.16 × 10⁷ (seconds in a year) for atoms cm⁻².
- The ranges are a quick (Laplace) approximation about the best fit.

For a tree from the Southern Hemisphere, use `hemisphere="south"` (in both calls) and
`growth_season="october-march"`, and pass `year_convention="schulman_start"` to `from_csv`
if each ring is named for the year its growth began, or `"end_year"` if for the year it
finished; see [Physical & Calendar Conventions](docs/conventions.md). `Guttler15` has a single
atmosphere, so it does not model the north–south difference; the two-hemisphere `Brehm21`
model does, and needs more memory and time.

For the full posterior rather than a quick range, run
`idata = tt.sample_nuts(result.model, dataset, space, init_map=False)`. The
[quickstart guide](docs/quickstart.md) continues from there.

## Tutorials (`notebooks/v2/`)

Worked end-to-end tutorials for `ticktack 2.0` are provided in [`notebooks/v2/`](notebooks/v2/):

1. [`01_miyake_774ce_inference.ipynb`](notebooks/v2/01_miyake_774ce_inference.ipynb) – Multi-laboratory 774 CE Miyake spike inference with exact linear marginalization, MAP + Laplace warm-start, and `NumPyro` NUTS.
2. [`02_effective_cbm_fisher_smc.ipynb`](notebooks/v2/02_effective_cbm_fisher_smc.ipynb) – Carbon-box Fisher eigenspectra (`Brehm21` vs `EffectiveCBM(K)`) and Bayesian model selection via `BlackJAX` tempered SMC.
3. [`03_nonparametric_gp_pod.ipynb`](notebooks/v2/03_nonparametric_gp_pod.ipynb) – Nonparametric cosmic-ray production recovery using Solin–Särkkä GP marginalization, canonical POD modes, and strictly positive `LogGPProduction` SVI.

> **Migrating from `ticktack 1.x`:** Legacy v1 classes (`CarbonBoxModel` mutable builder, `SingleFitter`, `MultiFitter`, `load_presets`, and `emcee` wrappers) have been replaced in `2.0` by `load_preset`, `RadiocarbonModel`, `ParameterSpace`, `fit_map`, `sample_nuts`, `fit_svi`, and `sample_smc`. Pin `pip install "ticktack<2.0"` if running unmodified v1 scripts.

## Citation & Licence

If you use `ticktack` in academic work, please cite [Sharma et al. (2023), JOSS 8(84), 5084](https://doi.org/10.21105/joss.05084). Released under the [MIT Licence](LICENSE).

## Name

The 'little boxes' in [Malvina Reynolds' famous song](https://www.youtube.com/watch?v=2_2lGkEU4Xs) are all made of ticky-tacky, and they all look just the same. Here we provide an open-source toolkit for reproducing and extending carbon box models for radiocarbon analysis, and we expect they will be as interchangeable as Malvina Reynolds' boxes.
