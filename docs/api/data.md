# Data & Calendar Auditing (`ticktack.data`)

Immutable tree-ring $\Delta^{14}\text{C}$ data containers (`SeasonalWeights`, `TreeRingSeries`, `Dataset`), mandatory calendar and Southern Hemisphere ring-dating converters, multi-year explicit-bound seasonal comb expansion (`expand_explicit_bounds_seasonal_comb`), and audited loaders for bundled cosmic-ray events (`BUNDLED_DATASET_CATALOGUE`, `load_bundled_series`, `load_bundled_event`). See [Physical & Calendar Conventions](../conventions.md) and [Bundled Datasets](../data.md).

## Multi-Year Explicit-Bound Seasonal Combs

When an `explicit_bounds` series contains multi-year pooled wood blocks (for example, 5-year or 10-year IntCal or dendrochronological blocks), passing a `SeasonalWeights` object to `TreeRingSeries` (or calling `expand_explicit_bounds_seasonal_comb` directly) expands each row spanning at least `min_annual_span` (default `0.95` yr) into its constituent annual seasonal sub-windows with per-observation `sub_weights`, while preserving sub-annual micro-slices verbatim and retaining outer `(t_starts, t_ends)`:

```python
from ticktack.data import (
    SeasonalWeights,
    TreeRingSeries,
    expand_explicit_bounds_seasonal_comb,
)

nh_summer = SeasonalWeights.from_string("april-september", year_convention="schulman_start")
sub_s, sub_e, sub_w = expand_explicit_bounds_seasonal_comb([770.0, 774.35], [775.0, 774.50], nh_summer)

series = TreeRingSeries(
    years=[772.5, 774.425],
    d14c=[0.0, 12.0],
    sigma_d14c=[2.0, 2.0],
    hemisphere="north",
    year_convention="explicit_bounds",
    t_starts=[770.0, 774.35],
    t_ends=[775.0, 774.50],
    seasonal_weights=nh_summer,
)
```

---

::: ticktack.data
    options:
      show_root_heading: false
