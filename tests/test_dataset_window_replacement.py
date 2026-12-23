"""Predictions must follow windows replaced inside an existing ``Dataset``."""

from __future__ import annotations

from pathlib import Path
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import ticktack as tt
from ticktack.data import Dataset, TreeRingSeries
from ticktack.model import RadiocarbonModel
from ticktack.production import HarmonicSolar, MiyakeSpike, ProductionSum, SteadyProduction
from ticktack.solvers import ExactLinearSolver

YEARS = np.arange(772.0, 779.0)
WINDOW_FIELDS = ("t_starts", "t_ends", "sub_t_starts", "sub_t_ends")


def _series(years: np.ndarray, name: str) -> TreeRingSeries:
    return TreeRingSeries(
        years, np.zeros_like(years), np.full_like(years, 2.0),
        hemisphere="north", seasonal_weights="april-september", name=name,
    )


def _dataset(shift_a: float = 0.0) -> Dataset:
    """Two series over the same years, so every window is repeated."""
    return Dataset([_series(YEARS + shift_a, "a"), _series(YEARS, "b")])


def _shift_first_series(dataset: Dataset, shift: jax.typing.ArrayLike) -> Dataset:
    """Move every window of the first series by ``shift`` years, in place."""

    def windows(d: Dataset) -> list[jax.Array]:
        return [getattr(d.series[0], f) for f in WINDOW_FIELDS]

    return eqx.tree_at(windows, dataset, [w + shift for w in windows(dataset)])


def _model() -> RadiocarbonModel:
    production = ProductionSum(
        steady=SteadyProduction(),
        solar=HarmonicSolar.from_polar(periods=11.0, amplitudes=0.25, phases=0.4),
        spike=MiyakeSpike(t_start=774.6, duration=0.22, fluence=6.4),
    )
    return RadiocarbonModel(tt.load_preset("Brehm21"), production, ExactLinearSolver())


@pytest.mark.parametrize("shift", [1.0, -1.0, 0.25])
def test_replaced_windows_match_freshly_built_dataset(shift: float) -> None:
    model = _model()
    replaced = model.predict_d14c(_shift_first_series(_dataset(), shift), concat=True)
    fresh = model.predict_d14c(_dataset(shift), concat=True)
    np.testing.assert_allclose(replaced, fresh, rtol=0.0, atol=1e-10)


def test_replaced_windows_under_jit_and_vmap() -> None:
    model, dataset = _model(), _dataset()
    shifts = jnp.array([0.0, 1.0])
    fresh = jnp.stack([model.predict_d14c(_dataset(float(s)), concat=True) for s in shifts])

    @eqx.filter_jit
    def predict(ds: Dataset) -> jax.Array:
        return model.predict_d14c(ds, concat=True)

    def predict_shifted(shift: jax.Array) -> jax.Array:
        return model.predict_d14c(_shift_first_series(dataset, shift), concat=True)

    jitted_arg = predict(_shift_first_series(dataset, 1.0))
    jitted_shift = jax.jit(predict_shifted)(shifts[1])
    vmapped = jax.vmap(predict_shifted)(shifts)
    np.testing.assert_allclose(jitted_arg, fresh[1], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(jitted_shift, fresh[1], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(vmapped, fresh, rtol=0.0, atol=1e-10)


def test_gradient_with_respect_to_window_shift() -> None:
    model, dataset = _model(), _dataset()

    def total(shift: jax.Array) -> jax.Array:
        return jnp.sum(model.predict_d14c(_shift_first_series(dataset, shift), concat=True))

    step = 1e-4
    finite_difference = (total(step) - total(-step)) / (2.0 * step)
    gradient = jax.grad(total)(0.0)
    assert abs(float(finite_difference)) > 1.0
    np.testing.assert_allclose(gradient, finite_difference, rtol=1e-5)


def test_gradient_with_respect_to_each_repeated_window() -> None:
    """Coincident windows keep their own gradients; none is credited to its twin."""
    model = _model()

    def total(ds: Dataset) -> jax.Array:
        return jnp.sum(model.predict_d14c(ds, concat=True))

    grads = eqx.filter_grad(total)(_dataset())
    first, second = (s.sub_t_starts for s in grads.series)
    assert float(jnp.max(jnp.abs(first))) > 0.0
    np.testing.assert_allclose(first, second, rtol=1e-10)


def test_repeated_windows_are_still_shared() -> None:
    """Concrete datasets keep the solve-once shortcut, also inside ``jax.jit``."""
    dataset = _dataset()
    starts, ends, index = dataset._shared_subwindows()
    all_ts, all_te, _ = dataset.padded_subwindows()
    assert starts.size == YEARS.size
    np.testing.assert_array_equal(starts[index], np.ravel(all_ts))
    np.testing.assert_array_equal(ends[index], np.ravel(all_te))

    shared_in_jit: list[bool] = []
    jax.jit(lambda x: shared_in_jit.append(dataset._shared_subwindows() is not None) or x)(0.0)
    assert shared_in_jit == [True]
