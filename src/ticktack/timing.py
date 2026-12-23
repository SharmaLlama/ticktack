"""Timing offsets: move the growth windows of whole groups of series.

A tree-ring series can be mis-dated as a whole. Give each series a *timing group*
(series that must move together) and each group one offset in years; a positive
offset moves every growth window of the group later. Offsets can be continuous
(:func:`shift_timing`, differentiable) or one of a few allowed values
(:func:`timing_mixture_log_likelihood`, which sums over them).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ._utils import _concrete
from .data import Dataset, TreeRingSeries
from .likelihood import (
    LinearMarginalConfig,
    _has_explicit_errors,
    joint_log_likelihood,
    marginal_log_likelihood,
)
from .model import RadiocarbonModel

__all__ = ["shift_timing", "timing_mixture_log_likelihood"]


def _move_series(series: TreeRingSeries, years: jax.Array) -> TreeRingSeries:
    return eqx.tree_at(
        lambda s: (s.t_starts, s.t_ends, s.sub_t_starts, s.sub_t_ends, s.window_shift),
        series,
        (
            series.t_starts + years,
            series.t_ends + years,
            series.sub_t_starts + years,
            series.sub_t_ends + years,
            series.window_shift + years,
        ),
    )


def shift_timing(dataset: Dataset, timing_group: Sequence[int], delta: ArrayLike) -> Dataset:
    """Return a new data set with each series' growth windows moved by its group's offset.

    Always use this to move windows: it moves the whole window and every
    sub-window together, so the model prediction really does change.

    Parameters
    ----------
    dataset : Dataset
        The data as dated.
    timing_group : sequence of int
        The group number (0, 1, ...) of each series, in the order of ``dataset.series``.
    delta : array
        One offset in years per group. It may be traced, so it can be differentiated,
        except with ``GriddedProduction``: there ``jax.grad`` and ``jax.jit`` raise
        "requires concrete time-grid bounds", because the shift moves the solver's grid.

    Returns
    -------
    Dataset
        The same measurements with later (``delta > 0``) or earlier windows. The year
        labels and the sub-window weights are unchanged. So is the extra scatter of
        :class:`~ticktack.error_model.ErrorModel`, which keeps using the stored years.
    """
    if isinstance(dataset, TreeRingSeries):
        raise TypeError("shift_timing moves a Dataset, not one series; pass Dataset([series]).")
    groups = np.asarray(timing_group).reshape(-1)
    offsets = jnp.atleast_1d(jnp.asarray(delta, dtype=jnp.float64))
    if groups.size != dataset.n_series:
        raise ValueError(
            f"timing_group needs one group number per series ({dataset.n_series}); "
            f"got {groups.size}."
        )
    if groups.dtype.kind not in "iu":
        raise ValueError(f"timing_group must be integers (0, 1, ...); got {groups.tolist()}.")
    if groups.min() < 0 or groups.max() + 1 != offsets.shape[0]:
        raise ValueError(
            "timing_group must number the groups 0, 1, ... with one delta per group; got "
            f"groups {sorted(set(groups.tolist()))} and {offsets.shape[0]} offsets."
        )
    moved = [_move_series(s, offsets[g]) for s, g in zip(dataset.series, groups)]
    return Dataset(moved, name=dataset.name)


def timing_mixture_log_likelihood(
    model: RadiocarbonModel,
    dataset: Dataset,
    timing_group: Sequence[int],
    offsets: Sequence[Sequence[float]],
    probabilities: Sequence[Sequence[float]],
    cfg: LinearMarginalConfig | None = None,
) -> jax.Array:
    """Log-likelihood when each group's offset is one of a few values.

    Every combination of the groups' values is tried, and their likelihoods are added
    with their prior probabilities: ``log sum_j P(delta_j) p(data | delta_j)``. The
    cost is the product of the numbers of values, so keep the groups few.

    Parameters
    ----------
    model, dataset, timing_group, cfg
        As for :func:`shift_timing` and :func:`~ticktack.likelihood.marginal_log_likelihood`.
        With sampled offsets (``offset_z``) the joint likelihood is used instead.
    offsets : sequence of sequences of float
        The allowed offsets (years) of each group.
    probabilities : sequence of sequences of float
        Their prior probabilities, in the same layout; each group's must sum to one.
    """
    for values, probs in zip(offsets, probabilities, strict=True):
        known = _concrete(jnp.asarray(values, dtype=jnp.float64))
        if not np.all(np.isfinite(probs)) or (known is not None and not np.all(np.isfinite(known))):
            raise ValueError("Every offset and probability must be a finite number.")
        if len(values) != len(probs) or min(probs) < 0.0 or abs(sum(probs) - 1.0) > 1e-9:
            raise ValueError(
                "Each group needs one probability per offset, none negative, summing to one."
            )
    loglike = (
        joint_log_likelihood if _has_explicit_errors(model) else marginal_log_likelihood
    )
    cfg = LinearMarginalConfig() if cfg is None else cfg
    terms = []
    for state in itertools.product(*(range(len(values)) for values in offsets)):
        delta = [offsets[group][i] for group, i in enumerate(state)]
        prior = np.prod([probabilities[group][i] for group, i in enumerate(state)])
        if prior > 0.0:
            moved = shift_timing(dataset, timing_group, jnp.asarray(delta))
            terms.append(np.log(prior) + loglike(model, moved, cfg))
    return jax.scipy.special.logsumexp(jnp.stack(terms))
