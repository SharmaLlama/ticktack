"""Reconstruct radiocarbon production from tree rings.

Tree rings record 14C after the carbon cycle has smoothed it. Treating the
production rate as a Gaussian process in time, a Kalman filter works through the
measurements in order and infers that history from them.

:class:`ReconstructionSetup` holds what stays fixed while parameters change (the
measurements and the time step), :func:`production_log_likelihood` says how
well a kernel and a model explain the measurements, and
:func:`reconstruct_production` gives the history itself.
"""

from __future__ import annotations

from operator import index
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tinygp.kernels as tgk
import zodiax as zdx
from jax.typing import ArrayLike

from . import kalman as _kalman
from ._utils import _concrete
from .data import Dataset
from .error_model import observation_sigma
from .likelihood import _obs_boxes
from .linear import LinearMarginal, _build_obs_matrix, hierarchical_offset_design
from .model import RadiocarbonModel
from .production import GPProduction, SteadyProduction
from .solvers import _unpack_terms

__all__ = [
    "BackgroundWeights",
    "background_weights",
    "ProductionReconstruction",
    "ReconstructionSetup",
    "production_log_likelihood",
    "reconstruct_production",
]

# Width of the series offsets (permil) when no error model gives one.
_DEFAULT_SERIES_SD = 1.5


def _box_choices(boxes) -> tuple | None:
    """``report_boxes`` as a tuple of positions, names and (name, hemisphere) pairs."""
    if boxes is None:
        return None
    if isinstance(boxes, str):
        raise TypeError(f"report_boxes must be a list; got the string {boxes!r}.")
    if not np.iterable(boxes):
        raise TypeError(f"report_boxes must be a list, such as [{boxes!r}]; got {boxes!r}.")
    chosen = []
    for box in boxes:
        pair = isinstance(box, (tuple, list)) and [type(part) for part in box] == [str, str]
        if isinstance(box, str) or pair:
            chosen.append(tuple(box) if pair else box)
        elif isinstance(box, (bool, np.bool_)) or not hasattr(box, "__index__"):
            raise TypeError(f"report_boxes takes positions, names or pairs; got {box!r}.")
        else:
            chosen.append(index(box))
    return tuple(chosen)


def _length_scales(kernel) -> list[str]:
    """Each part of a kernel that has a length scale, such as ``"Matern32 5.0 yr"``."""
    parts = [getattr(kernel, a) for a in ("kernel1", "kernel2", "kernel") if hasattr(kernel, a)]
    if parts:
        return [found for part in parts for found in _length_scales(part)]
    scale = _concrete(getattr(kernel, "scale", None))
    if scale is None or scale.dtype.kind not in "iuf":
        return []
    return [f"{type(kernel).__name__} {scale} yr"]


def _check_finite(kernel: tgk.Kernel, caller: str, *results: jax.Array) -> None:
    """Refuse a result that is not finite. Under ``jax.jit`` it cannot be looked at."""
    known = [_concrete(result) for result in results]
    if any(value is not None and not np.all(np.isfinite(value)) for value in known):
        raise ValueError(
            f"{caller} gave a result that is not finite. The kernel's length scales are "
            f"{', '.join(_length_scales(kernel)) or 'unknown'}; very short ones cause this "
            "(below about 0.13 yr for Matern52 and 0.013 yr for Matern32). Otherwise look "
            "for non-finite values in the model and error parameters."
        )


def _check_edges(dataset: Dataset, step_years: float, edges) -> tuple[float, ...] | None:
    """``report_edges`` as increasing years that fall on time steps."""
    if edges is None:
        return None
    known = _concrete(edges)
    if known is not None and (known.dtype.kind not in "iuf" or not np.all(np.isfinite(known))):
        raise ValueError(f"report_edges must be finite numbers of years; got {edges!r}.")
    if known is None or known.ndim != 1 or known.size < 2 or not np.all(np.diff(known) > 0.0):
        raise ValueError("report_edges must be at least two years, in increasing order.")
    windows = _kalman._dataset_ragged_windows(dataset)
    first = windows.starts_flat.min()
    steps = (known - first) / step_years
    off = np.abs(steps - np.round(steps)) > _kalman._AUTO_DT_GRID_RTOL
    if np.any(off):
        every = np.concatenate([windows.starts_flat, windows.ends_flat, known])
        try:
            best = _kalman._resolve_auto_step_dt(
                _kalman._RaggedWindows(every, every, np.ones_like(every), np.array([every.size]))
            )
            advice = f" The largest step that fits the measurements and report_edges is {best} yr."
        except ValueError:
            advice = ""
        nearest = round(float(first + step_years * np.round(steps[off][0])), 4)
        raise ValueError(
            f"Each of report_edges must be {first} plus a whole number of steps of "
            f"{step_years} yr; {known[off][0]} is not (the nearest year that is: {nearest})."
            + advice
        )
    return tuple(map(float, known))


class _Fixed:
    """The dataset and time steps. ``jax.jit`` treats them as constants, not as arguments."""

    def __init__(self, dataset: Dataset, schedule: _kalman._CompressedKalmanSchedule) -> None:
        self.dataset = dataset
        self.schedule = schedule


class ReconstructionSetup(zdx.Base):
    """The measurements and time step of a production reconstruction.

    Build it once and reuse it while the kernel or the model changes. It works
    out the time steps once, which saves repeating that for every trial.

    Parameters
    ----------
    dataset : Dataset
        The measurements (permil), with their growing seasons.
    step_years : float
        Time step in years. Every growing season must start and end on a step,
        counted from the earliest one. For example, seasons given in whole
        months need ``1 / 12`` or a fraction of it.
    level_prior_sd : float, default 200.0
        How far (permil, one standard deviation) the common baseline of the
        measurements may sit from that of the model.
    extra_terms : LinearMarginal, optional
        Further effects to allow for, one column per effect and one row per
        measurement, each with its own prior mean and width. An example is the
        response to an event of unknown size.
    report_boxes : sequence of int, str or (str, str), optional
        Reservoirs whose 14C :func:`reconstruct_production` reports, as positions
        in ``model.cbm.topology.box_names`` (from 0), as names that occur only once
        there, or as (name, hemisphere) pairs such as
        ``("Troposphere", "north")``. By default the troposphere of each hemisphere.
    report_edges : array, optional
        Years that bound consecutive blocks, such as ``[760.0, 780.0, 800.0]``:
        :func:`reconstruct_production` then also returns the average production
        of each block and their covariance. Each year must fall on a time step.
        The blocks may reach beyond the measurements, and the reconstruction then
        covers them too.

    Raises
    ------
    ValueError
        If a season starts or ends between two steps (the message names the
        largest step that fits), ``extra_terms`` has the wrong number of rows, or
        ``report_edges`` are not increasing years on time steps.
    TypeError
        If ``report_boxes`` is a single string or holds anything but the above.
    """

    fixed: _Fixed = eqx.field(static=True)
    d14c: jax.Array
    rows: jax.Array
    extra_terms: LinearMarginal | None
    level_prior_sd: jax.Array
    step_years: float = eqx.field(static=True)
    report_boxes: tuple | None = eqx.field(static=True)
    report_edges: tuple[float, ...] | None = eqx.field(static=True)

    def __init__(
        self,
        dataset: Dataset,
        step_years: float,
        level_prior_sd: float = 200.0,
        extra_terms: LinearMarginal | None = None,
        report_boxes: tuple | None = None,
        report_edges: ArrayLike | None = None,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError("ReconstructionSetup needs a Dataset; pass Dataset([series]).")
        step = _concrete(step_years)
        if step is None or step.ndim != 0 or not (np.isfinite(step) and step > 0.0):
            raise ValueError(
                f"step_years must be a number of years greater than zero; got {step_years}."
            )
        self.step_years = float(step)
        self.level_prior_sd = jnp.asarray(level_prior_sd, dtype=jnp.float64)
        known = _concrete(self.level_prior_sd)
        if known is not None and not (np.isfinite(known) and known > 0.0):
            raise ValueError(f"level_prior_sd must be greater than zero; got {level_prior_sd}.")
        if extra_terms is not None and (
            not isinstance(extra_terms, LinearMarginal)
            or extra_terms.design.shape[0] != dataset.n_obs
        ):
            raise ValueError(
                f"extra_terms must be a LinearMarginal with one row per measurement "
                f"({dataset.n_obs})."
            )
        design = None if extra_terms is None else _concrete(extra_terms.design)
        if design is not None and not np.all(np.isfinite(design)):
            raise ValueError("The extra_terms design must be finite.")
        self.report_boxes = _box_choices(report_boxes)
        self.d14c = dataset.d14c_flat
        self.extra_terms = extra_terms
        self.rows = jnp.arange(dataset.n_obs)
        schedule = _build_schedule(dataset, self.step_years, np.arange(dataset.n_obs))
        self.fixed = _Fixed(dataset, schedule)
        self.report_edges = _check_edges(dataset, self.step_years, report_edges)

    @property
    def dataset(self) -> Dataset:
        """The measurements the setup was built from."""
        return self.fixed.dataset

    def with_d14c(self, values: ArrayLike) -> ReconstructionSetup:
        """Return a copy with new measured values (permil), for example simulated ones.

        The time steps and errors stay as they were: the extra scatter of the
        error model is still scaled by the original measurements.

        Parameters
        ----------
        values : array
            One value per measurement of ``dataset``, shape ``(n_obs,)``.
        """
        new = jnp.asarray(values, dtype=jnp.float64)
        if new.shape != self.d14c.shape:
            raise ValueError(f"values must have shape {self.d14c.shape}; got {new.shape}.")
        known = _concrete(new)
        if known is not None and not np.all(np.isfinite(known)):
            raise ValueError("values must all be finite.")
        return eqx.tree_at(lambda s: s.d14c, self, new)

    def with_used(self, mask: ArrayLike) -> ReconstructionSetup:
        """Return a copy that uses only some of the measurements.

        Use it, for example, to leave one laboratory out. The result is the same
        as for a dataset without those measurements.

        Parameters
        ----------
        mask : array of bool
            ``True`` for each measurement of ``dataset`` to use, shape
            ``(n_obs,)``. It replaces any earlier choice and cannot be traced.
        """
        known = _concrete(mask)
        if known is None or known.dtype != bool or known.shape != self.d14c.shape:
            raise ValueError(f"mask must be a boolean array of shape {self.d14c.shape}.")
        if not known.any():
            raise ValueError("mask leaves no measurements.")
        rows = np.flatnonzero(known)
        schedule = _build_schedule(self.dataset, self.step_years, rows)
        chosen = eqx.tree_at(lambda s: s.rows, self, jnp.asarray(rows))
        object.__setattr__(chosen, "fixed", _Fixed(self.dataset, schedule))
        return chosen


def _box_labels(dataset: Dataset) -> list[tuple[str, str]]:
    """The distinct ``(hemisphere, box name)`` of the series, in order of appearance."""
    return list(dict.fromkeys((s.hemisphere, s.box_name) for s in dataset.series))


def _build_schedule(
    dataset: Dataset,
    step_years: float,
    rows: np.ndarray,
    dense: bool = False,
    cover: tuple[float, ...] = (),
) -> _kalman._CompressedKalmanSchedule:
    """Time steps of the measurements ``rows``, with one readout channel per box label.

    Which box each label is depends on the model, so the readouts and variances
    are left as zeros and filled in by :func:`_prepare`.
    """
    windows = _kalman._dataset_ragged_windows(dataset)
    used = np.isin(np.arange(dataset.n_obs), rows)
    part = np.repeat(used, windows.lengths)
    windows = _kalman._RaggedWindows(
        windows.starts_flat[part],
        windows.ends_flat[part],
        windows.weights_flat[part],
        windows.lengths[used],
    )
    edges = np.concatenate([windows.starts_flat, windows.ends_flat])
    steps = (edges - edges.min()) / step_years
    if np.any(np.abs(steps - np.round(steps)) > _kalman._AUTO_DT_GRID_RTOL):
        best = _largest_step(dataset, windows, used)
        raise ValueError(
            f"A growing season starts or ends between two steps of {step_years} yr. "
            f"The largest step that fits these measurements is {best} yr."
        )
    labels = _box_labels(dataset)
    per_obs = [labels.index((s.hemisphere, s.box_name)) for s in dataset.series]
    channel = np.repeat(per_obs, [s.n_obs for s in dataset.series])[rows].astype(np.int32)
    zeros = jnp.zeros((rows.size,), dtype=jnp.float64)
    channels = _kalman._ObsChannels(
        jnp.zeros((len(labels), 1)), zeros, channel, jnp.zeros((rows.size, 1))
    )
    return _kalman._build_compressed_kalman_schedule(
        windows, channels, zeros, step_years, "production_log_likelihood", dense, cover
    )


def _largest_step(dataset: Dataset, windows: _kalman._RaggedWindows, used: np.ndarray) -> float:
    """The largest step on which every window starts and ends, or a message naming the series."""
    try:
        return _kalman._resolve_auto_step_dt(windows)
    except ValueError:
        pass
    series = np.repeat(np.arange(dataset.n_series), [s.n_obs for s in dataset.series])[used]
    part = np.repeat(series, windows.lengths)
    first = windows.starts_flat.min()
    bad = []
    for i, one in enumerate(dataset.series):
        edges = np.r_[first, windows.starts_flat[part == i], windows.ends_flat[part == i]]
        try:
            _kalman._resolve_auto_step_dt(
                _kalman._RaggedWindows(edges, edges, np.ones_like(edges), np.array([edges.size]))
            )
        except ValueError:
            bad.append(one.name)
    named = f"of series {', '.join(map(repr, bad))} " if bad else ""
    raise ValueError(
        f"The growing seasons {named}fit no time step of at least 0.0001 yr; "
        "round their start and end times, for example to whole months."
    )


class _Offsets(NamedTuple):
    """The offsets and extra terms as standard normal weights ``β``.

    ``columns`` ``(n_obs, p)`` says how ``β`` moves each measurement (permil),
    ``mean`` ``(n_obs,)`` is what the extra terms add on average, and the offsets
    themselves are ``prior_mean + transform @ β``.
    """

    columns: jax.Array
    mean: jax.Array
    names: tuple[str, ...]
    prior_mean: jax.Array
    transform: jax.Array


def _offsets_and_terms(
    model: RadiocarbonModel, setup: ReconstructionSetup, ratios: jax.Array
) -> _Offsets:
    """The columns of the common baseline, series and laboratory offsets and extra terms."""
    dataset, errors = setup.dataset, model.error_model
    widths = {"lab_prior_sd": _DEFAULT_SERIES_SD}
    if errors is not None:
        errors.check_dataset(dataset)
        widths = {
            "lab_prior_sd": _DEFAULT_SERIES_SD if errors.series_sd is None else errors.series_sd,
            "laboratory_of_series": errors.lab_of_series,
            "laboratory_sd": errors.lab_sd,
        }
    design, _, sd = hierarchical_offset_design(
        dataset.series_indices,
        n_series=dataset.n_series,
        box_activity_ratios=ratios,
        global_prior_sd=setup.level_prior_sd,
        **widths,
    )
    # The same rule as hierarchical_offset_design: a width known to be zero has no offsets.
    names = ["level"]
    series = [one.name for one in dataset.series]
    # Series sharing a name (the default is "series") are numbered in order.
    series = [
        f"{n} {series[: i + 1].count(n)}" if series.count(n) > 1 else n
        for i, n in enumerate(series)
    ]
    blocks = [("series", series, widths["lab_prior_sd"])]
    if errors is not None:
        blocks.append(("laboratory", errors.lab_names, errors.lab_sd))
    for kind, members, width in blocks:
        known = _concrete(width)
        if known is None or known > 0.0:
            names += [f"{kind}:{member}" for member in members]
    columns, transform = design * sd, jnp.diag(sd)
    mean = jnp.zeros((dataset.n_obs,), dtype=jnp.float64)
    prior_mean = jnp.zeros((sd.shape[0],), dtype=jnp.float64)
    extra = setup.extra_terms
    if extra is not None:
        columns = jnp.concatenate([columns, extra.design @ extra.prior_root], axis=1)
        mean = extra.design @ extra.prior_mean
        names += [f"extra:{i}" for i in range(extra.design.shape[1])]
        prior_mean = jnp.concatenate([prior_mean, extra.prior_mean])
        transform = jax.scipy.linalg.block_diag(transform, extra.prior_root)
    return _Offsets(columns, mean, tuple(names), prior_mean, transform)


def _refuse_gp_production(model: RadiocarbonModel, caller: str) -> None:
    """A ``GPProduction`` in the model adds nothing here, so say so rather than ignore it."""

    def is_gp(part):
        return isinstance(part, GPProduction)

    parts = jax.tree_util.tree_leaves(model.production, is_leaf=is_gp)
    if any(is_gp(p) and p.coefficients is None for p in parts):
        raise ValueError(
            f"model.production holds a GPProduction, which {caller} would "
            "ignore. Pass its kernel as the kernel argument and remove it from the model."
        )


def _check_problem(model: RadiocarbonModel, setup: ReconstructionSetup, caller: str) -> None:
    """Refuse what the Kalman functions of this module cannot do."""
    if not isinstance(setup, ReconstructionSetup):
        raise TypeError(
            f"{caller} needs a ReconstructionSetup as its third argument; "
            "make one with ReconstructionSetup(dataset, step_years)."
        )
    _kalman._require_autonomous(model)
    _refuse_gp_production(model, caller)
    errors = model.error_model
    if errors is not None and errors.student_t_dof is not None and errors.kappa is None:
        raise ValueError(
            f"{caller} has no formula for Student-t errors without kappa; "
            "give ErrorModel(kappa=...)."
        )
    if errors is not None and errors.offset_z is not None:
        raise ValueError(
            f"{caller} averages over the offsets, so it cannot take sampled ones (offset_z)."
        )


class _Problem(NamedTuple):
    """The arrays the filter needs for one model and kernel."""

    schedule: _kalman._CompressedKalmanSchedule
    dynamics: _kalman._KalmanStepDynamics
    sigma_xi_inf: jax.Array
    nuis: _kalman._KalmanNuisanceSpec
    offsets: _Offsets
    block_ends: tuple[jax.Array, int] | None  # where the blocks of report_edges end


def _first_year(setup: ReconstructionSetup) -> float:
    """The start of the reconstruction: of the first season, or an earlier report edge."""
    first = _kalman._dataset_ragged_windows(setup.dataset).starts_flat.min()
    return min((float(first), *(setup.report_edges or ())[:1]))


def _block_nodes(setup: ReconstructionSetup) -> np.ndarray:
    """The time step, counted from the start of the reconstruction, of each report edge."""
    first = _first_year(setup)
    return np.round((np.asarray(setup.report_edges) - first) / setup.step_years).astype(int)


def _add_block_track(
    schedule: _kalman._CompressedKalmanSchedule, h_gp: jax.Array, nodes: np.ndarray
) -> tuple[_kalman._CompressedKalmanSchedule, tuple[jax.Array, int]]:
    """Add a running average of the unknown production, restarted at each block.

    Returns the schedule with one more accumulator track and readout channel, and
    the array saying after which steps the blocks end.
    """
    # Per time step, with one more entry for the padding between chunks.
    keep, rate, marks = np.zeros((3, schedule.n_steps + 1))
    marks -= 1
    for block, (start, end) in enumerate(zip(nodes[:-1], nodes[1:])):
        rate[start:end] = 1.0 / ((end - start) * schedule.step_dt)
        keep[start + 1 : end] = 1.0
        marks[end - 1] = block
    chunks = schedule.chunks
    real = chunks.gap_code.ravel() != _kalman._STEP_PAD
    step = jnp.where(real, jnp.cumsum(real) - 1, schedule.n_steps)
    n_channels, n_boxes = schedule.c_chan.shape
    c_chan = jnp.block(
        [
            [schedule.c_chan, jnp.zeros((n_channels, h_gp.size))],
            [jnp.zeros((1, n_boxes)), h_gp[None, :]],
        ]
    )

    def _extend(old: jax.Array, new: jax.Array) -> jax.Array:
        column = new.astype(old.dtype).reshape((*old.shape[:2], 1))
        return jnp.concatenate([old, column], axis=2)

    chunks = chunks._replace(
        keep_mask=_extend(chunks.keep_mask, jnp.asarray(keep)[step]),
        track_rate=_extend(chunks.track_rate, jnp.asarray(rate)[step]),
        track_chan=_extend(chunks.track_chan, jnp.full(step.shape, n_channels)),
    )
    wider = schedule._replace(n_tracks=schedule.n_tracks + 1, chunks=chunks, c_chan=c_chan)
    ends = jnp.asarray(marks, jnp.int32)[step].reshape(chunks.gap_code.shape)
    return wider, (ends, nodes.size - 1)


def _prepare(
    model: RadiocarbonModel,
    kernel: tgk.Kernel,
    setup: ReconstructionSetup,
    schedule: _kalman._CompressedKalmanSchedule,
    rows: jax.Array,
    blocks: bool = False,
) -> _Problem:
    """Fill the time steps of the measurements ``rows`` with what the model says of them.

    With ``blocks``, the schedule also averages production over ``report_edges``.
    """
    dataset = setup.dataset
    boxes, ratios, y_trop, m_rel = _obs_boxes(model, dataset)
    offsets = _offsets_and_terms(model, setup, ratios)
    resid = setup.d14c - model.predict_d14c(dataset, concat=True) - offsets.mean
    a_mat = model.cbm.matrix_A()
    reps = {(s.hemisphere, s.box_name): s for s in dataset.series}
    channel_boxes = [model._box_index_for_series(reps[label]) for label in _box_labels(dataset)]
    scale = 1000.0 / (y_trop * m_rel[boxes])
    schedule = schedule._replace(
        c_chan=jax.nn.one_hot(jnp.asarray(channel_boxes), a_mat.shape[0], dtype=jnp.float64),
        c_scales=scale[rows],
        c_obs=_build_obs_matrix(
            rows.shape[0], a_mat.shape[0], box_indices=boxes[rows], obs_scale=scale[rows]
        ),
        r_vars=jnp.square(observation_sigma(model.error_model, dataset))[rows],
    )
    ends = None
    if blocks and setup.report_edges is not None:
        h_gp = _kalman._extract_markov_sde(kernel, schedule.caller)[2]
        schedule, ends = _add_block_track(schedule, h_gp, _block_nodes(setup))
    p_nuis = offsets.columns.shape[1]
    nuis = _kalman._KalmanNuisanceSpec(
        p_nuis=p_nuis,
        resid_shifted=resid[rows],
        nuis_u_raw=offsets.columns[rows],
        prior_mean=jnp.zeros((p_nuis,)),
        prior_root=jnp.eye(p_nuis),
    )
    dynamics, sigma_xi_inf = _kalman._prepare_compressed_dynamics(
        a_mat, model.alpha_unit * model.cbm.production_vector(), kernel, schedule
    )
    return _Problem(schedule, dynamics, sigma_xi_inf, nuis, offsets, ends)


def production_log_likelihood(
    model: RadiocarbonModel, kernel: tgk.Kernel, setup: ReconstructionSetup
) -> jax.Array:
    """How well a kernel and a model explain the measurements (log marginal likelihood).

    Production is the model's own ``production`` plus an unknown history drawn
    from ``kernel``. The likelihood averages over that history, over a common
    baseline and over the offsets of each series and laboratory. Larger values
    mean a better explanation, so maximize it, or sample it, to fit the kernel.

    The errors come from ``model.error_model``: quoted errors, extra scatter
    (``tau``, also per laboratory) and Student-t weights (``kappa``), with
    laboratory offsets of width ``lab_sd`` and series offsets of width
    ``series_sd`` (1.5 permil if not set). Without an error model the quoted
    errors and series offsets of 1.5 permil are used.

    It works under ``jax.jit`` (the setup's measurement dates are then built into
    the compiled function), and ``jax.grad`` differentiates it in the
    kernel, ``tau``, the offset widths, ``kappa`` and the priors of the extra
    terms.

    Parameters
    ----------
    model : RadiocarbonModel
        Carbon box model with reservoirs that do not change in time, and any
        known production (a steady level, a spike).
    kernel : tinygp.kernels.Kernel
        A ``tinygp.kernels.quasisep`` kernel, or a sum of them, for the unknown
        production in atoms cm^-2 s^-1, with time in years. Below about 0.013 yr
        for ``Matern32`` and 0.13 yr for ``Matern52`` the calculation breaks
        down: it raises ``ValueError``, or gives NaN under ``jax.jit``.
    setup : ReconstructionSetup
        The measurements and time step.

    Returns
    -------
    jax.Array
        Scalar natural logarithm of the likelihood (nats).

    Raises
    ------
    ValueError
        If the errors are Student-t without ``kappa`` (there is then no formula
        for this likelihood), if the offsets are sampled (``offset_z``; they are
        averaged over here), if the reservoirs change in time, if ``kernel`` is
        not quasiseparable, or if ``model.production`` holds a ``GPProduction``
        without ``coefficients`` (give its kernel as ``kernel`` instead).
        Also if the result is not finite, as with a very short length scale;
        under ``jax.jit`` it is NaN instead.
    TypeError
        If ``setup`` is not a ``ReconstructionSetup``.

    Examples
    --------
    >>> import ticktack as tt
    >>> from tinygp.kernels import quasisep
    >>> rings = tt.TreeRingSeries(
    ...     years=[773.0, 774.0, 775.0], d14c=[-15.0, -14.2, -2.9],
    ...     sigma_d14c=[1.6, 1.5, 1.7], hemisphere="north",
    ...     seasonal_weights="april-september",
    ... )
    >>> setup = tt.ReconstructionSetup(tt.Dataset([rings]), step_years=0.25)
    >>> model = tt.RadiocarbonModel(tt.load_preset("Brehm21"), tt.SteadyProduction())
    >>> kernel = quasisep.Matern32(scale=5.0, sigma=0.3)
    >>> float(tt.production_log_likelihood(model, kernel, setup)) < 0.0
    True
    """
    _check_problem(model, setup, "production_log_likelihood")
    problem = _prepare(model, kernel, setup, setup.fixed.schedule, setup.rows)
    value = _kalman._run_compressed_kalman_loglike(
        problem.schedule, problem.dynamics, problem.sigma_xi_inf, problem.nuis
    )
    _check_finite(kernel, "production_log_likelihood", value)
    return value


class ProductionReconstruction(zdx.Base):
    """The production history behind a set of tree rings, with its uncertainties.

    ``T`` is one more than the number of time steps from the start of the first
    growing season to the end of the last (further if ``report_edges`` reach
    beyond them), and each ``_sd`` is one standard deviation.

    Attributes
    ----------
    log_likelihood : jax.Array
        Log marginal likelihood (nats), as from :func:`production_log_likelihood`.
    year : jax.Array
        Astronomical years CE, shape ``(T,)``.
    production_mean, production_sd : jax.Array
        Production rate in atoms cm^-2 s^-1, shape ``(T,)``. It includes the
        level: a common baseline of the measurements is read as a change in
        steady production, counted from the model's own steady rate. Production
        already in the model other than that rate (a spike, say) is not added.
    model_production : jax.Array
        That other production of the model at the same years, shape ``(T,)``.
        ``production_mean + model_production`` is what drives ``d14c_mean``. A
        pulse shorter than a step can fall between the years and not show here.
        The exception is a ``LinearTrend`` with ``switched_on=False``: its
        Delta14C does not follow from its production (see ``LinearTrend``).
    d14c_mean, d14c_sd : jax.Array
        Delta14C of the reported reservoirs (permil), baseline included, shape
        ``(T, boxes)``.
    box_names : tuple of str
        The reservoir of each column of ``d14c_mean``, such as
        ``"Troposphere (south)"``. The order is that of ``report_boxes``, or by
        default the model's, which for Brehm21 puts the south first.
    fitted_mean, fitted_sd : jax.Array
        The true value of each sample including its offsets and extra terms,
        without the quoted error and extra scatter (permil), shape ``(n_obs,)``.
        Measurements left out with ``with_used`` get a prediction.
    offset_names : tuple of str
        ``"level"``, ``"series:..."``, ``"laboratory:..."`` and ``"extra:..."``.
    offset_mean, offset_cov : jax.Array
        The offsets (permil) and the extra terms (their own units), shapes
        ``(p,)`` and ``(p, p)``.
    block_mean, block_cov : jax.Array or None
        If the setup has ``report_edges``: the average of production over each
        block between them (atoms cm^-2 s^-1, level included, the model's other
        production left out as in ``production_mean``), shape ``(K,)``, and the
        covariance of those averages (its square), ``(K, K)``. Blocks of equal
        length average exactly into longer ones: the mean of five 20 yr blocks
        is the 100 yr mean. ``None`` without ``report_edges``.
    """

    log_likelihood: jax.Array
    year: jax.Array
    production_mean: jax.Array
    production_sd: jax.Array
    model_production: jax.Array
    d14c_mean: jax.Array
    d14c_sd: jax.Array
    box_names: tuple[str, ...] = eqx.field(static=True)
    fitted_mean: jax.Array
    fitted_sd: jax.Array
    offset_names: tuple[str, ...] = eqx.field(static=True)
    offset_mean: jax.Array
    offset_cov: jax.Array
    block_mean: jax.Array | None
    block_cov: jax.Array | None


def _report_boxes(model: RadiocarbonModel, setup: ReconstructionSetup) -> np.ndarray:
    """Numbers of the reservoirs to report, from numbers, names or pairs."""
    chosen = setup.report_boxes
    if chosen is None:
        chosen = model.cbm.topology.trop_box_indices
    try:
        boxes = [
            model.cbm.box_index(b) if isinstance(b, str)
            else model.cbm.box_index(*b) if isinstance(b, tuple) else int(b)
            for b in chosen
        ]
    except (KeyError, ValueError) as bad:
        raise ValueError(
            f'report_boxes: {bad.args[0]} A box in both hemispheres is given as a pair, '
            'such as ("Troposphere", "north").'
        ) from None
    n_boxes = model.cbm.production_vector().shape[0]
    if not boxes or not all(0 <= b < n_boxes for b in boxes):
        raise ValueError(f"report_boxes must be box names or numbers below {n_boxes}; got {chosen}.")
    return np.array(boxes)


def _model_rates(model: RadiocarbonModel, year: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The model's steady production rate, and its other production at ``year``."""
    steady, other = model.q_std, jnp.zeros_like(year)
    for term in _unpack_terms(model.production):
        if isinstance(term, SteadyProduction):
            steady = steady + (term.rate - model.q_std)
        else:
            other = other + term.delta_q(year, q_std=model.q_std)
    return steady, other


def _smoothing_problem(
    model: RadiocarbonModel, kernel: tgk.Kernel, setup: ReconstructionSetup, caller: str
) -> tuple[_Problem, jax.Array]:
    """Every time step and measurement for the smoother, and which measurements it takes in."""
    _check_problem(model, setup, caller)
    every = np.arange(setup.dataset.n_obs)
    blocks = caller == "reconstruct_production"  # the only result with block averages
    cover = (setup.report_edges or ()) if blocks else ()
    schedule = _build_schedule(setup.dataset, setup.step_years, every, dense=True, cover=cover)
    schedule = schedule._replace(caller=caller)
    problem = _prepare(model, kernel, setup, schedule, jnp.asarray(every), blocks)
    return problem, jnp.zeros((every.size,), dtype=bool).at[setup.rows].set(True)


class BackgroundWeights(zdx.Base):
    """The inverse covariance of the measurements, applied to some columns.

    Attributes
    ----------
    weights : jax.Array
        ``C⁻¹ × columns`` (permil^-2 times the units of ``columns``), shape
        ``(n_obs, k)``.
    diagonal : jax.Array
        The diagonal of ``C⁻¹`` (permil^-2), shape ``(n_obs,)``.
    """

    weights: jax.Array
    diagonal: jax.Array


def background_weights(
    model: RadiocarbonModel, kernel: tgk.Kernel, setup: ReconstructionSetup, columns: ArrayLike
) -> BackgroundWeights:
    """Weigh patterns of Delta14C against everything else that moves the measurements.

    ``C`` is the covariance of the measurements (permil^2) from the unknown
    production drawn from ``kernel``, the common baseline, the series and
    laboratory offsets, any extra terms and the errors. The function returns
    ``C⁻¹ × columns`` without ever forming ``C``.

    To search for an event, give one column ``h`` per trial date: the Delta14C
    that the event would add to each sample, which is ``model.predict_d14c``
    with the event minus without it. Let ``d`` be the measured values minus
    ``model.predict_d14c``, and also minus
    ``extra_terms.design @ extra_terms.prior_mean`` if the setup has extra
    terms. With ``w`` the weights of the column, ``w @ d / sqrt(h @ w)`` is the
    score in standard deviations, and ``w @ d / (h @ w)`` is the best size of the
    event, in multiples of the one used to make ``h``.

    Measurements left out with ``with_used`` get zero weight and zero diagonal.

    Parameters
    ----------
    model : RadiocarbonModel
        As for :func:`production_log_likelihood`.
    kernel : tinygp.kernels.Kernel
        As for :func:`production_log_likelihood`.
    setup : ReconstructionSetup
        The measurements and time step. Its measured values are not used.
    columns : array
        One row per measurement of ``setup.dataset``, shape ``(n_obs, k)``.

    Returns
    -------
    BackgroundWeights
        The weights and the diagonal of ``C⁻¹``.

    Raises
    ------
    ValueError, TypeError
        As :func:`production_log_likelihood`, or if ``columns`` does not have
        one row per measurement or is not finite.

    Examples
    --------
    >>> import ticktack as tt
    >>> import numpy as np
    >>> from tinygp.kernels import quasisep
    >>> rings = tt.TreeRingSeries(
    ...     years=[773.0, 774.0, 775.0], d14c=[-15.0, -14.2, -2.9],
    ...     sigma_d14c=[1.6, 1.5, 1.7], hemisphere="north",
    ...     seasonal_weights="april-september",
    ... )
    >>> setup = tt.ReconstructionSetup(tt.Dataset([rings]), step_years=0.25)
    >>> model = tt.RadiocarbonModel(tt.load_preset("Brehm21"), tt.SteadyProduction())
    >>> kernel = quasisep.Matern32(scale=5.0, sigma=0.3)
    >>> event = tt.ProductionSum(steady=tt.SteadyProduction(), spike=tt.MiyakeSpike(775.0))
    >>> with_event = tt.RadiocarbonModel(model.cbm, event)
    >>> quiet = model.predict_d14c(setup.dataset, concat=True)
    >>> h = with_event.predict_d14c(setup.dataset, concat=True) - quiet
    >>> w = tt.background_weights(model, kernel, setup, h[:, None]).weights[:, 0]
    >>> d = setup.dataset.d14c_flat - quiet
    >>> score = w @ d / np.sqrt(h @ w)  # standard deviations
    >>> size = w @ d / (h @ w)  # 1.0 would be exactly this spike
    >>> bool(np.isfinite(score) and np.isfinite(size))
    True
    """
    problem, used = _smoothing_problem(model, kernel, setup, "background_weights")
    values = jnp.asarray(columns, dtype=jnp.float64)
    n_obs = used.shape[0]
    if values.ndim != 2 or values.shape[0] != n_obs or values.shape[1] == 0:
        raise ValueError(f"columns must have shape ({n_obs}, k); got {values.shape}.")
    known = _concrete(values)
    if known is not None and not np.all(np.isfinite(known)):
        raise ValueError("columns must all be finite.")
    nuis, schedule = problem.nuis, problem.schedule
    k = values.shape[1]
    nuis = nuis._replace(
        p_nuis=nuis.p_nuis + k,
        resid_shifted=jnp.zeros((n_obs,)),
        nuis_u_raw=jnp.concatenate([nuis.nuis_u_raw, values], axis=1),
        prior_mean=jnp.zeros((nuis.p_nuis + k,)),
        prior_root=jnp.eye(nuis.p_nuis + k),
    )
    # No reported rows are wanted, only the values at the measurements.
    width = schedule.n_tracks + problem.sigma_xi_inf.shape[0]
    result = _kalman._run_compressed_smoother(
        schedule, problem.dynamics, problem.sigma_xi_inf, nuis, used,
        (jnp.zeros((1, width)), jnp.zeros((1, nuis.p_nuis))), n_columns=k,
    )
    # With data v and noise variance D: C⁻¹v = (v − E[signal | v]) / D, and the
    # diagonal of C⁻¹ is (D − Var[signal | v]) / D².
    noise = schedule.r_vars
    weights = jnp.where(used[:, None], -result.obs_mean / noise[:, None], 0.0)
    diagonal = jnp.where(used, (noise - result.obs_var) / noise**2, 0.0)
    _check_finite(kernel, "background_weights", weights, diagonal)
    return BackgroundWeights(weights=weights, diagonal=diagonal)


def reconstruct_production(
    model: RadiocarbonModel, kernel: tgk.Kernel, setup: ReconstructionSetup
) -> ProductionReconstruction:
    """The production history that the measurements imply, with its uncertainties.

    It takes the same arguments as :func:`production_log_likelihood` and makes
    the same assumptions; fit the kernel with that function first. Every result
    is for one time, given all the measurements, and averages over the common
    baseline and the offsets. The uncertainties take the kernel, the error
    widths and the carbon model as exact.

    The work is split into stretches of time steps, so that the memory needed
    grows only slowly with the length of the record. It works under ``jax.jit``.

    Parameters
    ----------
    model : RadiocarbonModel
        Carbon box model with reservoirs that do not change in time, and any
        known production (a steady level, a spike).
    kernel : tinygp.kernels.Kernel
        A ``tinygp.kernels.quasisep`` kernel, or a sum of them, for the unknown
        production in atoms cm^-2 s^-1, with time in years. The same limits on
        length scales apply as for :func:`production_log_likelihood`.
    setup : ReconstructionSetup
        The measurements, time step and reservoirs to report.

    Returns
    -------
    ProductionReconstruction
        Production, reservoir Delta14C, fitted values and offsets.

    Raises
    ------
    ValueError, TypeError
        As :func:`production_log_likelihood`.

    Examples
    --------
    >>> import ticktack as tt
    >>> from tinygp.kernels import quasisep
    >>> rings = tt.TreeRingSeries(
    ...     years=[773.0, 774.0, 775.0], d14c=[-15.0, -14.2, -2.9],
    ...     sigma_d14c=[1.6, 1.5, 1.7], hemisphere="north",
    ...     seasonal_weights="april-september",
    ... )
    >>> setup = tt.ReconstructionSetup(tt.Dataset([rings]), step_years=0.25)
    >>> model = tt.RadiocarbonModel(tt.load_preset("Brehm21"), tt.SteadyProduction())
    >>> kernel = quasisep.Matern32(scale=5.0, sigma=0.3)
    >>> history = tt.reconstruct_production(model, kernel, setup)
    >>> history.year.shape == history.production_mean.shape
    True
    >>> history.offset_names
    ('level', 'series:series')
    """
    problem, used = _smoothing_problem(model, kernel, setup, "reconstruct_production")
    offsets, schedule = problem.offsets, problem.schedule

    cbm = model.cbm
    boxes = _report_boxes(model, setup)
    y_ss = model.steady_state()
    y_trop = jnp.sum(y_ss[jnp.asarray(cbm.topology.trop_box_indices)])
    m_rel = cbm.relative_reservoir_masses()[boxes]
    scale, ratio = 1000.0 / (y_trop * m_rel), y_ss[boxes] / (y_trop * m_rel)
    h_gp = _kalman._extract_markov_sde(kernel, "reconstruct_production")[2]
    first_gp = schedule.n_tracks + y_ss.shape[0]
    n_rows = 1 + boxes.size + (setup.report_edges is not None)
    rows_h = jnp.zeros((n_rows, first_gp + h_gp.shape[0]))
    rows_h = rows_h.at[0, first_gp:].set(h_gp)
    rows_h = rows_h.at[1 + np.arange(boxes.size), schedule.n_tracks + boxes].set(scale)
    # The level is the first offset: it shifts production and every reservoir.
    level = jnp.concatenate([model.q_std.reshape(1) / 1000.0, ratio]) * setup.level_prior_sd
    rows_b = jnp.zeros((n_rows, offsets.columns.shape[1])).at[: 1 + boxes.size, 0].set(level)
    if setup.report_edges is not None:
        # The last row reads the block average, which the level shifts like production.
        rows_h = rows_h.at[-1, schedule.n_tracks - 1].set(1.0)
        rows_b = rows_b.at[-1, 0].set(level[0])

    result = _kalman._run_compressed_smoother(
        schedule, problem.dynamics, problem.sigma_xi_inf, problem.nuis, used, (rows_h, rows_b),
        blocks=problem.block_ends,
    )
    _check_finite(
        kernel, "reconstruct_production", result.loglike, result.node_mean, result.node_var
    )
    year = jnp.asarray(_first_year(setup) + setup.step_years * np.arange(schedule.n_steps + 1))
    known = model.solver.solve_trajectory(
        cbm, model.production, year, q_std=model.q_std, alpha_unit=model.alpha_unit
    )
    sd = jnp.sqrt(result.node_var)
    steady, other = _model_rates(model, year)
    named = list(zip(cbm.topology.box_names, cbm.topology.hemispheres))
    block_mean = block_cov = None
    if setup.report_edges is not None:
        block_mean = steady + result.node_mean[_block_nodes(setup)[1:], -1]
        block_cov = result.block_cov
    return ProductionReconstruction(
        log_likelihood=result.loglike,
        year=year,
        production_mean=steady + result.node_mean[:, 0],
        production_sd=sd[:, 0],
        model_production=other,
        d14c_mean=known[:, boxes] * scale - 1000.0 + result.node_mean[:, 1 : 1 + boxes.size],
        d14c_sd=sd[:, 1 : 1 + boxes.size],
        box_names=tuple(n if h == "none" else f"{n} ({h})" for n, h in (named[b] for b in boxes)),
        fitted_mean=setup.d14c - problem.nuis.resid_shifted + result.obs_mean,
        fitted_sd=jnp.sqrt(result.obs_var),
        offset_names=offsets.names,
        offset_mean=offsets.prior_mean + offsets.transform @ result.offset_mean,
        offset_cov=offsets.transform @ result.offset_cov @ offsets.transform.T,
        block_mean=block_mean,
        block_cov=block_cov,
    )
