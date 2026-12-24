"""Reconstruct radiocarbon production from tree rings.

Tree rings record 14C after the carbon cycle has smoothed it. Treating the
production rate as a Gaussian process in time, a Kalman filter works through the
measurements in order and infers that history from them.

:class:`ReconstructionSetup` holds what stays fixed while parameters change (the
measurements and the time step), and :func:`production_log_likelihood` says how
well a kernel and a model explain the measurements.
"""

from __future__ import annotations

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

__all__ = ["ReconstructionSetup", "production_log_likelihood"]

# Width of the series offsets (permil) when no error model gives one.
_DEFAULT_SERIES_SD = 1.5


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

    Raises
    ------
    ValueError
        If a season starts or ends between two steps (the message names the
        largest step that fits), or ``extra_terms`` has the wrong number of rows.
    """

    dataset: Dataset
    d14c: jax.Array
    rows: jax.Array
    schedule: _kalman._CompressedKalmanSchedule
    extra_terms: LinearMarginal | None
    level_prior_sd: jax.Array
    step_years: float = eqx.field(static=True)

    def __init__(
        self,
        dataset: Dataset,
        step_years: float,
        level_prior_sd: float = 200.0,
        extra_terms: LinearMarginal | None = None,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError("ReconstructionSetup needs a Dataset; pass Dataset([series]).")
        self.step_years = _kalman._validate_scalar_step_dt(step_years)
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
        self.dataset = dataset
        self.d14c = dataset.d14c_flat
        self.extra_terms = extra_terms
        self.rows = jnp.arange(dataset.n_obs)
        self.schedule = _build_schedule(dataset, self.step_years, np.arange(dataset.n_obs))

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
        return eqx.tree_at(lambda s: (s.rows, s.schedule), self, (jnp.asarray(rows), schedule))


def _box_labels(dataset: Dataset) -> list[tuple[str, str]]:
    """The distinct ``(hemisphere, box name)`` of the series, in order of appearance."""
    return list(dict.fromkeys((s.hemisphere, s.box_name) for s in dataset.series))


def _build_schedule(
    dataset: Dataset, step_years: float, rows: np.ndarray
) -> _kalman._CompressedKalmanSchedule:
    """Time steps of the measurements ``rows``, with one readout channel per box label.

    Which box each label is depends on the model, so the readouts and variances
    are left as zeros and filled in by :func:`production_log_likelihood`.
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
        best = _kalman._resolve_auto_step_dt(windows)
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
        windows, channels, zeros, step_years, "production_log_likelihood"
    )


def _offsets_and_terms(
    model: RadiocarbonModel, setup: ReconstructionSetup, ratios: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Offset and extra-term columns, each times its prior width, and their prior mean.

    Returns ``(columns, mean)``: ``columns`` has shape ``(n_obs, p)`` in permil,
    and ``mean`` is what the extra terms add to the prediction on average.
    """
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
    columns = design * sd
    mean = jnp.zeros((dataset.n_obs,), dtype=jnp.float64)
    extra = setup.extra_terms
    if extra is not None:
        columns = jnp.concatenate([columns, extra.design @ extra.prior_root], axis=1)
        mean = extra.design @ extra.prior_mean
    return columns, mean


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

    It works under ``jax.jit``, and ``jax.grad`` differentiates it in the
    kernel, ``tau``, the offset widths, ``kappa`` and the priors of the extra
    terms.

    Parameters
    ----------
    model : RadiocarbonModel
        Carbon box model with reservoirs that do not change in time, and any
        known production (a steady level, a spike).
    kernel : tinygp.kernels.Kernel
        A ``tinygp.kernels.quasisep`` kernel, or a sum of them, for the unknown
        production in atoms cm^-2 s^-1, with time in years.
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
        averaged over here), if the reservoirs change in time, or if ``kernel``
        is not quasiseparable.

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
    _kalman._require_autonomous(model)
    errors = model.error_model
    if errors is not None and errors.student_t_dof is not None and errors.kappa is None:
        raise ValueError(
            "production_log_likelihood has no formula for Student-t errors without kappa; "
            "give ErrorModel(kappa=...)."
        )
    if errors is not None and errors.offset_z is not None:
        raise ValueError(
            "production_log_likelihood averages over the offsets, so it cannot take "
            "sampled ones (offset_z)."
        )
    dataset, rows = setup.dataset, setup.rows
    boxes, ratios, y_trop, m_rel = _obs_boxes(model, dataset)
    columns, mean = _offsets_and_terms(model, setup, ratios)
    resid = setup.d14c - model.predict_d14c(dataset, concat=True) - mean
    a_mat = model.cbm.matrix_A()
    reps = {(s.hemisphere, s.box_name): s for s in dataset.series}
    channel_boxes = [model._box_index_for_series(reps[label]) for label in _box_labels(dataset)]
    scale = 1000.0 / (y_trop * m_rel[boxes])
    schedule = setup.schedule._replace(
        c_chan=jax.nn.one_hot(jnp.asarray(channel_boxes), a_mat.shape[0], dtype=jnp.float64),
        c_scales=scale[rows],
        c_obs=_build_obs_matrix(
            rows.shape[0], a_mat.shape[0], box_indices=boxes[rows], obs_scale=scale[rows]
        ),
        r_vars=jnp.square(observation_sigma(errors, dataset))[rows],
    )
    nuis = _kalman._KalmanNuisanceSpec(
        p_nuis=columns.shape[1],
        resid_shifted=resid[rows],
        nuis_u_raw=columns[rows],
        prior_mean=jnp.zeros((columns.shape[1],)),
        prior_root=jnp.eye(columns.shape[1]),
    )
    dynamics, sigma_xi_inf = _kalman._prepare_compressed_dynamics(
        a_mat, model.alpha_unit * model.cbm.production_vector(), kernel, schedule
    )
    return _kalman._run_compressed_kalman_loglike(schedule, dynamics, sigma_xi_inf, nuis)
