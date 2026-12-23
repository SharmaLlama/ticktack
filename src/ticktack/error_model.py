"""Measurement-error model: extra scatter, laboratory and series offsets, heavy tails.

Attach an :class:`ErrorModel` to a :class:`~ticktack.model.RadiocarbonModel` and the
likelihoods in :mod:`ticktack.likelihood` use it:

* **Extra scatter** ``tau``: an independent error on every measurement, on top of the
  quoted one, with a variance ``tau**2 * F14C`` as in IntCal20 (Heaton et al. 2020,
  Radiocarbon 62, 821).
* **Offsets**: one shared by every series from a laboratory, plus one per series.
* **Heavy tails**: Student-t errors in place of Gaussian ones, either with the offsets
  sampled, or with the weights ``kappa`` given (Geweke 1993, J. Appl. Econometrics 8,
  S19): an error that is Gaussian with variance ``s**2 / kappa``, where ``kappa``
  follows a Gamma(dof / 2, dof / 2) distribution, is Student-t with scale ``s``.

Parameters are reached by path, for example ``"error_model.tau"``, so they can be
fitted with :class:`~ticktack.likelihood.ParameterSpace`.
"""

from __future__ import annotations

from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import zodiax as zdx
from jax.typing import ArrayLike

from ._utils import _concrete, _sigma_with_jitter
from .data import Dataset

__all__ = ["ErrorModel"]

# Spread of the laboratory-to-laboratory differences in extra scatter:
# tau_lab = tau * exp(LAB_SCATTER_SPREAD * lab_scatter_z).
LAB_SCATTER_SPREAD = 0.5


def _optional_scalar(value: ArrayLike | None, name: str, *, positive: bool = False):
    """Return ``value`` as a ``float64`` scalar, checking its sign when it is known."""
    if value is None:
        return None
    arr = jnp.asarray(value, dtype=jnp.float64).reshape(())
    known = _concrete(arr)
    if known is not None:
        low_ok = known > 0.0 if positive else known >= 0.0
        if not (np.isfinite(known) and low_ok):
            need = "greater than zero" if positive else "zero or more"
            raise ValueError(f"ErrorModel: {name} must be {need}; got {float(known)}.")
    return arr


def _optional_vector(value: ArrayLike | None):
    return None if value is None else jnp.asarray(value, dtype=jnp.float64).reshape(-1)


def _checked_kappa(kappa: ArrayLike | None, student_t_dof: jax.Array | None):
    """Return the Student-t weights as a vector, checking them when they are known."""
    arr = _optional_vector(kappa)
    if arr is None:
        return None
    if student_t_dof is None:
        raise ValueError("ErrorModel: kappa needs student_t_dof.")
    known = _concrete(arr)
    if known is not None and not np.all(known > 0.0):
        raise ValueError("ErrorModel: every kappa must be greater than zero.")
    return arr


class ErrorModel(zdx.Base):
    """How far the measurements may stray from the model beyond their quoted errors.

    Parameters
    ----------
    laboratories : sequence of str
        The laboratory of each series, in the order of ``dataset.series``. Series with
        the same name share one laboratory offset, so give series whose laboratories
        are unknown different names unless you mean them to share one.
    tau : float
        Extra scatter (dimensionless). It adds ``1000 * tau * sqrt(F14C)`` in permil
        to each quoted error, in quadrature; at 774 CE ``tau = 0.001`` is about 1.1 permil.
    lab_sd : float
        Width of the laboratory offsets (permil). Zero means no laboratory offsets.
    series_sd : float, optional
        Width of the series offsets (permil). If omitted, the
        ``lab_prior_sd`` of :class:`~ticktack.likelihood.LinearMarginalConfig` is used.
    student_t_dof : float, optional
        Degrees of freedom of Student-t measurement errors. If omitted the errors are
        Gaussian. Student-t errors need sampled offsets (``offset_z``).
    lab_scatter_z : array, optional
        One number per laboratory (in order of first appearance) that lets each have
        its own extra scatter, ``tau * exp(0.5 * z)``; give each a standard normal prior.
    offset_z : array, optional
        Sampled offsets, each in units of its prior width, in the order: common
        baseline, one per series, one per laboratory. Give each a standard normal
        prior. Use :meth:`with_sampled_offsets` to make a starting point.
    kappa : array, optional
        One weight per measurement for Student-t errors. Given ``kappa`` the errors are
        Gaussian, so the offsets can be integrated out. The likelihood is then
        conditional on ``kappa`` (its prior is not included): alternate
        :meth:`draw_kappa` with draws of the offsets to sample the Student-t posterior.
        A single fixed estimate of ``kappa`` must not be used to compare models.
    """

    tau: jax.Array
    lab_sd: jax.Array
    series_sd: jax.Array | None
    student_t_dof: jax.Array | None
    lab_scatter_z: jax.Array | None
    offset_z: jax.Array | None
    kappa: jax.Array | None
    laboratories: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        laboratories: Sequence[str],
        *,
        tau: ArrayLike = 0.0,
        lab_sd: ArrayLike = 0.0,
        series_sd: ArrayLike | None = None,
        student_t_dof: ArrayLike | None = None,
        lab_scatter_z: ArrayLike | None = None,
        offset_z: ArrayLike | None = None,
        kappa: ArrayLike | None = None,
    ) -> None:
        if isinstance(laboratories, str):
            raise TypeError("ErrorModel: laboratories must be a list with one name per series.")
        self.laboratories = tuple(str(name) for name in laboratories)
        self.tau = _optional_scalar(tau, "tau")
        self.lab_sd = _optional_scalar(lab_sd, "lab_sd")
        self.series_sd = _optional_scalar(series_sd, "series_sd")
        self.student_t_dof = _optional_scalar(student_t_dof, "student_t_dof", positive=True)
        self.lab_scatter_z = _optional_vector(lab_scatter_z)
        self.offset_z = _optional_vector(offset_z)
        self.kappa = _checked_kappa(kappa, self.student_t_dof)
        for name, vec, size in (
            ("lab_scatter_z", self.lab_scatter_z, self.n_labs),
            ("offset_z", self.offset_z, 1 + len(self.laboratories) + self.n_labs),
        ):
            if vec is not None and vec.shape[0] != size:
                raise ValueError(f"ErrorModel: {name} must have length {size}; got {vec.shape[0]}.")

    @property
    def lab_names(self) -> tuple[str, ...]:
        """Distinct laboratories, in order of first appearance."""
        return tuple(dict.fromkeys(self.laboratories))

    @property
    def n_labs(self) -> int:
        """Number of distinct laboratories."""
        return len(self.lab_names)

    @property
    def lab_of_series(self) -> np.ndarray:
        """Laboratory number of each series, indexing :attr:`lab_names`.

        A NumPy array: it follows from the names, so it stays known under ``jax.jit``.
        """
        names = self.lab_names
        return np.array([names.index(n) for n in self.laboratories], dtype=np.int32)

    def with_sampled_offsets(self) -> ErrorModel:
        """Return a copy whose offsets are parameters (starting at zero) to be sampled."""
        size = 1 + len(self.laboratories) + self.n_labs
        return eqx.tree_at(
            lambda e: e.offset_z,
            self,
            jnp.zeros((size,), dtype=jnp.float64),
            is_leaf=lambda x: x is None,
        )

    def with_kappa(self, kappa: ArrayLike) -> ErrorModel:
        """Return a copy with the given Student-t weights, one per measurement."""
        return eqx.tree_at(
            lambda e: e.kappa,
            self,
            _checked_kappa(kappa, self.student_t_dof),
            is_leaf=lambda x: x is None,
        )

    def draw_kappa(
        self,
        rng_key: jax.Array,
        dataset: Dataset,
        residuals: ArrayLike,
        sigma_jitter: ArrayLike | None = None,
    ) -> jax.Array:
        """Draw the Student-t weights given what is left over after model and offsets.

        ``residuals`` is data minus model minus a draw of the offsets (permil), one per
        measurement. Each weight is drawn from
        ``Gamma((dof + 1) / 2, rate=(dof + (residual / scale)**2) / 2)``.
        """
        if self.student_t_dof is None:
            raise ValueError("ErrorModel: draw_kappa needs student_t_dof.")
        resid = jnp.asarray(residuals, dtype=jnp.float64).reshape(-1)
        if resid.shape[0] != dataset.n_obs:
            raise ValueError(
                f"draw_kappa got {resid.shape[0]} residuals but the dataset has "
                f"{dataset.n_obs} measurements; give one per measurement."
            )
        scale = _error_scale(self, dataset, sigma_jitter)
        rate = 0.5 * (self.student_t_dof + jnp.square(resid / scale))
        shape = 0.5 * (self.student_t_dof + 1.0)
        return jax.random.gamma(rng_key, shape, resid.shape, dtype=jnp.float64) / rate

    def check_dataset(self, dataset: Dataset) -> None:
        """Raise if ``laboratories`` does not name one laboratory per series."""
        if len(self.laboratories) != dataset.n_series:
            raise ValueError(
                f"ErrorModel names {len(self.laboratories)} laboratories but the dataset has "
                f"{dataset.n_series} series; give one laboratory name per series."
            )
        if self.kappa is not None and self.kappa.shape[0] != dataset.n_obs:
            raise ValueError(
                f"ErrorModel has {self.kappa.shape[0]} kappa values but the dataset has "
                f"{dataset.n_obs} measurements; give one per measurement."
            )


def observation_sigma(
    error_model: ErrorModel | None,
    dataset: Dataset,
    sigma_jitter: ArrayLike | None = None,
) -> jax.Array:
    """Return the error scale of each measurement (permil), shape ``(n_obs,)``.

    This is the quoted error, ``sigma_jitter`` and the extra scatter added in
    quadrature. For Student-t errors it is the scale of the distribution, not its
    standard deviation. Student-t weights ``kappa``, when given, divide it by
    ``sqrt(kappa)``, which makes it the standard deviation of a Gaussian error.
    """
    scale = _error_scale(error_model, dataset, sigma_jitter)
    if error_model is None or error_model.kappa is None:
        return scale
    return scale / jnp.sqrt(error_model.kappa)


def _error_scale(
    error_model: ErrorModel | None, dataset: Dataset, sigma_jitter: ArrayLike | None
) -> jax.Array:
    """The scale before any ``kappa``.

    The extra scatter of a measurement is ``1000 * tau * sqrt(F14C)``, where
    ``F14C = exp((1950 - year) / 8267) * (1 + d14c / 1000)`` is found from the measured
    value and the middle of its growth window as stored (before any timing shift).
    """
    sigma = _sigma_with_jitter(dataset.sigma_flat, sigma_jitter)
    if error_model is None:
        return sigma
    error_model.check_dataset(dataset)
    known_tau = _concrete(error_model.tau)
    if known_tau is not None and known_tau == 0.0:
        return sigma
    tau = error_model.tau
    if error_model.lab_scatter_z is not None:
        per_series = tau * jnp.exp(
            LAB_SCATTER_SPREAD * error_model.lab_scatter_z[error_model.lab_of_series]
        )
        tau = per_series[dataset.series_indices]
    years = jnp.concatenate(
        [0.5 * (s.t_starts + s.t_ends) - s.window_shift for s in dataset.series]
    )
    f14c = jnp.exp((1950.0 - years) / 8267.0) * (1.0 + dataset.d14c_flat / 1000.0)
    return jnp.sqrt(jnp.square(sigma) + jnp.square(tau * 1000.0) * f14c)
