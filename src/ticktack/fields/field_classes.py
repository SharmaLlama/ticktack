"""The unknown production history itself.

``GaussianField`` and ``LogGaussianField`` describe production on a regular grid of
years; the second can never go negative. Both plug into a model like any other
production term.
"""

from __future__ import annotations

import math
import operator
import os
import sys
from typing import Any, Self
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .._utils import _concrete
from ..constants import DEFAULT_Q_STD
from ..production import GriddedProduction, ProductionTerm
from .kernels import (
    MaternSpectrum,
    SpectralKernel,
    _check_positive_concrete,
    _dct2_ortho_matrix,
    _kernel_lengths,
    _log_gaussian_variance_scale,
    _safe_sqrt,
    dct_knot_variance,
    idct2,
)
from .operators import DCTResponseOperator, _compute_template_digest


def _warn_if_subyear_structure(name: str, kernel: SpectralKernel, dt: float) -> None:
    """Warn when the prior asks for structure a uniform knot field cannot represent.

    A knot field is piecewise linear between knots and compared with annual tree-ring
    data, so it cannot resolve variation shorter than one year or the knot spacing ``dt``.
    Skipped when a length is traced (inside ``jit``/``grad``).
    """
    lengths = [_concrete(x) for x in _kernel_lengths(kernel)]
    if not lengths or any(x is None for x in lengths):
        return
    length = float(min(lengths))
    reasons = [r for ok, r in (
        (length < 1.0, "shorter than one year, which annual tree-ring data cannot constrain"),
        (dt > 1.0 and length < dt, f"shorter than the knot spacing ({dt:.3g} yr)"),
    ) if ok]
    if not reasons:
        return
    frame, level = sys._getframe(), 1
    while frame is not None and (
        os.path.dirname(frame.f_code.co_filename) == os.path.dirname(__file__)
        or "/equinox/" in frame.f_code.co_filename
    ):
        frame, level = frame.f_back, level + 1
    warnings.warn(
        f"{name}: correlation length {length:g} yr is {' and '.join(reasons)}, so a knot "
        f"field cannot represent it. Use a length of at least {max(1.0, dt):.3g} yr (raise "
        "length_yr, or raise n_grid to shrink the spacing), or model a sub-annual event such "
        "as a Miyake spike with MiyakeSpike instead of a knot field.",
        UserWarning,
        stacklevel=level,
    )


class _FieldBase(ProductionTerm):
    """Shared base class for standardized DCT-II IFT signal fields."""

    latent: jax.Array
    sigma: jax.Array
    length_yr: jax.Array
    order: jax.Array
    kernel: SpectralKernel | None
    template: jax.Array | None
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    zero_mode: bool = eqx.field(static=True)

    def _init_base_fields(
        self,
        *,
        latent: ArrayLike,
        t_bounds: tuple[float, float],
        sigma: ArrayLike,
        length_yr: ArrayLike,
        order: ArrayLike,
        kernel: SpectralKernel | None,
        zero_mode: bool,
        template: ArrayLike | None,
    ) -> None:
        """Validate and assign common signal-field attributes during subclass ``__init__``."""
        z = jnp.asarray(latent, dtype=jnp.float64)
        if z.ndim != 1 or z.shape[0] < 2:
            raise ValueError(
                f"{type(self).__name__} latent must be 1D with length >= 2, got shape {z.shape}."
            )
        t_start, t_end = t_bounds
        t0, t1 = float(t_start), float(t_end)
        if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
            raise ValueError(f"Expected finite t_end > t_start, got [{t_start}, {t_end}].")
        _check_positive_concrete("sigma", sigma, allow_zero=True)
        _check_positive_concrete("length_yr", length_yr)
        if kernel is not None and not isinstance(kernel, SpectralKernel):
            raise TypeError(f"kernel must be a SpectralKernel or None, got {type(kernel)!r}.")
        tmpl = None if template is None else jnp.asarray(template, dtype=jnp.float64)
        if tmpl is not None and tmpl.shape != z.shape:
            raise ValueError(f"template shape {tmpl.shape} must match latent shape {z.shape}.")
        self.latent = z
        self.t_start = t0
        self.t_end = t1
        self.sigma = jnp.asarray(sigma, dtype=jnp.float64).reshape(())
        self.length_yr = jnp.asarray(length_yr, dtype=jnp.float64).reshape(())
        self.order = jnp.asarray(order, dtype=jnp.float64).reshape(())
        self.kernel = kernel
        self.zero_mode = bool(zero_mode)
        self.template = tmpl
        _warn_if_subyear_structure(
            type(self).__name__, self.effective_kernel, (t1 - t0) / float(z.shape[0] - 1)
        )

    @classmethod
    def zeros(
        cls,
        t_start: float,
        t_end: float,
        *,
        n_grid: int = 128,
        kernel: SpectralKernel | None = None,
        sigma: ArrayLike = 0.3,
        length_yr: ArrayLike = 5.0,
        **kwargs: Any,
    ) -> Self:
        """Construct a zero-initialized standardized field on ``[t_start, t_end]``.

        Eliminates ``jnp.zeros(n_grid)`` boilerplate while preserving subclass defaults
        (``zero_mode=False`` on :class:`GaussianField`; ``zero_mode=True`` and
        ``ito_corrected=True`` on :class:`LogGaussianField`).

        Parameters
        ----------
        t_start, t_end : float
            Uniform DCT-II grid bounds in years (yr), with ``t_end > t_start``.
        n_grid : int, optional
            Number of uniform DCT-II knots (must be an integer ``>= 2``, default ``128``).
        kernel : SpectralKernel, optional
            Explicit spectral prior kernel; defaults to a :class:`MaternSpectrum`
            constructed from ``sigma``, ``length_yr``, ``order``, and ``zero_mode``.
        sigma : ArrayLike, optional
            Prior marginal standard deviation (``atoms cm^-2 s^-1`` for
            :class:`GaussianField`, dimensionless log-amplitude for
            :class:`LogGaussianField`; default ``0.3``).
        length_yr : ArrayLike, optional
            Prior correlation length scale in years (yr; default ``5.0``).
        **kwargs : Any
            Additional keyword arguments forwarded to the subclass constructor
            (e.g. ``order``, ``zero_mode``, ``template``, ``q_mean``,
            ``mean_floor``, ``ito_corrected``).

        Returns
        -------
        Self
            Zero-latent field instance of ``cls``.

        Examples
        --------
        >>> gf = GaussianField.zeros(760.0, 800.0, n_grid=64, sigma=0.4)
        >>> lgf = LogGaussianField.zeros(760.0, 800.0, n_grid=64, q_mean=1.8)
        """
        if isinstance(n_grid, bool):
            raise TypeError(f"n_grid must be an integer >= 2, got {n_grid!r}.")
        n_g = operator.index(n_grid)
        if n_g < 2:
            raise ValueError(f"n_grid must be >= 2, got {n_grid}.")
        z0 = jnp.zeros(n_g, dtype=jnp.float64)
        return cls(
            z0,
            t_start,
            t_end,
            sigma=sigma,
            length_yr=length_yr,
            kernel=kernel,
            **kwargs,
        )

    @classmethod
    def from_operator(
        cls,
        op: DCTResponseOperator,
        *,
        kernel: SpectralKernel | None = None,
        sigma: ArrayLike = 0.3,
        length_yr: ArrayLike = 5.0,
        **kwargs: Any,
    ) -> Self:
        """Construct a zero-initialized field aligned with a precomputed DCT operator grid.

        Reads ``(op.t_start, op.t_end, op.n_grid)`` from ``op`` and delegates grid and
        ``template_digest`` compatibility checks to ``field._validate_operator(op)``.

        Parameters
        ----------
        op : DCTResponseOperator
            Precomputed DCT-II response operator supplying ``t_start`` (yr),
            ``t_end`` (yr), and ``n_grid``.
        kernel : SpectralKernel, optional
            Explicit spectral prior kernel (overrides ``sigma`` / ``length_yr``).
        sigma : ArrayLike, optional
            Prior marginal standard deviation (``atoms cm^-2 s^-1`` for
            :class:`GaussianField`, dimensionless log-amplitude for
            :class:`LogGaussianField`; default ``0.3``).
        length_yr : ArrayLike, optional
            Prior correlation length scale in years (yr; default ``5.0``).
        **kwargs : Any
            Additional keyword arguments forwarded to :meth:`zeros` and ``cls``
            (e.g. ``order``, ``zero_mode``, ``template``, ``q_mean``,
            ``ito_corrected``).

        Returns
        -------
        Self
            Zero-latent field instance of ``cls`` on ``op``'s grid.

        Examples
        --------
        >>> field = GaussianField.from_operator(op, kernel=MaternSpectrum(sigma=0.3))
        >>> log_field = LogGaussianField.from_operator(op, q_mean=1.8)
        """
        if not isinstance(op, DCTResponseOperator):
            raise TypeError(f"op must be a DCTResponseOperator, got {type(op)!r}.")
        field = cls.zeros(
            op.t_start,
            op.t_end,
            n_grid=op.n_grid,
            kernel=kernel,
            sigma=sigma,
            length_yr=length_yr,
            **kwargs,
        )
        field._validate_operator(op)
        return field

    @property
    def n_grid(self) -> int:
        """Number of uniform DCT-II grid knots."""
        return int(self.latent.shape[0])

    @property
    def dt(self) -> float:
        """Uniform grid spacing in years (yr)."""
        return (self.t_end - self.t_start) / float(self.n_grid - 1)

    @property
    def t_grid(self) -> jax.Array:
        """Uniform grid knot times in years (yr) of shape ``(n_grid,)``."""
        return jnp.linspace(self.t_start, self.t_end, self.n_grid, dtype=jnp.float64)

    @property
    def effective_kernel(self) -> SpectralKernel:
        """Active :class:`SpectralKernel` (``kernel`` or default :class:`MaternSpectrum`)."""
        if self.kernel is not None:
            return self.kernel
        return MaternSpectrum(
            sigma=self.sigma,
            length_yr=self.length_yr,
            order=self.order,
            zero_mode=self.zero_mode,
        )

    def power_spectrum(self) -> jax.Array:
        """Return DCT-II mode variances ``S_j`` of shape ``(n_grid,)``."""
        return self.effective_kernel.spectrum(self.n_grid, self.dt)

    def knot_variance(self) -> jax.Array:
        """Exact per-knot prior variance ``Var[eta(t_g)]`` of shape ``(n_grid,)``."""
        return dct_knot_variance(self.power_spectrum())

    def with_latent(self, latent: ArrayLike) -> Self:
        """Return a copy of this field with updated standardized excitations ``latent``."""
        z = jnp.asarray(latent, dtype=jnp.float64)
        if z.shape != self.latent.shape:
            raise ValueError(f"Expected latent shape {self.latent.shape}, got {z.shape}.")
        return eqx.tree_at(lambda f: f.latent, self, z)

    def _operator_template(self) -> jax.Array | None:
        """Return the grid envelope baked into :class:`DCTResponseOperator`, if any."""
        return None

    def _validate_operator(self, op: DCTResponseOperator) -> None:
        """Validate static grid geometry and ``template_digest`` against ``op``."""
        if not isinstance(op, DCTResponseOperator):
            raise TypeError(f"Expected a DCTResponseOperator, got {type(op)!r}.")
        if (
            op.n_grid != self.n_grid
            or abs(op.t_start - self.t_start) > 1e-12
            or abs(op.t_end - self.t_end) > 1e-12
        ):
            raise ValueError(
                f"Operator grid [{op.t_start}, {op.t_end}] (n_grid={op.n_grid}) "
                f"does not match {type(self).__name__} grid "
                f"[{self.t_start}, {self.t_end}] (n_grid={self.n_grid})."
            )
        op_tmpl = self._operator_template()
        tmpl_digest = _compute_template_digest(op_tmpl)
        if op.template_digest != "":
            presence_mismatch = (op.template_digest == "none") != (op_tmpl is None)
            if presence_mismatch or (tmpl_digest != "" and op.template_digest != tmpl_digest):
                raise ValueError(
                    f"Operator template_digest {op.template_digest!r} does not match "
                    f"{type(self).__name__} template digest {tmpl_digest or '<traced>'!r}."
                )

    def _prior_variance_scale(self) -> jax.Array:
        """Return the stationary pre-history variance scale factor at ``t_start``."""
        raise NotImplementedError

    def excess(
        self,
        op: DCTResponseOperator,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        """Evaluate ``Delta14C`` excursion (‰) induced by this field under ``op``.

        Parameters
        ----------
        op : DCTResponseOperator
            Precomputed DCT-II response operator whose grid and template match this field.
        q_std : ArrayLike, optional
            Reference steady-state production rate in ``atoms cm^-2 s^-1`` (used by
            :class:`LogGaussianField`; ignored by :class:`GaussianField`).

        Returns
        -------
        jax.Array
            Predicted ``Delta14C`` excursion in permil (‰) of shape ``(n_obs,)``.

        Examples
        --------
        >>> field = GaussianField.from_operator(op, sigma=0.3).with_latent(z)
        >>> d14c_exc = field.excess(op)
        """
        raise NotImplementedError

    def _evaluate_grid_and_q(
        self,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[jax.Array, jax.Array]:
        """Return ``(delta_q_grid, q_grid)`` in ``atoms cm^-2 s^-1`` on ``t_grid``."""
        raise NotImplementedError

    def _evaluate_draws(
        self,
        op: DCTResponseOperator,
        z_draws: jax.Array,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Map latent draws ``(n_samples, n_grid)`` to ``(delta_q, q, d14c_exc)``."""
        raise NotImplementedError

    def _whitened_jacobian(
        self,
        op: DCTResponseOperator,
        inv_sig: ArrayLike,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        """Return noise-whitened Jacobian ``diag(inv_sig) @ d(excess)/d(latent)``."""
        self._validate_operator(op)
        inv_s = jnp.asarray(inv_sig, dtype=jnp.float64)
        return jax.jacfwd(
            lambda z_in: inv_s * self.with_latent(z_in).excess(op, q_std=q_std)
        )(self.latent)

    def _linearized_error_scale_inputs(
        self,
        op: DCTResponseOperator,
        d_obs: np.ndarray,
        base_pred: np.ndarray,
        inv_sig: np.ndarray,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return linearized ``(x_raw, j_raw)`` inputs for MacKay :func:`error_scale`."""
        self._validate_operator(op)
        f_exc_hat = np.asarray(self.excess(op, q_std=q_std), dtype=np.float64)
        r_data = inv_sig * (d_obs - base_pred - f_exc_hat)
        j_raw = np.asarray(
            self._whitened_jacobian(op, inv_sig, q_std=q_std),
            dtype=np.float64,
        )
        return r_data + j_raw @ np.asarray(self.latent, dtype=np.float64), j_raw


class GaussianField(_FieldBase):
    r"""Linear IFT Gaussian signal-field production perturbation ``delta_q(t) = eta(t)``.

    Represents cosmic-ray ``14C`` production excursions on ``[t_start, t_end]`` via
    standardized cosine excitations ``latent`` ``z ~ N(0, I_N)`` mapped through the
    orthonormal inverse DCT-II:

    .. math::

        \eta = \operatorname{IDCT}_{\mathrm{II}}\!\left(\sqrt{S(\phi)} \odot z\right),

    optionally modulated by a temporal envelope ``template``.

    A knot field cannot represent structure shorter than one year or than its knot spacing.
    Building one with a correlation length (the textbook Matérn length for a Matérn kernel)
    below either limit emits a `UserWarning` saying what to change.
    """

    def __init__(
        self,
        latent: ArrayLike,
        t_start: float,
        t_end: float,
        sigma: ArrayLike = 0.3,
        length_yr: ArrayLike = 5.0,
        order: ArrayLike = 2.0,
        *,
        kernel: SpectralKernel | None = None,
        zero_mode: bool = False,
        template: ArrayLike | None = None,
    ) -> None:
        self._init_base_fields(
            latent=latent,
            t_bounds=(t_start, t_end),
            sigma=sigma,
            length_yr=length_yr,
            order=order,
            kernel=kernel,
            zero_mode=zero_mode,
            template=template,
        )

    @property
    def is_linear_marginalizable(self) -> bool:
        return True

    def _default_slug_name(self) -> str:
        return "field"

    def _operator_template(self) -> jax.Array | None:
        return self.template

    def _prior_variance_scale(self) -> jax.Array:
        if self.template is None:
            return jnp.asarray(1.0, dtype=jnp.float64)
        return jnp.square(jnp.asarray(self.template, dtype=jnp.float64)[0])

    def knot_variance(self) -> jax.Array:
        """Exact per-knot prior variance ``Var[eta(t_g)]`` of shape ``(n_grid,)``."""
        var = super().knot_variance()
        return var if self.template is None else jnp.square(self.template) * var

    def evaluate_grid(self) -> jax.Array:
        """Evaluate perturbation ``delta_q`` at the ``n_grid`` uniform knots."""
        eta = idct2(_safe_sqrt(self.power_spectrum()) * self.latent)
        return eta if self.template is None else self.template * eta

    def _has_traced_template(self) -> bool:
        """True when traced ``template`` must use ``op.w_grid`` instead of frozen ``op.w_dct``."""
        return self.template is not None and _concrete(self.template) is None

    def excess(
        self,
        op: DCTResponseOperator,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        """Evaluate linear ``Delta14C`` excursion (‰) of shape ``(n_obs,)`` under ``op``.

        Parameters
        ----------
        op : DCTResponseOperator
            Precomputed DCT-II response operator matching ``(t_start, t_end, n_grid)``
            and ``template`` of this field.
        q_std : ArrayLike, optional
            Accepted for interface parity with :class:`LogGaussianField`; unused.

        Returns
        -------
        jax.Array
            ``Delta14C`` excursion in permil (‰) with shape ``(n_obs,)``.

        Examples
        --------
        >>> gf = GaussianField.from_operator(op, sigma=0.3).with_latent(z)
        >>> d14c_exc = gf.excess(op)
        """
        del q_std
        self._validate_operator(op)
        if self._has_traced_template():
            return op.w_grid @ self.evaluate_grid()
        return op.w_dct @ (_safe_sqrt(self.power_spectrum()) * self.latent)

    def _evaluate_grid_and_q(
        self,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[jax.Array, jax.Array]:
        dq = self.evaluate_grid()
        return dq, jnp.asarray(q_std, dtype=jnp.float64) + dq

    def _evaluate_draws(
        self,
        op: DCTResponseOperator,
        z_draws: jax.Array,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        self._validate_operator(op)
        dq_draws = jax.vmap(lambda z: self.with_latent(z).evaluate_grid())(z_draws)
        q_draws = jnp.asarray(q_std, dtype=jnp.float64) + dq_draws
        if self._has_traced_template():
            f_exc_draws = dq_draws @ op.w_grid.T
        else:
            f_exc_draws = (z_draws * _safe_sqrt(self.power_spectrum())[None, :]) @ op.w_dct.T
        return dq_draws, q_draws, f_exc_draws

    def _whitened_jacobian(
        self,
        op: DCTResponseOperator,
        inv_sig: ArrayLike,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        del q_std
        self._validate_operator(op)
        inv_s = jnp.asarray(inv_sig, dtype=jnp.float64)
        if self._has_traced_template():
            assert self.template is not None
            w_dct = (op.w_grid * self.template[None, :]) @ _dct2_ortho_matrix(self.n_grid).T
        else:
            w_dct = op.w_dct
        return inv_s[:, None] * (w_dct * _safe_sqrt(self.power_spectrum())[None, :])

    def _linearized_error_scale_inputs(
        self,
        op: DCTResponseOperator,
        d_obs: np.ndarray,
        base_pred: np.ndarray,
        inv_sig: np.ndarray,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._validate_operator(op)
        j_raw = np.asarray(
            self._whitened_jacobian(op, inv_sig, q_std=q_std),
            dtype=np.float64,
        )
        return inv_sig * (d_obs - base_pred), j_raw

    def sample_prior(
        self,
        rng_key: jax.Array,
        n_samples: int | None = None,
    ) -> jax.Array:
        """Draw prior realizations of ``delta_q(t_grid)`` from ``z ~ N(0, I_N)``."""
        if n_samples is None:
            z = jax.random.normal(rng_key, (self.n_grid,), dtype=jnp.float64)
            return self.with_latent(z).evaluate_grid()
        zs = jax.random.normal(rng_key, (int(n_samples), self.n_grid), dtype=jnp.float64)
        return jax.vmap(lambda z: self.with_latent(z).evaluate_grid())(zs)

    def prior_covariance(self) -> jax.Array:
        """Dense ``(n_grid, n_grid)`` prior covariance ``C^T diag(S) C`` (for validation)."""
        spec = self.power_spectrum()
        c_t = idct2(jnp.eye(self.n_grid, dtype=jnp.float64), axis=0)
        cov = (c_t * spec[None, :]) @ c_t.T
        if self.template is not None:
            cov = (self.template[:, None] * cov) * self.template[None, :]
        return 0.5 * (cov + cov.T)

    def to_gridded(self, q_std: ArrayLike = DEFAULT_Q_STD) -> GriddedProduction:
        """Materialize as a piecewise-linear :class:`GriddedProduction` on ``t_grid``."""
        del q_std
        return GriddedProduction(self.t_grid, self.evaluate_grid(), is_delta=True)

    def delta_q(
        self,
        t: ArrayLike,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        del q_std
        t_arr = jnp.asarray(t, dtype=jnp.float64)
        return jnp.interp(t_arr, self.t_grid, self.evaluate_grid(), left=0.0, right=0.0)


class LogGaussianField(_FieldBase):
    r"""Strictly positive IFT log-Gaussian production field ``Q(t) > 0``.

    Exponentiates a standardized DCT-II Gaussian log-field ``eta(t_g)``:

    .. math::

        Q(t_g) = q_{\mathrm{mean}}\,\tilde{\mu}_g\,\exp\!\left(\eta_g - \tfrac{1}{2} c_{\mathrm{Ito}}\,\sigma_{\eta,g}^2\right) > 0,

    where ``eta = IDCT_II(sqrt(S) * z)`` with standardized excitations ``z ~ N(0, I_N)``.
    By default (``ito_corrected=True``), the exact per-knot variance correction
    ``-0.5 * dct_knot_variance(S)`` ensures ``E_{z ~ N(0, I)}[Q(t_g)] == q_mean * tilde_mu_g``
    across both interior and reflecting-boundary knots (pass ``ito_corrected=False`` for
    median-anchored ``median[Q(t_g)] == q_mean * tilde_mu_g``).

    A knot field cannot represent structure shorter than one year or than its knot spacing.
    Building one with a correlation length (the textbook Matérn length for a Matérn kernel)
    below either limit emits a `UserWarning` saying what to change.
    """

    q_mean: jax.Array
    mean_floor: float = eqx.field(static=True)
    ito_corrected: bool = eqx.field(static=True)

    def __init__(
        self,
        latent: ArrayLike,
        t_start: float,
        t_end: float,
        sigma: ArrayLike = 0.3,
        length_yr: ArrayLike = 5.0,
        order: ArrayLike = 2.0,
        *,
        kernel: SpectralKernel | None = None,
        q_mean: ArrayLike = DEFAULT_Q_STD,
        template: ArrayLike | None = None,
        mean_floor: float = 1e-3,
        zero_mode: bool = True,
        ito_corrected: bool = True,
    ) -> None:
        self._init_base_fields(
            latent=latent,
            t_bounds=(t_start, t_end),
            sigma=sigma,
            length_yr=length_yr,
            order=order,
            kernel=kernel,
            zero_mode=zero_mode,
            template=template,
        )
        _check_positive_concrete("q_mean", q_mean)
        _check_positive_concrete("mean_floor", mean_floor)
        if self.template is not None:
            t_np = _concrete(self.template)
            if t_np is not None and not (np.all(np.isfinite(t_np)) and np.max(t_np) > 0.0):
                raise ValueError("template must be finite with a strictly positive peak.")
        self.q_mean = jnp.asarray(q_mean, dtype=jnp.float64).reshape(())
        self.mean_floor = float(mean_floor)
        self.ito_corrected = bool(ito_corrected)

    def _default_slug_name(self) -> str:
        return "log_field"

    def _prior_variance_scale(self) -> jax.Array:
        return _log_gaussian_variance_scale(
            self.effective_kernel,
            self.q_mean,
            template=self.template,
            mean_floor=self.mean_floor,
        )

    def evaluate_log_field(self) -> jax.Array:
        """Evaluate log-rate perturbation ``eta(t_grid)`` (including optional template & Itô shift)."""
        spec = self.power_spectrum()
        eta = idct2(_safe_sqrt(spec) * self.latent)
        if self.ito_corrected:
            eta = eta - 0.5 * dct_knot_variance(spec)
        if self.template is not None:
            eta = eta + jnp.log(jnp.maximum(self.template, self.mean_floor))
        return eta

    def evaluate_q_grid(self) -> jax.Array:
        """Evaluate strictly positive production rate ``Q(t_grid) > 0`` at uniform knots."""
        return self.q_mean * jnp.exp(self.evaluate_log_field())

    def evaluate_grid(self, q_std: ArrayLike = DEFAULT_Q_STD) -> jax.Array:
        """Evaluate ``delta_q(t_grid) = Q(t_grid) - q_std`` at uniform knots."""
        return self.evaluate_q_grid() - jnp.asarray(q_std, dtype=jnp.float64)

    def excess(
        self,
        op: DCTResponseOperator,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        """Evaluate ``Delta14C`` excursion (‰) of shape ``(n_obs,)`` under ``op``.

        Parameters
        ----------
        op : DCTResponseOperator
            Un-templated DCT-II response operator matching ``(t_start, t_end, n_grid)``.
        q_std : ArrayLike, optional
            Reference steady-state production rate in ``atoms cm^-2 s^-1`` subtracted
            from ``Q(t_grid)`` before applying ``op.w_grid``.

        Returns
        -------
        jax.Array
            ``Delta14C`` excursion in permil (‰) with shape ``(n_obs,)``.

        Examples
        --------
        >>> lgf = LogGaussianField.from_operator(op, q_mean=1.8).with_latent(z)
        >>> d14c_exc = lgf.excess(op, q_std=1.76)
        """
        self._validate_operator(op)
        return op.w_grid @ self.evaluate_grid(q_std=q_std)

    def _evaluate_grid_and_q(
        self,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[jax.Array, jax.Array]:
        q = self.evaluate_q_grid()
        return q - jnp.asarray(q_std, dtype=jnp.float64), q

    def _evaluate_draws(
        self,
        op: DCTResponseOperator,
        z_draws: jax.Array,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        self._validate_operator(op)
        q_draws = jax.vmap(lambda z: self.with_latent(z).evaluate_q_grid())(z_draws)
        dq_draws = q_draws - jnp.asarray(q_std, dtype=jnp.float64)
        return dq_draws, q_draws, dq_draws @ op.w_grid.T

    def sample_prior(
        self,
        rng_key: jax.Array,
        n_samples: int | None = None,
    ) -> jax.Array:
        """Draw strictly positive prior realizations ``Q(t_grid) > 0`` from ``z ~ N(0, I_N)``."""
        if n_samples is None:
            z = jax.random.normal(rng_key, (self.n_grid,), dtype=jnp.float64)
            return self.with_latent(z).evaluate_q_grid()
        zs = jax.random.normal(rng_key, (int(n_samples), self.n_grid), dtype=jnp.float64)
        return jax.vmap(lambda z: self.with_latent(z).evaluate_q_grid())(zs)

    def to_gridded(self, q_std: ArrayLike = DEFAULT_Q_STD) -> GriddedProduction:
        """Materialize as a piecewise-linear :class:`GriddedProduction` on ``t_grid``."""
        del q_std
        return GriddedProduction(self.t_grid, self.evaluate_q_grid(), is_delta=False)

    def delta_q(
        self,
        t: ArrayLike,
        q_std: ArrayLike = DEFAULT_Q_STD,
    ) -> jax.Array:
        q_std_arr = jnp.asarray(q_std, dtype=jnp.float64)
        t_arr = jnp.asarray(t, dtype=jnp.float64)
        q_interp = jnp.interp(
            t_arr,
            self.t_grid,
            self.evaluate_q_grid(),
            left=q_std_arr,
            right=q_std_arr,
        )
        return q_interp - q_std_arr
