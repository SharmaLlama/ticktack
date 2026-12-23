"""Smoothness priors for the production history, and the maths they rest on.

A "spectral kernel" says how quickly we expect cosmic-ray production to change from
year to year. This module holds those kernels, the cosine transform they are written
in, and the default ranges for their settings.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any, ClassVar, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.fft import dct as _jax_dct, idct as _jax_idct
from jax.scipy.special import gammaln as _gammaln
from jax.typing import ArrayLike
import numpy as np
import numpyro  # noqa: F401
import numpyro.distributions as dist
import numpyro.distributions.distribution as _np_dist_mod
import zodiax as zdx

if not hasattr(dist, "distribution"):
    dist.distribution = _np_dist_mod

from .._utils import _concrete, _safe_psd_root
from ..linear import _GLEG128_W, _GLEG128_X, _solve_complex_resolvents


def _check_positive_concrete(name: str, value: Any, *, allow_zero: bool = False) -> None:
    """Validate concrete numeric inputs while staying transparent to JAX tracers."""
    arr = _concrete(value)
    if arr is None:
        return
    arr_f = np.asarray(arr, dtype=np.float64)
    ok = np.all(np.isfinite(arr_f)) and (
        np.all(arr_f >= 0.0) if allow_zero else np.all(arr_f > 0.0)
    )
    if not ok:
        rel = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {rel}; got {value!r}.")


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """Differentiable square root with double-``where`` guard at ``x <= 0``."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


# =============================================================================
# 1. Orthonormal 1D DCT-II Transforms & Reflecting-Boundary Spectral Kernels
# =============================================================================


def _dct2_ortho_matrix(n_grid: int) -> jax.Array:
    """Orthonormal DCT-II matrix ``C`` satisfying ``dct2(x) == C @ x`` (vmap/jacfwd-safe)."""
    n = int(n_grid)
    k = jnp.arange(n, dtype=jnp.float64)[:, None]
    idx = jnp.arange(n, dtype=jnp.float64)[None, :]
    scale = jnp.where(k == 0.0, math.sqrt(1.0 / n), math.sqrt(2.0 / n))
    return scale * jnp.cos((math.pi / (2.0 * n)) * k * (2.0 * idx + 1.0))


def dct2(x: ArrayLike, *, axis: int = -1) -> jax.Array:
    """Orthonormal 1D Discrete Cosine Transform (DCT-II) in ``float64``."""
    return _jax_dct(jnp.asarray(x, dtype=jnp.float64), type=2, axis=axis, norm="ortho")


def idct2(x: ArrayLike, *, axis: int = -1) -> jax.Array:
    """Orthonormal 1D Inverse Discrete Cosine Transform (IDCT-II, transpose of :func:`dct2`)."""
    return _jax_idct(jnp.asarray(x, dtype=jnp.float64), type=2, axis=axis, norm="ortho")


def dct_laplacian_eigenvalues(n_grid: int, dt: ArrayLike) -> jax.Array:
    r"""Exact eigenvalues of the 1D Neumann discrete Laplacian under :func:`idct2`.

    For the reflecting-boundary discrete second-difference operator ``L`` satisfying
    ``x^T L x = dt^{-2} sum_{g=0}^{N-2} (x_{g+1} - x_g)^2``, the orthonormal DCT-II
    modes ``j = 0, ..., N - 1`` have exact eigenvalues

    .. math::

        \lambda_j = \left(\frac{2}{\Delta t}\right)^2 \sin^2\!\left(\frac{\pi j}{2 N}\right).
    """
    n = int(n_grid)
    if n < 1:
        raise ValueError(f"n_grid must be >= 1, got {n_grid}.")
    _check_positive_concrete("dt", dt)
    dt_arr = jnp.asarray(dt, dtype=jnp.float64)
    j = jnp.arange(n, dtype=jnp.float64)
    return jnp.square((2.0 / dt_arr) * jnp.sin(math.pi * j / (2.0 * n)))


def dct_knot_variance(spectrum: ArrayLike) -> jax.Array:
    r"""Exact per-knot marginal variance ``diag(C^T diag(S) C)`` in ``O(N log N)``.

    Near reflecting boundaries a knot correlates with its mirror image so its marginal
    variance rises to ``~2 sigma^2`` while the grid average remains ``(1/N) sum_j S_j``.
    Uses the trigonometric identity ``2 cos^2 theta = 1 + cos(2 theta)`` to fold mode
    variances ``S_j`` into a single orthonormal :func:`idct2` evaluation without
    allocating an ``N x N`` matrix.
    """
    s = jnp.asarray(spectrum, dtype=jnp.float64).reshape(-1)
    n = s.shape[0]
    if n == 0:
        return jnp.zeros((0,), dtype=jnp.float64)
    if n == 1:
        return s.copy()

    coeffs = jnp.zeros((n,), dtype=jnp.float64)
    coeffs = coeffs.at[0].set(jnp.sum(s) / math.sqrt(float(n)))

    # Positive frequencies 1 <= j <= N - 1 map 2*j either to k = 2*j < N (+)
    # or to k = 2*N - 2*j < N (-), while 2*j == N vanishes identically.
    j_low = jnp.arange(1, (n + 1) // 2, dtype=jnp.int32)
    if j_low.size > 0:
        coeffs = coeffs.at[2 * j_low].add(s[j_low] / math.sqrt(2.0 * float(n)))

    j_high = jnp.arange(n // 2 + 1, n, dtype=jnp.int32)
    if j_high.size > 0:
        coeffs = coeffs.at[2 * n - 2 * j_high].add(-s[j_high] / math.sqrt(2.0 * float(n)))

    return idct2(coeffs)


def _normalize_from_log_spectrum(
    log_raw: jax.Array,
    sigma: ArrayLike,
    *,
    zero_mode: bool,
) -> jax.Array:
    """Overflow-free normalization of log-power ``log_raw`` to grid-averaged variance ``sigma^2``."""
    n = log_raw.shape[0]
    sig = jnp.asarray(sigma, dtype=jnp.float64).reshape(())
    if n == 0:
        return jnp.zeros((0,), dtype=jnp.float64)
    if n == 1:
        return jnp.where(zero_mode, jnp.square(sig)[None], jnp.zeros((1,), dtype=jnp.float64))

    if zero_mode:
        shift = jnp.max(log_raw)
        spec = jnp.exp(log_raw - shift)
    else:
        shift = jnp.max(log_raw[1:])
        spec = jnp.concatenate(
            [jnp.zeros((1,), dtype=jnp.float64), jnp.exp(log_raw[1:] - shift)],
            axis=0,
        )
    total = jnp.sum(spec)
    pos_total = total > 0.0
    safe_total = jnp.where(pos_total, total, 1.0)
    scale = jnp.where(pos_total, jnp.square(sig) * float(n) / safe_total, 0.0)
    return spec * scale


def field_spectrum(
    n_grid: int,
    dt: ArrayLike,
    sigma: ArrayLike,
    length_yr: ArrayLike,
    order: ArrayLike = 2.0,
    *,
    zero_mode: bool = False,
) -> jax.Array:
    r"""Prior variances ``S_j`` of a 1D DCT-II signal field's cosine modes.

    Evaluates the reflecting-boundary Matérn-family mode spectrum

    .. math::

        S_j \propto \left(\ell^{-2} + \lambda_j\right)^{-\mathrm{order}}
        \propto \left(1 + \ell^2 \lambda_j\right)^{-\mathrm{order}},

    where ``lambda_j`` are the reflecting-boundary Laplacian eigenvalues from
    :func:`dct_laplacian_eigenvalues`. Supports both integer ``order``
    (``1`` = Ornstein–Uhlenbeck / exact GMRF total-squared-variation + ``L_2`` penalty,
    ``2`` = Matérn-3/2, ``3`` = Matérn-5/2) and continuous real ``order > 0.5``
    (``nu = order - 1/2`` in 1D, ``C^inf``-differentiable with respect to ``order``),
    as well as ``order = inf`` (Squared-Exponential limit).

    For finite ``order``, ``length_yr`` is *not* the textbook Matérn length scale: with
    ``nu = order - 1/2``, ``textbook_length_scale = sqrt(2 * nu) * length_yr``
    (Rasmussen & Williams, 2006, eq. 4.14). The two coincide for ``order=1`` and for
    ``order=inf`` (the squared-exponential limit, where the factor is dropped). See
    :class:`MaternSpectrum`.

    When ``zero_mode=False`` (default), ``S_0 = 0`` so a global constant production
    shift is separated cleanly from ``SteadyProduction`` / baseline offsets. The
    spectrum is normalized so the grid-averaged prior variance satisfies
    ``(1 / N) sum_{j=0}^{N-1} S_j = sigma^2``.
    """
    _check_positive_concrete("sigma", sigma, allow_zero=True)
    _check_positive_concrete("length_yr", length_yr)
    ord_np = _concrete(order)
    ord_f = None if ord_np is None else np.asarray(ord_np, dtype=np.float64)
    if ord_f is not None and not (np.isposinf(ord_f) or float(ord_f) > 0.5):
        raise ValueError(f"order must be > 0.5 (or inf), got {order!r}.")

    lam = dct_laplacian_eigenvalues(n_grid, dt)
    ell = jnp.asarray(length_yr, dtype=jnp.float64).reshape(())
    if ord_f is not None and bool(np.isposinf(ord_f)):
        log_raw = -0.5 * jnp.square(ell) * lam
    else:
        ord_arr = jnp.asarray(order, dtype=jnp.float64).reshape(())
        log_raw = -ord_arr * jnp.log1p(jnp.square(ell) * lam)
    return _normalize_from_log_spectrum(log_raw, sigma, zero_mode=zero_mode)


DEFAULT_LOG_SIGMA_PRIOR: tuple[float, float] = (math.log(0.25), 1.5)


DEFAULT_LOG_LENGTH_PRIOR: tuple[float, float] = (math.log(5.0), 1.5)


DEFAULT_LOG_NU_PRIOR: tuple[float, float] = (math.log(1.5), 1.0)


DEFAULT_LOG_PERIOD_PRIOR: tuple[float, float] = (math.log(11.0), 0.35)


DEFAULT_LOG_QUALITY_PRIOR: tuple[float, float] = (math.log(3.5), 1.0)


DEFAULT_SLOPE_PRIOR: tuple[float, float] = (-2.0, 1.5)


DEFAULT_SPIKE_LOG_FLUENCE_PRIOR: tuple[float, float] = (math.log(5.0), 2.0)


DEFAULT_SPIKE_LOG_DURATION_PRIOR: tuple[float, float] = (math.log(0.5), 1.5)


def _normal_logpdf(
    x: jax.Array, mean: float | jax.Array, sd: float | jax.Array
) -> jax.Array:
    z = (x - mean) / sd
    return -0.5 * jnp.square(z) - jnp.log(sd) - 0.5 * math.log(2.0 * math.pi)


def _safe_exp_hyper(u: jax.Array) -> jax.Array:
    """Overflow/underflow-guarded exponential matching ``exp(u)`` on ``[-80, 80]``."""
    return jnp.exp(jnp.clip(u, -80.0, 80.0))


class _KernelParamSpec(NamedTuple):
    """Declarative hyperparameter specification for a leaf :class:`SpectralKernel`."""

    name: str
    attr: str
    prior: tuple[float, float]
    transform: Literal["log", "log_shift_half", "identity"] = "log"
    summary_key: str | None = None


_KERNEL_TRANSFORMS: dict[
    str, tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]
] = {
    "log": (lambda x: jnp.log(jnp.maximum(x, 1e-30)), _safe_exp_hyper),
    "log_shift_half": (
        lambda x: jnp.log(jnp.maximum(x - 0.5, 1e-30)),
        lambda u: 0.5 + _safe_exp_hyper(u),
    ),
    "identity": (lambda x: x, lambda u: u),
}


class SpectralKernel(zdx.Base):
    """Abstract composable 1D DCT-II power-spectrum kernel (:class:`zodiax.Base`)."""

    _PARAM_SPECS: ClassVar[tuple[_KernelParamSpec, ...]] = ()
    _CACHE_PREFIX: ClassVar[str | None] = None
    #: Whether the kernel keeps a free zero-frequency (constant) mode. Kernels with
    #: a ``zero_mode`` constructor argument override this with an instance field;
    #: composite and custom kernels inherit this single default (no free constant).
    zero_mode: ClassVar[bool] = False

    def spectrum(self, n_grid: int, dt: ArrayLike) -> jax.Array:
        """Evaluate DCT-II mode variances ``S_j`` of shape ``(n_grid,)``."""
        raise NotImplementedError

    def _param_specs(self) -> tuple[_KernelParamSpec, ...]:
        return self._PARAM_SPECS

    def _require_specs(self) -> tuple[_KernelParamSpec, ...]:
        specs = self._param_specs()
        if not specs:
            raise NotImplementedError(f"{type(self).__name__} must define _PARAM_SPECS.")
        return specs

    def _param_array(self, attr: str) -> jax.Array:
        return jnp.asarray(getattr(self, attr), dtype=jnp.float64)

    def param_names(self) -> tuple[str, ...]:
        """Names of unconstrained hyperparameters ``phi``."""
        names: list[str] = []
        for s in self._require_specs():
            v = self._param_array(s.attr)
            names.extend(
                (s.name,) if v.ndim == 0 else (f"{s.name}_{i + 1}" for i in range(int(v.shape[0])))
            )
        return tuple(names)

    @property
    def n_hyperparams(self) -> int:
        """Number of unconstrained hyperparameters in ``phi``."""
        return len(self.param_names())

    def unconstrain_hyperparams(self) -> jax.Array:
        """Extract unconstrained hyperparameter vector ``phi`` from ``self``."""
        return jnp.concatenate(
            [
                jnp.atleast_1d(_KERNEL_TRANSFORMS[s.transform][0](self._param_array(s.attr)))
                for s in self._require_specs()
            ]
        )

    def _iter_param_slices(
        self, phi: ArrayLike
    ) -> tuple[tuple[_KernelParamSpec, ...], list[jax.Array]]:
        specs = self._require_specs()
        p = jnp.asarray(phi, dtype=jnp.float64).reshape(-1)
        if p.shape[0] != self.n_hyperparams:
            raise ValueError(f"Expected {self.n_hyperparams} hyperparameters, got {p.shape[0]}.")
        cursor, slices = 0, []
        for s in specs:
            v = self._param_array(s.attr)
            sz = 1 if v.ndim == 0 else int(v.shape[0])
            slices.append(p[cursor] if v.ndim == 0 else p[cursor : cursor + sz])
            cursor += sz
        return specs, slices

    def from_unconstrained_hyperparams(self, phi: ArrayLike) -> SpectralKernel:
        """Construct an updated :class:`SpectralKernel` from unconstrained ``phi``."""
        specs, slices = self._iter_param_slices(phi)
        vals = tuple(_KERNEL_TRANSFORMS[s.transform][1](u) for s, u in zip(specs, slices))
        return eqx.tree_at(lambda k: tuple(getattr(k, s.attr) for s in specs), self, vals)

    def hyperprior_log_prob(self, phi: ArrayLike | None = None) -> jax.Array:
        """Normalized Gaussian log-hyperprior density on unconstrained ``phi``."""
        specs, slices = self._iter_param_slices(
            self.unconstrain_hyperparams() if phi is None else phi
        )
        return sum(
            (jnp.sum(_normal_logpdf(u, *s.prior)) for s, u in zip(specs, slices)), jnp.float64(0.0)
        )

    def summarize(self) -> dict[str, float]:
        """Return a human-readable summary mapping of kernel hyperparameters."""
        specs = self._param_specs()
        if not specs:
            return {
                nm: float(v) for nm, v in zip(self.param_names(), self.unconstrain_hyperparams())
            }
        out: dict[str, float] = {}
        for s in specs:
            v = self._param_array(s.attr)
            reduced = v if v.ndim == 0 else jnp.sqrt(jnp.mean(jnp.square(v)))
            out[s.summary_key or s.attr] = float(reduced)
        return out

    def cache_tag(self) -> str:
        """Deterministic JIT cache tag for this kernel's structural configuration."""
        prefix = type(self).__dict__.get("_CACHE_PREFIX")
        if prefix is not None:
            return f"{prefix}:zm={self.zero_mode}"
        cls = type(self)
        return f"custom:{cls.__module__}.{cls.__qualname__}:{id(self)}"

    def __add__(self, other: SpectralKernel) -> SumSpectrum:
        if not isinstance(other, SpectralKernel):
            return NotImplemented
        left = self.parts if isinstance(self, SumSpectrum) else (self,)
        right = other.parts if isinstance(other, SumSpectrum) else (other,)
        return SumSpectrum(left + right)


def _resolve_length_args(
    length_yr: ArrayLike | None, length_scale: ArrayLike | None
) -> tuple[ArrayLike, bool]:
    """Pick ``length_yr`` or ``length_scale`` (never both); default ``length_yr=5.0``.

    Returns ``(value, from_length_scale)``.
    """
    if length_yr is not None and length_scale is not None:
        raise ValueError(
            "Pass either length_yr or length_scale, not both: they are two spellings of "
            "the same length (see the MaternSpectrum docstring for the conversion)."
        )
    if length_scale is not None:
        return length_scale, True
    return (5.0 if length_yr is None else length_yr), False


class MaternSpectrum(SpectralKernel):
    """Matérn-like reflecting-boundary DCT-II spectrum supporting continuous ``order > 0.5``.

    The mode variances are proportional to $(1 + \\ell^2 \\lambda_j)^{-\\text{order}}$, with
    $\\ell$ = ``length_yr``.

    **Two names for the length scale.** The textbook Matérn length scale $\\rho$
    (Rasmussen & Williams, 2006, eq. 4.14, where the correlation depends on
    $\\sqrt{2\\nu}\\,r/\\rho$) is larger than ``length_yr`` by a fixed factor, for finite
    ``order``:

        length_scale = sqrt(2 * nu) * length_yr,   nu = order - 1/2

    In plain words: for ``order=1`` ($\\nu = 1/2$, the exponential / Ornstein-Uhlenbeck
    kernel) the two are equal; for ``order=2`` ($\\nu = 3/2$) the textbook length is 1.73
    times ``length_yr``; for ``order=3`` ($\\nu = 5/2$) it is 2.24 times ``length_yr``. For
    ``order=inf`` (the squared-exponential limit) the factor is dropped and the two are
    equal. If you take a length from a paper or another GP package, pass it as
    ``length_scale`` and ticktack converts it to ``length_yr``. The textbook length of an
    existing kernel is the read-only property :attr:`length_scale`. Only ``length_yr`` is
    stored, is the differentiable leaf, and carries the hyperprior
    (``DEFAULT_LOG_LENGTH_PRIOR`` is placed on ``log(length_yr)``).

    Parameters
    ----------
    sigma : ArrayLike, optional
        Prior marginal standard deviation, scalar shape ``()`` (default ``0.3``).
    length_yr : ArrayLike, optional
        Length scale in the native convention above, scalar shape ``()``, in years (yr).
        Default ``5.0`` when neither length argument is given.
    order : ArrayLike, optional
        Spectral exponent, scalar shape ``()``, ``order > 0.5`` (default ``2.0``).
    learn_order : bool, optional
        Whether ``order`` is a free hyperparameter in kernel optimization.
    zero_mode : bool, optional
        Whether the constant (j = 0) cosine mode carries variance.
    length_scale : ArrayLike, optional
        Textbook Matérn length scale, scalar shape ``()``, in years (yr); converted to
        ``length_yr`` at construction using the ``order`` given. Passing both
        ``length_yr`` and ``length_scale`` raises ``ValueError``, as does combining
        ``length_scale`` with ``learn_order=True`` (the conversion depends on ``order``).
    """

    sigma: jax.Array
    length_yr: jax.Array
    order: jax.Array
    learn_order: bool = eqx.field(static=True)
    zero_mode: bool = eqx.field(static=True)

    def __init__(
        self,
        sigma: ArrayLike = 0.3,
        length_yr: ArrayLike | None = None,
        order: ArrayLike = 2.0,
        *,
        learn_order: bool = False,
        zero_mode: bool = False,
        length_scale: ArrayLike | None = None,
    ) -> None:
        length_val, from_scale = _resolve_length_args(length_yr, length_scale)
        _check_positive_concrete("length_scale" if from_scale else "length_yr", length_val)
        _check_positive_concrete("sigma", sigma, allow_zero=True)
        ord_np = _concrete(order)
        if ord_np is not None and not (float(ord_np) > 0.5):
            raise ValueError(f"MaternSpectrum order must be > 0.5, got {order!r}.")
        if from_scale:
            if learn_order:
                raise ValueError(
                    "length_scale cannot be combined with learn_order=True (the conversion to "
                    "length_yr depends on order); pass length_yr instead."
                )
            ord_arr = jnp.asarray(order, dtype=jnp.float64)
            # order = inf is the squared-exponential limit, where the two lengths coincide.
            factor = jnp.where(jnp.isposinf(ord_arr), 1.0, jnp.sqrt(2.0 * (ord_arr - 0.5)))
            length_val = jnp.asarray(length_val, dtype=jnp.float64) / factor
        self.sigma = jnp.asarray(sigma, dtype=jnp.float64).reshape(())
        self.length_yr = jnp.asarray(length_val, dtype=jnp.float64).reshape(())
        self.order = jnp.asarray(order, dtype=jnp.float64).reshape(())
        self.learn_order = bool(learn_order)
        self.zero_mode = bool(zero_mode)

    @property
    def length_scale(self) -> jax.Array:
        """Textbook Matérn length scale in yr: ``sqrt(2 * (order - 1/2)) * length_yr``.

        Read-only and derived from the current ``order`` (``length_yr`` for ``order=inf``).
        """
        factor = jnp.where(jnp.isposinf(self.order), 1.0, jnp.sqrt(2.0 * (self.order - 0.5)))
        return self.length_yr * factor

    def spectrum(self, n_grid: int, dt: ArrayLike) -> jax.Array:
        return field_spectrum(
            n_grid,
            dt,
            self.sigma,
            self.length_yr,
            self.order,
            zero_mode=self.zero_mode,
        )

    _PARAM_SPECS: ClassVar[tuple[_KernelParamSpec, ...]] = (
        _KernelParamSpec("log_sigma", "sigma", DEFAULT_LOG_SIGMA_PRIOR),
        _KernelParamSpec("log_length_yr", "length_yr", DEFAULT_LOG_LENGTH_PRIOR),
        _KernelParamSpec("log_nu", "order", DEFAULT_LOG_NU_PRIOR, "log_shift_half"),
    )

    def _param_specs(self) -> tuple[_KernelParamSpec, ...]:
        return self._PARAM_SPECS if self.learn_order else self._PARAM_SPECS[:2]

    def summarize(self) -> dict[str, float]:
        return {**super().summarize(), "order": float(self.order)}

    def cache_tag(self) -> str:
        if type(self) is not MaternSpectrum:
            return SpectralKernel.cache_tag(self)
        if self.learn_order:
            return f"canon:continuous_matern:zm={self.zero_mode}"
        return f"custom_matern:ord={round(float(self.order), 8)}:zm={self.zero_mode}"


class SquaredExpSpectrum(SpectralKernel):
    r"""Smooth Squared-Exponential (RBF) DCT-II spectrum ``S_j \propto exp(-0.5 ell^2 lambda_j)``.

    ``length_yr`` (years, scalar shape ``()``) *is* the standard squared-exponential length
    scale $\ell$ in $k(r) = \exp(-r^2 / 2\ell^2)$, so no conversion is needed.
    """

    sigma: jax.Array
    length_yr: jax.Array
    zero_mode: bool = eqx.field(static=True)

    def __init__(
        self,
        sigma: ArrayLike = 0.3,
        length_yr: ArrayLike = 5.0,
        *,
        zero_mode: bool = False,
    ) -> None:
        _check_positive_concrete("sigma", sigma, allow_zero=True)
        _check_positive_concrete("length_yr", length_yr)
        self.sigma = jnp.asarray(sigma, dtype=jnp.float64).reshape(())
        self.length_yr = jnp.asarray(length_yr, dtype=jnp.float64).reshape(())
        self.zero_mode = bool(zero_mode)

    def spectrum(self, n_grid: int, dt: ArrayLike) -> jax.Array:
        lam = dct_laplacian_eigenvalues(n_grid, dt)
        log_raw = -0.5 * jnp.square(self.length_yr) * lam
        return _normalize_from_log_spectrum(log_raw, self.sigma, zero_mode=self.zero_mode)

    _PARAM_SPECS: ClassVar[tuple[_KernelParamSpec, ...]] = (
        _KernelParamSpec("log_sigma", "sigma", DEFAULT_LOG_SIGMA_PRIOR),
        _KernelParamSpec("log_length_yr", "length_yr", DEFAULT_LOG_LENGTH_PRIOR),
    )
    _CACHE_PREFIX: ClassVar[str] = "canon:squared_exp"


class QuasiPeriodicSpectrum(SpectralKernel):
    r"""Damped harmonic oscillator (Lorentzian) DCT-II spectrum for quasi-periodic solar cycles.

    Models a wandering solar cycle with angular frequency ``omega_0 = 2 pi / period_yr``
    and quality factor ``Q = quality``:

    .. math::

        S_j \propto \left[(\lambda_j - \omega_0^2)^2 + \frac{\omega_0^2 \lambda_j}{Q^2}\right]^{-1}.
    """

    sigma: jax.Array
    period_yr: jax.Array
    quality: jax.Array
    zero_mode: bool = eqx.field(static=True)

    def __init__(
        self,
        sigma: ArrayLike = 0.2,
        period_yr: ArrayLike = 11.0,
        quality: ArrayLike = 4.0,
        *,
        zero_mode: bool = False,
    ) -> None:
        _check_positive_concrete("sigma", sigma, allow_zero=True)
        _check_positive_concrete("period_yr", period_yr)
        _check_positive_concrete("quality", quality)
        self.sigma = jnp.asarray(sigma, dtype=jnp.float64).reshape(())
        self.period_yr = jnp.asarray(period_yr, dtype=jnp.float64).reshape(())
        self.quality = jnp.asarray(quality, dtype=jnp.float64).reshape(())
        self.zero_mode = bool(zero_mode)

    def spectrum(self, n_grid: int, dt: ArrayLike) -> jax.Array:
        lam = dct_laplacian_eigenvalues(n_grid, dt)
        w0_sq = jnp.square(2.0 * math.pi / self.period_yr)
        denom = jnp.square(lam - w0_sq) + (w0_sq * lam) / jnp.square(self.quality)
        log_raw = -jnp.log(jnp.maximum(denom, 1e-300))
        return _normalize_from_log_spectrum(log_raw, self.sigma, zero_mode=self.zero_mode)

    _PARAM_SPECS: ClassVar[tuple[_KernelParamSpec, ...]] = (
        _KernelParamSpec("log_sigma", "sigma", DEFAULT_LOG_SIGMA_PRIOR),
        _KernelParamSpec("log_period_yr", "period_yr", DEFAULT_LOG_PERIOD_PRIOR),
        _KernelParamSpec(
            "log_q_minus_half", "quality", DEFAULT_LOG_QUALITY_PRIOR, "log_shift_half"
        ),
    )
    _CACHE_PREFIX: ClassVar[str] = "canon:sho_solar"


class SumSpectrum(SpectralKernel):
    """Additive composition ``S(omega) = sum_a S_a(omega)`` of :class:`SpectralKernel` terms."""

    parts: tuple[SpectralKernel, ...]

    def __init__(self, parts: Sequence[SpectralKernel]) -> None:
        items: list[SpectralKernel] = []
        for p in parts:
            if isinstance(p, SumSpectrum):
                items.extend(p.parts)
            elif isinstance(p, SpectralKernel):
                items.append(p)
            else:
                raise TypeError(f"Expected SpectralKernel, got {type(p)!r}.")
        if not items:
            raise ValueError("SumSpectrum requires at least one SpectralKernel.")
        self.parts = tuple(items)

    def spectrum(self, n_grid: int, dt: ArrayLike) -> jax.Array:
        acc = jnp.zeros((int(n_grid),), dtype=jnp.float64)
        for p in self.parts:
            acc = acc + p.spectrum(n_grid, dt)
        return acc

    def param_names(self) -> tuple[str, ...]:
        return tuple(
            f"p{idx + 1}_{nm}"
            for idx, part in enumerate(self.parts)
            for nm in part.param_names()
        )

    def unconstrain_hyperparams(self) -> jax.Array:
        return jnp.concatenate(
            [part.unconstrain_hyperparams() for part in self.parts], axis=0
        )

    def from_unconstrained_hyperparams(self, phi: ArrayLike) -> SumSpectrum:
        p = jnp.asarray(phi, dtype=jnp.float64).reshape(-1)
        if p.shape[0] != self.n_hyperparams:
            raise ValueError(f"Expected {self.n_hyperparams} hyperparameters, got {p.shape[0]}.")
        cursor = 0
        updated: list[SpectralKernel] = []
        for part in self.parts:
            sz = part.n_hyperparams
            updated.append(part.from_unconstrained_hyperparams(p[cursor : cursor + sz]))
            cursor += sz
        return SumSpectrum(updated)

    def hyperprior_log_prob(self, phi: ArrayLike | None = None) -> jax.Array:
        if phi is None:
            acc = jnp.asarray(0.0, dtype=jnp.float64)
            for part in self.parts:
                acc = acc + part.hyperprior_log_prob()
            return acc
        p = jnp.asarray(phi, dtype=jnp.float64).reshape(-1)
        if p.shape[0] != self.n_hyperparams:
            raise ValueError(f"Expected {self.n_hyperparams} hyperparameters, got {p.shape[0]}.")
        cursor = 0
        acc = jnp.asarray(0.0, dtype=jnp.float64)
        for part in self.parts:
            sz = part.n_hyperparams
            acc = acc + part.hyperprior_log_prob(p[cursor : cursor + sz])
            cursor += sz
        return acc

    def summarize(self) -> dict[str, float]:
        return {
            f"p{i + 1}_{k}": v for i, p in enumerate(self.parts) for k, v in p.summarize().items()
        }

    def cache_tag(self) -> str:
        if type(self) is not SumSpectrum:
            return SpectralKernel.cache_tag(self)
        return f"sum:({'+'.join(p.cache_tag() for p in self.parts)})"


class CorrelatedFieldSpectrum(SpectralKernel):
    r"""NIFTy-inspired non-parametric log-amplitude power spectrum on ``ln omega``.

    Models the log-power spectrum across non-zero discrete wavenumbers
    ``omega_j = sqrt(lambda_j)`` (``j = 1, ..., N - 1``) as a power-law slope plus
    smooth integrated cosine basis deviations ``xi_m ~ N(0, 1)`` (Enßlin & Frommert 2011;
    Arras et al. 2022; Edenhofer et al. 2024):

    .. math::

        \ln P_j = \mathrm{slope}\,(\ln\omega_j - \overline{\ln\omega})
        + \mathrm{flexibility}\,\sum_{m=1}^{M_{\mathrm{spec}}} \frac{\xi_m}{m}\sqrt{2}\cos(\pi m u_j),

    where ``u_j in [0, 1]`` linearly spans ``[ln omega_1, ln omega_{N-1}]`` and the
    spectrum is normalized to grid-averaged variance ``sigma^2``.
    """

    sigma: jax.Array
    slope: jax.Array
    log_deviations: jax.Array
    flexibility: float = eqx.field(static=True)
    zero_mode: bool = eqx.field(static=True)

    def __init__(
        self,
        sigma: ArrayLike = 0.3,
        slope: ArrayLike = -2.0,
        log_deviations: ArrayLike | None = None,
        *,
        n_modes: int = 4,
        flexibility: float = 0.5,
        zero_mode: bool = False,
    ) -> None:
        _check_positive_concrete("sigma", sigma, allow_zero=True)
        if float(flexibility) < 0.0:
            raise ValueError(f"flexibility must be >= 0, got {flexibility}.")
        if log_deviations is None:
            devs = jnp.zeros((int(n_modes),), dtype=jnp.float64)
        else:
            devs = jnp.asarray(log_deviations, dtype=jnp.float64).reshape(-1)
            if devs.shape[0] < 1:
                raise ValueError("log_deviations must be non-empty.")
        self.sigma = jnp.asarray(sigma, dtype=jnp.float64).reshape(())
        self.slope = jnp.asarray(slope, dtype=jnp.float64).reshape(())
        self.log_deviations = devs
        self.flexibility = float(flexibility)
        self.zero_mode = bool(zero_mode)

    def spectrum(self, n_grid: int, dt: ArrayLike) -> jax.Array:
        n = int(n_grid)
        if n <= 1:
            return _normalize_from_log_spectrum(
                jnp.zeros((n,), dtype=jnp.float64), self.sigma, zero_mode=self.zero_mode
            )
        lam = dct_laplacian_eigenvalues(n, dt)
        log_w = 0.5 * jnp.log(jnp.maximum(lam[1:], 1e-300))
        centred = log_w - jnp.mean(log_w)
        span = jnp.maximum(log_w[-1] - log_w[0], 1e-12)
        u = (log_w - log_w[0]) / span  # (N - 1,) in [0, 1]

        m_idx = jnp.arange(1, self.log_deviations.shape[0] + 1, dtype=jnp.float64)
        basis = (math.sqrt(2.0) / m_idx[:, None]) * jnp.cos(
            math.pi * m_idx[:, None] * u[None, :]
        )
        log_pos = self.slope * centred + self.flexibility * (self.log_deviations @ basis)
        log_raw = jnp.concatenate([log_pos[:1], log_pos], axis=0)
        return _normalize_from_log_spectrum(log_raw, self.sigma, zero_mode=self.zero_mode)

    _PARAM_SPECS: ClassVar[tuple[_KernelParamSpec, ...]] = (
        _KernelParamSpec("log_sigma", "sigma", DEFAULT_LOG_SIGMA_PRIOR),
        _KernelParamSpec("slope", "slope", DEFAULT_SLOPE_PRIOR, "identity"),
        _KernelParamSpec("xi_spec", "log_deviations", (0.0, 1.0), "identity", "rms_xi"),
    )

    def cache_tag(self) -> str:
        if type(self) is not CorrelatedFieldSpectrum:
            return SpectralKernel.cache_tag(self)
        m, flex = int(self.log_deviations.shape[0]), round(float(self.flexibility), 8)
        return f"custom_cf:m={m}:flex={flex}:zm={self.zero_mode}"


# =============================================================================
# 2. Standardized Signal Field ProductionTerms (GaussianField & LogGaussianField)
# =============================================================================


def _kernel_lengths(kernel: SpectralKernel) -> list[Any]:
    """Correlation lengths (yr) of the kernel's smooth parts; Matern in the textbook convention."""
    if isinstance(kernel, SumSpectrum):
        return [x for part in kernel.parts for x in _kernel_lengths(part)]
    if isinstance(kernel, MaternSpectrum):
        return [kernel.length_scale]
    return [kernel.length_yr] if isinstance(kernel, SquaredExpSpectrum) else []


def _field_omega_bounds(n_grid: int, dt: float) -> tuple[float, float]:
    """Return ``(omega_1, omega_{N-1})`` non-zero DCT-II angular wavenumber bounds (rad/yr)."""
    n = int(n_grid)
    if n <= 1:
        return (0.02, 4.0)
    dt_f = float(dt)
    w_lo = (2.0 / dt_f) * math.sin(0.5 * math.pi / n)
    w_hi = (2.0 / dt_f) * math.sin(0.5 * math.pi * (n - 1) / n)
    return (max(w_lo, 1e-150), max(w_hi, 1e-150))


def _spectral_part_char_scale(part: SpectralKernel) -> jax.Array:
    """Characteristic correlation timescale ``ell_char`` (yr) for spectral quadrature."""
    if isinstance(part, MaternSpectrum):
        return jnp.asarray(part.length_yr, dtype=jnp.float64).reshape(())
    if isinstance(part, SquaredExpSpectrum):
        return jnp.asarray(part.length_yr, dtype=jnp.float64).reshape(())
    if isinstance(part, QuasiPeriodicSpectrum):
        return jnp.asarray(part.period_yr, dtype=jnp.float64).reshape(()) / (2.0 * math.pi)
    if isinstance(part, CorrelatedFieldSpectrum):
        return jnp.asarray(1.0, dtype=jnp.float64)
    raise TypeError(f"Unsupported SpectralKernel part {type(part).__name__!r} for stationary_cbm_spectral_cov.")


def _spectral_quad_grid(
    ell_char: ArrayLike,
    *,
    n_quad: int = 128,
    omega_bounds: tuple[float, float] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Composite Gauss–Legendre frequency grid resolving decay, solar-cycle, and tail regimes."""
    if n_quad == 128:
        gl_x, gl_w = _GLEG128_X, _GLEG128_W
    else:
        gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    xi = 0.5 * (jnp.asarray(gl_x, dtype=jnp.float64) + 1.0)
    w_xi = 0.5 * jnp.asarray(gl_w, dtype=jnp.float64)

    ell = jnp.asarray(ell_char, dtype=jnp.float64).reshape(())
    w_max = jnp.hypot(1e5, 2e5 / jnp.hypot(ell, 1e-3))

    cuts = [float(v) for v in omega_bounds] if omega_bounds is not None else []
    c0_lo = 1e-6
    w_z1_hi = 0.05
    w_z2_hi = 4.0

    # Zone 1: [0, 0.05] sinh near 0 (radiocarbon decay λ_14), split at any bound < 0.05
    z1_cuts = sorted(c for c in cuts if 1e-12 < c < w_z1_hi - 1e-12)
    z1_first = z1_cuts[0] if z1_cuts else w_z1_hi
    alpha_lo = math.asinh(z1_first / c0_lo)
    om_parts: list[jax.Array] = [c0_lo * jnp.sinh(alpha_lo * xi)]
    dw_parts: list[jax.Array] = [w_xi * (c0_lo * alpha_lo * jnp.cosh(alpha_lo * xi))]
    z1_rest = [*z1_cuts, w_z1_hi]
    for e_lo, e_hi in zip(z1_rest[:-1], z1_rest[1:]):
        if e_hi > e_lo * (1.0 + 1e-12):
            ln_span = math.log(e_hi / e_lo)
            om_seg = e_lo * jnp.exp(ln_span * xi)
            om_parts.append(om_seg)
            dw_parts.append(w_xi * om_seg * ln_span)

    # Zone 2: [0.05, 4.0] log-spaced GL panels, split at any bound in (0.05, 4.0)
    z2_edges = [w_z1_hi, 0.5, w_z2_hi]
    for c in cuts:
        if w_z1_hi < c < w_z2_hi and all(abs(c - e) > 1e-9 for e in z2_edges):
            z2_edges.append(c)
    z2_edges.sort()
    for e_lo, e_hi in zip(z2_edges[:-1], z2_edges[1:]):
        ln_span = math.log(e_hi / e_lo)
        om_seg = e_lo * jnp.exp(ln_span * xi)
        om_parts.append(om_seg)
        dw_parts.append(w_xi * om_seg * ln_span)

    # Zone 3: [4.0, w_max], inserting log panels for any bound > 4.0 before shifted sinh tail
    z3_cuts = sorted(c for c in cuts if c > w_z2_hi + 1e-9)
    z3_start = w_z2_hi
    for c in z3_cuts:
        ln_span = math.log(c / z3_start)
        om_seg = z3_start * jnp.exp(ln_span * xi)
        om_parts.append(om_seg)
        dw_parts.append(w_xi * om_seg * ln_span)
        z3_start = c
    c0_hi = 0.2
    w_tail_hi = jnp.maximum(w_max, z3_start * 10.0)
    alpha_hi = jnp.arcsinh((w_tail_hi - z3_start) / c0_hi)
    om_parts.append(z3_start + c0_hi * jnp.sinh(alpha_hi * xi))
    dw_parts.append(w_xi * (c0_hi * alpha_hi * jnp.cosh(alpha_hi * xi)))

    return jnp.concatenate(om_parts), jnp.concatenate(dw_parts)


def _part_quad_grid(
    part: SpectralKernel,
    *,
    n_quad: int = 128,
    omega_bounds: tuple[float, float] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return an accurate composite Gauss–Legendre frequency grid tailored to one kernel part."""
    if not isinstance(part, (QuasiPeriodicSpectrum, CorrelatedFieldSpectrum)):
        return _spectral_quad_grid(_spectral_part_char_scale(part), n_quad=n_quad)

    if n_quad == 128:
        gl_x, gl_w = _GLEG128_X, _GLEG128_W
    else:
        gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    xi = 0.5 * (jnp.asarray(gl_x, dtype=jnp.float64) + 1.0)
    w_xi = 0.5 * jnp.asarray(gl_w, dtype=jnp.float64)
    c0_lo = 1e-6

    if isinstance(part, QuasiPeriodicSpectrum):
        w0 = 2.0 * math.pi / jnp.asarray(part.period_yr, dtype=jnp.float64).reshape(())
        q_val = jnp.asarray(part.quality, dtype=jnp.float64).reshape(())
        gamma = jnp.maximum(w0 / (2.0 * q_val), 1e-9)
        w_split = jnp.minimum(0.05, 0.5 * w0)
        w_max = jnp.maximum(1e5, 200.0 * w0)

        alpha_0 = jnp.arcsinh(w_split / c0_lo)
        om_0 = c0_lo * jnp.sinh(alpha_0 * xi)
        dw_0 = w_xi * (c0_lo * alpha_0 * jnp.cosh(alpha_0 * xi))

        alpha_lo = jnp.arcsinh((w0 - w_split) / gamma)
        om_lo = w0 - gamma * jnp.sinh(alpha_lo * (1.0 - xi))
        dw_lo = w_xi * (gamma * alpha_lo * jnp.cosh(alpha_lo * (1.0 - xi)))

        alpha_hi = jnp.arcsinh((w_max - w0) / gamma)
        om_hi = w0 + gamma * jnp.sinh(alpha_hi * xi)
        dw_hi = w_xi * (gamma * alpha_hi * jnp.cosh(alpha_hi * xi))
        return jnp.concatenate([om_0, om_lo, om_hi]), jnp.concatenate([dw_0, dw_lo, dw_hi])

    # CorrelatedFieldSpectrum: strictly [w_lo, w_hi] when zero_mode=False; [0, w_hi] when zero_mode=True
    w_lo, w_hi = (0.02, 4.0) if omega_bounds is None else omega_bounds
    w_lo_f = max(float(w_lo), 1e-12)
    w_hi_f = max(float(w_hi), w_lo_f * (1.0 + 1e-9))
    ln_span = math.log(w_hi_f / w_lo_f)
    om_band = w_lo_f * jnp.exp(ln_span * xi)
    dw_band = w_xi * om_band * ln_span
    if not part.zero_mode:
        return om_band, dw_band

    w_split_f = min(0.05, w_lo_f)
    alpha_0 = math.asinh(w_split_f / c0_lo)
    om_parts_cf: list[jax.Array] = [c0_lo * jnp.sinh(alpha_0 * xi)]
    dw_parts_cf: list[jax.Array] = [w_xi * (c0_lo * alpha_0 * jnp.cosh(alpha_0 * xi))]
    if w_lo_f > w_split_f * (1.0 + 1e-9):
        om_parts_cf.append(w_split_f + (w_lo_f - w_split_f) * xi)
        dw_parts_cf.append(w_xi * (w_lo_f - w_split_f))
    om_parts_cf.append(om_band)
    dw_parts_cf.append(dw_band)
    return jnp.concatenate(om_parts_cf), jnp.concatenate(dw_parts_cf)


def _spectral_part_log_raw(
    part: SpectralKernel,
    omegas: jax.Array,
    *,
    omega_bounds: tuple[float, float] | None = None,
) -> jax.Array:
    """Continuous unnormalized log-power shape ``ln P_tilde(omega^2)`` on ``omegas``."""
    lam = jnp.square(omegas)
    if isinstance(part, MaternSpectrum):
        ord_np = _concrete(part.order)
        if ord_np is not None and bool(np.isposinf(np.asarray(ord_np, dtype=np.float64))):
            return -0.5 * jnp.square(part.length_yr) * lam
        return -part.order * jnp.log1p(jnp.square(part.length_yr) * lam)
    if isinstance(part, SquaredExpSpectrum):
        return -0.5 * jnp.square(part.length_yr) * lam
    if isinstance(part, QuasiPeriodicSpectrum):
        w0_sq = jnp.square(2.0 * math.pi / part.period_yr)
        denom = jnp.square(lam - w0_sq) + (w0_sq * lam) / jnp.square(part.quality)
        return -jnp.log(jnp.maximum(denom, 1e-300))
    if isinstance(part, CorrelatedFieldSpectrum):
        w_lo, w_hi = (0.02, 4.0) if omega_bounds is None else omega_bounds
        w_lo_f = max(float(w_lo), 1e-12)
        w_hi_f = max(float(w_hi), w_lo_f * (1.0 + 1e-9))
        ln_w_lo = math.log(w_lo_f)
        ln_w_hi = math.log(w_hi_f)
        log_w = jnp.log(jnp.maximum(omegas, w_lo_f))
        centred = log_w - 0.5 * (ln_w_lo + ln_w_hi)
        u = jnp.clip((log_w - ln_w_lo) / max(ln_w_hi - ln_w_lo, 1e-12), 0.0, 1.0)
        m_idx = jnp.arange(1, part.log_deviations.shape[0] + 1, dtype=jnp.float64)
        basis = (math.sqrt(2.0) / m_idx[:, None]) * jnp.cos(
            math.pi * m_idx[:, None] * u[None, :]
        )
        return part.slope * centred + part.flexibility * (part.log_deviations @ basis)
    raise TypeError(
        f"Unsupported SpectralKernel part {type(part).__name__!r} for stationary_cbm_spectral_cov."
    )


def _spectral_kernel_quad_weights(
    spectral_kernel: SpectralKernel,
    omegas: jax.Array,
    dw_total: jax.Array,
    *,
    variance_scale: ArrayLike = 1.0,
    omega_bounds: tuple[float, float] | None = None,
) -> jax.Array:
    """Normalized quadrature weights ``w_q`` for stationary pre-history covariance."""
    parts = spectral_kernel.parts if isinstance(spectral_kernel, SumSpectrum) else (spectral_kernel,)
    v_scale = jnp.asarray(variance_scale, dtype=jnp.float64).reshape(())
    total_weights = jnp.zeros_like(omegas, dtype=jnp.float64)
    w_lo_cf, w_hi_cf = (0.02, 4.0) if omega_bounds is None else (
        float(omega_bounds[0]),
        float(omega_bounds[1]),
    )
    for part in parts:
        log_raw = _spectral_part_log_raw(part, omegas, omega_bounds=omega_bounds)
        sig = jnp.asarray(part.sigma, dtype=jnp.float64).reshape(())
        if isinstance(part, SquaredExpSpectrum):
            log_norm = 0.5 * math.log(0.5 * math.pi) - jnp.log(part.length_yr)
            part_w = jnp.where(
                sig > 0.0,
                v_scale * jnp.square(sig) * dw_total * jnp.exp(log_raw - log_norm),
                0.0,
            )
        elif isinstance(part, MaternSpectrum):
            ord_np = _concrete(part.order)
            if ord_np is not None and bool(np.isposinf(np.asarray(ord_np, dtype=np.float64))):
                log_norm = 0.5 * math.log(0.5 * math.pi) - jnp.log(part.length_yr)
                part_w = jnp.where(
                    sig > 0.0,
                    v_scale * jnp.square(sig) * dw_total * jnp.exp(log_raw - log_norm),
                    0.0,
                )
            else:
                # Exact [0, inf) Beta integral avoids finite-cutoff inflation as order -> 0.5+
                p_val = jnp.asarray(part.order, dtype=jnp.float64).reshape(())
                p_valid = p_val > 0.5
                p_safe = jnp.where(p_valid, p_val, 1.0)
                log_norm = (
                    0.5 * math.log(math.pi)
                    - math.log(2.0)
                    - jnp.log(part.length_yr)
                    + _gammaln(p_safe - 0.5)
                    - _gammaln(p_safe)
                )
                w_analytic = v_scale * jnp.square(sig) * dw_total * jnp.exp(log_raw - log_norm)
                shift = jnp.max(log_raw)
                dw_raw = dw_total * jnp.exp(log_raw - shift)
                denom = jnp.sum(dw_raw)
                w_grid = v_scale * jnp.square(sig) * dw_raw / jnp.where(denom > 0.0, denom, 1.0)
                part_w = jnp.where(sig > 0.0, jnp.where(p_valid, w_analytic, w_grid), 0.0)
        else:
            if isinstance(part, CorrelatedFieldSpectrum):
                if part.zero_mode:
                    in_band = omegas <= w_hi_cf * (1.0 + 1e-12)
                else:
                    in_band = (omegas >= w_lo_cf * (1.0 - 1e-12)) & (
                        omegas <= w_hi_cf * (1.0 + 1e-12)
                    )
                masked_log = jnp.where(in_band, log_raw, -jnp.inf)
                shift = jnp.max(masked_log)
                raw = jnp.where(
                    in_band,
                    jnp.exp(log_raw - jnp.where(jnp.isfinite(shift), shift, 0.0)),
                    0.0,
                )
            else:
                shift = jnp.max(log_raw)
                raw = jnp.exp(log_raw - shift)
            dw_raw = dw_total * raw
            denom = jnp.sum(dw_raw)
            part_w = jnp.where(
                (denom > 0.0) & (sig > 0.0),
                v_scale * jnp.square(sig) * dw_raw / jnp.where(denom > 0.0, denom, 1.0),
                0.0,
            )
        total_weights = total_weights + part_w
    return total_weights


def stationary_cbm_spectral_cov(
    A: ArrayLike,
    b: ArrayLike,
    spectral_kernel: SpectralKernel,
    *,
    alpha_unit: ArrayLike = 1.0,
    variance_scale: ArrayLike = 1.0,
    n_quad: int = 128,
    jitter: float = 1e-13,
    omega_bounds: tuple[float, float] | None = None,
) -> tuple[jax.Array, jax.Array]:
    r"""Stationary pre-history CBM covariance ``(Sigma_{y,0}, root_y0)`` from a :class:`SpectralKernel`.

    Evaluates the continuous Wiener–Khinchin frequency integral

    .. math::

        \Sigma_{y,0} = \int_0^\infty \operatorname{Re}\!\left[
            (i\omega I - A)^{-1} b_{\mathrm{eff}} b_{\mathrm{eff}}^\top (-i\omega I - A^\top)^{-1}
        \right] \frac{S(\omega)}{\pi}\,d\omega

    using composite Gauss–Legendre quadrature tailored to each elementary spectral component
    (sinh-clustered around the Lorentzian peak for :class:`QuasiPeriodicSpectrum`, band-limited
    to ``omega_bounds`` for :class:`CorrelatedFieldSpectrum`, and three-zone decay/log/tail
    quadrature for Matérn and squared-exponential spectra), normalizing each component on its
    quadrature domain to integrated variance ``variance_scale * sigma^2``.

    Notes
    -----
    - For :class:`MaternSpectrum` (``order > 0.5``) and :class:`SquaredExpSpectrum`,
      normalization uses the exact ``[0, inf)`` analytical integral so rough fractional
      Matérn tails (``order -> 0.5+``) are not inflated by finite quadrature cutoffs.
    - For :class:`CorrelatedFieldSpectrum`, ``omega_bounds`` (default ``(0.02, 4.0)`` rad/yr,
      or the field's DCT wavenumber band ``(omega_1, omega_{N-1})`` when derived from a field)
      sets the cosine-deviation coordinate ``u in [0, 1]`` and band support: strictly
      ``[omega_lo, omega_hi]`` with zero power outside when ``zero_mode=False`` (default),
      or ``[0, omega_hi]`` with a flat extension below ``omega_lo`` when ``zero_mode=True``.
      This keeps ``sigma`` consistent with the in-window spectrum for all slopes including
      ``slope > -1``.
    - In field fits, the resulting pre-history state ``delta_y(t_start)`` is modelled as a
      zero-mean Gaussian independent of the in-window DCT modes (a modelling choice that
      neglects pre-history/in-window cross-correlation for ``length_yr >> window`` and any
      non-zero steady production offset ``q_mean * template[0] - q_std``).
    """
    if not isinstance(spectral_kernel, SpectralKernel):
        raise TypeError(
            f"Expected SpectralKernel, got {type(spectral_kernel).__name__!r}."
        )
    a_mat = jnp.asarray(A, dtype=jnp.float64)
    b_eff = jnp.asarray(alpha_unit, dtype=jnp.float64) * jnp.asarray(
        b, dtype=jnp.float64
    ).reshape(-1)
    n_b = a_mat.shape[0]
    parts = spectral_kernel.parts if isinstance(spectral_kernel, SumSpectrum) else (spectral_kernel,)
    sigma_y0 = jnp.zeros((n_b, n_b), dtype=jnp.float64)
    for part in parts:
        omegas, dw_total = _part_quad_grid(part, n_quad=n_quad, omega_bounds=omega_bounds)
        u_mat, v_mat = _solve_complex_resolvents(a_mat, b_eff, omegas)
        quad_weights = _spectral_kernel_quad_weights(
            part,
            omegas,
            dw_total,
            variance_scale=variance_scale,
            omega_bounds=omega_bounds,
        )
        sigma_y0 = (
            sigma_y0
            + (u_mat * quad_weights[None, :]) @ u_mat.T
            + (v_mat * quad_weights[None, :]) @ v_mat.T
        )
    sigma_y0 = 0.5 * (sigma_y0 + sigma_y0.T)
    root_y0 = _safe_psd_root(sigma_y0, jitter=jitter)
    return sigma_y0, root_y0


def _log_gaussian_variance_scale(
    spectral_kernel: SpectralKernel,
    q_mean: ArrayLike,
    template: jax.Array | None = None,
    mean_floor: float = 1e-3,
) -> jax.Array:
    """Moment-matched ``Q(t)`` variance multiplier ``q_mean^2 * expm1(sigma^2) / sigma^2``.

    Notes
    -----
    This is a second-order moment-matched approximation that preserves the Gaussian
    log-field spectral shape rather than expanding the full log-normal autocovariance
    series ``sum_{k >= 1} (sigma^{2k} / k!) rho(tau)^k``; on reservoir variances the
    approximation differs from the exact log-normal series by ~3% at ``sigma = 0.35``
    and ~30% at ``sigma = 1.0``.
    """
    parts = spectral_kernel.parts if isinstance(spectral_kernel, SumSpectrum) else (spectral_kernel,)
    sq = jnp.asarray(0.0, dtype=jnp.float64)
    for part in parts:
        sq = sq + jnp.square(jnp.asarray(part.sigma, dtype=jnp.float64).reshape(()))
    ratio = jnp.where(
        sq > 1e-8,
        jnp.expm1(sq) / jnp.where(sq > 1e-8, sq, 1.0),
        1.0 + 0.5 * sq,
    )
    scale = jnp.square(jnp.asarray(q_mean, dtype=jnp.float64).reshape(())) * ratio
    if template is not None:
        t0 = jnp.maximum(jnp.asarray(template, dtype=jnp.float64)[0], mean_floor)
        scale = scale * jnp.square(t0)
    return scale
