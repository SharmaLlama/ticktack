"""Information Field Theory (IFT) production fields, MacKay evidence, and GP kernel selection.

Implements a reflecting-boundary cosine (DCT-II) signal-field architecture and
empirical-Bayes diagnostics (Enßlin et al. 2009; Arras et al. 2022; Edenhofer et al. 2024;
MacKay 1992) for 1D cosmic-ray ``14C`` production histories in ``ticktack 2.0``:

* **1D DCT-II spectra & composable spectral kernels**:
  :func:`dct_laplacian_eigenvalues`, :func:`field_spectrum`, :class:`SpectralKernel`,
  :class:`MaternSpectrum`, :class:`SquaredExpSpectrum`, :class:`QuasiPeriodicSpectrum`,
  :class:`CorrelatedFieldSpectrum`, and :class:`SumSpectrum`.
* **Whitened signal-field production terms**:
  :class:`GaussianField` (linear standardized DCT-II excitations ``z ~ N(0, I)``) and
  :class:`LogGaussianField` (strictly positive log-normal field ``Q(t) > 0``), backed
  by the precomputed first-order-hold operator :func:`build_dct_response_matrix`.
* **Wiener / MAP fitting, Laplace evidence, posterior draws, & noise diagnostics**:
  :func:`fit_ift_field`, :func:`log_evidence`, :func:`laplace_samples`, and MacKay's
  fixed-point :func:`error_scale` (global ``float`` and per-series ``dict[str, float]``).
* **Automatic empirical-Bayes GP kernel optimization & model selection**:
  :func:`evidence_grid`, :func:`optimize_gp_kernel`, and :func:`select_gp_kernel`
  across eight candidate spectral families with Laplace hyper-Occam penalties.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import hashlib
import math
import operator
import sys
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Self
import warnings

if TYPE_CHECKING:
    from tinygp import kernels as tgk

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.fft import dct as _jax_dct
from jax.scipy.fft import idct as _jax_idct
import jax.scipy.linalg as jsl
from jax.scipy.special import gammaln as _gammaln
from jax.typing import ArrayLike
import numpy as np
import numpyro  # noqa: F401
import numpyro.distributions as dist
import numpyro.distributions.distribution as _np_dist_mod
import optimistix as optx

if not hasattr(dist, "distribution"):
    dist.distribution = _np_dist_mod
from scipy.linalg import solve_triangular as _scipy_solve_triangular
from scipy.optimize import minimize as _scipy_minimize
import zodiax as zdx

from ._utils import _concrete, _safe_psd_root
from .cbm import CarbonBoxModel, SubspaceCBM
from .constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
from .data import Dataset, TreeRingSeries
from .linear import (
    LinearMarginal,
    _GLEG128_W,
    _GLEG128_X,
    _solve_complex_resolvents,
    hierarchical_offset_design,
    posterior as _linear_posterior_std,
    stationary_cbm_gp_cov,
    whiten_qr,
)
from .model import RadiocarbonModel, _require_hemisphere_for_t_fine
from .production import (
    GriddedProduction,
    MiyakeSpike,
    ProductionSum,
    ProductionTerm,
    SteadyProduction,
)
from .solvers import ExactLinearSolver, _modal_decomposition, van_loan_foh_blocks

__all__ = [
    "dct2",
    "idct2",
    "dct_laplacian_eigenvalues",
    "dct_knot_variance",
    "field_spectrum",
    "stationary_cbm_spectral_cov",
    "SpectralKernel",
    "MaternSpectrum",
    "SquaredExpSpectrum",
    "QuasiPeriodicSpectrum",
    "SumSpectrum",
    "CorrelatedFieldSpectrum",
    "GaussianField",
    "LogGaussianField",
    "DCTResponseOperator",
    "LinearizedDCTOperator",
    "build_dct_response_operator",
    "build_linearized_dct_operator",
    "build_dct_response_matrix",
    "predict_field_d14c",
    "IFTFieldFitResult",
    "fit_ift_field",
    "fit_field",
    "log_evidence",
    "laplace_samples",
    "error_scale",
    "apply_error_scale",
    "EvidenceGridResult",
    "evidence_grid",
    "OptimizedKernelResult",
    "optimize_gp_kernel",
    "KernelSelectionResult",
    "select_gp_kernel",
]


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


def _as_dataset(dataset_or_series: Dataset | TreeRingSeries) -> Dataset:
    """Wrap a single :class:`TreeRingSeries` into a :class:`Dataset` if needed."""
    if isinstance(dataset_or_series, Dataset):
        return dataset_or_series
    if isinstance(dataset_or_series, TreeRingSeries):
        return Dataset((dataset_or_series,), name=dataset_or_series.name)
    raise TypeError(
        f"Expected Dataset or TreeRingSeries, got {type(dataset_or_series)!r}."
    )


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
        frame.f_code.co_filename == __file__ or "/equinox/" in frame.f_code.co_filename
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


# =============================================================================
# 3. Precomputed First-Order-Hold DCT-II Response Operator
# =============================================================================


class DCTResponseOperator(zdx.Base):
    """Precomputed exact FOH seasonal-window CBM response on a uniform DCT-II grid."""

    w_grid: jax.Array
    w_dct: jax.Array
    ss_d14c: jax.Array
    box_activity_ratios: jax.Array
    steady_unit_response: jax.Array
    init_state_basis: jax.Array
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    n_grid: int = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    dataset_digest: str = eqx.field(static=True, default="")
    template_digest: str = eqx.field(static=True, default="")
    cbm_digest: str = eqx.field(static=True, default="")

    @property
    def t_grid(self) -> jax.Array:
        return jnp.linspace(self.t_start, self.t_end, self.n_grid, dtype=jnp.float64)

    def evaluate_init_state_basis(self, _alpha: ArrayLike | None = None) -> jax.Array:
        """Return ``init_state_basis`` (compatible with :meth:`LinearizedDCTOperator.evaluate_init_state_basis`)."""
        return self.init_state_basis


def _compute_dataset_digest(cbm: CarbonBoxModel, dataset: Dataset) -> str:
    """Deterministic SHA-256 fingerprint of ``(sub_t_starts, sub_t_ends, weights, box_indices)``."""
    h = hashlib.sha256()
    h.update(
        f"nb={cbm.n_boxes};ns={dataset.n_series};no={dataset.n_obs};".encode()
    )
    for s in dataset.series:
        sub_s, sub_e, w_sub = s.quadrature_windows()
        box_idx = int(cbm.box_index(s.box_name, hemisphere=s.hemisphere))
        h.update(f"s:{s.name}:b={box_idx}:sh={sub_s.shape};".encode())
        for arr in (sub_s, sub_e, w_sub):
            arr_np = _concrete(arr)
            if arr_np is None:
                return ""
            arr_f = np.asarray(arr_np, dtype=np.float64)
            h.update(np.ascontiguousarray(np.round(arr_f, 12)).tobytes())
    return h.hexdigest()


def _compute_template_digest(template: ArrayLike | None) -> str:
    """Deterministic SHA-256 fingerprint for an optional grid envelope ``template``."""
    if template is None:
        return "none"
    t_np = _concrete(template)
    if t_np is None:
        return ""
    t_f = np.asarray(t_np, dtype=np.float64)
    h = hashlib.sha256()
    h.update(f"sh={t_f.shape};".encode())
    h.update(np.ascontiguousarray(np.round(t_f, 14)).tobytes())
    return h.hexdigest()


def _pack_dataset_quadrature(
    cbm: CarbonBoxModel,
    dataset: Dataset,
) -> tuple[jax.Array, jax.Array, tuple[tuple[jax.Array, int, int, jax.Array, int], ...]]:
    """Pack deduplicated sub-window start/end times and series gather indices (JIT-trace safe)."""
    starts_np_list: list[np.ndarray] = []
    ends_np_list: list[np.ndarray] = []
    starts_jnp_list: list[jax.Array] = []
    ends_jnp_list: list[jax.Array] = []
    raw_specs: list[tuple[int, int, int, jax.Array, int]] = []
    is_traced = False
    cursor = 0
    for s in dataset.series:
        sub_s, sub_e, w_sub = s.quadrature_windows()  # (N_s, M_s), (N_s, M_s), (N_s, M_s)
        n_s, m_s = int(sub_s.shape[0]), int(sub_s.shape[1])
        box_idx = int(cbm.box_index(s.box_name, hemisphere=s.hemisphere))
        s_np = _concrete(sub_s)
        e_np = _concrete(sub_e)
        if s_np is None or e_np is None:
            is_traced = True
        else:
            starts_np_list.append(np.asarray(s_np, dtype=np.float64).reshape(-1))
            ends_np_list.append(np.asarray(e_np, dtype=np.float64).reshape(-1))
        starts_jnp_list.append(jnp.asarray(sub_s, dtype=jnp.float64).reshape(-1))
        ends_jnp_list.append(jnp.asarray(sub_e, dtype=jnp.float64).reshape(-1))
        raw_specs.append((cursor, n_s, m_s, w_sub, box_idx))
        cursor += n_s * m_s

    if is_traced:
        uniq_s = jnp.concatenate(starts_jnp_list, axis=0)
        uniq_e = jnp.concatenate(ends_jnp_list, axis=0)
        specs_traced: list[tuple[jax.Array, int, int, jax.Array, int]] = []
        for start_idx, n_s, m_s, w_sub, box_idx in raw_specs:
            end_idx = start_idx + n_s * m_s
            inv_slice = jnp.arange(start_idx, end_idx, dtype=jnp.int32)
            specs_traced.append((inv_slice, n_s, m_s, w_sub, box_idx))
        return uniq_s, uniq_e, tuple(specs_traced)

    s_cat = np.concatenate(starts_np_list, axis=0)
    e_cat = np.concatenate(ends_np_list, axis=0)
    pairs = np.column_stack([np.round(s_cat, 11), np.round(e_cat, 11)])
    _, first_idx, inv_all = np.unique(
        pairs, axis=0, return_index=True, return_inverse=True
    )
    uniq_s = jnp.asarray(s_cat[first_idx], dtype=jnp.float64)
    uniq_e = jnp.asarray(e_cat[first_idx], dtype=jnp.float64)
    specs: list[tuple[jax.Array, int, int, jax.Array, int]] = []
    for start_idx, n_s, m_s, w_sub, box_idx in raw_specs:
        end_idx = start_idx + n_s * m_s
        inv_slice = jnp.asarray(inv_all[start_idx:end_idx], dtype=jnp.int32)
        specs.append((inv_slice, n_s, m_s, w_sub, box_idx))
    return uniq_s, uniq_e, tuple(specs)


def _phi123_scalar(z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact, smooth ``(phi_1(z), phi_2(z), phi_3(z))`` with Taylor guard near ``z = 0``."""
    small = jnp.abs(z) < 1e-3
    z_safe = jnp.where(small, 1.0, z)
    p1_big = jnp.expm1(z_safe) / z_safe
    p2_big = (p1_big - 1.0) / z_safe
    p3_big = (p2_big - 0.5) / z_safe

    z2 = z * z
    z3 = z2 * z
    z4 = z2 * z2
    p1_sm = 1.0 + z / 2.0 + z2 / 6.0 + z3 / 24.0 + z4 / 120.0
    p2_sm = 0.5 + z / 6.0 + z2 / 24.0 + z3 / 120.0 + z4 / 720.0
    p3_sm = (1.0 / 6.0) + z / 24.0 + z2 / 120.0 + z3 / 720.0 + z4 / 5040.0

    return (
        jnp.where(small, p1_sm, p1_big),
        jnp.where(small, p2_sm, p2_big),
        jnp.where(small, p3_sm, p3_big),
    )


@eqx.filter_jit
def _compute_dct_operator_jit(  # shape-exempt(carbon): core JIT operator kernel adding static cbm_digest cache tag
    cbm: CarbonBoxModel,
    q_std: jax.Array,
    alpha_unit: jax.Array,
    t_start: float,
    t_end: float,
    n_grid: int,
    flat_starts: jax.Array,
    flat_ends: jax.Array,
    specs: tuple[tuple[jax.Array, int, int, jax.Array, int], ...],
    template: jax.Array | None,
    dataset_digest: str = "",
    template_digest: str = "none",
    cbm_digest: str = "",
) -> DCTResponseOperator:
    """Direct FOH DCT response operator (modal scalar path + low-RAM Van Loan fallback)."""
    dt_f = (t_end - t_start) / float(n_grid - 1)
    t0_arr = jnp.asarray(t_start, dtype=jnp.float64)
    dt_arr = jnp.asarray(dt_f, dtype=jnp.float64)

    A = cbm.matrix_A()
    n = cbm.n_boxes
    b_scaled = jnp.asarray(alpha_unit, dtype=jnp.float64) * cbm.production_vector()
    trop_idx = jnp.asarray(cbm.topology.trop_box_indices, dtype=jnp.int32)
    y_ss = cbm.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
    m_rel = cbm.relative_reservoir_masses()
    y_trop = jnp.sum(y_ss[trop_idx])
    r_ss_ratio = (y_ss / y_trop) / m_rel
    ss_all = 1000.0 * (r_ss_ratio - 1.0)

    b_tot = n_grid + n
    dq_mat = jnp.concatenate(
        [jnp.eye(n_grid, dtype=jnp.float64), jnp.zeros((n_grid, n), dtype=jnp.float64)],
        axis=1,
    )
    m_tot = flat_starts.shape[0]
    queries = jnp.concatenate([flat_starts, flat_ends], axis=0)
    n_cells = n_grid - 1
    pos = (queries - t0_arr) / dt_arr
    idx = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, n_cells - 1)
    s_all = jnp.clip(queries - (t0_arr + idx * dt_arr), 0.0, dt_arr)

    modal = _modal_decomposition(A, cbm=cbm)
    if modal is not None:
        lam, V, V_inv = modal
        dtype_m = lam.dtype
        b_tilde = V_inv @ b_scaled.astype(dtype_m)
        dy0_tilde = jnp.concatenate(
            [jnp.zeros((n, n_grid), dtype=dtype_m), V_inv],
            axis=1,
        )

        z_dt = lam * dt_arr
        phi0_dt = jnp.exp(z_dt)
        p1_dt, p2_dt, p3_dt = _phi123_scalar(z_dt)
        g0_dt = dt_arr * p1_dt * b_tilde
        g1_dt = dt_arr * p2_dt * b_tilde
        w0_dt = g0_dt - g1_dt
        psi_dt = dt_arr * p1_dt
        h0_dt = (dt_arr * dt_arr) * p2_dt * b_tilde
        h1_dt = (dt_arr * dt_arr) * p3_dt * b_tilde
        h0_m1_dt = h0_dt - h1_dt

        def _modal_step(
            dy_k: jax.Array, dq_pair: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            dq_k, dq_k1 = dq_pair
            dy_next = (
                phi0_dt[:, None] * dy_k
                + w0_dt[:, None] * dq_k[None, :]
                + g1_dt[:, None] * dq_k1[None, :]
            )
            cell_int = (
                psi_dt[:, None] * dy_k
                + h0_m1_dt[:, None] * dq_k[None, :]
                + h1_dt[:, None] * dq_k1[None, :]
            )
            return dy_next, (dy_k, cell_int)

        _, (dy_prev, cell_ints) = jax.lax.scan(
            _modal_step, dy0_tilde, (dq_mat[:-1], dq_mat[1:])
        )
        Y_grid = jnp.concatenate(
            [
                jnp.zeros((1, n, b_tot), dtype=dtype_m),
                jnp.cumsum(cell_ints[:-1], axis=0),
            ],
            axis=0,
        )

        z_s = s_all[:, None] * lam[None, :]  # (2*m_tot, n)
        p1_s, p2_s, p3_s = _phi123_scalar(z_s)
        psi_s = s_all[:, None] * p1_s
        s2 = (s_all * s_all)[:, None]
        h0_s = s2 * p2_s * b_tilde[None, :]
        h1_s = s2 * p3_s * b_tilde[None, :]

        dq0 = dq_mat[idx]
        dq1 = dq_mat[idx + 1]
        dqs = dq0 + (s_all / dt_arr)[:, None] * (dq1 - dq0)
        Y_tilde = (
            Y_grid[idx]
            + psi_s[:, :, None] * dy_prev[idx]
            + (h0_s - h1_s)[:, :, None] * dq0[:, None, :]
            + h1_s[:, :, None] * dqs[:, None, :]
        )
        widths = (flat_ends - flat_starts)[:, None, None]
        dy_tilde_sub = (Y_tilde[m_tot:] - Y_tilde[:m_tot]) / widths  # (M_uniq, n, b_tot)

        series_out: list[jax.Array] = []
        for inv_slice, n_s, m_s, w_sub, box_idx in specs:
            v_row = V[box_idx, :]  # (n,)
            sub_box = jnp.einsum("m,qmb->qb", v_row, dy_tilde_sub[inv_slice]).real
            block = sub_box.reshape(n_s, m_s, b_tot)
            dy_ring = jnp.sum(block * w_sub[:, :, None], axis=1)
            d14c_exc = 1000.0 * ((dy_ring / y_trop) / m_rel[box_idx])
            series_out.append(d14c_exc)
        full_mat = jnp.concatenate(series_out, axis=0)
    else:
        # Low-memory Van Loan fallback for traced non-symmetric CBMs (sequential lax.map)
        A_aug = jnp.zeros((2 * n, 2 * n), dtype=jnp.float64)
        A_aug = A_aug.at[:n, :n].set(A)
        A_aug = A_aug.at[n:, :n].set(jnp.eye(n, dtype=jnp.float64))
        b_aug = jnp.concatenate([b_scaled, jnp.zeros((n,), dtype=jnp.float64)])
        Phi_aug, g0_aug, g1_aug = van_loan_foh_blocks(A_aug, b_aug, dt_arr)
        Phi_dt = Phi_aug[:n, :n]
        g0_dt = g0_aug[:n]
        g1_dt = g1_aug[:n]
        w0_dt = g0_dt - g1_dt
        Psi_y = Phi_aug[n:, :n]
        h0 = g0_aug[n:]
        h1 = g1_aug[n:]
        h0_m1 = h0 - h1

        dy0_mat = jnp.concatenate(
            [jnp.zeros((n, n_grid), dtype=jnp.float64), jnp.eye(n, dtype=jnp.float64)],
            axis=1,
        )

        def _scan_step(
            dy_k: jax.Array, dq_pair: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            dq_k, dq_k1 = dq_pair
            dy_next = (
                Phi_dt @ dy_k
                + w0_dt[:, None] * dq_k[None, :]
                + g1_dt[:, None] * dq_k1[None, :]
            )
            cell_int = (
                Psi_y @ dy_k
                + h0_m1[:, None] * dq_k[None, :]
                + h1[:, None] * dq_k1[None, :]
            )
            return dy_next, (dy_k, cell_int)

        _, (dy_prev, cell_ints) = jax.lax.scan(
            _scan_step, dy0_mat, (dq_mat[:-1], dq_mat[1:])
        )
        Y_grid = jnp.concatenate(
            [
                jnp.zeros((1, n, b_tot), dtype=jnp.float64),
                jnp.cumsum(cell_ints[:-1], axis=0),
            ],
            axis=0,
        )

        @jax.checkpoint
        def _eval_query_vl(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
            s_q, idx_q = pair
            Phi_s, g0_s, g1_s = van_loan_foh_blocks(A_aug, b_aug, s_q)
            dq0_q = dq_mat[idx_q]
            dq1_q = dq_mat[idx_q + 1]
            dqs_q = dq0_q + (s_q / dt_arr) * (dq1_q - dq0_q)
            return (
                Y_grid[idx_q]
                + Phi_s[n:, :n] @ dy_prev[idx_q]
                + (g0_s[n:] - g1_s[n:])[:, None] * dq0_q[None, :]
                + g1_s[n:][:, None] * dqs_q[None, :]
            )

        Y_all = jax.lax.map(_eval_query_vl, (s_all, idx))
        widths = (flat_ends - flat_starts)[:, None, None]
        dy_sub = (Y_all[m_tot:] - Y_all[:m_tot]) / widths  # (M_uniq, n, b_tot)

        series_out = []
        for inv_slice, n_s, m_s, w_sub, box_idx in specs:
            block = dy_sub[inv_slice, box_idx, :].reshape(n_s, m_s, b_tot)
            dy_ring = jnp.sum(block * w_sub[:, :, None], axis=1)
            d14c_exc = 1000.0 * ((dy_ring / y_trop) / m_rel[box_idx])
            series_out.append(d14c_exc)
        full_mat = jnp.concatenate(series_out, axis=0)

    w_grid = full_mat[:, :n_grid]
    init_basis = full_mat[:, n_grid:]

    w_eff = w_grid if template is None else w_grid * template[None, :]
    w_dct = w_eff @ _dct2_ortho_matrix(n_grid).T

    v_unit = jnp.linalg.solve(-A, b_scaled)
    unit_d14c_boxes = 1000.0 * ((v_unit / y_trop) / m_rel)

    ss_blocks: list[jax.Array] = []
    ratio_blocks: list[jax.Array] = []
    unit_blocks: list[jax.Array] = []
    for _, n_s, _, _, box_idx in specs:
        ss_blocks.append(jnp.full((n_s,), ss_all[box_idx], dtype=jnp.float64))
        ratio_blocks.append(jnp.full((n_s,), r_ss_ratio[box_idx], dtype=jnp.float64))
        unit_blocks.append(jnp.full((n_s,), unit_d14c_boxes[box_idx], dtype=jnp.float64))

    return DCTResponseOperator(
        w_grid=w_grid,
        w_dct=w_dct,
        ss_d14c=jnp.concatenate(ss_blocks, axis=0),
        box_activity_ratios=jnp.concatenate(ratio_blocks, axis=0),
        steady_unit_response=jnp.concatenate(unit_blocks, axis=0),
        init_state_basis=init_basis,
        t_start=t_start,
        t_end=t_end,
        n_grid=n_grid,
        dt=dt_f,
        dataset_digest=dataset_digest,
        template_digest=template_digest,
        cbm_digest=cbm_digest,
    )


_DCT_OPERATOR_CACHE: OrderedDict[tuple[Any, ...], DCTResponseOperator] = OrderedDict()
_DCT_OPERATOR_CACHE_MAXSIZE: int = 16


def _compute_cbm_digest(cbm: CarbonBoxModel) -> str:
    """Deterministic SHA-256 fingerprint of a concrete :class:`CarbonBoxModel` (empty if traced)."""
    leaves, treedef = jax.tree_util.tree_flatten(cbm)
    h = hashlib.sha256()
    h.update(repr(treedef).encode("utf-8"))
    for leaf in leaves:
        if isinstance(leaf, jax.core.Tracer):
            return ""
        arr_np = _concrete(leaf)
        if arr_np is None:
            return ""
        h.update(f";sh={arr_np.shape};dt={arr_np.dtype};".encode("utf-8"))
        h.update(np.ascontiguousarray(arr_np).tobytes())
    return h.hexdigest()


def build_dct_response_operator(
    cbm: CarbonBoxModel,
    dataset: Dataset | TreeRingSeries,
    t_start: float | None = None,
    t_end: float | None = None,
    n_grid: int = 128,
    *,
    pad_years: float = 15.0,
    q_std: ArrayLike = DEFAULT_Q_STD,
    alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR,
    template: ArrayLike | None = None,
) -> DCTResponseOperator:
    """Precompute the exact FOH seasonal-window response operator :class:`DCTResponseOperator`.

    Once built for ``(cbm, dataset, t_start, t_end, n_grid)``, evaluating exact marginal
    log-evidence across any :class:`SpectralKernel` ``S_j(phi)`` requires only column
    rescaling ``w_dct * sqrt(S(phi))`` with zero additional matrix exponentials or ODE scans.
    Concrete-leaf calls are cached in a bounded LRU cache (``maxsize=16``) so joint spike +
    GP-hyperparameter ``fit_map`` / ``sample_nuts`` / ``sample_smc`` runs reuse ``w_dct``
    at trace time without tracing ``n_grid`` matrix exponentials per step.
    """
    ds = _as_dataset(dataset)
    n_g = int(n_grid)
    if n_g < 2:
        raise ValueError(f"n_grid must be >= 2, got {n_grid}.")
    if t_start is None or t_end is None:
        span_lo, span_hi = ds.time_span
        t0 = float(span_lo - float(pad_years)) if t_start is None else float(t_start)
        t1 = float(span_hi + 0.5) if t_end is None else float(t_end)
    else:
        t0 = float(t_start)
        t1 = float(t_end)
    if not (t1 > t0):
        raise ValueError(f"Expected t_end > t_start, got [{t0}, {t1}].")

    ds_digest = _compute_dataset_digest(cbm, ds)
    tmpl_digest = _compute_template_digest(template)
    cbm_digest = _compute_cbm_digest(cbm)
    q_np = None if isinstance(q_std, jax.core.Tracer) else _concrete(q_std)
    a_np = None if isinstance(alpha_unit, jax.core.Tracer) else _concrete(alpha_unit)
    tmpl_traced = template is not None and isinstance(template, jax.core.Tracer)
    if template is not None:
        tmpl_shape = np.shape(template)
        if tmpl_shape != (n_g,):
            raise ValueError(f"template shape {tmpl_shape} must be ({n_g},).")

    cache_key: tuple[Any, ...] | None = None
    if (
        cbm_digest != ""
        and ds_digest != ""
        and tmpl_digest != ""
        and not tmpl_traced
        and q_np is not None
        and a_np is not None
    ):
        q_val = float(q_np.reshape(()))
        a_val = float(a_np.reshape(()))
        cache_key = (cbm_digest, ds_digest, tmpl_digest, t0, t1, n_g, q_val, a_val)
        cached = _DCT_OPERATOR_CACHE.get(cache_key)
        if cached is not None:
            _DCT_OPERATOR_CACHE.move_to_end(cache_key)
            return cached

        with jax.ensure_compile_time_eval():
            tmpl_arr = None if template is None else jnp.asarray(template, dtype=jnp.float64)
            flat_s, flat_e, specs = _pack_dataset_quadrature(cbm, ds)
            op = _compute_dct_operator_jit(
                cbm,
                jnp.asarray(q_val, dtype=jnp.float64).reshape(()),
                jnp.asarray(a_val, dtype=jnp.float64).reshape(()),
                t0, t1, n_g, flat_s, flat_e, specs, tmpl_arr,
                ds_digest, tmpl_digest, cbm_digest,
            )
        if not any(
            isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(op)
        ):
            _DCT_OPERATOR_CACHE[cache_key] = op
            if len(_DCT_OPERATOR_CACHE) > _DCT_OPERATOR_CACHE_MAXSIZE:
                _DCT_OPERATOR_CACHE.popitem(last=False)
        return op

    tmpl_arr = None if template is None else jnp.asarray(template, dtype=jnp.float64)
    flat_s, flat_e, specs = _pack_dataset_quadrature(cbm, ds)
    return _compute_dct_operator_jit(
        cbm,
        jnp.asarray(q_std, dtype=jnp.float64).reshape(()),
        jnp.asarray(alpha_unit, dtype=jnp.float64).reshape(()),
        t0,
        t1,
        n_g,
        flat_s,
        flat_e,
        specs,
        tmpl_arr,
        ds_digest,
        tmpl_digest,
        cbm_digest,
    )


def _ensure_matching_operator(
    op: DCTResponseOperator | None,
    cbm: CarbonBoxModel,
    ds: Dataset,
    field: _FieldBase,
    *,
    q_std: ArrayLike,
    alpha_unit: ArrayLike,
) -> tuple[DCTResponseOperator, bool]:
    """Return ``(valid_op, matched)`` rebuilding if ``ds`` or ``field`` geometry differs."""
    tmpl = field._operator_template()
    ds_digest = _compute_dataset_digest(cbm, ds)
    tmpl_digest = _compute_template_digest(tmpl)
    if (
        op is not None
        and op.w_grid.shape == (ds.n_obs, field.n_grid)
        and abs(op.t_start - field.t_start) <= 1e-12
        and abs(op.t_end - field.t_end) <= 1e-12
        and ds_digest != ""
        and op.dataset_digest == ds_digest
        and tmpl_digest != ""
        and op.template_digest == tmpl_digest
    ):
        return op, True
    rebuilt = build_dct_response_operator(
        cbm,
        ds,
        t_start=field.t_start,
        t_end=field.t_end,
        n_grid=field.n_grid,
        q_std=q_std,
        alpha_unit=alpha_unit,
        template=tmpl,
    )
    return rebuilt, False


def build_dct_response_matrix(
    cbm: CarbonBoxModel,
    dataset: Dataset | TreeRingSeries,
    t_start: float,
    t_end: float,
    n_grid: int,
    *,
    q_std: ArrayLike = DEFAULT_Q_STD,
    alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR,
    template: ArrayLike | None = None,
    return_operator: bool = False,
) -> jax.Array | DCTResponseOperator:
    """Return the ``(N_obs, n_grid)`` DCT-II response matrix ``W_DCT`` (or full operator).

    Satisfies ``Delta(Delta14C) == W_DCT @ (sqrt(S) * z)`` to machine precision against
    :class:`~ticktack.solvers.ExactLinearSolver` on ``GriddedProduction(t_grid, dq, is_delta=True)``.
    """
    op = build_dct_response_operator(
        cbm,
        dataset,
        t_start=t_start,
        t_end=t_end,
        n_grid=n_grid,
        q_std=q_std,
        alpha_unit=alpha_unit,
        template=template,
    )
    return op if return_operator else op.w_dct


def _has_subspace_chart_basis(chart: Any) -> bool:
    """Return True if ``chart`` exposes static ``(_full_theta_0, _active_indices, basis_rows)``."""
    return (
        chart is not None
        and hasattr(chart, "_full_theta_0")
        and hasattr(chart, "_active_indices")
        and hasattr(chart, "basis_rows")
    )


def _is_subspace_cbm(cbm: Any) -> bool:
    """Return True for :class:`SubspaceCBM` or a chart-backed subspace ``CarbonBoxModel``."""
    return isinstance(cbm, CarbonBoxModel) and (
        isinstance(cbm, SubspaceCBM)
        or (
            bool(getattr(cbm, "is_subspace", False))
            and hasattr(cbm, "alpha")
            and _has_subspace_chart_basis(getattr(cbm, "chart", None))
        )
    )


def _subspace_n_modes(cbm: CarbonBoxModel) -> int:
    """Return subspace dimension ``m`` from ``cbm.alpha`` without requiring ``.n_modes``."""
    return int(np.shape(cbm.alpha)[0])


def _cbm_with_alpha(cbm: CarbonBoxModel, alpha_val: jax.Array) -> CarbonBoxModel:
    """Return ``cbm`` updated at subspace coordinates ``alpha_val``."""
    cls_fn = getattr(type(cbm), "with_alpha", None)
    base_fn = getattr(CarbonBoxModel, "with_alpha", None)
    if callable(cls_fn) and (
        cls_fn is not base_fn or hasattr(getattr(cbm, "chart", None), "with_alpha")
    ):
        return cbm.with_alpha(alpha_val)
    return eqx.tree_at(lambda c: c.alpha, cbm, alpha_val)


def _hash_cbm_static_header(h: Any, cbm: CarbonBoxModel) -> None:
    """Append class, topology, production weights, and decay rate of ``cbm`` to SHA-256 ``h``."""
    topo = cbm.topology
    prod_w = getattr(cbm, "prod_weights", None)
    h.update(
        f"cls={type(cbm).__module__}.{type(cbm).__qualname__};"
        f"nb={topo.n_boxes};ne={topo.n_edges};"
        f"src={topo.edges_src};dst={topo.edges_dst};"
        f"trop={topo.trop_box_indices};prod={topo.prod_box_indices};"
        f"pw={prod_w};decay={cbm.decay_rate:.16e};".encode("utf-8")
    )


def _hash_typed_array(h: Any, arr_like: Any, dtype: Any) -> None:
    """Append shape, dtype, and contiguous bytes of ``arr_like`` to SHA-256 ``h``."""
    arr = np.ascontiguousarray(np.asarray(arr_like, dtype=dtype))
    h.update(f";sh={arr.shape};dt={arr.dtype};".encode("utf-8"))
    h.update(arr.tobytes())


def _compute_subspace_basis_digest(cbm: CarbonBoxModel) -> str:
    """Deterministic SHA-256 fingerprint of a subspace CBM's static basis & topology."""
    chart = getattr(cbm, "chart", None)
    if _has_subspace_chart_basis(chart):
        h = hashlib.sha256()
        _hash_cbm_static_header(h, cbm)
        static_ch = getattr(chart, "_static_chart", None)
        h.update(
            f"chart_tree={jax.tree_util.tree_structure(chart)!r};static_chart={static_ch!r};".encode(
                "utf-8"
            )
        )
        _hash_typed_array(h, chart._full_theta_0, np.float64)
        _hash_typed_array(h, chart._active_indices, np.int64)
        _hash_typed_array(h, chart.basis_rows, np.float64)
        return h.hexdigest()

    if isinstance(cbm, SubspaceCBM):
        h = hashlib.sha256()
        _hash_cbm_static_header(h, cbm)
        h.update(f"lmt={cbm.base_log_total_mass:.16e};".encode("utf-8"))
        _hash_typed_array(h, cbm.base_log_rates_free, np.float64)
        _hash_typed_array(h, cbm.basis_rows, np.float64)
        if cbm.tie_matrix_rows is not None:
            _hash_typed_array(h, cbm.tie_matrix_rows, np.float64)
        return h.hexdigest()

    raise TypeError(
        "Expected a subspace CarbonBoxModel (SubspaceCBM or cbm.to_subspace(...)); "
        f"got {type(cbm).__name__}."
    )


class LinearizedDCTOperator(zdx.Base):
    r"""First-order tangent-linear approximation of ``W_DCT(alpha)`` for :class:`SubspaceCBM`.

    Evaluates the DCT-II forward response matrix of a :class:`GaussianField` around
    a reference subspace coordinate ``alpha_ref`` (typically the exact MAP ``alpha_MAP``):

    .. math::

        W_{\mathrm{tan}}(\boldsymbol{\alpha})
        = W_{\mathrm{DCT}}(\boldsymbol{\alpha}_{\mathrm{ref}})
        + \sum_{k=1}^{m} (\alpha_k - \alpha_{\mathrm{ref}, k})\,
          \left.\frac{\partial W_{\mathrm{DCT}}}{\partial \alpha_k}\right|_{\boldsymbol{\alpha}_{\mathrm{ref}}},

    avoiding per-step matrix eigendecompositions inside NUTS/SMC while keeping
    ``SteadyProduction + MiyakeSpike`` and steady-state offset ratios exact at ``alpha``.
    """

    alpha_ref: jax.Array
    w_ref: jax.Array
    dw_dalpha: jax.Array
    t_grid: jax.Array
    init_basis_ref: jax.Array | None
    d_init_basis_dalpha: jax.Array | None
    dt: float = eqx.field(static=True)
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    n_grid: int = eqx.field(static=True)
    dataset_digest: str = eqx.field(static=True)
    template_digest: str = eqx.field(static=True)
    subspace_basis_digest: str = eqx.field(static=True)

    def __init__(  # shape-exempt(carbon): PyTree constructor exposing explicit keyword fields for LinearizedDCTOperator
        self,
        alpha_ref: ArrayLike,
        w_ref: ArrayLike,
        dw_dalpha: ArrayLike,
        t_grid: ArrayLike,
        dt: float,
        *,
        t_start: float | None = None,
        t_end: float | None = None,
        n_grid: int | None = None,
        dataset_digest: str = "",
        template_digest: str = "none",
        subspace_basis_digest: str = "",
        init_basis_ref: ArrayLike | None = None,
        d_init_basis_dalpha: ArrayLike | None = None,
    ) -> None:
        a_ref = jnp.asarray(alpha_ref, dtype=jnp.float64).reshape(-1)
        w_r = jnp.asarray(w_ref, dtype=jnp.float64)
        dw = jnp.asarray(dw_dalpha, dtype=jnp.float64)
        tg = jnp.asarray(t_grid, dtype=jnp.float64).reshape(-1)
        if w_r.ndim != 2:
            raise ValueError(f"w_ref must be 2D (n_obs, n_grid), got shape {w_r.shape}.")
        n_obs, n_g = int(w_r.shape[0]), int(w_r.shape[1])
        m_modes = int(a_ref.shape[0])
        if dw.shape != (m_modes, n_obs, n_g):
            raise ValueError(
                f"dw_dalpha must have shape ({m_modes}, {n_obs}, {n_g}), got {dw.shape}."
            )
        if tg.shape != (n_g,):
            raise ValueError(f"t_grid must have length {n_g}, got shape {tg.shape}.")

        dt_f = float(dt)
        if not (math.isfinite(dt_f) and dt_f > 0.0):
            raise ValueError(f"dt must be finite and positive, got {dt}.")

        ib_r = None if init_basis_ref is None else jnp.asarray(init_basis_ref, dtype=jnp.float64)
        dib = (
            None
            if d_init_basis_dalpha is None
            else jnp.asarray(d_init_basis_dalpha, dtype=jnp.float64)
        )

        t0 = float(tg[0]) if t_start is None else float(t_start)
        t1 = float(tg[-1]) if t_end is None else float(t_end)
        self.alpha_ref = a_ref
        self.w_ref = w_r
        self.dw_dalpha = dw
        self.t_grid = tg
        self.init_basis_ref = ib_r
        self.d_init_basis_dalpha = dib
        self.dt = dt_f
        self.t_start = t0
        self.t_end = t1
        self.n_grid = n_g if n_grid is None else int(n_grid)
        self.dataset_digest = str(dataset_digest)
        self.template_digest = str(template_digest)
        self.subspace_basis_digest = str(subspace_basis_digest)

    @property
    def n_modes(self) -> int:
        """Number of :class:`SubspaceCBM` modes ``m``."""
        return int(self.alpha_ref.shape[0])

    def evaluate_w_dct(self, alpha: ArrayLike) -> jax.Array:
        """Evaluate tangent-linear ``W_tan(alpha)`` of shape ``(n_obs, n_grid)``."""
        a = jnp.asarray(alpha, dtype=jnp.float64).reshape(-1)
        if a.shape != self.alpha_ref.shape:
            raise ValueError(
                f"Expected alpha of shape {self.alpha_ref.shape}, got {a.shape}."
            )
        if self.alpha_ref.shape[0] == 0:
            return self.w_ref
        return self.w_ref + jnp.tensordot(a - self.alpha_ref, self.dw_dalpha, axes=([0], [0]))

    def evaluate_init_state_basis(self, alpha: ArrayLike) -> jax.Array:
        """Evaluate tangent-linear initial-state basis ``(n_obs, n_boxes)`` at ``alpha``."""
        if self.init_basis_ref is None or self.d_init_basis_dalpha is None:
            raise ValueError(
                "LinearizedDCTOperator was constructed without init_basis_ref / d_init_basis_dalpha."
            )
        a = jnp.asarray(alpha, dtype=jnp.float64).reshape(-1)
        if a.shape != self.alpha_ref.shape:
            raise ValueError(
                f"Expected alpha of shape {self.alpha_ref.shape}, got {a.shape}."
            )
        if self.alpha_ref.shape[0] == 0:
            return self.init_basis_ref
        return self.init_basis_ref + jnp.tensordot(
            a - self.alpha_ref, self.d_init_basis_dalpha, axes=([0], [0])
        )


def build_linearized_dct_operator(
    subspace_cbm: CarbonBoxModel,
    dataset: Dataset | TreeRingSeries,
    *,
    t_start: float | None = None,
    t_end: float | None = None,
    pad_years: float = 15.0,
    n_grid: int | None = None,
    dt_target: float = 1.0,
    solver: Any | None = None,
    q_std: ArrayLike = DEFAULT_Q_STD,
    alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR,
    template: ArrayLike | None = None,
) -> LinearizedDCTOperator:
    """Build a :class:`LinearizedDCTOperator` around ``subspace_cbm.alpha`` via ``m`` forward JVPs.

    Parameters
    ----------
    subspace_cbm : SubspaceCBM or subspace CarbonBoxModel
        Reference subspace carbon-box model whose ``alpha`` serves as the linearization
        centre (typically the exact MAP estimate).
    dataset : Dataset or TreeRingSeries
        Observational dataset defining ring quadrature windows and hemisphere routing.
    t_start, t_end : float, optional
        Field grid bounds (years CE). Defaults to ``(span_lo - pad_years, span_hi + 0.5)``.
    pad_years : float, optional
        Pre-data spin-up padding (years) when ``t_start`` is omitted (default ``15.0``).
    n_grid : int, optional
        Number of uniform DCT-II knots. When omitted, chosen from ``dt_target`` as
        ``max(round((t_end - t_start) / dt_target) + 1, 2)``.
    dt_target : float, optional
        Target knot spacing in years used when ``n_grid is None`` (default ``1.0``).
    solver : AbstractSolver, optional
        Accepted for interface compatibility (exact analytical FOH integration is used).
    q_std, alpha_unit : ArrayLike, optional
        Reference production rate and unit conversion factor.
    template : ArrayLike, optional
        Optional temporal envelope of shape ``(n_grid,)``.
    """
    del solver
    if not _is_subspace_cbm(subspace_cbm):
        raise TypeError(
            "build_linearized_dct_operator requires a subspace CarbonBoxModel "
            f"(SubspaceCBM or cbm.to_subspace(...)); got {type(subspace_cbm).__name__}."
        )
    ds = _as_dataset(dataset)
    if t_start is None or t_end is None:
        span_lo, span_hi = ds.time_span
        t0 = float(span_lo - float(pad_years)) if t_start is None else float(t_start)
        t1 = float(span_hi + 0.5) if t_end is None else float(t_end)
    else:
        t0 = float(t_start)
        t1 = float(t_end)
    if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0):
        raise ValueError(f"Expected finite t_end > t_start, got [{t0}, {t1}].")

    if n_grid is None:
        dt_t = float(dt_target)
        if not (math.isfinite(dt_t) and dt_t > 0.0):
            raise ValueError(f"dt_target must be finite and positive, got {dt_target}.")
        n_g = max(int(round((t1 - t0) / dt_t)) + 1, 2)
    else:
        n_g = int(n_grid)
        if n_g < 2:
            raise ValueError(f"n_grid must be >= 2, got {n_grid}.")

    if template is not None:
        tmpl_shape = np.shape(template)
        if tmpl_shape != (n_g,):
            raise ValueError(f"template shape {tmpl_shape} must be ({n_g},).")

    ds_digest = _compute_dataset_digest(subspace_cbm, ds)
    tmpl_digest = _compute_template_digest(template)
    basis_digest = _compute_subspace_basis_digest(subspace_cbm)
    tmpl_arr = None if template is None else jnp.asarray(template, dtype=jnp.float64)
    q_arr = jnp.asarray(q_std, dtype=jnp.float64).reshape(())
    a_arr = jnp.asarray(alpha_unit, dtype=jnp.float64).reshape(())
    flat_s, flat_e, specs = _pack_dataset_quadrature(subspace_cbm, ds)

    alpha_ref = jnp.asarray(subspace_cbm.alpha, dtype=jnp.float64).reshape(-1)
    m_modes = int(alpha_ref.shape[0])
    dt_f = (t1 - t0) / float(n_g - 1)
    t_grid = jnp.linspace(t0, t1, n_g, dtype=jnp.float64)

    def _w_and_init_of_alpha(alpha_vec: jax.Array) -> tuple[jax.Array, jax.Array]:
        cbm_a = _cbm_with_alpha(subspace_cbm, alpha_vec)
        op_a = _compute_dct_operator_jit(
            cbm_a,
            q_arr,
            a_arr,
            t0,
            t1,
            n_g,
            flat_s,
            flat_e,
            specs,
            tmpl_arr,
            ds_digest,
            tmpl_digest,
        )
        return op_a.w_dct, op_a.init_state_basis

    if m_modes == 0:
        w_ref, ib_ref = _w_and_init_of_alpha(alpha_ref)
        dw_dalpha = jnp.zeros((0, w_ref.shape[0], n_g), dtype=jnp.float64)
        dib_dalpha = jnp.zeros((0, ib_ref.shape[0], ib_ref.shape[1]), dtype=jnp.float64)
    elif _concrete(alpha_ref) is not None:
        @jax.jit
        def _jvp_one(
            a_val: jax.Array, tang: jax.Array
        ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
            return jax.jvp(_w_and_init_of_alpha, (a_val,), (tang,))

        eye_m = jnp.eye(m_modes, dtype=jnp.float64)
        (w_ref, ib_ref), (dw0, dib0) = _jvp_one(alpha_ref, eye_m[0])
        dw_list = [dw0]
        dib_list = [dib0]
        for k in range(1, m_modes):
            _, (dw_k, dib_k) = _jvp_one(alpha_ref, eye_m[k])
            dw_list.append(dw_k)
            dib_list.append(dib_k)
        dw_dalpha = jnp.stack(dw_list, axis=0)
        dib_dalpha = jnp.stack(dib_list, axis=0)
    else:
        w_ref, ib_ref = _w_and_init_of_alpha(alpha_ref)
        jac_w, jac_ib = jax.jacfwd(_w_and_init_of_alpha)(alpha_ref)
        dw_dalpha = jnp.moveaxis(jac_w, -1, 0)
        dib_dalpha = jnp.moveaxis(jac_ib, -1, 0)

    return LinearizedDCTOperator(
        alpha_ref=alpha_ref,
        w_ref=w_ref,
        dw_dalpha=dw_dalpha,
        t_grid=t_grid,
        dt=dt_f,
        t_start=t0,
        t_end=t1,
        n_grid=n_g,
        dataset_digest=ds_digest,
        template_digest=tmpl_digest,
        subspace_basis_digest=basis_digest,
        init_basis_ref=ib_ref,
        d_init_basis_dalpha=dib_dalpha,
    )


# =============================================================================
# 4. Model Unpacking, Wiener / LM Fitting, Evidence, Samples, & Error Scale
# =============================================================================


def _extract_field_and_extras(
    production: ProductionTerm,
    prefix: str = "production",
) -> tuple[_FieldBase, str, tuple[tuple[str, ProductionTerm], ...]]:
    """Locate the single IFT field term and any sibling ``ProductionTerm`` components."""
    found_fields: list[tuple[str, _FieldBase]] = []
    extras: list[tuple[str, ProductionTerm]] = []

    def _walk(term: ProductionTerm, path: str) -> None:
        if isinstance(term, _FieldBase):
            found_fields.append((path, term))
        elif isinstance(term, ProductionSum):
            for name, part in zip(term.names, term.parts):
                _walk(part, f"{path}.{name}")
        else:
            extras.append((path, term))

    _walk(production, prefix)
    if len(found_fields) != 1:
        raise ValueError(
            f"Expected exactly one GaussianField or LogGaussianField in model.production; "
            f"found {len(found_fields)}."
        )
    field_path, field_obj = found_fields[0]
    return field_obj, field_path, tuple(extras)


@eqx.filter_jit
def _eval_packed_term_d14c(
    cbm: CarbonBoxModel,
    solver: ExactLinearSolver,
    term: ProductionTerm,
    flat_starts: jax.Array,
    flat_ends: jax.Array,
    specs: tuple[tuple[jax.Array, int, int, jax.Array, int], ...],
    y_trop: jax.Array,
    m_rel: jax.Array,
    q_std: ArrayLike,
    alpha_unit: ArrayLike,
    modal: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Evaluate a single ``ProductionTerm`` across all deduplicated dataset sub-windows."""
    dy_sub = solver.solve_delta_binned(
        cbm,
        term,
        flat_starts,
        flat_ends,
        q_std=q_std,
        alpha_unit=alpha_unit,
        modal=modal,
    )
    series_out: list[jax.Array] = []
    for inv_slice, n_s, m_s, w_sub, box_idx in specs:
        block = dy_sub[inv_slice, box_idx].reshape(n_s, m_s)
        dy_ring = jnp.sum(block * w_sub, axis=1)
        series_out.append(1000.0 * ((dy_ring / y_trop) / m_rel[box_idx]))
    return jnp.concatenate(series_out, axis=0)


def _eval_extra_terms_d14c(
    cbm: CarbonBoxModel,
    solver: ExactLinearSolver,
    dataset: Dataset,
    extras: tuple[tuple[str, ProductionTerm], ...],
    q_std: ArrayLike,
    alpha_unit: ArrayLike,
    steady_unit_response: jax.Array,
    modal: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Evaluate additive ``Delta14C`` excursion from non-field ``ProductionTerm`` siblings."""
    n_obs = dataset.n_obs
    if not extras:
        return jnp.zeros((n_obs,), dtype=jnp.float64)

    trop_idx = jnp.asarray(cbm.topology.trop_box_indices, dtype=jnp.int32)
    y_ss = cbm.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
    m_rel = cbm.relative_reservoir_masses()
    y_trop = jnp.sum(y_ss[trop_idx])

    non_steady = [term for _, term in extras if not isinstance(term, SteadyProduction)]
    packed = _pack_dataset_quadrature(cbm, dataset) if non_steady else None
    eff_modal = (
        _modal_decomposition(cbm.matrix_A(), cbm=cbm)
        if (non_steady and modal is None)
        else modal
    )

    total_exc = jnp.zeros((n_obs,), dtype=jnp.float64)
    for _, term in extras:
        if isinstance(term, SteadyProduction):
            dq = term.rate - jnp.asarray(q_std, dtype=jnp.float64)
            total_exc = total_exc + dq * steady_unit_response
        else:
            assert packed is not None
            flat_s, flat_e, specs = packed
            total_exc = total_exc + _eval_packed_term_d14c(
                cbm,
                solver,
                term,
                flat_s,
                flat_e,
                specs,
                y_trop,
                m_rel,
                q_std,
                alpha_unit,
                modal=eff_modal,
            )
    return total_exc


def predict_field_d14c(
    model_or_result: RadiocarbonModel | IFTFieldFitResult,
    dataset_or_series: Dataset | TreeRingSeries | None = None,
    *,
    t_fine: ArrayLike | None = None,
    hemisphere: Literal["north", "south"] | None = None,
    box_name: str = "troposphere",
    include_offsets: bool = True,
    baseline_d14c: ArrayLike | None = None,
    operator: DCTResponseOperator | None = None,
) -> jax.Array:
    """Predict ring-binned or continuous fine-grid ``Delta14C`` (‰) for an IFT field model.

    ``hemisphere`` (``"north"`` or ``"south"``) is required, with no default, when ``t_fine`` is
    given: it selects the box of the continuous prediction.  Ring-binned predictions use each
    series' own hemisphere and ignore it.
    """
    _require_hemisphere_for_t_fine("predict_field_d14c", t_fine, hemisphere)
    if isinstance(model_or_result, IFTFieldFitResult):
        fit_res: IFTFieldFitResult | None = model_or_result
        model = fit_res.model
        eff_op = fit_res.operator if operator is None else operator
    elif isinstance(model_or_result, RadiocarbonModel):
        fit_res = None
        model = model_or_result
        eff_op = operator
    else:
        raise TypeError(
            f"Expected RadiocarbonModel or IFTFieldFitResult, got {type(model_or_result)!r}."
        )

    solver = model.solver if isinstance(model.solver, ExactLinearSolver) else ExactLinearSolver()
    field, _, extras = _extract_field_and_extras(model.production)

    if t_fine is not None:
        t_arr = jnp.atleast_1d(jnp.asarray(t_fine, dtype=jnp.float64))
        trop_idx = jnp.asarray(model.cbm.topology.trop_box_indices, dtype=jnp.int32)
        y_ss = model.cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit)
        m_rel = model.cbm.relative_reservoir_masses()
        y_trop = jnp.sum(y_ss[trop_idx])
        box_idx = model.cbm.box_index(box_name, hemisphere=hemisphere)
        r_ratio = (y_ss[box_idx] / y_trop) / m_rel[box_idx]
        ss_val = 1000.0 * (r_ratio - 1.0)

        t_field = jnp.maximum(t_arr, field.t_start)
        dy_field = solver.solve_delta_trajectory(
            model.cbm,
            field,
            t_field,
            q_std=model.q_std,
            alpha_unit=model.alpha_unit,
        )
        dy_box = jnp.where(t_arr >= field.t_start, dy_field[:, box_idx], 0.0)
        if extras:
            ext_prod: ProductionTerm = extras[0][1]
            for _, ext_t in extras[1:]:
                ext_prod = ext_prod + ext_t
            dy_ext = solver.solve_delta_trajectory(
                model.cbm,
                ext_prod,
                t_arr,
                q_std=model.q_std,
                alpha_unit=model.alpha_unit,
            )
            dy_box = dy_box + dy_ext[:, box_idx]
        d14c_curve = ss_val + 1000.0 * ((dy_box / y_trop) / m_rel[box_idx])
        if fit_res is not None and fit_res.initial_state_mean is not None:
            a_mat = model.cbm.matrix_A()
            dt_arr = jnp.maximum(t_arr - field.t_start, 0.0)
            modal = _modal_decomposition(a_mat, cbm=model.cbm)
            if modal is not None:
                lam_m, v_eig_m, v_inv_m = modal
                y0_modes = v_inv_m @ fit_res.initial_state_mean.astype(v_inv_m.dtype)
                dy_init_box = jnp.real(
                    (
                        v_eig_m[box_idx, :][None, :]
                        * jnp.exp(dt_arr[:, None] * lam_m[None, :])
                    )
                    @ y0_modes
                )
            else:
                dy_init_box = jax.vmap(
                    lambda dt_s: (jsl.expm(a_mat * dt_s) @ fit_res.initial_state_mean)[
                        box_idx
                    ]
                )(dt_arr)
            dy_init_box = jnp.where(t_arr >= field.t_start, dy_init_box, 0.0)
            d14c_curve = d14c_curve + 1000.0 * (
                (dy_init_box / y_trop) / m_rel[box_idx]
            )
        if baseline_d14c is not None:
            d14c_curve = d14c_curve + jnp.asarray(baseline_d14c, dtype=jnp.float64)
        elif include_offsets and fit_res is not None:
            d14c_curve = d14c_curve + fit_res.global_offset * r_ratio
        return d14c_curve

    if dataset_or_series is None:
        if fit_res is not None:
            return fit_res.d14c_pred if include_offsets else (fit_res.d14c_pred - fit_res.baseline_d14c)
        raise ValueError("dataset_or_series or t_fine must be supplied when passing a RadiocarbonModel.")

    ds = _as_dataset(dataset_or_series)
    ds_digest = _compute_dataset_digest(model.cbm, ds)
    same_training_ds = (
        fit_res is not None
        and ds_digest != ""
        and fit_res.operator.dataset_digest == ds_digest
    )
    if (
        same_training_ds
        and fit_res is not None
        and operator is None
        and baseline_d14c is None
    ):
        return (
            fit_res.d14c_pred
            if include_offsets
            else (fit_res.d14c_pred - fit_res.baseline_d14c)
        )

    op, _ = _ensure_matching_operator(
        eff_op,
        model.cbm,
        ds,
        field,
        q_std=model.q_std,
        alpha_unit=model.alpha_unit,
    )
    extra_exc = _eval_extra_terms_d14c(
        model.cbm,
        solver,
        ds,
        extras,
        model.q_std,
        model.alpha_unit,
        op.steady_unit_response,
    )
    field_exc = field.excess(op, q_std=model.q_std)

    pred = op.ss_d14c + extra_exc + field_exc
    if fit_res is not None and fit_res.initial_state_mean is not None:
        pred = pred + op.init_state_basis @ fit_res.initial_state_mean
    if baseline_d14c is not None:
        pred = pred + jnp.asarray(baseline_d14c, dtype=jnp.float64)
    elif include_offsets and fit_res is not None:
        if same_training_ds:
            pred = pred + fit_res.baseline_d14c
        else:
            pred = pred + fit_res.global_offset * op.box_activity_ratios
    return pred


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


def _field_prehistory_root_y0(
    cbm: CarbonBoxModel,
    alpha_unit: ArrayLike,
    field: _FieldBase,
) -> jax.Array:
    """Return stationary pre-history root ``root_y0`` derived from ``field``'s spectral kernel."""
    _, root_y0 = stationary_cbm_spectral_cov(
        cbm.matrix_A(),
        cbm.production_vector(),
        field.effective_kernel,
        alpha_unit=alpha_unit,
        variance_scale=field._prior_variance_scale(),
        omega_bounds=_field_omega_bounds(field.n_grid, field.dt),
    )
    return root_y0


def _resolve_prehistory_root_y0(
    cbm: CarbonBoxModel,
    alpha_unit: ArrayLike,
    prehistory_kernel: Any | None,
    *,
    omega_bounds: tuple[float, float] | None = None,
) -> jax.Array | None:
    """Return ``root_y0`` such that ``root_y0 @ root_y0.T == Sigma_{y,0}``."""
    if prehistory_kernel is None:
        return None
    if isinstance(prehistory_kernel, SpectralKernel):
        _, root_y0 = stationary_cbm_spectral_cov(
            cbm.matrix_A(),
            cbm.production_vector(),
            prehistory_kernel,
            alpha_unit=alpha_unit,
            omega_bounds=omega_bounds,
        )
        return root_y0
    _, root_y0 = stationary_cbm_gp_cov(
        cbm.matrix_A(),
        jnp.asarray(alpha_unit, dtype=jnp.float64) * cbm.production_vector(),
        prehistory_kernel,
    )
    return root_y0


def _resolve_effective_prehistory_root_y0(
    cbm: CarbonBoxModel,
    alpha_unit: ArrayLike,
    field: _FieldBase,
    *,
    prehistory_root_y0: jax.Array | None = None,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool = True,
) -> jax.Array | None:
    """Precedence: explicit ``prehistory_root_y0`` > ``prehistory_kernel`` > ``field`` kernel."""
    if prehistory_root_y0 is not None:
        return prehistory_root_y0
    if prehistory_kernel is not None:
        return _resolve_prehistory_root_y0(
            cbm,
            alpha_unit,
            prehistory_kernel,
            omega_bounds=_field_omega_bounds(field.n_grid, field.dt),
        )
    if include_field_initial_cov:
        return _field_prehistory_root_y0(cbm, alpha_unit, field)
    return None


def _validate_dct_operator_geometry(
    op_cfg: DCTResponseOperator | LinearizedDCTOperator,
    cbm: CarbonBoxModel,
    dataset: Dataset,
    gf: GaussianField,
) -> None:
    """Validate geometry and SHA-256 digests of a supplied DCT response operator."""
    is_lin = isinstance(op_cfg, LinearizedDCTOperator)
    kind = "LinearizedDCTOperator" if is_lin else "DCTResponseOperator"
    w_shape = op_cfg.w_ref.shape if is_lin else op_cfg.w_dct.shape
    if is_lin and not _is_subspace_cbm(cbm):
        raise TypeError(
            "LinearMarginalConfig.dct_operator is a LinearizedDCTOperator, "
            "which requires model.cbm to be a subspace CarbonBoxModel "
            f"(SubspaceCBM or cbm.to_subspace(...)); got {type(cbm).__name__}."
        )
    if w_shape != (dataset.n_obs, gf.n_grid) or (
        abs(op_cfg.t_start - gf.t_start) > 1e-9
        or abs(op_cfg.t_end - gf.t_end) > 1e-9
    ):
        raise ValueError(
            f"{kind} geometry (shape={w_shape}, [{op_cfg.t_start}, {op_cfg.t_end}]) "
            f"does not match dataset/GaussianField "
            f"(shape=({dataset.n_obs}, {gf.n_grid}), [{gf.t_start}, {gf.t_end}])."
        )
    if op_cfg.dataset_digest:
        ds_dig = _compute_dataset_digest(cbm, dataset)
        if ds_dig and ds_dig != op_cfg.dataset_digest:
            raise ValueError(f"{kind} dataset_digest does not match dataset.")
    if op_cfg.template_digest:
        tmpl_dig = _compute_template_digest(gf.template)
        if tmpl_dig and tmpl_dig != op_cfg.template_digest:
            raise ValueError(
                f"{kind} template_digest does not match GaussianField.template."
            )
    if is_lin and op_cfg.subspace_basis_digest:
        if _compute_subspace_basis_digest(cbm) != op_cfg.subspace_basis_digest:
            raise ValueError(
                "LinearizedDCTOperator subspace_basis_digest does not match model.cbm."
            )


def _resolve_dct_operator_pair(
    cbm: CarbonBoxModel,
    dataset: Dataset,
    gf: GaussianField,
    dct_operator: DCTResponseOperator | LinearizedDCTOperator | None,
    *,
    q_std: ArrayLike = DEFAULT_Q_STD,
    alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR,
    need_init_basis: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
    """Return ``(w_dct, init_state_basis)`` for exact, cached, or tangent DCT operators."""
    if isinstance(dct_operator, LinearizedDCTOperator):
        _validate_dct_operator_geometry(dct_operator, cbm, dataset, gf)
        w_dct = dct_operator.evaluate_w_dct(cbm.alpha)
        init_b = (
            dct_operator.evaluate_init_state_basis(cbm.alpha)
            if need_init_basis
            else None
        )
        return w_dct, init_b
    if isinstance(dct_operator, DCTResponseOperator):
        _validate_dct_operator_geometry(dct_operator, cbm, dataset, gf)
        cur_cbm_dig = _compute_cbm_digest(cbm)
        if cur_cbm_dig != "" and (
            dct_operator.cbm_digest == "" or cur_cbm_dig == dct_operator.cbm_digest
        ):
            init_b = (
                dct_operator.evaluate_init_state_basis()
                if need_init_basis
                else None
            )
            return dct_operator.w_dct, init_b
    op_gf = build_dct_response_operator(
        cbm,
        dataset,
        t_start=gf.t_start,
        t_end=gf.t_end,
        n_grid=gf.n_grid,
        q_std=q_std,
        alpha_unit=alpha_unit,
        template=gf.template,
    )
    return op_gf.w_dct, (op_gf.init_state_basis if need_init_basis else None)


def _build_field_cov_columns(
    cbm: CarbonBoxModel,
    dataset: Dataset,
    gf: GaussianField,
    dct_operator: DCTResponseOperator | LinearizedDCTOperator | None = None,
    *,
    q_std: ArrayLike = DEFAULT_Q_STD,
    alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
    """Build ``([H_gf, H_init], root_y0)`` shared by likelihood, Fisher, and CBM+GP EB."""
    need_init = (prehistory_kernel is not None) or bool(include_field_initial_cov)
    w_dct_gf, init_basis_gf = _resolve_dct_operator_pair(
        cbm,
        dataset,
        gf,
        dct_operator,
        q_std=q_std,
        alpha_unit=alpha_unit,
        need_init_basis=need_init,
    )
    h_gf = w_dct_gf * _safe_sqrt(gf.power_spectrum())[None, :]
    root_y0 = _resolve_effective_prehistory_root_y0(
        cbm,
        alpha_unit,
        gf,
        prehistory_kernel=prehistory_kernel,
        include_field_initial_cov=include_field_initial_cov,
    )
    if root_y0 is not None:
        assert init_basis_gf is not None
        h_init = init_basis_gf @ root_y0
        return jnp.concatenate([h_gf, h_init], axis=1), root_y0
    return h_gf, None


def _build_offset_whitening(
    dataset: Dataset,
    box_activity_ratios: jax.Array,
    *,
    offset_mode: Literal["hierarchical", "none"],
    global_offset_prior_sd: float,
    lab_offset_prior_sd: float,
    prehistory_root_y0: jax.Array | None = None,
    prehistory_cov_y0: jax.Array | None = None,
    init_state_basis: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(X_nuis, mu_nuis, root_nuis, U_nuis)`` for QR whitening of offsets & ``y_0``."""
    n_obs = dataset.n_obs
    inv_sig = 1.0 / dataset.sigma_flat

    designs: list[jax.Array] = []
    means: list[jax.Array] = []
    roots: list[jax.Array] = []

    if offset_mode == "hierarchical":
        x_off, mu_off, sd_off = hierarchical_offset_design(
            dataset.series_indices,
            dataset.n_series,
            box_activity_ratios=box_activity_ratios,
            global_prior_sd=global_offset_prior_sd,
            lab_prior_sd=lab_offset_prior_sd,
        )
        designs.append(x_off)
        means.append(mu_off)
        roots.append(jnp.diag(sd_off))
    elif offset_mode != "none":
        raise ValueError(
            f"offset_mode must be 'hierarchical' or 'none', got {offset_mode!r}."
        )

    if prehistory_root_y0 is not None and init_state_basis is not None:
        designs.append(init_state_basis)
        means.append(jnp.zeros((init_state_basis.shape[1],), dtype=jnp.float64))
        roots.append(prehistory_root_y0)
    elif prehistory_cov_y0 is not None and init_state_basis is not None:
        cov0 = 0.5 * (prehistory_cov_y0 + prehistory_cov_y0.T)
        evals, evecs = jnp.linalg.eigh(cov0)
        pos = evals > 1e-30
        l_y0 = evecs * jnp.where(pos, jnp.sqrt(jnp.where(pos, evals, 1.0)), 0.0)[None, :]
        designs.append(init_state_basis)
        means.append(jnp.zeros((init_state_basis.shape[1],), dtype=jnp.float64))
        roots.append(l_y0)

    if not designs:
        empty_x = jnp.zeros((n_obs, 0), dtype=jnp.float64)
        empty_m = jnp.zeros((0,), dtype=jnp.float64)
        empty_r = jnp.zeros((0, 0), dtype=jnp.float64)
        return empty_x, empty_m, empty_r, empty_x

    x_nuis = jnp.concatenate(designs, axis=1)
    mu_nuis = jnp.concatenate(means, axis=0)
    root_nuis = jsl.block_diag(*roots)
    u_nuis = (inv_sig[:, None] * x_nuis) @ root_nuis
    return x_nuis, mu_nuis, root_nuis, u_nuis


@jax.jit
def _whiten_vec_and_mat_qr(
    vec: jax.Array,
    mat: jax.Array,
    u_nuis: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply exact QR square-root whitening ``W_nuis`` to ``vec`` ``(N,)`` and ``mat`` ``(N, P)``."""
    k = u_nuis.shape[1]
    if k == 0:
        return vec, mat, jnp.asarray(0.0, dtype=jnp.float64)
    combined = jnp.concatenate([vec[:, None], mat], axis=1)
    whitened, half_logdet = whiten_qr(combined, u_nuis)
    return whitened[:, 0], whitened[:, 1:], half_logdet


class IFTFieldFitResult(zdx.Base):
    """Result of :func:`fit_ift_field` (exact Wiener solution or Levenberg–Marquardt MAP)."""

    model: RadiocarbonModel
    latent: jax.Array
    field_grid: jax.Array
    q_grid: jax.Array
    t_grid: jax.Array
    d14c_pred: jax.Array
    baseline_d14c: jax.Array
    global_offset: jax.Array
    lab_offsets: jax.Array
    chi2: jax.Array
    latent_norm_sq: jax.Array
    log_evidence: jax.Array
    gamma: jax.Array
    operator: DCTResponseOperator
    offset_mode: str = eqx.field(static=True)
    global_offset_prior_sd: float = eqx.field(static=True)
    lab_offset_prior_sd: float = eqx.field(static=True)
    converged: bool = eqx.field(static=True)
    n_steps: int = eqx.field(static=True)
    prehistory_root_y0: jax.Array | None = None
    prehistory_kernel: Any = None
    include_field_initial_cov: bool = eqx.field(static=True, default=True)
    initial_state_mean: jax.Array | None = None
    initial_state_sd: jax.Array | None = None
    initial_state_d14c_mean: jax.Array | None = None
    initial_state_d14c_sd: jax.Array | None = None


class _FieldSolveState(NamedTuple):
    """Solved latent field, Laplace/Wiener SVD spectrum, and Occam diagnostics."""

    fitted_model: RadiocarbonModel
    z_hat: jax.Array
    j_raw_at_z: jax.Array
    s_vals: jax.Array
    vt_svd: jax.Array
    chi2_eff: jax.Array
    half_logdet_nuis: jax.Array
    spike_occam_term: jax.Array
    converged: bool
    n_steps: int


def _reconstruct_nuisance_and_initial_state(
    prep: _PreparedFieldFit,
    solve: _FieldSolveState,
    pred_no_off: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    """Reconstruct baseline offsets, exact marginal initial-state posterior, and ``d14c_pred``."""
    ds, op, inv_sig = prep.ds, prep.op, prep.inv_sig
    x_nuis, mu_nuis, root_nuis, u_nuis = prep.x_nuis, prep.mu_nuis, prep.root_nuis, prep.u_nuis
    eff_root_y0 = prep.prehistory_root_y0
    n_obs = ds.n_obs
    has_lab = (
        prep.offset_mode == "hierarchical"
        and prep.nuisance.lab_offset_prior_sd > 0.0
        and ds.n_series > 0
    )
    n_off = (1 + (ds.n_series if has_lab else 0)) if prep.offset_mode == "hierarchical" else 0

    g_off = jnp.asarray(0.0, dtype=jnp.float64)
    l_off = jnp.zeros((ds.n_series,), dtype=jnp.float64)
    base_d14c = jnp.zeros((n_obs,), dtype=jnp.float64)
    if u_nuis.shape[1] > 0:
        resid_for_nuis = inv_sig * (ds.d14c_flat - pred_no_off - x_nuis @ mu_nuis)
        w_std, c_w = _linear_posterior_std(resid_for_nuis, u_nuis)
        w_nuis = mu_nuis + root_nuis @ w_std
        if n_off > 0:
            w_off = w_nuis[:n_off]
            g_off = w_off[0]
            l_off = w_off[1:] if has_lab else l_off
            base_d14c = x_nuis[:, :n_off] @ w_off
    else:
        w_std = jnp.zeros((0,), dtype=jnp.float64)
        c_w = jnp.zeros((0, 0), dtype=jnp.float64)

    init_mean: jax.Array | None = None
    init_sd: jax.Array | None = None
    init_d14c_mean: jax.Array | None = None
    init_d14c_sd: jax.Array | None = None
    init_d14c = jnp.zeros((n_obs,), dtype=jnp.float64)

    if eff_root_y0 is not None and u_nuis.shape[1] > n_off:
        init_mean = eff_root_y0 @ w_std[n_off:]
        init_d14c = op.init_state_basis @ init_mean

        # Law of total covariance: conditional nuisance covariance + field-latent propagation
        c_y0_cond = eff_root_y0 @ c_w[n_off:, n_off:] @ eff_root_y0.T
        m_y0 = eff_root_y0 @ (c_w[n_off:, :] @ (u_nuis.T @ solve.j_raw_at_z))
        m_v = m_y0 @ solve.vt_svd.T
        s_sq = jnp.square(solve.s_vals)
        shrink = s_sq / (1.0 + s_sq)
        cov_y0 = c_y0_cond + m_y0 @ m_y0.T - (m_v * shrink[None, :]) @ m_v.T
        cov_y0 = 0.5 * (cov_y0 + cov_y0.T)
        init_sd = jnp.sqrt(jnp.maximum(jnp.diag(cov_y0), 0.0))

        fitted_model = solve.fitted_model
        cbm = fitted_model.cbm
        y_ss = cbm.steady_state_c14(q_std=fitted_model.q_std, alpha_unit=fitted_model.alpha_unit)
        trop_idx = jnp.asarray(cbm.topology.trop_box_indices, dtype=jnp.int32)
        scale_all_boxes = 1000.0 / (jnp.sum(y_ss[trop_idx]) * cbm.relative_reservoir_masses())
        init_d14c_mean = scale_all_boxes * init_mean
        init_d14c_sd = scale_all_boxes * init_sd

    return (
        pred_no_off + base_d14c + init_d14c,
        base_d14c,
        g_off,
        l_off,
        init_mean,
        init_sd,
        init_d14c_mean,
        init_d14c_sd,
    )


def _parse_spike_priors(
    spike_priors: Mapping[str, Any] | None,
    t_start_grid: float,
    t_end_grid: float,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(prior_means, prior_sds)`` on ``(t_start, log_duration, log_fluence)``."""
    span = max(float(t_end_grid) - float(t_start_grid), 1.0)
    defaults: dict[str, tuple[float, float]] = {
        "t_start": (
            0.5 * (float(t_start_grid) + float(t_end_grid)),
            max(0.25 * span, 1.0),
        ),
        "log_duration": DEFAULT_SPIKE_LOG_DURATION_PRIOR,
        "log_fluence": DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    }
    alias_map = {
        "t_start": "t_start",
        "log_duration": "log_duration",
        "log_fluence": "log_fluence",
        "duration": "log_duration",
        "fluence": "log_fluence",
    }
    if spike_priors is not None:
        unknown = set(spike_priors) - set(alias_map)
        if unknown:
            raise ValueError(
                f"Unknown spike_priors keys {sorted(unknown)}; expected subset of "
                f"{sorted(alias_map)}."
            )
        for k, spec in spike_priors.items():
            target_k = alias_map[k]
            if isinstance(spec, dist.Normal) and k in ("t_start", "log_duration", "log_fluence"):
                mu_f, sd_f = float(spec.loc), float(spec.scale)
            elif isinstance(spec, dist.LogNormal) and k in ("duration", "fluence"):
                mu_f, sd_f = float(spec.loc), float(spec.scale)
            elif isinstance(spec, (tuple, list)) and len(spec) == 2:
                mu_f, sd_f = float(spec[0]), float(spec[1])
            else:
                raise ValueError(
                    f"Unsupported spike_priors[{k!r}]={spec!r}; pass a (mean, sd) tuple or "
                    "Normal (for t_start / log_*) / LogNormal (for duration / fluence)."
                )
            if not (math.isfinite(mu_f) and math.isfinite(sd_f) and sd_f > 0.0):
                raise ValueError(
                    f"spike_priors[{k!r}] must be finite (mean, positive_sd), got {spec!r}."
                )
            defaults[target_k] = (mu_f, sd_f)
    means = jnp.array(
        [
            defaults["t_start"][0],
            defaults["log_duration"][0],
            defaults["log_fluence"][0],
        ],
        dtype=jnp.float64,
    )
    sds = jnp.array(
        [
            defaults["t_start"][1],
            defaults["log_duration"][1],
            defaults["log_fluence"][1],
        ],
        dtype=jnp.float64,
    )
    return means, sds


@jax.jit
def _wiener_solve_from_svd(
    x_target: jax.Array,
    j_mat: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact SVD Wiener solve ``z_hat = (I + J^T J)^{-1} J^T x_target``."""
    u_svd, s_vals, vt_svd = jnp.linalg.svd(j_mat, full_matrices=False)
    ut_x = u_svd.T @ x_target
    z_hat = vt_svd.T @ ((s_vals / (1.0 + jnp.square(s_vals))) * ut_x)
    r_post = x_target - j_mat @ z_hat
    chi2_eff = r_post @ r_post
    return z_hat, s_vals, vt_svd, chi2_eff


class _FieldNuisanceConfig(NamedTuple):
    """Offset-whitening and pre-history initial-state options for IFT field solves."""

    offset_mode: Literal["hierarchical", "flat_per_series", "none"] | None = None
    global_offset_prior_sd: float = 200.0
    lab_offset_prior_sd: float = 1.5
    prehistory_kernel: SpectralKernel | tgk.Kernel | None = None
    prehistory_root_y0: jax.Array | None = None
    include_field_initial_cov: bool | None = None
    allowed_offset_modes: tuple[str, ...] = ("hierarchical", "none")


class _PreparedFieldFit(NamedTuple):
    """Resolved model, field, DCT operator, and QR-whitened nuisance state."""

    model: RadiocarbonModel
    ds: Dataset
    field: _FieldBase
    field_path: str
    extras: tuple[tuple[str, ProductionTerm], ...]
    op: DCTResponseOperator
    offset_mode: Literal["hierarchical", "flat_per_series", "none"]
    prehistory_root_y0: jax.Array | None
    x_nuis: jax.Array
    mu_nuis: jax.Array
    root_nuis: jax.Array
    u_nuis: jax.Array
    nuisance: _FieldNuisanceConfig = _FieldNuisanceConfig()

    @property
    def solver(self) -> ExactLinearSolver:
        """Exact linear solver used to evaluate non-field production terms."""
        return (
            self.model.solver
            if isinstance(self.model.solver, ExactLinearSolver)
            else ExactLinearSolver()
        )

    @property
    def inv_sig(self) -> jax.Array:
        """Inverse per-observation noise standard deviations ``1 / sigma``."""
        return 1.0 / self.ds.sigma_flat

    @property
    def log_norm_d(self) -> jax.Array:
        """Gaussian data normalization constant ``0.5 * N * ln(2*pi) + sum(ln sigma)``."""
        return 0.5 * self.ds.n_obs * math.log(2.0 * math.pi) + jnp.sum(
            jnp.log(self.ds.sigma_flat)
        )

    @property
    def nuis_shift(self) -> jax.Array | float:
        """Prior-mean nuisance contribution ``X_nuis @ mu_nuis`` (or ``0.0`` if empty)."""
        return self.x_nuis @ self.mu_nuis if self.x_nuis.shape[1] else 0.0


def _validate_offset_mode(
    offset_mode: str | None,
    allowed: tuple[str, ...] = ("hierarchical", "none"),
) -> Literal["hierarchical", "flat_per_series", "none"]:
    """Validate ``offset_mode`` against the caller's ``allowed`` modes."""
    if offset_mode not in allowed:
        raise ValueError(
            f"offset_mode must be {', '.join(repr(m) for m in allowed)}, got {offset_mode!r}."
        )
    return offset_mode  # type: ignore[return-value]


def _build_field_fit_workspace(
    model: RadiocarbonModel,
    ds: Dataset,
    nuisance: _FieldNuisanceConfig,
    *,
    operator: DCTResponseOperator | None = None,
) -> _PreparedFieldFit:
    """Build operator and QR-whitened nuisance state for a validated ``RadiocarbonModel``."""
    if not isinstance(model, RadiocarbonModel):
        raise TypeError(f"Expected RadiocarbonModel, got {type(model)!r}.")
    eff_mode = _validate_offset_mode(nuisance.offset_mode, nuisance.allowed_offset_modes)
    eff_inc_init = (
        True
        if nuisance.include_field_initial_cov is None
        else bool(nuisance.include_field_initial_cov)
    )
    field, field_path, extras = _extract_field_and_extras(model.production)
    op, _ = _ensure_matching_operator(
        operator,
        model.cbm,
        ds,
        field,
        q_std=model.q_std,
        alpha_unit=model.alpha_unit,
    )
    eff_root_y0 = _resolve_effective_prehistory_root_y0(
        model.cbm,
        model.alpha_unit,
        field,
        prehistory_root_y0=nuisance.prehistory_root_y0,
        prehistory_kernel=nuisance.prehistory_kernel,
        include_field_initial_cov=eff_inc_init,
    )
    whiten_mode: Literal["hierarchical", "none"] = (
        "hierarchical" if eff_mode == "hierarchical" else "none"
    )
    x_nuis, mu_nuis, root_nuis, u_nuis = _build_offset_whitening(
        ds,
        op.box_activity_ratios,
        offset_mode=whiten_mode,
        global_offset_prior_sd=nuisance.global_offset_prior_sd,
        lab_offset_prior_sd=nuisance.lab_offset_prior_sd,
        prehistory_root_y0=eff_root_y0,
        init_state_basis=op.init_state_basis,
    )
    return _PreparedFieldFit(
        model=model,
        ds=ds,
        field=field,
        field_path=field_path,
        extras=extras,
        op=op,
        offset_mode=eff_mode,
        prehistory_root_y0=eff_root_y0,
        x_nuis=x_nuis,
        mu_nuis=mu_nuis,
        root_nuis=root_nuis,
        u_nuis=u_nuis,
        nuisance=nuisance._replace(offset_mode=eff_mode, include_field_initial_cov=eff_inc_init),
    )


def _prepare_whitened_field(
    model_or_result: RadiocarbonModel | IFTFieldFitResult,
    dataset: Dataset | TreeRingSeries | None,
    nuisance: _FieldNuisanceConfig,
    *,
    operator: DCTResponseOperator | None = None,
) -> _PreparedFieldFit:
    """Resolve ``RadiocarbonModel`` or ``IFTFieldFitResult`` into a whitened workspace without fitting."""
    if not isinstance(model_or_result, (IFTFieldFitResult, RadiocarbonModel)):
        raise TypeError(
            f"Expected RadiocarbonModel or IFTFieldFitResult, got {type(model_or_result)!r}."
        )
    if dataset is None:
        raise ValueError("dataset must be provided.")
    ds = _as_dataset(dataset)

    if isinstance(model_or_result, IFTFieldFitResult):
        fit_res = model_or_result
        eff_inc_init = (
            fit_res.include_field_initial_cov
            if nuisance.include_field_initial_cov is None
            else bool(nuisance.include_field_initial_cov)
        )
        # Pre-history precedence: explicit root_y0 > explicit prehistory_kernel >
        # inherited fit-result pre-history (cleared when include_field_initial_cov is False) >
        # field stationary spectrum.
        inherit_pre = nuisance.include_field_initial_cov is None or eff_inc_init
        inh_root = fit_res.prehistory_root_y0 if inherit_pre else None
        inh_kern = fit_res.prehistory_kernel if inherit_pre else None
        root_arg = (
            nuisance.prehistory_root_y0
            if nuisance.prehistory_root_y0 is not None
            else (None if nuisance.prehistory_kernel is not None else inh_root)
        )
        eff_mode_res: Literal["hierarchical", "flat_per_series", "none"] = (
            fit_res.offset_mode  # type: ignore[assignment]
            if nuisance.offset_mode is None
            else nuisance.offset_mode
        )
        resolved = nuisance._replace(
            offset_mode=eff_mode_res,
            global_offset_prior_sd=fit_res.global_offset_prior_sd,
            lab_offset_prior_sd=fit_res.lab_offset_prior_sd,
            prehistory_kernel=(
                inh_kern if nuisance.prehistory_kernel is None else nuisance.prehistory_kernel
            ),
            prehistory_root_y0=root_arg,
            include_field_initial_cov=eff_inc_init,
        )
        eff_op = fit_res.operator if operator is None else operator
        return _build_field_fit_workspace(fit_res.model, ds, resolved, operator=eff_op)

    eff_mode = "hierarchical" if nuisance.offset_mode is None else nuisance.offset_mode
    eff_inc_init = (
        True
        if nuisance.include_field_initial_cov is None
        else bool(nuisance.include_field_initial_cov)
    )
    resolved = nuisance._replace(offset_mode=eff_mode, include_field_initial_cov=eff_inc_init)
    return _build_field_fit_workspace(model_or_result, ds, resolved, operator=operator)


def _prepare_fitted_field(
    model_or_result: RadiocarbonModel | IFTFieldFitResult,
    dataset: Dataset | TreeRingSeries | None,
    nuisance: _FieldNuisanceConfig,
) -> _PreparedFieldFit:
    """Fit ``RadiocarbonModel`` if needed, then build a whitened diagnostic workspace."""
    if not isinstance(model_or_result, (IFTFieldFitResult, RadiocarbonModel)):
        raise TypeError(
            f"Expected RadiocarbonModel or IFTFieldFitResult, got {type(model_or_result)!r}."
        )
    if dataset is None:
        raise ValueError("dataset must be provided.")
    if isinstance(model_or_result, IFTFieldFitResult):
        return _prepare_whitened_field(model_or_result, dataset, nuisance)

    ds = _as_dataset(dataset)
    eff_mode = "hierarchical" if nuisance.offset_mode is None else nuisance.offset_mode
    _validate_offset_mode(eff_mode, nuisance.allowed_offset_modes)
    eff_inc_init = (
        True
        if nuisance.include_field_initial_cov is None
        else bool(nuisance.include_field_initial_cov)
    )
    fit_mode: Literal["hierarchical", "none"] = "none" if eff_mode == "none" else "hierarchical"
    fit_res = fit_ift_field(
        model_or_result,
        ds,
        offset_mode=fit_mode,
        global_offset_prior_sd=nuisance.global_offset_prior_sd,
        lab_offset_prior_sd=nuisance.lab_offset_prior_sd,
        prehistory_kernel=nuisance.prehistory_kernel,
        prehistory_root_y0=nuisance.prehistory_root_y0,
        include_field_initial_cov=eff_inc_init,
    )
    resolved = nuisance._replace(
        offset_mode=eff_mode,
        prehistory_kernel=None,
        prehistory_root_y0=fit_res.prehistory_root_y0,
        include_field_initial_cov=eff_inc_init,
    )
    return _build_field_fit_workspace(fit_res.model, ds, resolved, operator=fit_res.operator)


def _spike_to_unconstrained(spike: MiyakeSpike, floor: float = 1e-4) -> jax.Array:
    """Pack ``(t_start, log(duration), log(fluence))`` with positivity floor ``floor``."""
    return jnp.array(
        [
            spike.t_start,
            jnp.log(jnp.maximum(spike.duration, floor)),
            jnp.log(jnp.maximum(spike.fluence, floor)),
        ],
        dtype=jnp.float64,
    )


def _spike_from_unconstrained(spike: MiyakeSpike, u_sp: jax.Array) -> MiyakeSpike:
    """Return ``spike`` updated at unconstrained ``u_sp = (t_start, log_dur, log_fl)``."""
    return eqx.tree_at(
        lambda s: (s.t_start, s.duration, s.fluence),
        spike,
        (u_sp[0], jnp.exp(u_sp[1]), jnp.exp(u_sp[2])),
    )


def _make_spike_d14c_evaluator(
    prep: _PreparedFieldFit,
    spike_template: MiyakeSpike,
) -> Callable[[jax.Array], jax.Array]:
    """Build a pre-packed evaluator mapping unconstrained ``u_sp`` to ``Delta14C`` (‰)."""
    cbm = prep.model.cbm
    flat_s, flat_e, packed_specs = _pack_dataset_quadrature(cbm, prep.ds)
    modal_cbm = _modal_decomposition(cbm.matrix_A(), cbm=cbm)
    trop_idx = jnp.asarray(cbm.topology.trop_box_indices, dtype=jnp.int32)
    y_ss = cbm.steady_state_c14(q_std=prep.model.q_std, alpha_unit=prep.model.alpha_unit)
    m_rel = cbm.relative_reservoir_masses()
    y_trop = jnp.sum(y_ss[trop_idx])

    def _eval_sp(u_sp: jax.Array) -> jax.Array:
        return _eval_packed_term_d14c(
            cbm,
            prep.solver,
            _spike_from_unconstrained(spike_template, u_sp),
            flat_s,
            flat_e,
            packed_specs,
            y_trop,
            m_rel,
            prep.model.q_std,
            prep.model.alpha_unit,
            modal=modal_cbm,
        )

    return _eval_sp


def _unpack_optx_status(sol: Any, max_steps: int) -> tuple[bool, int]:
    """Extract ``(converged, n_steps)`` from an ``optimistix`` solution object."""
    converged = bool(sol.result == optx.RESULTS.successful)
    try:
        n_steps = int(sol.stats.get("num_steps", max_steps))
    except Exception:
        n_steps = max_steps
    return converged, n_steps


def _spike_laplace_occam(
    h_sp: jax.Array,
    u_sp_opt: jax.Array,
    spike_prior: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, bool]:
    """Return ``(occam_term, is_pd)`` for 3-parameter Laplace marginalization over ``u_sp``."""
    h_sym = 0.5 * (h_sp + h_sp.T)
    lp_sp = jnp.sum(_normal_logpdf(u_sp_opt, spike_prior[0], spike_prior[1]))
    sign_sp, logdet_sp = jnp.linalg.slogdet(h_sym)
    occam = jnp.where(
        sign_sp > 0.0,
        lp_sp + 1.5 * math.log(2.0 * math.pi) - 0.5 * logdet_sp,
        -jnp.inf,
    )
    return occam, float(sign_sp) > 0.0


def _build_varpro_qr_projector(u_all: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Build square-root Woodbury projector ``(W, P_right)`` for ``(I + U_all U_all^T)^{-1}``."""
    # Augmented thin QR of [U_all; I_k] yields Cholesky factor L of (I_k + U_all^T U_all)
    # without squaring cond(U_all). Setting W = U_all L^{-T} and P_right = (I_k + L^{-T})^{-1} W^T
    # gives ||r - W (P_right r)||^2 == r^T (I + U_all U_all^T)^{-1} r = min_v (||r - U_all v||^2 + ||v||^2),
    # eliminating all linear offsets, pre-history modes, and DCT field modes analytically.
    k_all = int(u_all.shape[1])
    eye_k = jnp.eye(k_all, dtype=jnp.float64)
    _, r_upper = jnp.linalg.qr(jnp.concatenate([u_all, eye_k], axis=0), mode="reduced")
    signs = jnp.where(jnp.diag(r_upper) >= 0.0, 1.0, -1.0)
    chol_k = (signs[:, None] * r_upper).T
    l_inv_t = jsl.solve_triangular(chol_k, eye_k, lower=True).T
    w_mat = u_all @ l_inv_t
    p_right = jsl.solve_triangular(eye_k + l_inv_t, w_mat.T, lower=False)
    return w_mat, p_right


def _log_gaussian_spike_schur_occam(
    r_eff_sp_fn: Callable[[jax.Array], jax.Array],
    u_sp_opt: jax.Array,
    spike_prior: tuple[jax.Array, jax.Array],
    j_eff: jax.Array,
    svd_pair: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, bool]:
    """Compute Gauss–Newton Schur-complement spike Occam term marginalizing tangent ``z``."""
    s_vals, vt_svd = svd_pair
    j_u_eff = jax.jacfwd(r_eff_sp_fn)(u_sp_opt)
    h_uu = jax.hessian(
        lambda u_in: 0.5 * jnp.sum(jnp.square(r_eff_sp_fn(u_in)))
        - jnp.sum(_normal_logpdf(u_in, spike_prior[0], spike_prior[1]))
    )(u_sp_opt)
    # Schur complement H_sp = H_uu - J_u^T J_z (I + J_z^T J_z)^{-1} J_z^T J_u via thin SVD J_z = U S V^T:
    c_mat = vt_svd @ (j_eff.T @ j_u_eff)
    h_sp = h_uu - (c_mat.T / (1.0 + jnp.square(s_vals))) @ c_mat
    return _spike_laplace_occam(h_sp, u_sp_opt, spike_prior)


def _eval_prep_extras_d14c(
    prep: _PreparedFieldFit,
    extras: tuple[tuple[str, ProductionTerm], ...],
    model: RadiocarbonModel | None = None,
) -> jax.Array:
    """Evaluate additive ``Delta14C`` excursion of ``extras`` in workspace ``prep``."""
    mdl = prep.model if model is None else model
    return _eval_extra_terms_d14c(
        mdl.cbm,
        prep.solver,
        prep.ds,
        extras,
        mdl.q_std,
        mdl.alpha_unit,
        prep.op.steady_unit_response,
    )


def _build_ift_fit_result(
    prep: _PreparedFieldFit,
    solve: _FieldSolveState,
) -> IFTFieldFitResult:
    """Assemble ``IFTFieldFitResult`` with reconstructed offsets, ``y_0``, and MacKay ``ln Z``."""
    nuisance = prep.nuisance
    fitted_model = solve.fitted_model
    fitted_field, _, fitted_extras = _extract_field_and_extras(fitted_model.production)
    extra_exc_final = _eval_prep_extras_d14c(prep, fitted_extras, model=fitted_model)
    f_grid, q_grid = fitted_field._evaluate_grid_and_q(q_std=fitted_model.q_std)
    pred_no_off = (
        prep.op.ss_d14c
        + extra_exc_final
        + fitted_field.excess(prep.op, q_std=fitted_model.q_std)
    )
    (
        d14c_pred,
        base_d14c,
        g_off,
        l_off,
        init_mean,
        init_sd,
        init_d14c_mean,
        init_d14c_sd,
    ) = _reconstruct_nuisance_and_initial_state(prep, solve, pred_no_off)
    z_norm_sq = solve.z_hat @ solve.z_hat
    s_sq = jnp.square(solve.s_vals)
    half_logdet_field = 0.5 * jnp.sum(jnp.log1p(s_sq))
    ln_z = (
        -0.5 * solve.chi2_eff
        - 0.5 * z_norm_sq
        - prep.log_norm_d
        - solve.half_logdet_nuis
        - half_logdet_field
        + solve.spike_occam_term
    )
    gamma = jnp.sum(s_sq / (1.0 + s_sq))
    eff_inc_init = (
        True
        if nuisance.include_field_initial_cov is None
        else bool(nuisance.include_field_initial_cov)
    )
    return IFTFieldFitResult(
        model=fitted_model,
        latent=solve.z_hat,
        field_grid=f_grid,
        q_grid=q_grid,
        t_grid=prep.op.t_grid,
        d14c_pred=d14c_pred,
        baseline_d14c=base_d14c,
        global_offset=g_off,
        lab_offsets=l_off,
        chi2=solve.chi2_eff,
        latent_norm_sq=z_norm_sq,
        log_evidence=ln_z,
        gamma=gamma,
        operator=prep.op,
        offset_mode=prep.offset_mode,
        global_offset_prior_sd=float(nuisance.global_offset_prior_sd),
        lab_offset_prior_sd=float(nuisance.lab_offset_prior_sd),
        converged=solve.converged,
        n_steps=solve.n_steps,
        prehistory_root_y0=prep.prehistory_root_y0,
        prehistory_kernel=nuisance.prehistory_kernel,
        include_field_initial_cov=eff_inc_init,
        initial_state_mean=init_mean,
        initial_state_sd=init_sd,
        initial_state_d14c_mean=init_d14c_mean,
        initial_state_d14c_sd=init_d14c_sd,
    )


def _fit_gaussian_wiener_field(prep: _PreparedFieldFit) -> IFTFieldFitResult:
    """Closed-form thin-SVD Wiener filter for a linear ``GaussianField``."""
    model, ds, op = prep.model, prep.ds, prep.op
    m_base = op.ss_d14c + _eval_prep_extras_d14c(prep, prep.extras) + prep.nuis_shift
    x_raw = prep.inv_sig * (ds.d14c_flat - m_base)
    j_raw = prep.field._whitened_jacobian(op, prep.inv_sig, q_std=model.q_std)
    x_eff, j_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(x_raw, j_raw, prep.u_nuis)
    z_hat, s_vals, vt_svd, chi2_eff = _wiener_solve_from_svd(x_eff, j_eff)
    solve = _FieldSolveState(
        fitted_model=model.set(f"{prep.field_path}.latent", z_hat),
        z_hat=z_hat,
        j_raw_at_z=j_raw,
        s_vals=s_vals,
        vt_svd=vt_svd,
        chi2_eff=chi2_eff,
        half_logdet_nuis=half_logdet_nuis,
        spike_occam_term=jnp.asarray(0.0, dtype=jnp.float64),
        converged=True,
        n_steps=1,
    )
    return _build_ift_fit_result(prep, solve)


def _fit_varproj_spike_field(
    prep: _PreparedFieldFit,
    spike_entry: tuple[str, MiyakeSpike],
    spike_prior: tuple[jax.Array, jax.Array],
    *,
    max_steps: int = 50,
    tol: float = 1e-8,
) -> IFTFieldFitResult:
    """Golub–Pereyra variable-projection spike profiler over a marginalized ``GaussianField``."""
    # Golub & Pereyra (1973) variable projection: for any trial spike u_sp = (t_start, log_dur, log_fl),
    # the optimal DCT modes z_hat(u_sp), baseline offsets, and pre-history state y_0(u_sp) solve a
    # linear Gaussian subproblem whose exact marginal quadratic form is ||r_raw - W (P_right r_raw)||^2.
    # Profiling over u_sp in 3D avoids slow zig-zagging between spike amplitude and smooth DCT modes,
    # and the Hessian H_sp of the profiled objective equals the exact Schur complement of the joint
    # (n_nuis + n_grid + 3) Hessian so ln det H_joint = ln det(I + U_all^T U_all) + ln det H_sp.
    model, ds, op = prep.model, prep.ds, prep.op
    sp_path, sp_term = spike_entry
    sp_prior_means, sp_prior_sds = spike_prior
    fixed_extras = tuple((p, t) for p, t in prep.extras if p != sp_path)
    fixed_exc = _eval_prep_extras_d14c(prep, fixed_extras)
    j_raw = prep.field._whitened_jacobian(op, prep.inv_sig, q_std=model.q_std)
    w_mat, p_right = _build_varpro_qr_projector(jnp.concatenate([prep.u_nuis, j_raw], axis=1))
    eval_sp = _make_spike_d14c_evaluator(prep, sp_term)
    r_fixed_raw = prep.inv_sig * (op.ss_d14c + fixed_exc + prep.nuis_shift - ds.d14c_flat)

    def _varpro_spike_residual(u_sp: jax.Array, _args: Any) -> jax.Array:
        r_raw = r_fixed_raw + prep.inv_sig * eval_sp(u_sp)
        r_marg = r_raw - w_mat @ (p_right @ r_raw)
        return jnp.concatenate([r_marg, (u_sp - sp_prior_means) / sp_prior_sds], axis=0)

    sol = optx.least_squares(
        _varpro_spike_residual,
        optx.LevenbergMarquardt(rtol=tol, atol=tol),
        _spike_to_unconstrained(sp_term),
        max_steps=max_steps,
        throw=False,
    )
    u_sp_opt = sol.value
    converged, n_steps = _unpack_optx_status(sol, max_steps)

    def _varpro_spike_loss(u_in: jax.Array) -> jax.Array:
        r_tot = _varpro_spike_residual(u_in, None)
        return 0.5 * (r_tot @ r_tot)

    vg_sp = jax.jit(jax.value_and_grad(_varpro_spike_loss))
    hess_sp = jax.jit(jax.hessian(_varpro_spike_loss))
    for _ in range(2):
        v_cur, g_cur = vg_sp(u_sp_opt)
        h_raw = hess_sp(u_sp_opt)
        h_cur = 0.5 * (h_raw + h_raw.T)
        evals_cur = jnp.linalg.eigvalsh(h_cur)
        if not bool(jnp.all(jnp.isfinite(evals_cur) & (evals_cur > 1e-12))):
            break
        u_cand = u_sp_opt - jnp.linalg.solve(h_cur, g_cur)
        if not bool(jnp.all(jnp.isfinite(u_cand))):
            break
        v_cand, g_cand = vg_sp(u_cand)
        v_tol = 1e-12 * max(abs(float(v_cur)), 1.0)
        improved = float(v_cand) < float(v_cur) or (
            float(v_cand) <= float(v_cur) + v_tol
            and float(g_cand @ g_cand) < float(g_cur @ g_cur)
        )
        if bool(jnp.isfinite(v_cand) & jnp.all(jnp.isfinite(g_cand))) and improved:
            u_sp_opt = u_cand

    spike_occam_term, is_pd = _spike_laplace_occam(hess_sp(u_sp_opt), u_sp_opt, spike_prior)
    x_raw_opt = -(r_fixed_raw + prep.inv_sig * eval_sp(u_sp_opt))
    x_eff, j_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(x_raw_opt, j_raw, prep.u_nuis)
    z_hat, s_vals, vt_svd, chi2_eff = _wiener_solve_from_svd(x_eff, j_eff)
    fitted_model = model.set(f"{prep.field_path}.latent", z_hat).set(
        sp_path, _spike_from_unconstrained(sp_term, u_sp_opt)
    )
    solve = _FieldSolveState(
        fitted_model=fitted_model, z_hat=z_hat, j_raw_at_z=j_raw, s_vals=s_vals,
        vt_svd=vt_svd, chi2_eff=chi2_eff, half_logdet_nuis=half_logdet_nuis,
        spike_occam_term=spike_occam_term, converged=converged and is_pd, n_steps=n_steps,
    )
    return _build_ift_fit_result(prep, solve)


def _fit_log_gaussian_lm_field(
    prep: _PreparedFieldFit,
    spike_entry: tuple[str, MiyakeSpike] | None,
    spike_prior: tuple[jax.Array, jax.Array],
    *,
    max_steps: int = 50,
    tol: float = 1e-8,
) -> IFTFieldFitResult:
    """Whitened Levenberg–Marquardt MAP solver for nonlinear ``LogGaussianField``."""
    model, ds, op, field = prep.model, prep.ds, prep.op, prep.field
    sp_prior_means, sp_prior_sds = spike_prior
    n_z = field.n_grid
    if spike_entry is not None:
        sp_path, sp_term = spike_entry
        eval_sp: Callable[[jax.Array], jax.Array] | None = _make_spike_d14c_evaluator(prep, sp_term)
        y0_vec = jnp.concatenate([field.latent, _spike_to_unconstrained(sp_term)], axis=0)
    else:
        sp_path, eval_sp, y0_vec = "", None, field.latent

    fixed_extras = tuple((p, t) for p, t in prep.extras if p != sp_path)
    fixed_exc = _eval_prep_extras_d14c(prep, fixed_extras)

    def _lm_residual(y_vec: jax.Array, _args: Any) -> jax.Array:
        z_cur = y_vec[:n_z]
        f_exc = field.with_latent(z_cur).excess(op, q_std=model.q_std)
        if eval_sp is not None:
            u_sp = y_vec[n_z:]
            sp_exc: jax.Array | float = eval_sp(u_sp)
            sp_pen = (u_sp - sp_prior_means) / sp_prior_sds
        else:
            sp_exc = 0.0
            sp_pen = jnp.zeros((0,), dtype=jnp.float64)
        r_raw = prep.inv_sig * (
            op.ss_d14c + fixed_exc + sp_exc + f_exc + prep.nuis_shift - ds.d14c_flat
        )
        r_eff = whiten_qr(r_raw, prep.u_nuis)[0] if prep.u_nuis.shape[1] > 0 else r_raw
        return jnp.concatenate([r_eff, z_cur, sp_pen], axis=0)

    sol = optx.least_squares(
        _lm_residual, optx.LevenbergMarquardt(rtol=tol, atol=tol), y0_vec, max_steps=max_steps, throw=False
    )
    y_opt = sol.value
    z_hat = y_opt[:n_z]
    converged, n_steps = _unpack_optx_status(sol, max_steps)

    fitted_model = model.set(f"{prep.field_path}.latent", z_hat)
    if spike_entry is not None:
        _, sp_term = spike_entry
        fitted_model = fitted_model.set(
            sp_path, _spike_from_unconstrained(sp_term, y_opt[n_z:])
        )

    fitted_field, _, fitted_extras = _extract_field_and_extras(fitted_model.production)
    extra_exc = _eval_prep_extras_d14c(prep, fitted_extras, model=fitted_model)
    f_map_exc = fitted_field.excess(op, q_std=fitted_model.q_std)
    r_raw_map = prep.inv_sig * (op.ss_d14c + extra_exc + f_map_exc + prep.nuis_shift - ds.d14c_flat)
    j_raw_at_z = fitted_field._whitened_jacobian(op, prep.inv_sig, q_std=fitted_model.q_std)
    r_eff_map, j_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(r_raw_map, j_raw_at_z, prep.u_nuis)
    _, s_vals, vt_svd = jnp.linalg.svd(j_eff, full_matrices=False)
    spike_occam_term = jnp.asarray(0.0, dtype=jnp.float64)
    if eval_sp is not None:
        def _r_eff_sp_only(u_in: jax.Array) -> jax.Array:
            rr = prep.inv_sig * (
                op.ss_d14c + fixed_exc + eval_sp(u_in) + f_map_exc + prep.nuis_shift - ds.d14c_flat
            )
            return whiten_qr(rr, prep.u_nuis)[0] if prep.u_nuis.shape[1] > 0 else rr

        spike_occam_term, is_pd = _log_gaussian_spike_schur_occam(
            _r_eff_sp_only, y_opt[n_z:], spike_prior, j_eff, (s_vals, vt_svd)
        )
        converged = converged and is_pd

    solve = _FieldSolveState(
        fitted_model=fitted_model, z_hat=z_hat, j_raw_at_z=j_raw_at_z, s_vals=s_vals,
        vt_svd=vt_svd, chi2_eff=r_eff_map @ r_eff_map, half_logdet_nuis=half_logdet_nuis,
        spike_occam_term=spike_occam_term, converged=converged, n_steps=n_steps,
    )
    return _build_ift_fit_result(prep, solve)


def fit_ift_field(
    model: RadiocarbonModel,
    dataset: Dataset | TreeRingSeries,
    *,
    offset_mode: Literal["hierarchical", "none"] = "hierarchical",
    global_offset_prior_sd: float = 200.0,
    lab_offset_prior_sd: float = 1.5,
    optimize_spike: bool = False,
    spike_priors: Mapping[str, dist.Distribution | Sequence[float]] | None = None,
    max_steps: int = 50,
    tol: float = 1e-8,
    operator: DCTResponseOperator | None = None,
    prehistory_kernel: Any | None = None,
    prehistory_root_y0: jax.Array | None = None,
    include_field_initial_cov: bool = True,
) -> IFTFieldFitResult:
    """Fit a :class:`GaussianField` (exact Wiener) or :class:`LogGaussianField` (whitened LM).

    Minimizes the whitened IFT Hamiltonian ``H(d, z) = 0.5 ||r_eff(z)||^2 + 0.5 ||z||^2``
    with analytical QR marginalization over hierarchical global and per-series laboratory
    baseline offsets ``(Delta_global, delta_{lab,s})`` and stationary pre-history reservoir
    state ``delta_y(t_start)`` (derived from the field's spectral kernel by default when
    ``include_field_initial_cov=True``).

    * For linear :class:`GaussianField` (with ``optimize_spike=False``), computes the exact
      closed-form SVD Wiener filter in a single pass (``n_steps = 1``).
    * For linear :class:`GaussianField` with ``optimize_spike=True``, profiles ``MiyakeSpike``
      parameters ``(t_start, duration, fluence)`` via Golub–Pereyra variable projection and
      safeguarded Newton polish on top of the marginalized field.
    * For nonlinear :class:`LogGaussianField` (with optional joint ``MiyakeSpike`` parameters),
      runs ``optimistix.LevenbergMarquardt`` on ``[r_eff(z), z]`` up to ``max_steps`` steps.
    """
    prep = _build_field_fit_workspace(
        model,
        _as_dataset(dataset),
        _FieldNuisanceConfig(
            offset_mode=offset_mode,
            global_offset_prior_sd=global_offset_prior_sd,
            lab_offset_prior_sd=lab_offset_prior_sd,
            prehistory_kernel=prehistory_kernel,
            prehistory_root_y0=prehistory_root_y0,
            include_field_initial_cov=include_field_initial_cov,
        ),
        operator=operator,
    )
    spike_entries = [
        (p, t) for p, t in prep.extras if optimize_spike and isinstance(t, MiyakeSpike)
    ]
    spike_entry = spike_entries[0] if spike_entries else None
    spike_prior = _parse_spike_priors(spike_priors, prep.field.t_start, prep.field.t_end)
    if isinstance(prep.field, GaussianField) and spike_entry is None:
        return _fit_gaussian_wiener_field(prep)
    if isinstance(prep.field, GaussianField) and spike_entry is not None:
        return _fit_varproj_spike_field(
            prep, spike_entry, spike_prior, max_steps=max_steps, tol=tol
        )
    return _fit_log_gaussian_lm_field(
        prep, spike_entry, spike_prior, max_steps=max_steps, tol=tol
    )


fit_field = fit_ift_field


def _smooth_logdet_and_gamma(j_eff: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ``(0.5 * ln det(I + J^T J), tr(J^T J (I + J^T J)^{-1}))`` smoothly via Cholesky."""
    n_obs, n_lat = j_eff.shape
    if n_obs <= n_lat:
        eye = jnp.eye(n_obs, dtype=jnp.float64)
        chol = jnp.linalg.cholesky(eye + j_eff @ j_eff.T)
        half_logdet = jnp.sum(jnp.log(jnp.diag(chol)))
        l_inv = jsl.solve_triangular(chol, eye, lower=True)
        gamma = float(n_obs) - jnp.sum(jnp.square(l_inv))
        return half_logdet, gamma
    eye = jnp.eye(n_lat, dtype=jnp.float64)
    chol = jnp.linalg.cholesky(eye + j_eff.T @ j_eff)
    half_logdet = jnp.sum(jnp.log(jnp.diag(chol)))
    l_inv = jsl.solve_triangular(chol, eye, lower=True)
    gamma = float(n_lat) - jnp.sum(jnp.square(l_inv))
    return half_logdet, gamma


def _exact_linear_evidence_core(
    x_eff: jax.Array,
    j_eff: jax.Array,
    log_norm_d: jax.Array,
    half_logdet_nuis: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact Gaussian marginal ``(log_evidence, gamma)`` with ``C^inf`` Cholesky autodiff."""
    n_obs, n_lat = j_eff.shape
    if n_obs <= n_lat:
        eye = jnp.eye(n_obs, dtype=jnp.float64)
        chol = jnp.linalg.cholesky(eye + j_eff @ j_eff.T)
        v = jsl.solve_triangular(chol, x_eff, lower=True)
        quad = v @ v
        half_logdet = jnp.sum(jnp.log(jnp.diag(chol)))
        l_inv = jsl.solve_triangular(chol, eye, lower=True)
        gamma = float(n_obs) - jnp.sum(jnp.square(l_inv))
    else:
        eye = jnp.eye(n_lat, dtype=jnp.float64)
        chol = jnp.linalg.cholesky(eye + j_eff.T @ j_eff)
        w = jsl.solve_triangular(chol, j_eff.T @ x_eff, lower=True)
        quad = jnp.maximum((x_eff @ x_eff) - (w @ w), 0.0)
        half_logdet = jnp.sum(jnp.log(jnp.diag(chol)))
        l_inv = jsl.solve_triangular(chol, eye, lower=True)
        gamma = float(n_lat) - jnp.sum(jnp.square(l_inv))
    ln_z = -0.5 * quad - log_norm_d - half_logdet_nuis - half_logdet
    return ln_z, gamma


def _build_extra_prior_adapter(
    path: str, prior_obj: Any
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Return ``(constrain_fn, unconstrain_fn, log_prob_unconstrained_fn)`` for ``prior_obj``."""
    if (
        hasattr(prior_obj, "constrain")
        and hasattr(prior_obj, "unconstrain")
        and hasattr(prior_obj, "log_prior_unconstrained")
    ):
        return (
            lambda u: jnp.asarray(prior_obj.constrain(u), dtype=jnp.float64).reshape(()),
            lambda t: jnp.asarray(prior_obj.unconstrain(t), dtype=jnp.float64).reshape(()),
            lambda u: jnp.asarray(
                prior_obj.log_prior_unconstrained(u), dtype=jnp.float64
            ).reshape(()),
        )

    support = getattr(prior_obj, "support", None)
    if support is not None:
        from numpyro.distributions import biject_to

        bij = biject_to(support)

        def _constrain_bij(u: jax.Array) -> jax.Array:
            return jnp.asarray(bij(u), dtype=jnp.float64).reshape(())

        def _unconstrain_bij(t: jax.Array) -> jax.Array:
            return jnp.asarray(bij.inv(t), dtype=jnp.float64).reshape(())

        def _lp_u_bij(u: jax.Array) -> jax.Array:
            th = _constrain_bij(u)
            ladj = jnp.sum(bij.log_abs_det_jacobian(u, th))
            return jnp.sum(prior_obj.log_prob(th)) + ladj

        return _constrain_bij, _unconstrain_bij, _lp_u_bij

    if path.endswith((".duration", ".sigma", ".length_yr", ".period_yr")):
        return (
            lambda u: _safe_exp_hyper(u).reshape(()),
            lambda t: jnp.log(jnp.maximum(jnp.asarray(t, dtype=jnp.float64), 1e-30)).reshape(()),
            lambda u: jnp.sum(prior_obj.log_prob(_safe_exp_hyper(u))) + u,
        )

    return (
        lambda u: jnp.asarray(u, dtype=jnp.float64).reshape(()),
        lambda t: jnp.asarray(t, dtype=jnp.float64).reshape(()),
        lambda u: jnp.sum(prior_obj.log_prob(u)),
    )


def log_evidence(
    model_or_result: RadiocarbonModel | IFTFieldFitResult,
    dataset: Dataset | TreeRingSeries | None = None,
    *,
    offset_mode: Literal["hierarchical", "none"] | None = None,
    global_offset_prior_sd: float = 200.0,
    lab_offset_prior_sd: float = 1.5,
    extra_priors: Mapping[str, Any] | None = None,
    operator: DCTResponseOperator | None = None,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool | None = None,
) -> jax.Array:
    r"""MacKay marginal log-evidence ``ln Z`` of a :class:`GaussianField` or :class:`LogGaussianField`.

    Evaluates

    .. math::

        \ln Z = -\frac{1}{2}\chi_{\mathrm{eff}}^2
        - \frac{1}{2}\sum_{i=1}^{N_d}\ln(2\pi\sigma_i^2)
        - \frac{1}{2}\|z\|^2
        - \frac{1}{2}\ln\det(I + U_{\mathrm{off}}^\top U_{\mathrm{off}})
        - \frac{1}{2}\ln\det(I + J_{\mathrm{eff}}^\top J_{\mathrm{eff}}),

    which is **exact** for linear :class:`GaussianField` models (independent of initial
    ``latent`` values) and equals the Laplace approximation around the MAP ``model`` for
    nonlinear :class:`LogGaussianField` models. Optional ``extra_priors`` ``{path: dist}``
    enter via their ``log_prob`` and Schur-complement curvature block.
    """
    if (
        isinstance(model_or_result, IFTFieldFitResult)
        and dataset is None
        and not extra_priors
        and offset_mode is None
        and prehistory_kernel is None
        and include_field_initial_cov is None
    ):
        return model_or_result.log_evidence

    prep = _prepare_whitened_field(
        model_or_result,
        dataset,
        _FieldNuisanceConfig(
            offset_mode=offset_mode,
            global_offset_prior_sd=global_offset_prior_sd,
            lab_offset_prior_sd=lab_offset_prior_sd,
            prehistory_kernel=prehistory_kernel,
            include_field_initial_cov=include_field_initial_cov,
        ),
        operator=operator,
    )
    model = prep.model
    ds = prep.ds
    field, field_path, extras = prep.field, prep.field_path, prep.extras
    op, solver, u_nuis, inv_sig = prep.op, prep.solver, prep.u_nuis, prep.inv_sig
    d_obs, log_norm_d, nuis_shift = ds.d14c_flat, prep.log_norm_d, prep.nuis_shift

    extra_paths = tuple(
        p for p in (extra_priors or ()) if p != f"{field_path}.latent"
    )

    if isinstance(field, GaussianField) and not extra_paths:
        extra_exc = _eval_extra_terms_d14c(
            model.cbm, solver, ds, extras, model.q_std, model.alpha_unit, op.steady_unit_response
        )
        x_raw = inv_sig * (d_obs - op.ss_d14c - extra_exc - nuis_shift)
        j_raw = field._whitened_jacobian(op, inv_sig, q_std=model.q_std)
        x_eff, j_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(x_raw, j_raw, u_nuis)
        ln_z, _ = _exact_linear_evidence_core(x_eff, j_eff, log_norm_d, half_logdet_nuis)
        return ln_z

    if not extra_paths:
        # LogGaussianField with no extra_priors: Laplace evidence around model's z_val
        extra_exc = _eval_extra_terms_d14c(
            model.cbm, solver, ds, extras, model.q_std, model.alpha_unit, op.steady_unit_response
        )
        z_val = field.latent
        r_raw = inv_sig * (
            op.ss_d14c + extra_exc + field.excess(op, q_std=model.q_std) + nuis_shift - d_obs
        )
        j_z_raw = field._whitened_jacobian(op, inv_sig, q_std=model.q_std)
        r_eff, j_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(r_raw, j_z_raw, u_nuis)
        half_logdet_field, _ = _smooth_logdet_and_gamma(j_eff)
        return (
            -0.5 * (r_eff @ r_eff)
            - 0.5 * (z_val @ z_val)
            - log_norm_d
            - half_logdet_nuis
            - half_logdet_field
        )

    assert extra_priors is not None
    d_ext = len(extra_paths)
    adapters = tuple(_build_extra_prior_adapter(p, extra_priors[p]) for p in extra_paths)
    u_ext0 = jnp.stack(
        [
            adapters[i][1](jnp.asarray(model.get(p), dtype=jnp.float64).reshape(()))
            for i, p in enumerate(extra_paths)
        ],
        axis=0,
    )

    def _constrain_u(u_vec: jax.Array) -> jax.Array:
        return jnp.stack([adapters[i][0](u_vec[i]) for i in range(d_ext)], axis=0)

    def _log_p_u(u_vec: jax.Array) -> jax.Array:
        acc = jnp.asarray(0.0, dtype=jnp.float64)
        for i in range(d_ext):
            acc = acc + adapters[i][2](u_vec[i])
        return acc

    modal_ext = (
        _modal_decomposition(model.cbm.matrix_A(), cbm=model.cbm)
        if not any(p == "cbm" or p.startswith("cbm.") for p in extra_paths)
        else None
    )

    if isinstance(field, GaussianField):
        def _profile_neg_log_post(u_vec: jax.Array) -> jax.Array:
            e_cur = _constrain_u(u_vec)
            m_cur = model
            for i, p in enumerate(extra_paths):
                m_cur = m_cur.set(p, e_cur[i])
            f_cur, _, ext_cur = _extract_field_and_extras(m_cur.production)
            ext_exc = _eval_extra_terms_d14c(
                m_cur.cbm,
                solver,
                ds,
                ext_cur,
                m_cur.q_std,
                m_cur.alpha_unit,
                op.steady_unit_response,
                modal=modal_ext,
            )
            x_raw_u = inv_sig * (d_obs - op.ss_d14c - ext_exc - nuis_shift)
            j_raw_u = f_cur._whitened_jacobian(op, inv_sig, q_std=m_cur.q_std)
            x_eff_u, j_eff_u, h_ld_nuis = _whiten_vec_and_mat_qr(x_raw_u, j_raw_u, u_nuis)
            ln_z_cond, _ = _exact_linear_evidence_core(
                x_eff_u, j_eff_u, log_norm_d, h_ld_nuis
            )
            return -(ln_z_cond + _log_p_u(u_vec))

        sol_u = optx.minimise(
            lambda u_in, _: _profile_neg_log_post(u_in),
            optx.BFGS(rtol=1e-10, atol=1e-10),
            u_ext0,
            max_steps=100,
            throw=False,
        )
        u_cand = sol_u.value
        v_c, g_c = jax.value_and_grad(_profile_neg_log_post)(u_cand)
        h_raw_c = jax.hessian(_profile_neg_log_post)(u_cand)
        h_c = 0.5 * (h_raw_c + h_raw_c.T)
        is_pd = jnp.all(jnp.linalg.eigvalsh(h_c) > 1e-14)
        h_safe = jnp.where(is_pd, h_c, jnp.eye(d_ext, dtype=jnp.float64))
        u_newt = u_cand - jnp.linalg.solve(h_safe, g_c)
        v_newt = _profile_neg_log_post(u_newt)
        u_map = jnp.where(
            is_pd & jnp.isfinite(v_newt) & (v_newt <= v_c + 1e-12), u_newt, u_cand
        )
        neg_lp_map = _profile_neg_log_post(u_map)
        h_map = jax.hessian(_profile_neg_log_post)(u_map)
        h_sym = 0.5 * (h_map + h_map.T)
        sign, logdet_ext = jnp.linalg.slogdet(h_sym)
        return jnp.where(
            sign > 0.0,
            -neg_lp_map + 0.5 * d_ext * math.log(2.0 * math.pi) - 0.5 * logdet_ext,
            -jnp.inf,
        )

    # LogGaussianField with extra_priors: joint MAP over (z, u_ext) + 2nd-order Schur curvature
    n_z = field.n_grid

    def _r_raw_joint_u(z_in: jax.Array, u_vec: jax.Array) -> jax.Array:
        e_cur = _constrain_u(u_vec)
        m_cur = model.set(f"{field_path}.latent", z_in)
        for i, p in enumerate(extra_paths):
            m_cur = m_cur.set(p, e_cur[i])
        f_cur, _, ext_cur = _extract_field_and_extras(m_cur.production)
        ext_exc = _eval_extra_terms_d14c(
            m_cur.cbm,
            solver,
            ds,
            ext_cur,
            m_cur.q_std,
            m_cur.alpha_unit,
            op.steady_unit_response,
            modal=modal_ext,
        )
        f_exc = f_cur.excess(op, q_std=m_cur.q_std)
        return inv_sig * (op.ss_d14c + ext_exc + f_exc + nuis_shift - d_obs)

    def _r_eff_joint_u(z_in: jax.Array, u_vec: jax.Array) -> jax.Array:
        rr = _r_raw_joint_u(z_in, u_vec)
        return whiten_qr(rr, u_nuis)[0] if u_nuis.shape[1] > 0 else rr

    def _joint_neg_lp(yu: jax.Array, _: Any = None) -> jax.Array:
        zc, uc = yu[:n_z], yu[n_z:]
        re = _r_eff_joint_u(zc, uc)
        return 0.5 * (re @ re) + 0.5 * (zc @ zc) - _log_p_u(uc)

    sol_joint = optx.minimise(
        _joint_neg_lp,
        optx.BFGS(rtol=1e-8, atol=1e-8),
        jnp.concatenate([field.latent, u_ext0], axis=0),
        max_steps=150,
        throw=False,
    )
    z_val = sol_joint.value[:n_z]
    u_map = sol_joint.value[n_z:]

    r_raw = _r_raw_joint_u(z_val, u_map)
    j_z_raw = jax.jacfwd(lambda z_in: _r_raw_joint_u(z_in, u_map))(z_val)
    r_eff, j_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(r_raw, j_z_raw, u_nuis)
    half_logdet_field, _ = _smooth_logdet_and_gamma(j_eff)
    base_ln_z = (
        -0.5 * (r_eff @ r_eff)
        - 0.5 * (z_val @ z_val)
        - log_norm_d
        - half_logdet_nuis
        - half_logdet_field
    )

    h_uu = jax.hessian(
        lambda u_in: 0.5 * jnp.sum(jnp.square(_r_eff_joint_u(z_val, u_in))) - _log_p_u(u_in)
    )(u_map)
    h_zu = jax.jacfwd(
        lambda u_in: jax.grad(
            lambda z_in: 0.5 * jnp.sum(jnp.square(_r_eff_joint_u(z_in, u_in)))
            + 0.5 * (z_in @ z_in)
        )(z_val)
    )(u_map)
    _, s_vals, vt_svd = jnp.linalg.svd(j_eff, full_matrices=False)
    v_hzu = vt_svd @ h_zu
    inv_hzz_hzu = h_zu - vt_svd.T @ (
        (jnp.square(s_vals) / (1.0 + jnp.square(s_vals)))[:, None] * v_hzu
    )
    h_ext = 0.5 * ((h_uu - h_zu.T @ inv_hzz_hzu) + (h_uu - h_zu.T @ inv_hzz_hzu).T)
    lp_val = _log_p_u(u_map)
    sign, logdet_ext = jnp.linalg.slogdet(h_ext)
    extra_term = jnp.where(
        sign > 0.0,
        lp_val + 0.5 * d_ext * math.log(2.0 * math.pi) - 0.5 * logdet_ext,
        -jnp.inf,
    )
    return base_ln_z + extra_term


def laplace_samples(
    model_or_result: RadiocarbonModel | IFTFieldFitResult,
    dataset: Dataset | TreeRingSeries | None = None,
    *,
    n_samples: int = 200,
    rng_key: jax.Array | None = None,
    offset_mode: Literal["hierarchical", "none"] | None = None,
    global_offset_prior_sd: float = 200.0,
    lab_offset_prior_sd: float = 1.5,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool | None = None,
) -> dict[str, jax.Array]:
    r"""Draw ``z^{(m)} = z_hat + (I + J^T J)^{-1/2} eps^{(m)}`` via economy SVD.

    Decomposes posterior fluctuations into data-informed singular directions
    ``V diag((1 + s^2)^{-1/2}) eps_1`` and prior-dominated null-space directions
    ``(I - V V^T) eps_2`` without ever forming an ``N x N`` covariance matrix.

    * **Exact** Wiener posterior samples for linear :class:`GaussianField` models.
    * **Laplace / MGVI** local Gaussian posterior samples for :class:`LogGaussianField`.

    Returns a dictionary containing ``"latents"`` ``(n_samples, n_grid)``,
    ``"delta_q"`` ``(n_samples, n_grid)``, ``"q"`` ``(n_samples, n_grid)``,
    ``"d14c_pred"`` ``(n_samples, n_obs)``, and ``"t_grid"`` ``(n_grid,)``,
    plus ``"initial_state"`` ``(n_samples, n_boxes)`` and ``"initial_state_d14c"``
    ``(n_samples, n_boxes)`` when initial-state covariance is active.
    """
    n_s = int(n_samples)
    if n_s < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    key = jax.random.PRNGKey(0) if rng_key is None else rng_key

    prep = _prepare_fitted_field(
        model_or_result,
        dataset,
        _FieldNuisanceConfig(
            offset_mode=offset_mode,
            global_offset_prior_sd=global_offset_prior_sd,
            lab_offset_prior_sd=lab_offset_prior_sd,
            prehistory_kernel=prehistory_kernel,
            include_field_initial_cov=include_field_initial_cov,
        ),
    )
    model = prep.model
    ds = prep.ds
    field, extras, op, solver = prep.field, prep.extras, prep.op, prep.solver
    eff_offset_mode, eff_root_y0 = prep.offset_mode, prep.prehistory_root_y0
    eff_lab_sd = (
        model_or_result.lab_offset_prior_sd
        if isinstance(model_or_result, IFTFieldFitResult)
        else lab_offset_prior_sd
    )
    x_nuis, mu_nuis, root_nuis, u_nuis, inv_sig = (
        prep.x_nuis,
        prep.mu_nuis,
        prep.root_nuis,
        prep.u_nuis,
        prep.inv_sig,
    )
    extra_exc = _eval_extra_terms_d14c(
        model.cbm, solver, ds, extras, model.q_std, model.alpha_unit, op.steady_unit_response
    )
    z_hat = field.latent
    n_z = field.n_grid

    j_raw = field._whitened_jacobian(op, inv_sig, q_std=model.q_std)

    _, j_eff, _ = _whiten_vec_and_mat_qr(jnp.zeros((ds.n_obs,), dtype=jnp.float64), j_raw, u_nuis)
    _, s_vals, vt_svd = jnp.linalg.svd(j_eff, full_matrices=False)

    k1, k2, k3 = jax.random.split(key, 3)
    e1 = jax.random.normal(k1, (n_s, s_vals.shape[0]), dtype=jnp.float64)
    e2 = jax.random.normal(k2, (n_s, n_z), dtype=jnp.float64)
    fluct = (e1 / jnp.sqrt(1.0 + jnp.square(s_vals))[None, :]) @ vt_svd
    fluct = fluct + (e2 - (e2 @ vt_svd.T) @ vt_svd)
    z_draws = z_hat[None, :] + fluct

    dq_draws, q_draws, f_exc_draws = field._evaluate_draws(op, z_draws, q_std=model.q_std)

    pred_no_off_draws = op.ss_d14c[None, :] + extra_exc[None, :] + f_exc_draws
    k_nuis = u_nuis.shape[1]
    out: dict[str, jax.Array] = {
        "latents": z_draws,
        "delta_q": dq_draws,
        "q": q_draws,
        "t_grid": op.t_grid,
    }
    if k_nuis > 0:
        _, c_w = _linear_posterior_std(jnp.zeros((ds.n_obs,), dtype=jnp.float64), u_nuis)
        l_cw = jnp.linalg.cholesky(
            0.5 * (c_w + c_w.T) + 1e-12 * jnp.eye(k_nuis, dtype=jnp.float64)
        )
        nuis_shift = x_nuis @ mu_nuis
        resid_draws = (ds.d14c_flat[None, :] - pred_no_off_draws - nuis_shift[None, :]) * inv_sig[None, :]
        w_std_mean_draws = (resid_draws @ u_nuis) @ c_w.T
        eps_nuis = jax.random.normal(k3, (n_s, k_nuis), dtype=jnp.float64)
        w_std_draws = w_std_mean_draws + eps_nuis @ l_cw.T
        w_nuis_draws = mu_nuis[None, :] + w_std_draws @ root_nuis.T
        d14c_pred_draws = pred_no_off_draws + w_nuis_draws @ x_nuis.T
        out["d14c_pred"] = d14c_pred_draws

        has_lab = eff_offset_mode == "hierarchical" and eff_lab_sd > 0.0 and ds.n_series > 0
        n_off = (1 + (ds.n_series if has_lab else 0)) if eff_offset_mode == "hierarchical" else 0
        if eff_root_y0 is not None and k_nuis > n_off:
            init_draws = w_std_draws[:, n_off:] @ eff_root_y0.T
            y_ss = model.cbm.steady_state_c14(q_std=model.q_std, alpha_unit=model.alpha_unit)
            trop_idx = jnp.asarray(model.cbm.topology.trop_box_indices, dtype=jnp.int32)
            y_trop = jnp.sum(y_ss[trop_idx])
            scale_all = 1000.0 / (y_trop * model.cbm.relative_reservoir_masses())
            out["initial_state"] = init_draws
            out["initial_state_d14c"] = init_draws * scale_all[None, :]
    else:
        out["d14c_pred"] = pred_no_off_draws

    return out


def error_scale(
    model_or_result: RadiocarbonModel | IFTFieldFitResult,
    dataset: Dataset | TreeRingSeries | None = None,
    *,
    by_series: bool = False,
    offset_mode: Literal["hierarchical", "flat_per_series", "none"] | None = None,
    global_offset_prior_sd: float = 200.0,
    lab_offset_prior_sd: float = 1.5,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool | None = None,
    max_iter: int = 200,
    rtol: float = 1e-10,
) -> float | dict[str, float]:
    r"""Re-estimate noise error-bar scaling ``s`` via MacKay's (1992) evidence fixed point.

    Solves the empirical-Bayes stationary condition ``s^2 = chi^2(s) / (N_eff - gamma(s))``
    under the marginal Gaussian covariance of field modes and hierarchical baseline
    offsets (or explicit unpenalized ``"flat_per_series"`` projection if requested).
    For linear :class:`GaussianField` models the marginal covariance is exact and the
    scalar fixed point is solved numerically to ``rtol``; for nonlinear
    :class:`LogGaussianField` models the covariance uses the Gauss–Newton tangent
    linearization around the MAP estimate ``z_hat``.

    * ``by_series=False`` (default): returns a single global ``float`` ``s``
      (``s < 1`` means quoted error bars are conservative/overstated; after rescaling
      with ``dataset.with_error_scale(s)`` and refitting, ``error_scale`` yields ``1.0``).
    * ``by_series=True``: returns ``dict[series.name, s_b]`` via monotone block
      fixed-point iteration ``beta_b <- N_{b,eff} / (chi_b^2(beta) + gamma_b(beta)/beta_b)``.
    """
    prep = _prepare_fitted_field(
        model_or_result,
        dataset,
        _FieldNuisanceConfig(
            offset_mode=offset_mode,
            global_offset_prior_sd=global_offset_prior_sd,
            lab_offset_prior_sd=lab_offset_prior_sd,
            prehistory_kernel=prehistory_kernel,
            include_field_initial_cov=include_field_initial_cov,
            allowed_offset_modes=("hierarchical", "flat_per_series", "none"),
        ),
    )
    model = prep.model
    ds = prep.ds
    field, extras, op, solver = prep.field, prep.extras, prep.op, prep.solver
    eff_offset_mode, u_nuis = prep.offset_mode, prep.u_nuis
    extra_exc = _eval_extra_terms_d14c(
        model.cbm, solver, ds, extras, model.q_std, model.alpha_unit, op.steady_unit_response
    )
    inv_sig = np.asarray(prep.inv_sig, dtype=np.float64)
    d_obs = np.asarray(ds.d14c_flat, dtype=np.float64)
    base_pred = np.asarray(op.ss_d14c + extra_exc + prep.nuis_shift, dtype=np.float64)
    x_raw, j_raw = field._linearized_error_scale_inputs(
        op, d_obs, base_pred, inv_sig, q_std=model.q_std
    )

    slices_by_idx: list[np.ndarray] = []
    counts_by_idx: list[int] = []
    x_proj = x_raw.copy()
    j_proj = (
        np.hstack([j_raw, np.asarray(u_nuis, dtype=np.float64)])
        if u_nuis.shape[1] > 0
        else j_raw.copy()
    )
    cursor = 0
    for s in ds.series:
        sl = np.arange(cursor, cursor + s.n_obs, dtype=np.int64)
        slices_by_idx.append(sl)
        if eff_offset_mode == "flat_per_series":
            if s.n_obs <= 1:
                raise ValueError(
                    f"Series {s.name!r} has only {s.n_obs} observation; cannot estimate "
                    "error_scale while also projecting an unpenalized per-series offset."
                )
            w_s = inv_sig[sl] * np.asarray(op.box_activity_ratios[sl], dtype=np.float64)
            q_s = w_s / np.linalg.norm(w_s)
            x_proj[sl] = x_proj[sl] - q_s * float(q_s @ x_proj[sl])
            j_proj[sl] = j_proj[sl] - np.outer(q_s, q_s @ j_proj[sl])
            counts_by_idx.append(s.n_obs - 1)
        else:
            counts_by_idx.append(s.n_obs)
        cursor += s.n_obs

    if not by_series:
        n_eff = float(sum(counts_by_idx))
        u_svd, s_vals, _ = np.linalg.svd(j_proj, full_matrices=False)
        lam = s_vals**2
        proj_sq = (u_svd.T @ x_proj) ** 2
        perp_sq = max(float(x_proj @ x_proj) - float(np.sum(proj_sq)), 0.0)
        total_sq = float(x_proj @ x_proj)
        if total_sq <= 0.0:
            raise ValueError("error_scale: exact zero residual vector; noise scale undefined.")

        # Reparameterize in ln(beta) = -2 ln(s) so beta > 0 automatically and
        # f(ln beta) = beta * chi^2(beta) + gamma(beta) - N_eff is smooth with
        # f(-inf) = -N_eff < 0 and f(+inf) = +inf; safeguarded Newton-bisection
        # therefore converges globally even when d(f)/d(ln beta) flattens locally.
        def _f_and_df_log_beta(lb: float) -> tuple[float, float]:
            b = math.exp(lb)
            denom = 1.0 + b * lam
            chi2_b = float(np.sum(proj_sq / (denom**2))) + perp_sq
            gamma_b = float(np.sum((b * lam) / denom))
            val = b * chi2_b + gamma_b - n_eff
            # d/d(ln b) [b * chi2(b) + gamma(b)]
            d_b_chi2 = float(np.sum(proj_sq * (1.0 - b * lam) / (denom**3))) + perp_sq
            d_gamma = float(np.sum((b * lam) / (denom**2)))
            deriv = b * d_b_chi2 + d_gamma
            return val, deriv

        lo, hi = -30.0, 30.0
        while _f_and_df_log_beta(lo)[0] > 0.0 and lo > -80.0:
            lo -= 10.0
        while _f_and_df_log_beta(hi)[0] < 0.0 and hi < 80.0:
            hi += 10.0

        lb = math.log(max(n_eff / max(total_sq, 1e-30), 1e-12))
        lb = min(max(lb, lo), hi)
        for _ in range(max_iter):
            val, deriv = _f_and_df_log_beta(lb)
            if abs(val) <= rtol * max(n_eff, 1.0):
                break
            if val < 0.0:
                lo = max(lo, lb)
            else:
                hi = min(hi, lb)
            if deriv > 1e-14:
                cand = lb - val / deriv
                if lo < cand < hi:
                    step = abs(cand - lb)
                    lb = cand
                else:
                    cand = 0.5 * (lo + hi)
                    step = abs(cand - lb)
                    lb = cand
            else:
                cand = 0.5 * (lo + hi)
                step = abs(cand - lb)
                lb = cand
            if step <= rtol:
                break
        return float(math.exp(-0.5 * lb))

    # Per-series block re-estimation: beta_b <- N_{b,eff} / (chi2_b(beta) + tr_b(beta))
    if len(set(ds.series_names)) != ds.n_series:
        raise ValueError(
            "error_scale(by_series=True) requires unique TreeRingSeries names in Dataset; "
            f"got {ds.series_names}."
        )
    n_vec = np.asarray(counts_by_idx, dtype=np.float64)
    init_sq = np.array(
        [max(float(x_proj[sl] @ x_proj[sl]), 1e-24) for sl in slices_by_idx],
        dtype=np.float64,
    )
    beta = np.clip(n_vec / init_sq, 1e-6, 1e6)
    n_rows, n_lat = j_proj.shape
    eye_lat = np.eye(n_lat, dtype=np.float64)

    for _ in range(max_iter):
        row_b = np.empty(n_rows, dtype=np.float64)
        for idx_k, b_val in enumerate(beta):
            row_b[slices_by_idx[idx_k]] = b_val
        sqrt_b = np.sqrt(row_b)
        j_scaled = sqrt_b[:, None] * j_proj
        x_scaled = sqrt_b * x_proj

        # QR of [j_scaled; I] avoids forming J^T B J directly
        r_fac = np.linalg.qr(np.vstack([j_scaled, eye_lat]), mode="r")
        rhs = j_scaled.T @ x_scaled
        # Solve (R^T R) z_b = rhs in C/LAPACK
        tmp = _scipy_solve_triangular(r_fac, rhs, trans="T", lower=False)
        z_b = _scipy_solve_triangular(r_fac, tmp, lower=False)
        r_unscaled = x_proj - j_proj @ z_b
        v_all = _scipy_solve_triangular(r_fac, j_proj.T, trans="T", lower=False)
        col_tr = np.sum(v_all**2, axis=0)

        new_beta = np.empty_like(beta)
        for idx_k, sl in enumerate(slices_by_idx):
            chi2_k = float(r_unscaled[sl] @ r_unscaled[sl])
            tr_k = float(np.sum(col_tr[sl]))
            denom_k = max(chi2_k + tr_k, 1e-30)
            new_beta[idx_k] = n_vec[idx_k] / denom_k

        rel_change = float(np.max(np.abs(new_beta - beta) / np.maximum(new_beta, 1e-30)))
        beta = new_beta
        if rel_change < rtol:
            break
    else:
        warnings.warn(
            f"error_scale(by_series=True) did not converge in {max_iter} iterations "
            f"(max relative change {rel_change:.2e}).",
            RuntimeWarning,
            stacklevel=2,
        )

    return {
        ds.series[idx_k].name: float(1.0 / math.sqrt(float(b_val)))
        for idx_k, b_val in enumerate(beta)
    }


def apply_error_scale(
    dataset_or_series: Dataset | TreeRingSeries,
    scale: float | Mapping[str, float],
) -> Dataset | TreeRingSeries:
    """Return a copy of ``dataset_or_series`` with ``sigma_d14c`` multiplied by ``scale``.

    Delegates to ``.with_error_scale(scale)`` when available on :class:`Dataset` /
    :class:`TreeRingSeries`, and provides a standalone ``zodiax`` PyTree fallback.
    """
    if hasattr(dataset_or_series, "with_error_scale"):
        return dataset_or_series.with_error_scale(scale)  # type: ignore[no-any-return]

    if isinstance(dataset_or_series, TreeRingSeries):
        if isinstance(scale, Mapping):
            if dataset_or_series.name not in scale:
                raise KeyError(
                    f"Series {dataset_or_series.name!r} missing from scale mapping {list(scale)}."
                )
            s_val = float(scale[dataset_or_series.name])
        else:
            s_val = float(scale)
        if not (math.isfinite(s_val) and s_val > 0.0):
            raise ValueError(f"Error scale must be finite and positive, got {s_val}.")
        return eqx.tree_at(
            lambda s: s.sigma_d14c,
            dataset_or_series,
            dataset_or_series.sigma_d14c * s_val,
        )

    if isinstance(dataset_or_series, Dataset):
        if isinstance(scale, Mapping):
            if len(set(dataset_or_series.series_names)) != dataset_or_series.n_series:
                raise ValueError(
                    "Per-series error scaling via a Mapping requires unique TreeRingSeries "
                    f"names in Dataset; got {dataset_or_series.series_names}."
                )
            unknown = set(scale) - set(dataset_or_series.series_names)
            if unknown:
                raise KeyError(
                    f"Unknown series names {sorted(unknown)} in scale mapping; "
                    f"dataset has {dataset_or_series.series_names}."
                )
            new_series = tuple(
                apply_error_scale(s, scale[s.name])  # type: ignore[misc]
                if s.name in scale
                else s
                for s in dataset_or_series.series
            )
        else:
            new_series = tuple(
                apply_error_scale(s, float(scale))  # type: ignore[misc]
                for s in dataset_or_series.series
            )
        return Dataset(new_series, name=dataset_or_series.name)

    raise TypeError(
        f"Expected Dataset or TreeRingSeries, got {type(dataset_or_series)!r}."
    )


# =============================================================================
# 5. Empirical-Bayes Evidence Grids, Kernel Optimization, & Model Selection
# =============================================================================


class EvidenceGridResult(zdx.Base):
    """2D ``(sigma, length_yr)`` marginal log-evidence surface from :func:`evidence_grid`."""

    sigmas: jax.Array
    lengths_yr: jax.Array
    log_evidence: jax.Array
    best_sigma: jax.Array
    best_length_yr: jax.Array
    best_log_evidence: jax.Array
    best_fit: IFTFieldFitResult


class _GPSetupConfig(NamedTuple):
    """Grid, extra-production, offset, and pre-history setup options for GP sweeps."""

    field_kind: Literal["gaussian", "log_gaussian"] = "gaussian"
    extra_production: ProductionTerm | None = None
    optimize_spike: bool = False
    spike_priors: Mapping[str, dist.Distribution | Sequence[float]] | None = None
    spike_log_fluence_prior: tuple[float, float] = DEFAULT_SPIKE_LOG_FLUENCE_PRIOR
    cbm_prior_sd: float = 1.0
    prehistory_kernel: SpectralKernel | tgk.Kernel | None = None
    include_field_initial_cov: bool = True
    multi_start: int = 3
    n_grid: int = 128
    pad_years: float = 15.0
    offset_mode: Literal["hierarchical", "none"] = "hierarchical"
    q_std: float = DEFAULT_Q_STD


class _KernelCandidate(NamedTuple):
    """Compiled spectral kernel builder, hyperprior, initial vector, and cache tag."""

    label: str
    cache_tag: str
    build_kernel_fn: Callable[[jax.Array], SpectralKernel]
    prior_fn: Callable[[jax.Array], jax.Array]
    phi0: jax.Array


class _WhitenedGPBlocks(NamedTuple):
    """QR-whitened data residual, DCT/grid blocks, and optional dynamic pre-history."""

    x_nuis: jax.Array
    mu_nuis: jax.Array
    root_nuis: jax.Array
    u_nuis: jax.Array
    log_norm_d: jax.Array
    half_logdet_nuis: jax.Array
    x_eff_base: jax.Array
    w_dct_eff: jax.Array
    w_grid_eff: jax.Array
    init_eff: jax.Array | None
    unit_spike_eff: jax.Array | None
    pre_resolvents: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None


class _PreparedGPSetup(NamedTuple):
    """Precomputed DCT operator, extra-production state, and whitened GP blocks."""

    cbm: CarbonBoxModel
    ds: Dataset
    op: DCTResponseOperator
    root_y0: jax.Array | None
    dynamic_prehistory: bool
    updated_extra: ProductionTerm | None
    fixed_exc: jax.Array
    unit_sp_raw: jax.Array | None
    spike_fluence_init: float
    spike_log_fluence_prior: tuple[float, float]
    whitened: _WhitenedGPBlocks


def _validate_field_kind(field_kind: str) -> Literal["gaussian", "log_gaussian"]:
    """Validate ``field_kind`` once at public GP sweep entry points."""
    if field_kind not in ("gaussian", "log_gaussian"):
        raise ValueError(
            f"field_kind must be 'gaussian' or 'log_gaussian', got {field_kind!r}."
        )
    return field_kind  # type: ignore[return-value]


def _resolve_spike_log_fluence_prior(
    spike_priors: Mapping[str, Any] | None,
    spike_log_fluence_prior: tuple[float, float],
    t_start: float,
    t_end: float,
) -> tuple[float, float]:
    """Resolve effective ``(mean, sd)`` for spike ``log_fluence`` prior."""
    if (
        spike_priors is not None
        and spike_log_fluence_prior == DEFAULT_SPIKE_LOG_FLUENCE_PRIOR
        and ("fluence" in spike_priors or "log_fluence" in spike_priors)
    ):
        sp_means, sp_sds = _parse_spike_priors(spike_priors, t_start, t_end)
        return float(sp_means[2]), float(sp_sds[2])
    return float(spike_log_fluence_prior[0]), float(spike_log_fluence_prior[1])


def _whiten_gp_operator_blocks(
    cbm: CarbonBoxModel,
    ds: Dataset,
    op: DCTResponseOperator,
    cfg: _GPSetupConfig,
    fixed_exc: jax.Array,
    *,
    root_y0: jax.Array | None,
    unit_sp: jax.Array | None = None,
) -> _WhitenedGPBlocks:
    """QR-whiten residual, DCT/grid blocks, and optional dynamic pre-history basis."""
    dynamic_prehistory = (cfg.prehistory_kernel is None) and bool(cfg.include_field_initial_cov)
    x_nuis, mu_nuis, root_nuis, u_nuis = _build_offset_whitening(
        ds,
        op.box_activity_ratios,
        offset_mode=cfg.offset_mode,
        global_offset_prior_sd=200.0,
        lab_offset_prior_sd=1.5,
        prehistory_root_y0=root_y0,
        init_state_basis=op.init_state_basis,
    )
    inv_sig = 1.0 / ds.sigma_flat
    log_norm_d = 0.5 * ds.n_obs * math.log(2.0 * math.pi) + jnp.sum(jnp.log(ds.sigma_flat))
    nuis_shift = x_nuis @ mu_nuis if x_nuis.shape[1] else 0.0
    x_raw_base = inv_sig * (ds.d14c_flat - op.ss_d14c - fixed_exc - nuis_shift)
    n_g = op.n_grid
    n_b = op.init_state_basis.shape[1]
    need_w_grid = cfg.field_kind == "log_gaussian"

    # Append op.init_state_basis (and any unit-spike column) before QR whitening
    # against u_nuis: because whiten_qr acts linearly column-by-column, whitening
    # the (n_obs, n_boxes) initial-state basis once lets every trial kernel form
    # init_eff @ r_y0 in whitened space so the Woodbury/Gram matrix stays
    # (n_grid + n_boxes)-dimensional without re-running QR per hyperparameter step.
    blocks = [inv_sig[:, None] * op.w_dct]
    if need_w_grid:
        blocks.append(inv_sig[:, None] * op.w_grid)
    if dynamic_prehistory:
        blocks.append(inv_sig[:, None] * op.init_state_basis)
    if unit_sp is not None:
        blocks.append((inv_sig * unit_sp)[:, None])
    x_eff_base, aug_eff, half_logdet_nuis = _whiten_vec_and_mat_qr(
        x_raw_base,
        jnp.concatenate(blocks, axis=1),
        u_nuis,
    )
    w_dct_eff = aug_eff[:, :n_g]
    cursor = n_g
    if need_w_grid:
        w_grid_eff = aug_eff[:, cursor : cursor + n_g]
        cursor += n_g
    else:
        w_grid_eff = jnp.zeros((ds.n_obs, 0), dtype=jnp.float64)
    init_eff: jax.Array | None = None
    pre_resolvents: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
    if dynamic_prehistory:
        init_eff = aug_eff[:, cursor : cursor + n_b]
        cursor += n_b
        omega_bounds = _field_omega_bounds(n_g, op.dt)
        om_q, dw_q = _spectral_quad_grid(ell_char=0.5, n_quad=128, omega_bounds=omega_bounds)
        u_r, v_r = _solve_complex_resolvents(
            cbm.matrix_A(),
            ALPHA_ATOMS_CM2_S_TO_KG_YR * cbm.production_vector(),
            om_q,
        )
        pre_resolvents = (om_q, dw_q, u_r, v_r)
    unit_sp_eff = aug_eff[:, cursor] if unit_sp is not None else None
    return _WhitenedGPBlocks(
        x_nuis=x_nuis,
        mu_nuis=mu_nuis,
        root_nuis=root_nuis,
        u_nuis=u_nuis,
        log_norm_d=log_norm_d,
        half_logdet_nuis=half_logdet_nuis,
        x_eff_base=x_eff_base,
        w_dct_eff=w_dct_eff,
        w_grid_eff=w_grid_eff,
        init_eff=init_eff,
        unit_spike_eff=unit_sp_eff,
        pre_resolvents=pre_resolvents,
    )


def _prepare_gp_kernel_setup(
    cbm: CarbonBoxModel,
    ds: Dataset,
    cfg: _GPSetupConfig,
) -> _PreparedGPSetup:
    """Build operator, extra-production response, QR-whitened blocks, and pre-history resolvents."""
    op = build_dct_response_operator(
        cbm,
        ds,
        n_grid=cfg.n_grid,
        pad_years=cfg.pad_years,
        q_std=cfg.q_std,
    )
    root_y0 = _resolve_prehistory_root_y0(
        cbm,
        ALPHA_ATOMS_CM2_S_TO_KG_YR,
        cfg.prehistory_kernel,
        omega_bounds=_field_omega_bounds(op.n_grid, op.dt),
    )
    dynamic_prehistory = (cfg.prehistory_kernel is None) and bool(cfg.include_field_initial_cov)
    eff_fluence_prior = _resolve_spike_log_fluence_prior(
        cfg.spike_priors,
        cfg.spike_log_fluence_prior,
        op.t_start,
        op.t_end,
    )
    if cfg.extra_production is not None:
        upd_extra, fixed_exc, unit_sp, sp_fl = _preoptimize_extra_production(
            cbm,
            ds,
            cfg.extra_production,
            op,
            cfg.offset_mode,
            cfg.q_std,
            optimize_spike=cfg.optimize_spike,
            spike_priors=cfg.spike_priors,
            prehistory_root_y0=root_y0,
            include_field_initial_cov=cfg.include_field_initial_cov,
        )
    else:
        upd_extra = None
        fixed_exc = jnp.zeros((ds.n_obs,), dtype=jnp.float64)
        unit_sp = None
        sp_fl = 0.0
    whitened = _whiten_gp_operator_blocks(
        cbm,
        ds,
        op,
        cfg,
        fixed_exc,
        root_y0=root_y0,
        unit_sp=unit_sp,
    )
    return _PreparedGPSetup(
        cbm=cbm,
        ds=ds,
        op=op,
        root_y0=root_y0,
        dynamic_prehistory=dynamic_prehistory,
        updated_extra=upd_extra,
        fixed_exc=fixed_exc,
        unit_sp_raw=unit_sp,
        spike_fluence_init=sp_fl,
        spike_log_fluence_prior=eff_fluence_prior,
        whitened=whitened,
    )


def evidence_grid(
    cbm: CarbonBoxModel,
    dataset: Dataset | TreeRingSeries,
    sigmas: ArrayLike,
    lengths_yr: ArrayLike,
    *,
    order: float = 2.0,
    field_kind: Literal["gaussian", "log_gaussian"] = "gaussian",
    extra_production: ProductionTerm | None = None,
    n_grid: int = 128,
    pad_years: float = 15.0,
    offset_mode: Literal["hierarchical", "none"] = "hierarchical",
    zero_mode: bool | None = None,
    q_std: float = DEFAULT_Q_STD,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool = True,
) -> EvidenceGridResult:
    """Evaluate the 2D ``(sigma, length_yr)`` marginal log-evidence surface.

    Precomputes :class:`DCTResponseOperator` once and sweeps all ``(len(sigmas), len(lengths_yr))``
    grid points via ``jax.vmap`` for ``field_kind="gaussian"`` (or warm-started
    Levenberg–Marquardt fits for ``field_kind="log_gaussian"``).
    """
    ds = _as_dataset(dataset)
    sig_arr = jnp.asarray(sigmas, dtype=jnp.float64).reshape(-1)
    len_arr = jnp.asarray(lengths_yr, dtype=jnp.float64).reshape(-1)
    if sig_arr.size < 1 or len_arr.size < 1:
        raise ValueError("sigmas and lengths_yr must be non-empty 1D sequences.")
    _check_positive_concrete("sigmas", sig_arr)
    _check_positive_concrete("lengths_yr", len_arr)
    field_kind = _validate_field_kind(field_kind)

    op = build_dct_response_operator(cbm, ds, n_grid=n_grid, pad_years=pad_years, q_std=q_std)
    omega_bounds_grid = _field_omega_bounds(op.n_grid, op.dt)
    root_y0 = _resolve_prehistory_root_y0(
        cbm, ALPHA_ATOMS_CM2_S_TO_KG_YR, prehistory_kernel, omega_bounds=omega_bounds_grid
    )
    solver = ExactLinearSolver()

    if field_kind == "gaussian":
        zm = False if zero_mode is None else bool(zero_mode)
        dynamic_prehistory = (prehistory_kernel is None) and bool(include_field_initial_cov)
        if extra_production is None:
            fixed_exc = jnp.zeros((ds.n_obs,), dtype=jnp.float64)
        else:
            extras = (
                tuple(
                    (f"production.{n}", p)
                    for n, p in zip(extra_production.names, extra_production.parts)
                )
                if isinstance(extra_production, ProductionSum)
                else (("production.extra", extra_production),)
            )
            fixed_exc = _eval_extra_terms_d14c(
                cbm, solver, ds, extras, q_std, ALPHA_ATOMS_CM2_S_TO_KG_YR, op.steady_unit_response
            )
        cfg = _GPSetupConfig(
            field_kind="gaussian",
            prehistory_kernel=prehistory_kernel,
            include_field_initial_cov=include_field_initial_cov,
            offset_mode=offset_mode,
            q_std=q_std,
        )
        whitened = _whiten_gp_operator_blocks(cbm, ds, op, cfg, fixed_exc, root_y0=root_y0)

        @jax.jit
        def _eval_grid_linear(s_vec: jax.Array, l_vec: jax.Array) -> jax.Array:
            def _one(s_val: jax.Array, l_val: jax.Array) -> jax.Array:
                spec = field_spectrum(op.n_grid, op.dt, s_val, l_val, order, zero_mode=zm)
                j_eff = whitened.w_dct_eff * _safe_sqrt(spec)[None, :]
                if dynamic_prehistory:
                    assert whitened.init_eff is not None and whitened.pre_resolvents is not None
                    omegas_q, dw_q, u_res, v_res = whitened.pre_resolvents
                    kern_ij = MaternSpectrum(
                        sigma=s_val, length_yr=l_val, order=order, zero_mode=zm
                    )
                    qw = _spectral_kernel_quad_weights(
                        kern_ij, omegas_q, dw_q, omega_bounds=omega_bounds_grid
                    )
                    sig_y0 = (u_res * qw[None, :]) @ u_res.T + (v_res * qw[None, :]) @ v_res.T
                    r_y0 = _safe_psd_root(0.5 * (sig_y0 + sig_y0.T), jitter=1e-13)
                    j_eff = jnp.concatenate([j_eff, whitened.init_eff @ r_y0], axis=1)
                return _exact_linear_evidence_core(
                    whitened.x_eff_base, j_eff, whitened.log_norm_d, whitened.half_logdet_nuis
                )[0]

            return jax.vmap(lambda s_v: jax.vmap(lambda l_v: _one(s_v, l_v))(l_vec))(s_vec)

        grid_lnz = _eval_grid_linear(sig_arr, len_arr)
    else:
        zm = True if zero_mode is None else bool(zero_mode)
        rows_out: list[jax.Array] = []
        z_warm = jnp.zeros((op.n_grid,), dtype=jnp.float64)
        for s_val in np.asarray(sig_arr, dtype=np.float64):
            row_vals: list[jax.Array] = []
            for l_val in np.asarray(len_arr, dtype=np.float64):
                lgf = LogGaussianField(
                    z_warm,
                    op.t_start,
                    op.t_end,
                    sigma=s_val,
                    length_yr=l_val,
                    order=order,
                    q_mean=q_std,
                    zero_mode=zm,
                )
                prod = lgf if extra_production is None else (extra_production + lgf)
                mdl = RadiocarbonModel(cbm, prod, solver, q_std=q_std)
                res_ij = fit_ift_field(
                    mdl,
                    ds,
                    offset_mode=offset_mode,
                    operator=op,
                    max_steps=35,
                    prehistory_kernel=prehistory_kernel,
                    prehistory_root_y0=root_y0,
                    include_field_initial_cov=include_field_initial_cov,
                )
                z_warm = res_ij.latent
                row_vals.append(res_ij.log_evidence)
            rows_out.append(jnp.stack(row_vals, axis=0))
        grid_lnz = jnp.stack(rows_out, axis=0)

    flat_idx = int(jnp.argmax(grid_lnz))
    i_best, j_best = divmod(flat_idx, int(len_arr.shape[0]))
    best_sig = sig_arr[i_best]
    best_len = len_arr[j_best]
    best_lnz = grid_lnz[i_best, j_best]

    if field_kind == "gaussian":
        zm_b = False if zero_mode is None else bool(zero_mode)
        best_field: ProductionTerm = GaussianField.from_operator(
            op,
            sigma=best_sig,
            length_yr=best_len,
            order=order,
            zero_mode=zm_b,
        )
    else:
        zm_b = True if zero_mode is None else bool(zero_mode)
        best_field = LogGaussianField.from_operator(
            op,
            sigma=best_sig,
            length_yr=best_len,
            order=order,
            q_mean=q_std,
            zero_mode=zm_b,
        )
    best_prod = best_field if extra_production is None else (extra_production + best_field)
    best_fit = fit_ift_field(
        RadiocarbonModel(cbm, best_prod, solver, q_std=q_std),
        ds,
        offset_mode=offset_mode,
        operator=op,
        prehistory_kernel=prehistory_kernel,
        prehistory_root_y0=root_y0,
        include_field_initial_cov=include_field_initial_cov,
    )

    return EvidenceGridResult(
        sigmas=sig_arr,
        lengths_yr=len_arr,
        log_evidence=grid_lnz,
        best_sigma=best_sig,
        best_length_yr=best_len,
        best_log_evidence=best_lnz,
        best_fit=best_fit,
    )


DEFAULT_CANDIDATE_KERNELS: tuple[str, ...] = (
    "matern12",
    "matern32",
    "matern52",
    "squared_exp",
    "continuous_matern",
    "sho_solar",
    "matern32_plus_solar",
    "correlated_field",
)

_KERNEL_NAME_ALIASES: dict[str, str] = {
    "exp": "matern12",
    "ou": "matern12",
    "matern12": "matern12",
    "matern32": "matern32",
    "matern52": "matern52",
    "squared_exp": "squared_exp",
    "rbf": "squared_exp",
    "continuous_matern": "continuous_matern",
    "matern_free": "continuous_matern",
    "sho_solar": "sho_solar",
    "quasi_periodic": "sho_solar",
    "matern32_plus_solar": "matern32_plus_solar",
    "composite_solar": "matern32_plus_solar",
    "correlated_field": "correlated_field",
    "nifty_correlated": "correlated_field",
}


def _matern_proto(
    order: float, zero_mode: bool, *, sigma: float = 0.25, learn_order: bool = False
) -> MaternSpectrum:
    return MaternSpectrum(
        sigma=sigma, length_yr=5.0, order=order, learn_order=learn_order, zero_mode=zero_mode
    )


def _solar_proto(zero_mode: bool) -> QuasiPeriodicSpectrum:
    return QuasiPeriodicSpectrum(sigma=0.22, period_yr=11.0, quality=5.0, zero_mode=zero_mode)


_KERNEL_PROTOTYPES: dict[str, Callable[[bool, int], SpectralKernel]] = {
    "matern12": lambda zm, _: _matern_proto(1.0, zm),
    "matern32": lambda zm, _: _matern_proto(2.0, zm),
    "matern52": lambda zm, _: _matern_proto(3.0, zm),
    "squared_exp": lambda zm, _: SquaredExpSpectrum(sigma=0.25, length_yr=5.0, zero_mode=zm),
    "continuous_matern": lambda zm, _: _matern_proto(2.0, zm, learn_order=True),
    "sho_solar": lambda zm, _: _solar_proto(zm),
    "matern32_plus_solar": lambda zm, _: _matern_proto(2.0, zm, sigma=0.18) + _solar_proto(False),
    "correlated_field": lambda zm, m: CorrelatedFieldSpectrum(
        sigma=0.25, slope=-2.0, n_modes=m, flexibility=0.5, zero_mode=zm
    ),
}


def _prototype_kernel_from_name(
    canonical_name: str,
    *,
    zero_mode: bool,
    n_corr_modes: int = 4,
) -> SpectralKernel:
    """Return a dataset-independent prototype :class:`SpectralKernel` for ``canonical_name``."""
    factory = _KERNEL_PROTOTYPES.get(canonical_name)
    if factory is None:
        raise ValueError(
            f"Unknown kernel identifier {canonical_name!r}; expected one of "
            f"{sorted(_KERNEL_NAME_ALIASES)}."
        )
    return factory(zero_mode, n_corr_modes)

def _kernel_builders_from_spec(
    spec_item: str | SpectralKernel,
    *,
    zero_mode: bool,
    hyperprior_override: Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[
    Callable[[jax.Array], SpectralKernel],
    Callable[[jax.Array], jax.Array],
    tuple[str, ...],
    jax.Array,
    str,
]:
    """Return ``(build_fn, prior_fn, param_names, phi0, cache_tag)`` via :class:`SpectralKernel`."""
    if isinstance(spec_item, str):
        k_clean = spec_item.strip().lower()
        if k_clean not in _KERNEL_NAME_ALIASES:
            raise ValueError(
                f"Unknown kernel name {spec_item!r}; expected one of {sorted(_KERNEL_NAME_ALIASES)}."
            )
        canon = _KERNEL_NAME_ALIASES[k_clean]
        proto = _prototype_kernel_from_name(canon, zero_mode=zero_mode)
        cache_tag = f"canon:{canon}:zm={zero_mode}"
    elif isinstance(spec_item, SpectralKernel):
        proto = spec_item
        cache_tag = proto.cache_tag()
    else:
        raise TypeError(
            f"kernel must be a str or SpectralKernel, got {type(spec_item)!r}."
        )

    prior_fn = proto.hyperprior_log_prob if hyperprior_override is None else hyperprior_override
    if hyperprior_override is not None:
        cache_tag = f"{cache_tag}:hp={id(hyperprior_override)}"
    return (
        proto.from_unconstrained_hyperparams,
        prior_fn,
        proto.param_names(),
        proto.unconstrain_hyperparams(),
        cache_tag,
    )


class OptimizedKernelResult(zdx.Base):
    """Empirical-Bayes optimization result for a single GP spectral family."""

    name: str = eqx.field(static=True)
    kernel: SpectralKernel
    fit: IFTFieldFitResult
    phi_map: jax.Array
    hyperparameters: dict[str, float] = eqx.field(static=True)
    log_evidence: jax.Array
    log_hyperprior: jax.Array
    log_joint_hyper: jax.Array
    log_hyper_evidence: jax.Array
    hyper_hessian: jax.Array
    gamma: jax.Array
    aic: jax.Array
    bic: jax.Array
    n_hyperparams: int = eqx.field(static=True)
    converged: bool = eqx.field(static=True)
    cbm_opt: CarbonBoxModel | None = None
    alpha_opt: jax.Array | None = None

    @property
    def log_evidence_hyper(self) -> jax.Array:
        """Alias for :attr:`log_hyper_evidence`."""
        return self.log_hyper_evidence


def _preoptimize_extra_production(
    cbm: CarbonBoxModel,
    ds: Dataset,
    extra_production: ProductionTerm,
    op: DCTResponseOperator,
    offset_mode: Literal["hierarchical", "none"],
    q_std: float,
    *,
    optimize_spike: bool = False,
    spike_priors: Mapping[str, Any] | None = None,
    prehistory_root_y0: jax.Array | None = None,
    include_field_initial_cov: bool = True,
) -> tuple[ProductionTerm, jax.Array, jax.Array | None, float]:
    """Extract linear unit-fluence response for any ``MiyakeSpike`` in ``extra_production``.

    When ``optimize_spike=True`` and ``extra_production`` contains a :class:`MiyakeSpike`,
    first profiles ``(t_start, duration, fluence)`` on top of a marginalized reference
    :class:`GaussianField` via Golub–Pereyra variable projection (:func:`fit_ift_field`)
    so the returned ``updated_extra`` carries the profiled spike onset and duration.
    """
    solver = ExactLinearSolver()
    probe_model = RadiocarbonModel(
        cbm,
        extra_production
        + GaussianField.from_operator(
            op,
            sigma=0.25,
            length_yr=5.0,
            order=2.0,
        ),
        solver,
        q_std=q_std,
    )
    _, _, extras_init = _extract_field_and_extras(probe_model.production)
    has_spike = any(isinstance(t, MiyakeSpike) for _, t in extras_init)

    if not has_spike:
        exc = _eval_extra_terms_d14c(
            cbm,
            solver,
            ds,
            extras_init,
            q_std,
            ALPHA_ATOMS_CM2_S_TO_KG_YR,
            op.steady_unit_response,
        )
        return extra_production, exc, None, 0.0

    if optimize_spike:
        fit_ref = fit_ift_field(
            probe_model,
            ds,
            offset_mode=offset_mode,
            optimize_spike=True,
            spike_priors=spike_priors,
            operator=op,
            prehistory_root_y0=prehistory_root_y0,
            include_field_initial_cov=include_field_initial_cov,
        )
        _, _, extras_init = _extract_field_and_extras(fit_ref.model.production)

    non_spike_terms: list[tuple[str, ProductionTerm]] = []
    spike_term: MiyakeSpike | None = None
    updated_parts: dict[str, ProductionTerm] = {}
    for p_str, term in extras_init:
        short_name = p_str.split(".")[-1]
        updated_parts[short_name] = term
        if isinstance(term, MiyakeSpike) and spike_term is None:
            spike_term = term
        else:
            non_spike_terms.append((p_str, term))

    updated_extra: ProductionTerm = (
        list(updated_parts.values())[0]
        if len(updated_parts) == 1
        else ProductionSum(updated_parts)
    )
    assert spike_term is not None
    unit_spike = eqx.tree_at(
        lambda s: s.fluence, spike_term, jnp.asarray(1.0, dtype=jnp.float64)
    )
    unit_spike_vec = _eval_extra_terms_d14c(
        cbm,
        solver,
        ds,
        (("spike", unit_spike),),
        q_std,
        ALPHA_ATOMS_CM2_S_TO_KG_YR,
        op.steady_unit_response,
    )
    fixed_non_spike_exc = _eval_extra_terms_d14c(
        cbm,
        solver,
        ds,
        tuple(non_spike_terms),
        q_std,
        ALPHA_ATOMS_CM2_S_TO_KG_YR,
        op.steady_unit_response,
    )
    return updated_extra, fixed_non_spike_exc, unit_spike_vec, float(spike_term.fluence)


class _PrecomputedGramStats(NamedTuple):
    """Precomputed whitened Gram sufficient statistics for ``O(n_grid^3)`` GP EB."""

    gram_mat: jax.Array
    wt_x_base: jax.Array
    x_base_sq: jax.Array
    wt_sp: jax.Array
    x_dot_sp: jax.Array
    sp_sq: jax.Array
    log_norm_d: jax.Array
    half_logdet_nuis: jax.Array
    sp_prior_mu: jax.Array
    sp_prior_sd: jax.Array
    pre_resolvents: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None


def _gram_neg_log_evidence(
    amp: jax.Array,
    fl: jax.Array,
    stats: _PrecomputedGramStats,
) -> jax.Array:
    """Shared ``O(n_grid^3)`` Woodbury negative log-evidence compiled once across all kernels."""
    n_g = amp.shape[0]
    wt_x = stats.wt_x_base - fl * stats.wt_sp
    x_sq = stats.x_base_sq - 2.0 * fl * stats.x_dot_sp + (fl * fl) * stats.sp_sq
    c_mat = jnp.eye(n_g, dtype=jnp.float64) + (amp[:, None] * stats.gram_mat) * amp[None, :]
    chol = jnp.linalg.cholesky(c_mat)
    w_sol = jsl.solve_triangular(chol, amp * wt_x, lower=True)
    quad = jnp.maximum(x_sq - (w_sol @ w_sol), 0.0)
    half_logdet = jnp.sum(jnp.log(jnp.diag(chol)))
    return 0.5 * quad + stats.log_norm_d + stats.half_logdet_nuis + half_logdet


def _gram_neg_log_evidence_with_init(
    amp: jax.Array,
    root_y0: jax.Array,
    fl: jax.Array,
    stats: _PrecomputedGramStats,
) -> jax.Array:
    """Shared ``O((n_grid + n_boxes)^3)`` Woodbury negative log-evidence with dynamic ``Sigma_{y,0}(phi)``."""
    n_g = amp.shape[0]
    n_b = root_y0.shape[1]
    gram_ext = stats.gram_mat
    wt_x = stats.wt_x_base - fl * stats.wt_sp
    x_sq = stats.x_base_sq - 2.0 * fl * stats.x_dot_sp + (fl * fl) * stats.sp_sq
    g_dd = (amp[:, None] * gram_ext[:n_g, :n_g]) * amp[None, :]
    g_di = amp[:, None] * (gram_ext[:n_g, n_g:] @ root_y0)
    g_ii = root_y0.T @ gram_ext[n_g:, n_g:] @ root_y0
    c_mat = jnp.eye(n_g + n_b, dtype=jnp.float64) + jnp.block([[g_dd, g_di], [g_di.T, g_ii]])
    chol = jnp.linalg.cholesky(0.5 * (c_mat + c_mat.T))
    rhs = jnp.concatenate([amp * wt_x[:n_g], root_y0.T @ wt_x[n_g:]], axis=0)
    w_sol = jsl.solve_triangular(chol, rhs, lower=True)
    quad = jnp.maximum(x_sq - (w_sol @ w_sol), 0.0)
    half_logdet = jnp.sum(jnp.log(jnp.diag(chol)))
    return 0.5 * quad + stats.log_norm_d + stats.half_logdet_nuis + half_logdet


def _finite_diff_hessian_from_grad(
    grad_fn: Any,
    u_opt: np.ndarray,
    eps: float = 1e-5,
) -> jax.Array:
    """Central-difference Hessian from exact analytical gradient ``grad_fn`` (``O(eps^2) ~ 1e-10``)."""
    d = int(u_opt.size)
    hess = np.empty((d, d), dtype=np.float64)
    for j in range(d):
        step = np.zeros(d, dtype=np.float64)
        step[j] = eps
        g_plus = grad_fn(u_opt + step)
        g_minus = grad_fn(u_opt - step)
        hess[:, j] = (g_plus - g_minus) / (2.0 * eps)
    return jnp.asarray(0.5 * (hess + hess.T), dtype=jnp.float64)


_SPEC_JIT_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_cached_gram_grad_fn(
    candidate: _KernelCandidate,
    n_g: int,
    dt: float,
    *,
    has_spike_amp: bool,
    n_boxes_dyn: int = 0,
) -> tuple[Any, Any]:
    """Return module-cached ``@jax.jit`` ``(value_and_grad_fn, hess_fn)`` for ``candidate``."""
    n_k = int(candidate.phi0.shape[0])
    cache_key = (
        candidate.cache_tag,
        n_g,
        round(float(dt), 11),
        bool(has_spike_amp),
        n_k,
        int(n_boxes_dyn),
    )
    cached = _SPEC_JIT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    build_kernel_fn = candidate.build_kernel_fn
    prior_fn = candidate.prior_fn
    omega_bounds = _field_omega_bounds(n_g, dt)

    def _loss_u(u_vec: jax.Array, stats: _PrecomputedGramStats) -> jax.Array:
        u_like = jnp.clip(u_vec, -20.0, 20.0)
        kern_u = build_kernel_fn(u_like[:n_k])
        amp = _safe_sqrt(kern_u.spectrum(n_g, dt))
        if has_spike_amp:
            fl = _safe_exp_hyper(u_like[n_k])
            lp_sp = _normal_logpdf(u_vec[n_k], stats.sp_prior_mu, stats.sp_prior_sd)
        else:
            fl = jnp.asarray(0.0, dtype=jnp.float64)
            lp_sp = jnp.asarray(0.0, dtype=jnp.float64)
        if stats.pre_resolvents is not None:
            omegas_q, dw_q, u_res, v_res = stats.pre_resolvents
            qw = _spectral_kernel_quad_weights(kern_u, omegas_q, dw_q, omega_bounds=omega_bounds)
            sig_y0 = (u_res * qw[None, :]) @ u_res.T + (v_res * qw[None, :]) @ v_res.T
            root_y0 = _safe_psd_root(0.5 * (sig_y0 + sig_y0.T), jitter=1e-13)
            nll = _gram_neg_log_evidence_with_init(amp, root_y0, fl, stats)
        else:
            nll = _gram_neg_log_evidence(amp, fl, stats)
        return nll - (prior_fn(u_vec[:n_k]) + lp_sp)

    pair = (
        jax.jit(jax.value_and_grad(_loss_u, argnums=0)),
        jax.jit(jax.hessian(_loss_u, argnums=0)),
    )
    _SPEC_JIT_CACHE[cache_key] = pair
    return pair


def _update_extra_spike_fluence(
    updated_extra: ProductionTerm | None,
    fl_opt: jax.Array,
) -> ProductionTerm | None:
    if updated_extra is None:
        return None
    if isinstance(updated_extra, MiyakeSpike):
        return eqx.tree_at(lambda s: s.fluence, updated_extra, fl_opt)
    if isinstance(updated_extra, ProductionSum):
        new_parts = {
            n: (
                eqx.tree_at(lambda s: s.fluence, p, fl_opt)
                if isinstance(p, MiyakeSpike)
                else p
            )
            for n, p in zip(updated_extra.names, updated_extra.parts)
        }
        return ProductionSum(new_parts)
    return updated_extra


def _run_multistart_scipy_bfgs(
    obj_and_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    starts: jax.Array,
    *,
    gtol: float = 1e-6,
    maxiter_bfgs: int = 200,
    maxiter_lbfgs: int = 200,
    ftol_lbfgs: float = 1e-13,
    accept_tol: float = 1e-12,
    on_start: Callable[[], None] | None = None,
) -> tuple[np.ndarray, bool]:
    """Run multi-start SciPy BFGS with L-BFGS-B fallback when line-search stalls early."""
    best_val = float("inf")
    best_u_np = np.asarray(starts[0], dtype=np.float64)
    converged = False
    for s_idx in range(int(starts.shape[0])):
        if on_start is not None:
            on_start()
        res_s = _scipy_minimize(
            obj_and_grad_fn,
            np.asarray(starts[s_idx], dtype=np.float64),
            method="BFGS",
            jac=True,
            options={"gtol": gtol, "maxiter": maxiter_bfgs},
        )
        if not res_s.success and int(getattr(res_s, "nit", maxiter_bfgs)) < maxiter_bfgs:
            res_l = _scipy_minimize(
                obj_and_grad_fn,
                np.asarray(res_s.x, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"ftol": ftol_lbfgs, "gtol": gtol, "maxiter": maxiter_lbfgs},
            )
            if math.isfinite(float(res_l.fun)) and float(res_l.fun) <= float(res_s.fun) + accept_tol:
                res_s = res_l
        val_s = float(res_s.fun)
        conv_s = bool(res_s.success)
        if math.isfinite(val_s) and (
            (conv_s and not converged) or (conv_s == converged and val_s < best_val)
        ):
            best_val = val_s
            best_u_np = np.asarray(res_s.x, dtype=np.float64)
            converged = conv_s
    return best_u_np, converged


class _KernelOptSolve(NamedTuple):
    """Optimized hyperparameter vector, joint Hessian, and MAP field fit."""

    u_opt: jax.Array
    hess_all: jax.Array
    fit_res: IFTFieldFitResult
    converged: bool


def _build_optimized_kernel_result(
    setup: _PreparedGPSetup,
    candidate: _KernelCandidate,
    solve: _KernelOptSolve,
) -> OptimizedKernelResult:
    """Assemble ``OptimizedKernelResult`` with Schur ``hyper_hessian`` and Laplace hyper-evidence."""
    n_k = int(candidate.phi0.shape[0])
    d_u = int(solve.u_opt.shape[0])
    phi_opt = solve.u_opt[:n_k]
    kern_opt = candidate.build_kernel_fn(phi_opt)
    hess_all_sym = 0.5 * (solve.hess_all + solve.hess_all.T)

    # When a MiyakeSpike amplitude is co-optimized (u = [phi, log_fluence], d_u = d_phi + 1),
    # marginalize spike log-fluence out of the reported (d_phi, d_phi) hyperparameter precision
    # via the Schur complement H_phi,marg = H_pp - H_ps H_ss^{-1} H_sp (whose inverse equals the
    # phi-phi block of H_all^{-1}), while retaining the full (d_phi + 1) determinant slogdet(H_all)
    # and (d_u / 2) ln(2 pi) normalization in log_hyper_evidence to integrate over both phi and spike.
    if setup.whitened.unit_spike_eff is not None:
        sp_mu, sp_sd = setup.spike_log_fluence_prior
        h_pp = hess_all_sym[:n_k, :n_k]
        h_ps = hess_all_sym[:n_k, n_k]
        h_ss = hess_all_sym[n_k, n_k]
        schur = h_pp - jnp.outer(h_ps, h_ps) / jnp.where(h_ss > 0.0, h_ss, 1.0)
        h_sym = jnp.where(h_ss > 0.0, 0.5 * (schur + schur.T), h_pp)
        lp_sp_opt = _normal_logpdf(solve.u_opt[n_k], float(sp_mu), float(sp_sd))
    else:
        h_sym = hess_all_sym
        lp_sp_opt = jnp.asarray(0.0, dtype=jnp.float64)

    ln_z_val = solve.fit_res.log_evidence
    lp_val = candidate.prior_fn(phi_opt) + lp_sp_opt
    ln_joint = ln_z_val + lp_val
    evals_all = jnp.linalg.eigvalsh(hess_all_sym)
    hess_is_pd = bool(jnp.all(jnp.isfinite(evals_all)) and jnp.all(evals_all > 0.0))
    converged = solve.converged
    if converged and hess_is_pd and bool(jnp.isfinite(ln_joint)):
        _, logdet_h_all = jnp.linalg.slogdet(hess_all_sym)
        ln_hyper = ln_joint + 0.5 * d_u * math.log(2.0 * math.pi) - 0.5 * logdet_h_all
    else:
        converged = False
        ln_hyper = jnp.asarray(-jnp.inf, dtype=jnp.float64)

    return OptimizedKernelResult(
        name=candidate.label,
        kernel=kern_opt,
        fit=solve.fit_res,
        phi_map=phi_opt,
        hyperparameters=kern_opt.summarize(),
        log_evidence=ln_z_val,
        log_hyperprior=lp_val,
        log_joint_hyper=ln_joint,
        log_hyper_evidence=ln_hyper,
        hyper_hessian=h_sym,
        gamma=solve.fit_res.gamma,
        aic=-2.0 * ln_z_val + 2.0 * d_u,
        bic=-2.0 * ln_z_val + float(d_u) * math.log(max(setup.ds.n_obs, 1)),
        n_hyperparams=n_k,
        converged=converged,
    )


def _build_gaussian_gram_stats(setup: _PreparedGPSetup) -> tuple[_PrecomputedGramStats, int]:
    """Assemble whitened Gram sufficient statistics and dynamic pre-history rank for GP EB."""
    w = setup.whitened
    if setup.dynamic_prehistory and w.init_eff is not None and w.pre_resolvents is not None:
        w_mat = jnp.concatenate([w.w_dct_eff, w.init_eff], axis=1)
        n_b_dyn = int(w.init_eff.shape[1])
        pre_res: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = w.pre_resolvents
    else:
        w_mat = w.w_dct_eff
        n_b_dyn = 0
        pre_res = None

    if w.unit_spike_eff is not None:
        wt_sp = w_mat.T @ w.unit_spike_eff
        x_dot_sp = w.x_eff_base @ w.unit_spike_eff
        sp_sq = w.unit_spike_eff @ w.unit_spike_eff
    else:
        wt_sp = jnp.zeros((w_mat.shape[1],), dtype=jnp.float64)
        x_dot_sp = jnp.asarray(0.0, dtype=jnp.float64)
        sp_sq = jnp.asarray(0.0, dtype=jnp.float64)

    stats = _PrecomputedGramStats(
        gram_mat=w_mat.T @ w_mat,
        wt_x_base=w_mat.T @ w.x_eff_base,
        x_base_sq=w.x_eff_base @ w.x_eff_base,
        wt_sp=wt_sp,
        x_dot_sp=x_dot_sp,
        sp_sq=sp_sq,
        log_norm_d=w.log_norm_d,
        half_logdet_nuis=w.half_logdet_nuis,
        sp_prior_mu=jnp.asarray(float(setup.spike_log_fluence_prior[0]), dtype=jnp.float64),
        sp_prior_sd=jnp.asarray(float(setup.spike_log_fluence_prior[1]), dtype=jnp.float64),
        pre_resolvents=pre_res,
    )
    return stats, n_b_dyn


def _optimize_gaussian_kernel_precomputed(
    setup: _PreparedGPSetup,
    cfg: _GPSetupConfig,
    candidate: _KernelCandidate,
    starts: jax.Array,
) -> OptimizedKernelResult:
    """Optimize ``GaussianField`` hyperparameters using precomputed whitened Gram matrices."""
    op = setup.op
    n_k = int(candidate.phi0.shape[0])
    has_spike_amp = setup.whitened.unit_spike_eff is not None
    gram_stats, n_b_dyn = _build_gaussian_gram_stats(setup)
    jit_vg, jit_hess = _get_cached_gram_grad_fn(
        candidate, op.n_grid, op.dt, has_spike_amp=has_spike_amp, n_boxes_dyn=n_b_dyn
    )

    def _obj_and_grad_np(u_np: np.ndarray) -> tuple[float, np.ndarray]:
        val_j, g_u = jit_vg(jnp.asarray(u_np, dtype=jnp.float64), gram_stats)
        total_val = float(val_j)
        grad_arr = np.asarray(g_u, dtype=np.float64)
        if not (math.isfinite(total_val) and np.all(np.isfinite(grad_arr))):
            return 1e30, np.zeros_like(u_np)
        return total_val, grad_arr

    best_u_np, converged = _run_multistart_scipy_bfgs(
        _obj_and_grad_np,
        starts,
        gtol=1e-6,
        maxiter_bfgs=200,
        maxiter_lbfgs=200,
        ftol_lbfgs=1e-13,
        accept_tol=1e-12,
    )
    u_opt = jnp.asarray(best_u_np, dtype=jnp.float64)
    hess_all = jit_hess(u_opt, gram_stats)
    kern_opt = candidate.build_kernel_fn(u_opt[:n_k])
    final_extra = (
        _update_extra_spike_fluence(setup.updated_extra, _safe_exp_hyper(u_opt[n_k]))
        if has_spike_amp
        else setup.updated_extra
    )
    gf_init = GaussianField.from_operator(
        op, kernel=kern_opt, zero_mode=kern_opt.zero_mode
    )
    prod_final = gf_init if final_extra is None else (final_extra + gf_init)
    fit_res = fit_ift_field(
        RadiocarbonModel(setup.cbm, prod_final, ExactLinearSolver(), q_std=cfg.q_std),
        setup.ds,
        offset_mode=cfg.offset_mode,
        operator=op,
        prehistory_kernel=cfg.prehistory_kernel,
        prehistory_root_y0=setup.root_y0,
        include_field_initial_cov=cfg.include_field_initial_cov,
    )
    return _build_optimized_kernel_result(
        setup,
        candidate,
        _KernelOptSolve(u_opt=u_opt, hess_all=hess_all, fit_res=fit_res, converged=converged),
    )


def _log_gaussian_ham_z(
    z_in: jax.Array,
    amp: jax.Array,
    ito_shift: jax.Array,
    x_t: jax.Array,
    wg_q: jax.Array,
) -> jax.Array:
    """Whitened IFT Hamiltonian ``0.5 ||(q_0 W_grid) expm1(f(z)) - x_t||^2 + 0.5 ||z||^2``."""
    r_e = wg_q @ jnp.expm1(jnp.clip(idct2(amp * z_in) + ito_shift, -30.0, 30.0)) - x_t
    return 0.5 * (r_e @ r_e) + 0.5 * (z_in @ z_in)


def _eval_lg_hyper_state(
    u_vec: jax.Array,
    setup: _PreparedGPSetup,
    candidate: _KernelCandidate,
    q_std: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate ``(amp, ito_shift, x_t, wg_eff_u, half_ld_tot, lp_tot)`` for ``LogGaussianField``."""
    op, w = setup.op, setup.whitened
    n_k = int(candidate.phi0.shape[0])
    n_g = op.n_grid
    u_like = jnp.clip(u_vec, -20.0, 20.0)
    kern_u = candidate.build_kernel_fn(u_like[:n_k])
    spec = kern_u.spectrum(n_g, op.dt)
    amp = _safe_sqrt(spec)
    ito_shift = -0.5 * dct_knot_variance(spec)
    if w.unit_spike_eff is not None:
        sp_mu, sp_sd = setup.spike_log_fluence_prior
        fl = _safe_exp_hyper(u_like[n_k])
        x_t = w.x_eff_base - fl * w.unit_spike_eff
        lp_s = _normal_logpdf(u_vec[n_k], float(sp_mu), float(sp_sd))
    else:
        x_t = w.x_eff_base
        lp_s = jnp.asarray(0.0, dtype=jnp.float64)
    if setup.dynamic_prehistory and w.init_eff is not None and w.pre_resolvents is not None:
        om_q, dw_q_arr, u_r, v_r = w.pre_resolvents
        v_scale = _log_gaussian_variance_scale(kern_u, q_std)
        qw = _spectral_kernel_quad_weights(
            kern_u, om_q, dw_q_arr, variance_scale=v_scale, omega_bounds=_field_omega_bounds(n_g, op.dt)
        )
        sig_y0 = (u_r * qw[None, :]) @ u_r.T + (v_r * qw[None, :]) @ v_r.T
        r_y0 = _safe_psd_root(0.5 * (sig_y0 + sig_y0.T), jitter=1e-13)
        x_t, wg_eff_u, half_ld_init = _whiten_vec_and_mat_qr(x_t, w.w_grid_eff, w.init_eff @ r_y0)
        half_ld_tot = w.half_logdet_nuis + half_ld_init
    else:
        wg_eff_u = w.w_grid_eff
        half_ld_tot = w.half_logdet_nuis
    return amp, ito_shift, x_t, wg_eff_u, half_ld_tot, candidate.prior_fn(u_vec[:n_k]) + lp_s


def _build_log_gaussian_hyper_fns(
    setup: _PreparedGPSetup,
    candidate: _KernelCandidate,
    q_std: float,
) -> tuple[Any, Any, Any]:
    """Compile inner MAP ``z*(u)`` solver and implicit-Laplace ``(vg_lg, hess_lg)`` callables."""
    n_g = setup.op.n_grid
    eye_g = jnp.eye(n_g, dtype=jnp.float64)
    log_norm_d = setup.whitened.log_norm_d

    @jax.jit
    def _solve_inner_z(u_vec: jax.Array, z_init: jax.Array) -> jax.Array:
        amp, ito_shift, x_t, wg_eff_u, _, _ = _eval_lg_hyper_state(u_vec, setup, candidate, q_std)
        wg_q = q_std * wg_eff_u

        def _res_z(z_in: jax.Array, _: Any) -> jax.Array:
            dq_rel = jnp.expm1(jnp.clip(idct2(amp * z_in) + ito_shift, -30.0, 30.0))
            return jnp.concatenate([wg_q @ dq_rel - x_t, z_in], axis=0)

        sol_z = optx.least_squares(
            _res_z, optx.LevenbergMarquardt(rtol=1e-10, atol=1e-10), z_init, max_steps=60, throw=False
        )
        z_c = sol_z.value
        for _ in range(2):
            g_z = jax.grad(_log_gaussian_ham_z, argnums=0)(z_c, amp, ito_shift, x_t, wg_q)
            k_zz = jax.hessian(_log_gaussian_ham_z, argnums=0)(z_c, amp, ito_shift, x_t, wg_q)
            k_zz = 0.5 * (k_zz + k_zz.T)
            min_ev = jnp.min(jnp.linalg.eigvalsh(k_zz))
            damp = jnp.where(min_ev > 1e-8, 0.0, 1e-6 - min_ev)
            z_step = z_c - jnp.linalg.solve(k_zz + damp * eye_g, g_z)
            z_c = jnp.where(
                _log_gaussian_ham_z(z_step, amp, ito_shift, x_t, wg_q)
                <= _log_gaussian_ham_z(z_c, amp, ito_shift, x_t, wg_q) + 1e-12,
                z_step,
                z_c,
            )
        return z_c

    def _implicit_laplace_loss(u_vec: jax.Array, z_anchor: jax.Array) -> jax.Array:
        # Implicit-function theorem via 2 unrolled Newton steps from detached z_anchor = z*(u):
        # at the primal point grad_z H(z_anchor, u) = 0, so z_c stays at z*(u) while
        # differentiating z_1 = z_anchor - K_zz^{-1} grad_z H recovers the exact IFT Jacobian
        # dz*/du = -K_zz^{-1} d^2 H / (dz du), and the second Newton step matches z*(u + du)
        # through O(||du||^3) (error O(||du||^4)), making both jax.grad and jax.hessian exact
        # without differentiating through the 60-step Levenberg-Marquardt loop.
        amp, ito_shift, x_t, wg_eff_u, half_ld_tot, lp_tot = _eval_lg_hyper_state(
            u_vec, setup, candidate, q_std
        )
        wg_q = q_std * wg_eff_u
        z_c = z_anchor
        for _ in range(2):
            g_z = jax.grad(_log_gaussian_ham_z, argnums=0)(z_c, amp, ito_shift, x_t, wg_q)
            k_zz = jax.hessian(_log_gaussian_ham_z, argnums=0)(z_c, amp, ito_shift, x_t, wg_q)
            z_c = z_c - jnp.linalg.solve(0.5 * (k_zz + k_zz.T), g_z)
        f_clipped = jnp.clip(idct2(amp * z_c) + ito_shift, -30.0, 30.0)
        r_e = wg_q @ jnp.expm1(f_clipped) - x_t
        q = q_std * jnp.exp(f_clipped)
        j_e = dct2(wg_eff_u * q[None, :], axis=1) * amp[None, :]
        chol = jnp.linalg.cholesky(eye_g + j_e.T @ j_e)
        half_ld = jnp.sum(jnp.log(jnp.diag(chol)))
        ln_z_lap = -0.5 * (r_e @ r_e) - 0.5 * (z_c @ z_c) - log_norm_d - half_ld_tot - half_ld
        return -(ln_z_lap + lp_tot)

    return (
        _solve_inner_z,
        jax.jit(jax.value_and_grad(_implicit_laplace_loss, argnums=0)),
        jax.jit(jax.hessian(_implicit_laplace_loss, argnums=0)),
    )


def _optimize_log_gaussian_kernel_precomputed(
    setup: _PreparedGPSetup,
    cfg: _GPSetupConfig,
    candidate: _KernelCandidate,
    starts: jax.Array,
) -> OptimizedKernelResult:
    """Optimize ``LogGaussianField`` hyperparameters via implicit-Laplace multi-start BFGS."""
    op = setup.op
    n_g = op.n_grid
    n_k = int(candidate.phi0.shape[0])
    has_spike_amp = setup.whitened.unit_spike_eff is not None
    solve_inner_z, vg_lg, hess_lg = _build_log_gaussian_hyper_fns(setup, candidate, cfg.q_std)
    z_zero = jnp.zeros((n_g,), dtype=jnp.float64)
    z_warm_box = [z_zero]

    def _reset_warm() -> None:
        z_warm_box[0] = z_zero

    def _lg_obj_and_grad_np(u_np: np.ndarray) -> tuple[float, np.ndarray]:
        u_j = jnp.asarray(u_np, dtype=jnp.float64)
        z_st = solve_inner_z(u_j, z_warm_box[0])
        if bool(jnp.all(jnp.isfinite(z_st))):
            z_warm_box[0] = z_st
        val_j, g_j = vg_lg(u_j, z_st)
        v_f = float(val_j)
        g_arr = np.asarray(g_j, dtype=np.float64)
        if not (math.isfinite(v_f) and np.all(np.isfinite(g_arr))):
            return 1e30, np.zeros_like(u_np)
        return v_f, g_arr

    best_u_np, converged = _run_multistart_scipy_bfgs(
        _lg_obj_and_grad_np,
        starts,
        gtol=1e-5,
        maxiter_bfgs=120,
        maxiter_lbfgs=120,
        ftol_lbfgs=1e-12,
        accept_tol=1e-11,
        on_start=_reset_warm,
    )
    u_opt = jnp.asarray(best_u_np, dtype=jnp.float64)
    kern_opt = candidate.build_kernel_fn(u_opt[:n_k])
    z_star_opt = solve_inner_z(u_opt, z_zero)
    hess_all = hess_lg(u_opt, z_star_opt)
    final_extra = (
        _update_extra_spike_fluence(setup.updated_extra, _safe_exp_hyper(u_opt[n_k]))
        if has_spike_amp
        else setup.updated_extra
    )
    lgf_fin = LogGaussianField(
        z_star_opt,
        op.t_start,
        op.t_end,
        kernel=kern_opt,
        q_mean=cfg.q_std,
        zero_mode=kern_opt.zero_mode,
    )
    prod_fin = lgf_fin if final_extra is None else (final_extra + lgf_fin)
    fit_res = fit_ift_field(
        RadiocarbonModel(setup.cbm, prod_fin, ExactLinearSolver(), q_std=cfg.q_std),
        setup.ds,
        offset_mode=cfg.offset_mode,
        operator=op,
        max_steps=60,
        tol=1e-10,
        prehistory_kernel=cfg.prehistory_kernel,
        prehistory_root_y0=setup.root_y0,
        include_field_initial_cov=cfg.include_field_initial_cov,
    )
    return _build_optimized_kernel_result(
        setup,
        candidate,
        _KernelOptSolve(
            u_opt=u_opt,
            hess_all=hess_all,
            fit_res=fit_res,
            converged=bool(converged and fit_res.converged),
        ),
    )


def _optimize_single_kernel_precomputed(
    setup: _PreparedGPSetup,
    cfg: _GPSetupConfig,
    candidate: _KernelCandidate,
    rng_key: jax.Array,
) -> OptimizedKernelResult:
    """Optimize ``phi`` (and optional spike log-fluence) via multi-start BFGS."""
    if setup.whitened.unit_spike_eff is not None:
        log_fl0 = math.log(max(setup.spike_fluence_init, 1e-3))
        u0 = jnp.concatenate([candidate.phi0, jnp.array([log_fl0], dtype=jnp.float64)], axis=0)
    else:
        u0 = candidate.phi0
    n_starts = max(int(cfg.multi_start), 1)
    if n_starts == 1:
        starts = u0[None, :]
    else:
        pert = 0.45 * jax.random.normal(rng_key, (n_starts - 1, int(u0.shape[0])), dtype=jnp.float64)
        starts = jnp.concatenate([u0[None, :], u0[None, :] + pert], axis=0)
    if cfg.field_kind == "gaussian":
        return _optimize_gaussian_kernel_precomputed(setup, cfg, candidate, starts)
    return _optimize_log_gaussian_kernel_precomputed(setup, cfg, candidate, starts)


def _extract_spike_from_extra(
    extra_production: ProductionTerm | None,
) -> tuple[MiyakeSpike | None, str | None]:
    """Locate the first :class:`MiyakeSpike` in ``extra_production`` and its key name."""
    if extra_production is None:
        return None, None
    if isinstance(extra_production, MiyakeSpike):
        return extra_production, None
    if isinstance(extra_production, ProductionSum):
        for target_name, part in zip(extra_production.names, extra_production.parts):
            if isinstance(part, MiyakeSpike):
                return part, target_name
    return None, None


def _replace_spike_in_extra(
    extra_production: ProductionTerm | None,
    spike_name: str | None,
    new_spike: MiyakeSpike | None,
    q_std: float,
) -> ProductionTerm:
    """Return deterministic production term with ``new_spike`` substituted in."""
    if extra_production is None:
        return SteadyProduction(q_std)
    if new_spike is None:
        return extra_production
    if isinstance(extra_production, MiyakeSpike):
        return new_spike
    if isinstance(extra_production, ProductionSum) and spike_name is not None:
        new_parts = {
            nm: (new_spike if nm == spike_name else pt)
            for nm, pt in zip(extra_production.names, extra_production.parts)
        }
        return ProductionSum(new_parts)
    return extra_production


def _unpack_spike_from_vec(
    sp_u: jax.Array,
    spike_ref: MiyakeSpike | None,
    *,
    opt_full_spike: bool,
    t_bounds: tuple[float, float],
    clip_like: bool = True,
) -> MiyakeSpike | None:
    if spike_ref is None:
        return None
    if opt_full_spike:
        ts_raw, ld_raw, lf_raw = sp_u[0], sp_u[1], sp_u[2]
        if clip_like:
            ts_v = jnp.clip(ts_raw, t_bounds[0], t_bounds[1])
            dur_v = jnp.exp(jnp.clip(ld_raw, -8.0, 4.0))
            fl_v = jnp.exp(jnp.clip(lf_raw, -12.0, 12.0))
        else:
            ts_v = ts_raw
            dur_v = _safe_exp_hyper(ld_raw)
            fl_v = _safe_exp_hyper(lf_raw)
        return eqx.tree_at(
            lambda s: (s.t_start, s.duration, s.fluence), spike_ref, (ts_v, dur_v, fl_v)
        )
    lf_raw = sp_u[0]
    fl_v = jnp.exp(jnp.clip(lf_raw, -12.0, 12.0)) if clip_like else _safe_exp_hyper(lf_raw)
    return eqx.tree_at(lambda s: s.fluence, spike_ref, fl_v)


class _CBMKernelOptSpec(NamedTuple):
    """Static problem specification for joint ``(phi, cbm.alpha[, spike])`` optimization."""

    label: str
    build_kernel_fn: Callable[[jax.Array], SpectralKernel]
    prior_fn: Callable[[jax.Array], jax.Array]
    phi0: jax.Array
    cbm: CarbonBoxModel
    ds: Dataset
    extra_production: ProductionTerm | None
    optimize_spike: bool
    spike_priors: Mapping[str, Any] | None
    spike_log_fluence_prior: tuple[float, float]
    cbm_prior_sd: float
    offset_mode: Literal["hierarchical", "none"]
    multi_start: int
    q_std: float
    rng_key: jax.Array
    prehistory_kernel: Any | None
    include_field_initial_cov: bool
    global_offset_prior_sd: float = 200.0
    lab_offset_prior_sd: float = 1.5


class _CBMSpikeOptMeta(NamedTuple):
    """Spike parameterization and prior vectors for joint CBM+kernel optimization."""

    spike_ref: MiyakeSpike | None
    spike_name: str | None
    has_spike: bool
    opt_full_spike: bool
    sp_mu_vec: jax.Array
    sp_sd_vec: jax.Array


def _init_cbm_kernel_starts(
    spec: _CBMKernelOptSpec,
    lin_op: LinearizedDCTOperator,
    alpha_init: jax.Array | None,
    spike_init_term: MiyakeSpike | None,
) -> tuple[jax.Array, _CBMSpikeOptMeta]:
    """Build multi-start array and spike metadata for CBM+kernel optimization."""
    n_k = int(spec.phi0.shape[0])
    m_modes = _subspace_n_modes(spec.cbm)
    t0, t1 = lin_op.t_start, lin_op.t_end
    spike_orig, spike_name = _extract_spike_from_extra(spec.extra_production)
    spike_ref = spike_init_term if spike_init_term is not None else spike_orig
    has_spike = spike_ref is not None
    opt_full_spike = bool(has_spike and spec.optimize_spike)

    sp_means, sp_sds = _parse_spike_priors(spec.spike_priors, t0, t1)
    eff_fl_mu, eff_fl_sd = _resolve_spike_log_fluence_prior(
        spec.spike_priors, spec.spike_log_fluence_prior, t0, t1
    )

    a0 = jnp.asarray(
        spec.cbm.alpha if alpha_init is None else alpha_init, dtype=jnp.float64
    ).reshape(m_modes)
    if opt_full_spike:
        assert spike_ref is not None
        sp_u0 = _spike_to_unconstrained(spike_ref, floor=1e-3)
        sp_mu_vec, sp_sd_vec = sp_means, sp_sds
        u0 = jnp.concatenate([spec.phi0, a0, sp_u0], axis=0)
    elif has_spike:
        assert spike_ref is not None
        sp_u0 = jnp.array(
            [math.log(max(float(spike_ref.fluence), 1e-3))], dtype=jnp.float64
        )
        sp_mu_vec = jnp.array([eff_fl_mu], dtype=jnp.float64)
        sp_sd_vec = jnp.array([eff_fl_sd], dtype=jnp.float64)
        u0 = jnp.concatenate([spec.phi0, a0, sp_u0], axis=0)
    else:
        sp_mu_vec = jnp.zeros((0,), dtype=jnp.float64)
        sp_sd_vec = jnp.ones((0,), dtype=jnp.float64)
        u0 = jnp.concatenate([spec.phi0, a0], axis=0)

    d_u = int(u0.shape[0])
    n_starts = max(int(spec.multi_start), 1)
    if n_starts == 1:
        starts = u0[None, :]
    else:
        pert = jax.random.normal(spec.rng_key, (n_starts - 1, d_u), dtype=jnp.float64)
        scale_vec = np.full(d_u, 0.35, dtype=np.float64)
        scale_vec[n_k : n_k + m_modes] = 0.15
        if opt_full_spike:
            scale_vec[n_k + m_modes :] = np.array([0.1, 0.15, 0.15], dtype=np.float64)
        elif has_spike:
            scale_vec[n_k + m_modes :] = 0.15
        starts = jnp.concatenate(
            [u0[None, :], u0[None, :] + pert * jnp.asarray(scale_vec)[None, :]],
            axis=0,
        )
    return starts, _CBMSpikeOptMeta(
        spike_ref=spike_ref,
        spike_name=spike_name,
        has_spike=has_spike,
        opt_full_spike=opt_full_spike,
        sp_mu_vec=sp_mu_vec,
        sp_sd_vec=sp_sd_vec,
    )


class _CBMNLLContext(NamedTuple):
    """Static/array context passed to module-level ``_cbm_kern_nll_vg``."""

    cbm_template: CarbonBoxModel
    ds: Dataset
    extra_production: ProductionTerm | None
    spike_ref: MiyakeSpike | None
    x_off_base: jax.Array
    pm_off: jax.Array
    ps_off: jax.Array
    box_indices_flat: jax.Array
    trop_idx: jax.Array
    prehistory_kernel: Any | None
    spike_name: str | None
    offset_mode: str
    has_spike: bool
    opt_full_spike: bool
    include_field_initial_cov: bool
    q_std: float
    n_g: int
    t0: float
    t1: float


@eqx.filter_jit
def _cbm_kern_nll_vg(
    dyn_k: Any,
    alpha: jax.Array,
    sp_u: jax.Array,
    static_k: Any,
    cur_op: LinearizedDCTOperator,
    ctx: _CBMNLLContext,
) -> tuple[jax.Array, tuple[Any, jax.Array, jax.Array]]:
    """Shared module-level JIT negative log-evidence + gradients wrt ``(dyn_k, alpha, sp_u)``."""
    solver = ExactLinearSolver()

    def _nll(dk_in: Any, alpha_in: jax.Array, sp_in: jax.Array) -> jax.Array:
        alpha_like = jnp.clip(alpha_in, -12.0, 12.0)
        cbm_a = _cbm_with_alpha(ctx.cbm_template, alpha_like)
        kern_a = eqx.combine(dk_in, static_k)
        sp_a = _unpack_spike_from_vec(
            sp_in,
            ctx.spike_ref,
            opt_full_spike=ctx.opt_full_spike,
            t_bounds=(ctx.t0, ctx.t1),
            clip_like=True,
        )
        det_prod = _replace_spike_in_extra(
            ctx.extra_production, ctx.spike_name, sp_a, ctx.q_std
        )
        pred_det = RadiocarbonModel(
            cbm_a, det_prod, solver, q_std=ctx.q_std
        ).predict_d14c(ctx.ds, concat=True)
        resid = ctx.ds.d14c_flat - pred_det
        gf_a = GaussianField.zeros(
            ctx.t0,
            ctx.t1,
            n_grid=ctx.n_g,
            kernel=kern_a,
            zero_mode=False,
        )
        h_field, _ = _build_field_cov_columns(
            cbm_a,
            ctx.ds,
            gf_a,
            cur_op,
            q_std=ctx.q_std,
            alpha_unit=ALPHA_ATOMS_CM2_S_TO_KG_YR,
            prehistory_kernel=ctx.prehistory_kernel,
            include_field_initial_cov=ctx.include_field_initial_cov,
        )
        n_fc = h_field.shape[1]
        if ctx.offset_mode == "hierarchical":
            y_ss = cbm_a.steady_state_c14(
                q_std=ctx.q_std, alpha_unit=ALPHA_ATOMS_CM2_S_TO_KG_YR
            )
            r_ratio = (y_ss / jnp.sum(y_ss[ctx.trop_idx])) / cbm_a.relative_reservoir_masses()
            x_off = ctx.x_off_base.at[:, 0].set(r_ratio[ctx.box_indices_flat])
            x_mat = jnp.concatenate([x_off, h_field], axis=1)
        else:
            x_mat = h_field
        pm_all = jnp.concatenate([ctx.pm_off, jnp.zeros((n_fc,), dtype=jnp.float64)])
        ps_all = jnp.concatenate([ctx.ps_off, jnp.ones((n_fc,), dtype=jnp.float64)])
        return -LinearMarginal(
            x_mat, prior_mean=pm_all, prior_sd=ps_all, method="cholesky"
        ).loglike(resid, ctx.ds.sigma_flat)

    return jax.value_and_grad(_nll, argnums=(0, 1, 2))(dyn_k, alpha, sp_u)


def _make_cbm_nll_context(
    spec: _CBMKernelOptSpec,
    lin_op0: LinearizedDCTOperator,
    spike_meta: _CBMSpikeOptMeta,
) -> _CBMNLLContext:
    """Assemble static/array ``_CBMNLLContext`` for ``_cbm_kern_nll_vg``."""
    box_indices_flat = jnp.array(
        [
            int(spec.cbm.box_index(s.box_name, hemisphere=s.hemisphere))
            for s in spec.ds.series
            for _ in range(s.n_obs)
        ],
        dtype=jnp.int32,
    )
    trop_idx = jnp.asarray(spec.cbm.topology.trop_box_indices, dtype=jnp.int32)
    if spec.offset_mode == "hierarchical":
        x_off_base, pm_off, ps_off = hierarchical_offset_design(
            spec.ds.series_indices,
            spec.ds.n_series,
            global_prior_mean=0.0,
            global_prior_sd=float(spec.global_offset_prior_sd),
            lab_prior_sd=float(spec.lab_offset_prior_sd),
        )
    elif spec.offset_mode == "none":
        x_off_base = jnp.zeros((spec.ds.n_obs, 0), dtype=jnp.float64)
        pm_off = jnp.zeros((0,), dtype=jnp.float64)
        ps_off = jnp.ones((0,), dtype=jnp.float64)
    else:
        raise ValueError(
            f"offset_mode must be 'hierarchical' or 'none', got {spec.offset_mode!r}."
        )
    return _CBMNLLContext(
        cbm_template=spec.cbm,
        ds=spec.ds,
        extra_production=spec.extra_production,
        spike_ref=spike_meta.spike_ref,
        x_off_base=x_off_base,
        pm_off=pm_off,
        ps_off=ps_off,
        box_indices_flat=box_indices_flat,
        trop_idx=trop_idx,
        prehistory_kernel=spec.prehistory_kernel,
        spike_name=spike_meta.spike_name,
        offset_mode=spec.offset_mode,
        has_spike=spike_meta.has_spike,
        opt_full_spike=spike_meta.opt_full_spike,
        include_field_initial_cov=spec.include_field_initial_cov,
        q_std=float(spec.q_std),
        n_g=lin_op0.n_grid,
        t0=lin_op0.t_start,
        t1=lin_op0.t_end,
    )


def _build_cbm_kernel_eval_vg(
    spec: _CBMKernelOptSpec,
    lin_op0: LinearizedDCTOperator,
    spike_meta: _CBMSpikeOptMeta,
) -> Callable[[np.ndarray, LinearizedDCTOperator], tuple[float, np.ndarray]]:
    """Build module-JIT-cached joint negative log-hyper-posterior + gradient evaluator."""
    n_k = int(spec.phi0.shape[0])
    m_modes = _subspace_n_modes(spec.cbm)
    cbm_sd_f = float(spec.cbm_prior_sd)
    _, static_k = eqx.partition(spec.build_kernel_fn(spec.phi0), eqx.is_inexact_array)
    ctx = _make_cbm_nll_context(spec, lin_op0, spike_meta)
    prior_vg_fn = jax.jit(jax.value_and_grad(spec.prior_fn))

    def _phi_to_dyn_k(p_vec: jax.Array) -> Any:
        return eqx.partition(
            spec.build_kernel_fn(jnp.clip(p_vec, -20.0, 20.0)), eqx.is_inexact_array
        )[0]

    def _eval_vg(u_np: np.ndarray, cur_lin_op: LinearizedDCTOperator) -> tuple[float, np.ndarray]:
        u_j = jnp.asarray(u_np, dtype=jnp.float64)
        phi_j = u_j[:n_k]
        alpha_j = u_j[n_k : n_k + m_modes]
        sp_j = u_j[n_k + m_modes :]

        dyn_k, vjp_k = jax.vjp(_phi_to_dyn_k, phi_j)
        nll, (g_dk, g_alpha_nll, g_sp_nll) = _cbm_kern_nll_vg(
            dyn_k, alpha_j, sp_j, static_k, cur_lin_op, ctx
        )
        g_phi_nll = vjp_k(g_dk)[0]
        lp_phi, g_phi_lp = prior_vg_fn(phi_j)
        lp_alpha = jnp.sum(_normal_logpdf(alpha_j, 0.0, cbm_sd_f))
        g_alpha_lp = -alpha_j / (cbm_sd_f * cbm_sd_f)
        if spike_meta.has_spike:
            lp_sp = jnp.sum(
                _normal_logpdf(sp_j, spike_meta.sp_mu_vec, spike_meta.sp_sd_vec)
            )
            g_sp_lp = -(sp_j - spike_meta.sp_mu_vec) / jnp.square(spike_meta.sp_sd_vec)
        else:
            lp_sp = jnp.asarray(0.0, dtype=jnp.float64)
            g_sp_lp = jnp.zeros((0,), dtype=jnp.float64)

        val_f = float(nll - (lp_phi + lp_alpha + lp_sp))
        g_arr = np.asarray(
            jnp.concatenate(
                [g_phi_nll - g_phi_lp, g_alpha_nll - g_alpha_lp, g_sp_nll - g_sp_lp],
                axis=0,
            ),
            dtype=np.float64,
        )
        if not (math.isfinite(val_f) and np.all(np.isfinite(g_arr))):
            return 1e30, np.zeros_like(u_np)
        return val_f, g_arr

    return _eval_vg


def _fit_exact_wiener_at_cbm_opt(
    spec: _CBMKernelOptSpec,
    active_lin_op: LinearizedDCTOperator,
    u_opt: jax.Array,
    spike_meta: _CBMSpikeOptMeta,
) -> tuple[SpectralKernel, CarbonBoxModel, IFTFieldFitResult, jax.Array, jax.Array]:
    """Build exact ``DCTResponseOperator`` and Wiener ``fit_ift_field`` at ``u_opt``."""
    n_k, m_modes = int(spec.phi0.shape[0]), _subspace_n_modes(spec.cbm)
    n_g, t0, t1 = active_lin_op.n_grid, active_lin_op.t_start, active_lin_op.t_end
    phi_opt = u_opt[:n_k]
    alpha_opt = u_opt[n_k : n_k + m_modes]
    kern_opt = spec.build_kernel_fn(phi_opt)
    cbm_opt = _cbm_with_alpha(spec.cbm, alpha_opt)
    sp_opt = _unpack_spike_from_vec(
        u_opt[n_k + m_modes :],
        spike_meta.spike_ref,
        opt_full_spike=spike_meta.opt_full_spike,
        t_bounds=(t0, t1),
        clip_like=False,
    )
    final_extra = (
        None
        if spec.extra_production is None
        else _replace_spike_in_extra(
            spec.extra_production, spike_meta.spike_name, sp_opt, float(spec.q_std)
        )
    )
    op_opt = build_dct_response_operator(
        cbm_opt, spec.ds, t_start=t0, t_end=t1, n_grid=n_g, q_std=spec.q_std
    )
    gf_init = GaussianField.from_operator(
        op_opt,
        kernel=kern_opt,
        zero_mode=kern_opt.zero_mode,
    )
    prod_opt = gf_init if final_extra is None else (final_extra + gf_init)
    fit_res = fit_ift_field(
        RadiocarbonModel(cbm_opt, prod_opt, ExactLinearSolver(), q_std=spec.q_std),
        spec.ds,
        offset_mode=spec.offset_mode,
        global_offset_prior_sd=float(spec.global_offset_prior_sd),
        lab_offset_prior_sd=float(spec.lab_offset_prior_sd),
        operator=op_opt,
        prehistory_kernel=spec.prehistory_kernel,
        include_field_initial_cov=spec.include_field_initial_cov,
    )
    return kern_opt, cbm_opt, fit_res, phi_opt, alpha_opt


def _finalize_cbm_kernel_laplace(
    spec: _CBMKernelOptSpec,
    best_u_np: np.ndarray,
    active_lin_op: LinearizedDCTOperator,
    eval_vg: Callable[[np.ndarray, LinearizedDCTOperator], tuple[float, np.ndarray]],
    converged: bool,
    spike_meta: _CBMSpikeOptMeta,
) -> OptimizedKernelResult:
    """Evaluate exact Wiener fit and Laplace hyper-evidence at the CBM+kernel MAP."""
    has_spike = spike_meta.has_spike
    opt_full_spike = spike_meta.opt_full_spike
    sp_mu_vec, sp_sd_vec = spike_meta.sp_mu_vec, spike_meta.sp_sd_vec
    n_k, m_modes = int(spec.phi0.shape[0]), _subspace_n_modes(spec.cbm)
    u_opt = jnp.asarray(best_u_np, dtype=jnp.float64)
    kern_opt, cbm_opt, fit_res, phi_opt, alpha_opt = _fit_exact_wiener_at_cbm_opt(
        spec, active_lin_op, u_opt, spike_meta
    )
    ln_z_val, gamma_val = fit_res.log_evidence, fit_res.gamma

    d_u = int(u_opt.shape[0])
    lap_idx = (
        list(range(n_k + m_modes)) + [n_k + m_modes + 2]
        if opt_full_spike
        else list(range(d_u))
    )
    d_lap = len(lap_idx)

    def _grad_lap_np(v_lap_np: np.ndarray) -> np.ndarray:
        u_full_np = best_u_np.copy()
        u_full_np[lap_idx] = v_lap_np
        return eval_vg(u_full_np, active_lin_op)[1][lap_idx]

    hess_lap = _finite_diff_hessian_from_grad(_grad_lap_np, best_u_np[lap_idx], eps=1e-5)
    hess_lap_sym = 0.5 * (hess_lap + hess_lap.T)
    if d_lap > n_k:
        h_pp, h_pn, h_nn = (
            hess_lap_sym[:n_k, :n_k],
            hess_lap_sym[:n_k, n_k:],
            hess_lap_sym[n_k:, n_k:],
        )
        evals_nn = jnp.linalg.eigvalsh(h_nn)
        h_sym = (
            0.5 * ((h_pp - h_pn @ jnp.linalg.solve(h_nn, h_pn.T)) + (h_pp - h_pn @ jnp.linalg.solve(h_nn, h_pn.T)).T)
            if bool(jnp.all(jnp.isfinite(evals_nn)) and jnp.all(evals_nn > 0.0))
            else h_pp
        )
    else:
        h_sym = hess_lap_sym

    lp_val = spec.prior_fn(phi_opt) + jnp.sum(
        _normal_logpdf(alpha_opt, 0.0, float(spec.cbm_prior_sd))
    )
    if has_spike:
        log_fl = u_opt[n_k + m_modes + 2] if opt_full_spike else u_opt[n_k + m_modes]
        fl_mu = sp_mu_vec[2] if opt_full_spike else sp_mu_vec[0]
        fl_sd = sp_sd_vec[2] if opt_full_spike else sp_sd_vec[0]
        lp_val = lp_val + _normal_logpdf(log_fl, fl_mu, fl_sd)

    ln_joint = ln_z_val + lp_val
    evals_lap = jnp.linalg.eigvalsh(hess_lap_sym)
    if converged and bool(jnp.all(jnp.isfinite(evals_lap)) and jnp.all(evals_lap > 0.0) and jnp.isfinite(ln_joint)):
        _, logdet_h_lap = jnp.linalg.slogdet(hess_lap_sym)
        ln_hyper = ln_joint + 0.5 * d_lap * math.log(2.0 * math.pi) - 0.5 * logdet_h_lap
    else:
        converged = False
        ln_hyper = jnp.asarray(-jnp.inf, dtype=jnp.float64)

    return OptimizedKernelResult(
        name=spec.label,
        kernel=kern_opt,
        fit=fit_res,
        phi_map=phi_opt,
        hyperparameters=kern_opt.summarize(),
        log_evidence=ln_z_val,
        log_hyperprior=lp_val,
        log_joint_hyper=ln_joint,
        log_hyper_evidence=ln_hyper,
        hyper_hessian=h_sym,
        gamma=gamma_val,
        aic=-2.0 * ln_z_val + 2.0 * d_lap,
        bic=-2.0 * ln_z_val + float(d_lap) * math.log(max(spec.ds.n_obs, 1)),
        n_hyperparams=n_k + m_modes,
        converged=converged,
        cbm_opt=cbm_opt,
        alpha_opt=alpha_opt,
    )


def _optimize_single_kernel_with_cbm(
    spec: _CBMKernelOptSpec,
    lin_op: LinearizedDCTOperator,
    *,
    alpha_init: jax.Array | None = None,
    spike_init_term: MiyakeSpike | None = None,
    recenter_threshold: float = 1e-3,
) -> OptimizedKernelResult:
    """Jointly optimize ``(phi, cbm.alpha[, spike])`` with tangent-linear ``W_DCT(alpha)``."""
    n_k, m_modes = int(spec.phi0.shape[0]), _subspace_n_modes(spec.cbm)
    n_g, t0, t1 = lin_op.n_grid, lin_op.t_start, lin_op.t_end
    starts, spike_meta = _init_cbm_kernel_starts(
        spec, lin_op, alpha_init, spike_init_term
    )
    eval_vg = _build_cbm_kernel_eval_vg(spec, lin_op, spike_meta)
    active_lin_op = lin_op
    best_u_np, converged = _run_multistart_scipy_bfgs(
        lambda u_np: eval_vg(u_np, active_lin_op),
        starts,
        gtol=1e-5,
        maxiter_bfgs=160,
        maxiter_lbfgs=160,
        ftol_lbfgs=1e-12,
        accept_tol=1e-11,
    )

    for max_it in (80, 30):
        alpha_cur = best_u_np[n_k : n_k + m_modes]
        shift = float(np.linalg.norm(alpha_cur - np.asarray(active_lin_op.alpha_ref)))
        thresh = float(recenter_threshold) if max_it == 80 else 1e-3
        if recenter_threshold >= 1e8 or shift <= thresh:
            break
        cbm_cur = _cbm_with_alpha(spec.cbm, jnp.asarray(alpha_cur, dtype=jnp.float64))
        active_lin_op = build_linearized_dct_operator(
            cbm_cur, spec.ds, t_start=t0, t_end=t1, n_grid=n_g, q_std=spec.q_std
        )
        best_u_np, converged = _run_multistart_scipy_bfgs(
            lambda u_np: eval_vg(u_np, active_lin_op),
            jnp.asarray(best_u_np, dtype=jnp.float64)[None, :],
            gtol=1e-5,
            maxiter_bfgs=max_it,
            maxiter_lbfgs=max_it,
            ftol_lbfgs=1e-12,
            accept_tol=1e-11,
        )

    alpha_fin = best_u_np[n_k : n_k + m_modes]
    if recenter_threshold < 1e8 and float(
        np.linalg.norm(alpha_fin - np.asarray(active_lin_op.alpha_ref))
    ) > 1e-4:
        cbm_fin = _cbm_with_alpha(spec.cbm, jnp.asarray(alpha_fin, dtype=jnp.float64))
        active_lin_op = build_linearized_dct_operator(
            cbm_fin, spec.ds, t_start=t0, t_end=t1, n_grid=n_g, q_std=spec.q_std
        )

    return _finalize_cbm_kernel_laplace(
        spec, best_u_np, active_lin_op, eval_vg, converged, spike_meta
    )


def _resolve_subspace_cbm(
    cbm: CarbonBoxModel,
    cfg: _GPSetupConfig,
    *,
    optimize_cbm: bool,
) -> CarbonBoxModel | None:
    """Validate ``optimize_cbm`` options and return subspace ``cbm`` or ``None``."""
    if not optimize_cbm:
        return None
    _check_positive_concrete("cbm_prior_sd", cfg.cbm_prior_sd)
    if not _is_subspace_cbm(cbm):
        return None
    if cfg.field_kind != "gaussian":
        raise NotImplementedError(
            "optimize_cbm=True is currently supported for field_kind='gaussian'."
        )
    return cbm


def _build_cbm_opt_spec(
    cbm: CarbonBoxModel,
    ds: Dataset,
    cfg: _GPSetupConfig,
    candidate: _KernelCandidate,
    rng_key: jax.Array,
) -> tuple[_CBMKernelOptSpec, LinearizedDCTOperator]:
    """Build linearized DCT operator and problem spec for joint CBM + kernel optimization."""
    lin_op0 = build_linearized_dct_operator(
        cbm,
        ds,
        pad_years=cfg.pad_years,
        n_grid=cfg.n_grid,
        q_std=cfg.q_std,
    )
    spec = _CBMKernelOptSpec(
        label=candidate.label,
        build_kernel_fn=candidate.build_kernel_fn,
        prior_fn=candidate.prior_fn,
        phi0=candidate.phi0,
        cbm=cbm,
        ds=ds,
        extra_production=cfg.extra_production,
        optimize_spike=cfg.optimize_spike,
        spike_priors=cfg.spike_priors,
        spike_log_fluence_prior=cfg.spike_log_fluence_prior,
        cbm_prior_sd=float(cfg.cbm_prior_sd),
        offset_mode=cfg.offset_mode,
        multi_start=cfg.multi_start,
        q_std=cfg.q_std,
        rng_key=rng_key,
        prehistory_kernel=cfg.prehistory_kernel,
        include_field_initial_cov=bool(cfg.include_field_initial_cov),
    )
    return spec, lin_op0


def optimize_gp_kernel(
    cbm: CarbonBoxModel,
    dataset: Dataset | TreeRingSeries,
    kernel: str | SpectralKernel = "matern32",
    *,
    field_kind: Literal["gaussian", "log_gaussian"] = "gaussian",
    extra_production: ProductionTerm | None = None,
    optimize_spike: bool = False,
    optimize_cbm: bool = False,
    cbm_prior_sd: float = 1.0,
    spike_priors: Mapping[str, Any] | None = None,
    hyperprior: Callable[[jax.Array], jax.Array] | None = None,
    spike_log_fluence_prior: tuple[float, float] = DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool = True,
    multi_start: int = 3,
    n_grid: int = 128,
    pad_years: float = 15.0,
    offset_mode: Literal["hierarchical", "none"] = "hierarchical",
    q_std: float = DEFAULT_Q_STD,
    rng_key: jax.Array | None = None,
) -> OptimizedKernelResult:
    r"""Optimize GP spectral hyperparameters via empirical Bayes (MAP-II + Laplace Occam).

    Maximizes ``ln Z(d | phi) + ln p(phi)`` using a precomputed :class:`DCTResponseOperator`
    and dataset-independent :class:`SpectralKernel` hyperpriors (overridable via ``hyperprior``).
    When ``optimize_spike=True`` and ``extra_production`` contains a :class:`MiyakeSpike`,
    first profiles ``(t_start, duration, fluence)`` on top of a marginalized reference
    :class:`GaussianField` using ``spike_priors`` before profiling ``fluence`` jointly with
    each kernel's spectral hyperparameters. When ``optimize_cbm=True`` and ``cbm`` is a
    :class:`SubspaceCBM`, jointly optimizes ``cbm.alpha`` under ``N(0, cbm_prior_sd^2 I)``
    alongside kernel hyperparameters (and spike parameters) and includes the ``cbm.alpha``
    prior and Laplace Occam determinant in ``log_hyper_evidence`` and ``n_hyperparams``.

    .. math::

        \ln \mathcal{Z}_{\mathrm{hyper}} = \ln Z(d \mid \hat{\phi}) + \ln p(\hat{\phi})
        + \frac{d_\phi}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_\phi.
    """
    ds = _as_dataset(dataset)
    key = jax.random.PRNGKey(0) if rng_key is None else rng_key
    zm = _validate_field_kind(field_kind) == "log_gaussian"
    build_fn, prior_fn, _, phi0, cache_tag = _kernel_builders_from_spec(
        kernel, zero_mode=zm, hyperprior_override=hyperprior
    )
    label = kernel if isinstance(kernel, str) else type(kernel).__name__
    candidate = _KernelCandidate(
        label=label,
        cache_tag=cache_tag,
        build_kernel_fn=build_fn,
        prior_fn=prior_fn,
        phi0=phi0,
    )
    cfg = _GPSetupConfig(
        field_kind=field_kind,
        extra_production=extra_production,
        optimize_spike=optimize_spike,
        spike_priors=spike_priors,
        spike_log_fluence_prior=spike_log_fluence_prior,
        cbm_prior_sd=cbm_prior_sd,
        prehistory_kernel=prehistory_kernel,
        include_field_initial_cov=bool(include_field_initial_cov),
        multi_start=multi_start,
        n_grid=n_grid,
        pad_years=pad_years,
        offset_mode=offset_mode,
        q_std=q_std,
    )
    sub_cbm = _resolve_subspace_cbm(cbm, cfg, optimize_cbm=optimize_cbm)
    if sub_cbm is not None:
        spec_opt, lin_op0 = _build_cbm_opt_spec(sub_cbm, ds, cfg, candidate, key)
        return _optimize_single_kernel_with_cbm(spec_opt, lin_op0)
    if optimize_cbm:
        warnings.warn(
            "optimize_cbm=True requires a SubspaceCBM; proceeding with fixed CBM.",
            UserWarning,
            stacklevel=2,
        )
    setup = _prepare_gp_kernel_setup(cbm, ds, cfg)
    return _optimize_single_kernel_precomputed(setup, cfg, candidate, key)


class KernelSelectionResult(zdx.Base):
    """Ranked empirical-Bayes GP kernel comparison from :func:`select_gp_kernel`."""

    best_name: str = eqx.field(static=True)
    best_result: OptimizedKernelResult
    best_kernel: SpectralKernel
    best_model: RadiocarbonModel
    rankings: tuple[OptimizedKernelResult, ...]
    names: tuple[str, ...] = eqx.field(static=True)
    log_hyper_evidences: jax.Array
    log_evidences: jax.Array
    delta_log_evidence: jax.Array
    model_weights: jax.Array
    aics: jax.Array
    bics: jax.Array
    gammas: jax.Array
    posterior_latents: jax.Array
    posterior_q: jax.Array
    posterior_spectrum: jax.Array
    t_grid: jax.Array
    error_scale_global: float = eqx.field(static=True)
    error_scale_by_series: dict[str, float] = eqx.field(static=True)

    def get_candidate(self, name: str) -> OptimizedKernelResult:
        """Retrieve a specific candidate's :class:`OptimizedKernelResult` by name."""
        for r in self.rankings:
            if r.name == name:
                return r
        raise KeyError(f"Candidate {name!r} not in {self.names}.")

    def format_table(self) -> str:
        """Format a publication-ready Bayesian kernel comparison summary table."""
        header = (
            f"{'Rank':<4} {'Kernel':<22} {'d':>2} {'ln Z(phi)':>11} "
            f"{'ln Z_hyper':>11} {'dlnZ':>8} {'Weight':>8} {'gamma':>7} {'BIC':>10}"
        )
        sep = "-" * len(header)
        lines = [header, sep]
        for idx, r in enumerate(self.rankings):
            d_lnz = float(self.delta_log_evidence[idx])
            w_k = float(self.model_weights[idx])
            lines.append(
                f"{idx + 1:<4d} {r.name:<22} {r.n_hyperparams:>2d} "
                f"{float(r.log_evidence):>11.2f} {float(r.log_hyper_evidence):>11.2f} "
                f"{d_lnz:>+8.2f} {w_k:>8.3f} {float(r.gamma):>7.2f} {float(r.bic):>10.2f}"
            )
        lines.append(sep)
        hp_str = ", ".join(
            f"{k}={v:.3g}" for k, v in self.best_result.hyperparameters.items()
        )
        lines.append(f"Selected kernel : {self.best_name} ({hp_str})")
        lines.append(f"MacKay s_error  : {self.error_scale_global:.3f}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_table()


def _select_gp_kernels_with_cbm(
    cand_items: list[tuple[str, str | SpectralKernel]],
    base_spec: _CBMKernelOptSpec,
    lin_op0: LinearizedDCTOperator,
    hyperprior: Callable[[jax.Array], jax.Array] | None,
    hyperpriors: Mapping[str, Callable[[jax.Array], jax.Array]] | None,
) -> tuple[list[OptimizedKernelResult], jax.Array, jax.Array]:
    """Optimize and rank candidate GP kernels jointly with ``SubspaceCBM.alpha``."""
    subkeys = jax.random.split(base_spec.rng_key, len(cand_items) + 2)
    ref_spec = base_spec._replace(multi_start=1, rng_key=subkeys[-2])
    ref_res = _optimize_single_kernel_with_cbm(ref_spec, lin_op0, recenter_threshold=1e9)
    alpha_ref_shared = ref_res.alpha_opt
    assert alpha_ref_shared is not None
    cbm_ref_shared = _cbm_with_alpha(base_spec.cbm, alpha_ref_shared)
    lin_op_shared = build_linearized_dct_operator(
        cbm_ref_shared,
        base_spec.ds,
        t_start=lin_op0.t_start,
        t_end=lin_op0.t_end,
        n_grid=lin_op0.n_grid,
        q_std=base_spec.q_std,
    )
    spike_ref_shared, _ = _extract_spike_from_extra(ref_res.fit.model.production)
    results: list[OptimizedKernelResult] = []
    for idx, (label, spec_item) in enumerate(cand_items):
        hp_override = (
            hyperpriors[label]
            if hyperpriors is not None and label in hyperpriors
            else hyperprior
        )
        try:
            build_fn, prior_fn, _, phi0, _ = _kernel_builders_from_spec(
                spec_item, zero_mode=False, hyperprior_override=hp_override
            )
        except TypeError as exc:
            raise TypeError(
                f"Candidate {label!r} must be a str or SpectralKernel, got {type(spec_item)!r}."
            ) from exc
        cand_spec = base_spec._replace(
            label=label,
            build_kernel_fn=build_fn,
            prior_fn=prior_fn,
            phi0=phi0,
            rng_key=subkeys[idx],
        )
        results.append(
            _optimize_single_kernel_with_cbm(
                cand_spec,
                lin_op_shared,
                alpha_init=alpha_ref_shared,
                spike_init_term=spike_ref_shared,
            )
        )
    return results, lin_op_shared.t_grid, subkeys[-1]


def select_gp_kernel(
    cbm: CarbonBoxModel,
    dataset: Dataset | TreeRingSeries,
    candidates: Sequence[str | SpectralKernel] | Mapping[str, str | SpectralKernel] | None = None,
    *,
    field_kind: Literal["gaussian", "log_gaussian"] = "gaussian",
    extra_production: ProductionTerm | None = None,
    optimize_spike: bool = False,
    optimize_cbm: bool = False,
    cbm_prior_sd: float = 1.0,
    spike_priors: Mapping[str, Any] | None = None,
    hyperprior: Callable[[jax.Array], jax.Array] | None = None,
    hyperpriors: Mapping[str, Callable[[jax.Array], jax.Array]] | None = None,
    spike_log_fluence_prior: tuple[float, float] = DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    prehistory_kernel: Any | None = None,
    include_field_initial_cov: bool = True,
    multi_start: int = 3,
    n_grid: int = 128,
    pad_years: float = 15.0,
    n_posterior_samples: int = 200,
    offset_mode: Literal["hierarchical", "none"] = "hierarchical",
    q_std: float = DEFAULT_Q_STD,
    rng_key: jax.Array | None = None,
) -> KernelSelectionResult:
    """Optimize and rank candidate GP spectral families via Bayesian model evidence.

    By default compares all eight canonical IFT / GP spectral families:
    ``("matern12", "matern32", "matern52", "squared_exp", "continuous_matern",
    "sho_solar", "matern32_plus_solar", "correlated_field")``, sharing a single precomputed
    :class:`DCTResponseOperator` across all candidate models without recomputing response matrices.
    When ``optimize_spike=True`` and ``extra_production`` contains a :class:`MiyakeSpike`,
    first profiles ``(t_start, duration, fluence)`` on top of a marginalized reference
    :class:`GaussianField` using ``spike_priors`` before ranking all candidate kernels.
    When ``optimize_cbm=True`` and ``cbm`` is a :class:`SubspaceCBM`, jointly optimizes
    ``cbm.alpha`` under ``N(0, cbm_prior_sd^2 I)`` alongside each candidate kernel's
    hyperparameters (and spike parameters) and includes the ``cbm.alpha`` prior and
    Laplace Occam determinant in ``log_hyper_evidence`` and ``n_hyperparams``.
    """
    ds = _as_dataset(dataset)
    key = jax.random.PRNGKey(0) if rng_key is None else rng_key
    zm = _validate_field_kind(field_kind) == "log_gaussian"

    if candidates is None:
        cand_items: list[tuple[str, str | SpectralKernel]] = [
            (k, k) for k in DEFAULT_CANDIDATE_KERNELS
        ]
    elif isinstance(candidates, Mapping):
        cand_items = list(candidates.items())
    else:
        cand_items = [
            (c if isinstance(c, str) else type(c).__name__, c) for c in candidates
        ]
    if not cand_items:
        raise ValueError("candidates must contain at least one kernel.")

    cfg = _GPSetupConfig(
        field_kind=field_kind,
        extra_production=extra_production,
        optimize_spike=optimize_spike,
        spike_priors=spike_priors,
        spike_log_fluence_prior=spike_log_fluence_prior,
        cbm_prior_sd=cbm_prior_sd,
        prehistory_kernel=prehistory_kernel,
        include_field_initial_cov=bool(include_field_initial_cov),
        multi_start=multi_start,
        n_grid=n_grid,
        pad_years=pad_years,
        offset_mode=offset_mode,
        q_std=q_std,
    )
    sub_cbm = _resolve_subspace_cbm(cbm, cfg, optimize_cbm=optimize_cbm)
    if sub_cbm is not None:
        ref_build, ref_prior, _, ref_phi0, ref_tag = _kernel_builders_from_spec(
            "matern32", zero_mode=False
        )
        ref_candidate = _KernelCandidate(
            label="_ref_matern32",
            cache_tag=ref_tag,
            build_kernel_fn=ref_build,
            prior_fn=ref_prior,
            phi0=ref_phi0,
        )
        base_spec, lin_op0 = _build_cbm_opt_spec(sub_cbm, ds, cfg, ref_candidate, key)
        results, t_grid_out, sample_key = _select_gp_kernels_with_cbm(
            cand_items, base_spec, lin_op0, hyperprior, hyperpriors
        )
    else:
        if optimize_cbm:
            warnings.warn(
                "optimize_cbm=True requires a SubspaceCBM; proceeding with fixed CBM.",
                UserWarning,
                stacklevel=2,
            )
        subkeys = jax.random.split(key, len(cand_items) + 1)
        sample_key = subkeys[-1]
        setup = _prepare_gp_kernel_setup(cbm, ds, cfg)
        t_grid_out = setup.op.t_grid
        results = []
        for idx, (label, spec_item) in enumerate(cand_items):
            hp_override = (
                hyperpriors[label]
                if hyperpriors is not None and label in hyperpriors
                else hyperprior
            )
            try:
                build_fn, prior_fn, _, phi0, cache_tag = _kernel_builders_from_spec(
                    spec_item, zero_mode=zm, hyperprior_override=hp_override
                )
            except TypeError as exc:
                raise TypeError(
                    f"Candidate {label!r} must be a str or SpectralKernel, got {type(spec_item)!r}."
                ) from exc
            cand = _KernelCandidate(
                label=label,
                cache_tag=cache_tag,
                build_kernel_fn=build_fn,
                prior_fn=prior_fn,
                phi0=phi0,
            )
            results.append(_optimize_single_kernel_precomputed(setup, cfg, cand, subkeys[idx]))

    ranked = tuple(
        sorted(
            results,
            key=lambda r: (float(r.log_hyper_evidence), float(r.log_evidence)),
            reverse=True,
        )
    )
    best = ranked[0]
    ln_hyper_arr = jnp.array([r.log_hyper_evidence for r in ranked], dtype=jnp.float64)
    ln_ev_arr = jnp.array([r.log_evidence for r in ranked], dtype=jnp.float64)
    finite_mask = jnp.isfinite(ln_hyper_arr)
    delta_lnz = jnp.where(
        jnp.isfinite(ln_hyper_arr[0]),
        ln_hyper_arr - ln_hyper_arr[0],
        jnp.full_like(ln_hyper_arr, jnp.nan),
    )
    weights = jnp.where(
        jnp.any(finite_mask),
        jax.nn.softmax(jnp.where(finite_mask, ln_hyper_arr, -jnp.inf)),
        jnp.full_like(ln_hyper_arr, jnp.nan),
    )
    aics = jnp.array([r.aic for r in ranked], dtype=jnp.float64)
    bics = jnp.array([r.bic for r in ranked], dtype=jnp.float64)
    gammas = jnp.array([r.gamma for r in ranked], dtype=jnp.float64)

    draws = laplace_samples(
        best.fit,
        ds,
        n_samples=n_posterior_samples,
        rng_key=sample_key,
        offset_mode=offset_mode,
        prehistory_kernel=prehistory_kernel,
    )
    s_glob = float(
        error_scale(
            best.fit,
            ds,
            by_series=False,
            offset_mode=offset_mode,
            prehistory_kernel=prehistory_kernel,
        )
    )
    if len(set(ds.series_names)) == ds.n_series:
        s_by_ser_res = error_scale(
            best.fit,
            ds,
            by_series=True,
            offset_mode=offset_mode,
            prehistory_kernel=prehistory_kernel,
        )
        assert isinstance(s_by_ser_res, dict)
        s_by_ser = s_by_ser_res
    else:
        s_by_ser = {
            f"{s.name}#{idx_s}": s_glob for idx_s, s in enumerate(ds.series)
        }

    best_field, _, _ = _extract_field_and_extras(best.fit.model.production)
    post_spec = best_field.power_spectrum()

    return KernelSelectionResult(
        best_name=best.name,
        best_result=best,
        best_kernel=best.kernel,
        best_model=best.fit.model,
        rankings=ranked,
        names=tuple(r.name for r in ranked),
        log_hyper_evidences=ln_hyper_arr,
        log_evidences=ln_ev_arr,
        delta_log_evidence=delta_lnz,
        model_weights=weights,
        aics=aics,
        bics=bics,
        gammas=gammas,
        posterior_latents=draws["latents"],
        posterior_q=draws["q"],
        posterior_spectrum=post_spec,
        t_grid=t_grid_out,
        error_scale_global=s_glob,
        error_scale_by_series=s_by_ser,
    )
