"""Choosing the smoothness prior from the data.

``optimize_gp_kernel`` tunes the settings of one kernel, and ``select_gp_kernel``
ranks several candidate kernels against each other.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any, Literal, NamedTuple
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import optimistix as optx
from scipy.optimize import minimize as _scipy_minimize
import zodiax as zdx

from .._utils import _safe_psd_root
from ..cbm import CarbonBoxModel
from ..constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
from ..data import Dataset, TreeRingSeries
from ..linear import LinearMarginal, hierarchical_offset_design
from ..model import RadiocarbonModel
from ..production import MiyakeSpike, ProductionSum, ProductionTerm, SteadyProduction
from ..solvers import ExactLinearSolver
from .evidence import (
    _GPSetupConfig,
    _WhitenedGPBlocks,
    _validate_field_kind,
    _whiten_gp_operator_blocks,
    error_scale,
    laplace_samples,
)
from .field_classes import GaussianField, LogGaussianField
from .fitting import (
    IFTFieldFitResult,
    _build_field_cov_columns,
    _eval_extra_terms_d14c,
    _extract_field_and_extras,
    _parse_spike_priors,
    _resolve_prehistory_root_y0,
    _spike_to_unconstrained,
    _whiten_vec_and_mat_qr,
    fit_ift_field,
)
from .kernels import (
    DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    CorrelatedFieldSpectrum,
    MaternSpectrum,
    QuasiPeriodicSpectrum,
    SpectralKernel,
    SquaredExpSpectrum,
    _check_positive_concrete,
    _field_omega_bounds,
    _log_gaussian_variance_scale,
    _normal_logpdf,
    _safe_exp_hyper,
    _safe_sqrt,
    _spectral_kernel_quad_weights,
    dct2,
    dct_knot_variance,
    idct2,
)
from .operators import (
    DCTResponseOperator,
    LinearizedDCTOperator,
    _as_dataset,
    _cbm_with_alpha,
    _is_subspace_cbm,
    _subspace_n_modes,
    build_dct_response_operator,
    build_linearized_dct_operator,
)


class _KernelCandidate(NamedTuple):
    """Compiled spectral kernel builder, hyperprior, initial vector, and cache tag."""

    label: str
    cache_tag: str
    build_kernel_fn: Callable[[jax.Array], SpectralKernel]
    prior_fn: Callable[[jax.Array], jax.Array]
    phi0: jax.Array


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
