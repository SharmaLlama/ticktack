"""How well a fit explains the data.

The Bayesian evidence (a score for comparing priors), random plausible histories drawn
around the best fit, a check on whether quoted laboratory errors are too small, and a
grid of evidence over kernel settings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
import warnings

if TYPE_CHECKING:
    from tinygp import kernels as tgk

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.typing import ArrayLike
import numpy as np
import numpyro.distributions as dist
import optimistix as optx
from scipy.linalg import solve_triangular as _scipy_solve_triangular
import zodiax as zdx

from .._utils import _safe_psd_root
from ..cbm import CarbonBoxModel
from ..constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
from ..data import Dataset, TreeRingSeries
from ..linear import (
    _solve_complex_resolvents,
    posterior as _linear_posterior_std,
    whiten_qr,
)
from ..model import RadiocarbonModel
from ..production import ProductionSum, ProductionTerm
from ..solvers import ExactLinearSolver, _modal_decomposition
from .field_classes import GaussianField, LogGaussianField
from .fitting import (
    IFTFieldFitResult,
    _FieldNuisanceConfig,
    _build_offset_whitening,
    _eval_extra_terms_d14c,
    _extract_field_and_extras,
    _prepare_fitted_field,
    _prepare_whitened_field,
    _resolve_prehistory_root_y0,
    _whiten_vec_and_mat_qr,
    fit_ift_field,
)
from .kernels import (
    DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    MaternSpectrum,
    SpectralKernel,
    _check_positive_concrete,
    _field_omega_bounds,
    _safe_exp_hyper,
    _safe_sqrt,
    _spectral_kernel_quad_weights,
    _spectral_quad_grid,
    field_spectrum,
)
from .operators import DCTResponseOperator, _as_dataset, build_dct_response_operator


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


def _validate_field_kind(field_kind: str) -> Literal["gaussian", "log_gaussian"]:
    """Validate ``field_kind`` once at public GP sweep entry points."""
    if field_kind not in ("gaussian", "log_gaussian"):
        raise ValueError(
            f"field_kind must be 'gaussian' or 'log_gaussian', got {field_kind!r}."
        )
    return field_kind  # type: ignore[return-value]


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
