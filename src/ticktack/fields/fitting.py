"""Fitting a production history to tree-ring data.

``fit_ift_field`` finds the most probable history given the data, allowing for
laboratory offsets and, optionally, a sharp Miyake-event spike. ``predict_field_d14c``
turns a history back into radiocarbon values.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from tinygp import kernels as tgk

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.typing import ArrayLike
import numpyro.distributions as dist
import optimistix as optx
import zodiax as zdx

from ..cbm import CarbonBoxModel
from ..constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
from ..data import Dataset, TreeRingSeries
from ..linear import (
    hierarchical_offset_design,
    posterior as _linear_posterior_std,
    stationary_cbm_gp_cov,
    whiten_qr,
)
from ..model import RadiocarbonModel, _require_hemisphere_for_t_fine
from ..production import MiyakeSpike, ProductionSum, ProductionTerm, SteadyProduction
from ..solvers import ExactLinearSolver, _modal_decomposition, _require_fixed_matrix
from .field_classes import GaussianField, _FieldBase
from .kernels import (
    DEFAULT_SPIKE_LOG_DURATION_PRIOR,
    DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    SpectralKernel,
    _field_omega_bounds,
    _normal_logpdf,
    _safe_sqrt,
    stationary_cbm_spectral_cov,
)
from .operators import (
    DCTResponseOperator,
    LinearizedDCTOperator,
    _as_dataset,
    _compute_cbm_digest,
    _compute_dataset_digest,
    _compute_subspace_basis_digest,
    _compute_template_digest,
    _is_subspace_cbm,
    _pack_dataset_quadrature,
    build_dct_response_operator,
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


def _field_solver(solver: object) -> ExactLinearSolver:
    """The solver `predict_field_d14c` uses, refusing one whose matrix it would ignore."""
    _require_fixed_matrix(
        solver, "predict_field_d14c",
        "Use model.predict_d14c or predict_fine, which solve with your solver.")
    return solver if isinstance(solver, ExactLinearSolver) else ExactLinearSolver()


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

    solver = _field_solver(model.solver)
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
    _require_fixed_matrix(
        model.solver, "A field fit, its evidence or its samples",
        "Use a solver without matrix_A_fn, or give the field its latent values and use "
        "joint_log_likelihood.")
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
