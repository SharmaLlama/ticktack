"""The pre-computed link from a production history to tree-ring measurements.

Working out once how each cosine wave of production shows up in each sample lets later
fits reuse the answer instead of running the carbon box model again.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
import zodiax as zdx

from .._utils import _concrete
from ..cbm import CarbonBoxModel, SubspaceCBM
from ..constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
from ..data import Dataset, TreeRingSeries
from ..solvers import _modal_decomposition, van_loan_foh_blocks
from .kernels import _dct2_ortho_matrix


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
