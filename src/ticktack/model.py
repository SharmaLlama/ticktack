"""Top-level ``RadiocarbonModel`` integrating CBM, production, and solver.

:class:`RadiocarbonModel` is the central user-facing ``zodiax.Base`` PyTree,
wrapping a :class:`~ticktack.cbm.CarbonBoxModel`, a
:class:`~ticktack.production.ProductionTerm`, and an
:class:`~ticktack.solvers.AbstractSolver`, exposing:

* ``steady_state()`` / ``reference_specific_activity()``: closed-form
  pre-industrial steady-state ``14C`` inventory and single global
  tropospheric reference specific activity (preserving the ``~4.38‰``
  NH–SH gradient).
* ``predict_d14c(dataset_or_series, ...)``: seasonal-window-binned
  ``Delta14C`` (‰) for a :class:`~ticktack.data.TreeRingSeries` or a
  :class:`~ticktack.data.Dataset`, routing each series to its hemisphere's
  tropospheric box and optionally concatenating the per-series arrays.
* ``predict_fine(t_eval, ...)``: ``Delta14C`` on a continuous time grid.
* ``impulse_response(t_lag, ...)`` / ``transfer_function(omegas, ...)``:\
  system identification helpers.
* Explicit fluence reporting helpers: ``fluence_atoms_cm2(fluence)`` and
  ``fluence_q0_years(fluence, ...)``.

All methods are differentiable via JAX and are designed to be ``jit``-compiled
through ``zodiax`` / ``equinox`` ``filter_jit``.
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import zodiax as zdx

from .cbm import CarbonBoxModel
from .constants import (
    ALPHA_ATOMS_CM2_S_TO_KG_YR,
    DEFAULT_Q_STD,
    SECONDS_PER_JULIAN_YEAR,
)
from .data import Dataset, TreeRingSeries
from .error_model import ErrorModel
from .production import ProductionTerm
from .solvers import (
    AbstractSolver,
    ExactLinearSolver,
    ModaxSolver,
    _cbm_has_nonautonomous_masses,
    _delta_y_to_d14c,
    _require_fixed_matrix,
)

__all__ = [
    "RadiocarbonModel",
]

_ALLOWED_HEMISPHERES = ("north", "south")


def _require_hemisphere(hemisphere: object, *, caller: str, needed_for: str) -> str:
    """Return ``hemisphere`` if it is ``"north"`` or ``"south"``; otherwise raise ``ValueError``.

    ticktack never assumes a hemisphere: v1.1.0 routed southern series to the northern box because
    the hemisphere was defaulted silently.  The caller must state it (for a series, its own
    ``TreeRingSeries.hemisphere``).
    """
    if hemisphere not in _ALLOWED_HEMISPHERES:
        raise ValueError(
            f"{caller}: hemisphere={hemisphere!r} is missing or invalid, but it is needed to "
            f"{needed_for}. Allowed values are 'north' or 'south'. Pass hemisphere=... "
            "explicitly, e.g. the hemisphere of the series being predicted "
            "(series.hemisphere); ticktack does not assume one."
        )
    return str(hemisphere)


def _require_hemisphere_for_t_fine(
    caller: str, t_fine: object, hemisphere: object, *, box: object = None, active: bool = True
) -> None:
    """Require ``hemisphere`` when ``t_fine`` trajectories need a box and no ``box`` is given."""
    if active and t_fine is not None and box is None:
        _require_hemisphere(
            hemisphere, caller=caller, needed_for="choose the box for the t_fine trajectories"
        )


class RadiocarbonModel(zdx.Base):
    """Immutable ``zodiax`` top-level radiocarbon model.

    Wraps a :class:`~ticktack.cbm.CarbonBoxModel` (CBM), a
    :class:`~ticktack.production.ProductionTerm`, and an
    :class:`~ticktack.solvers.AbstractSolver` into a unified differentiable
    PyTree supporting ``zodiax`` string-path parameter addressing:

    .. code-block:: python

        model = RadiocarbonModel(cbm, production, solver)
        t_start = model.get("production.spike.t_start")     # read leaf
        model2  = model.set("production.spike.t_start", 774.6)  # update

    Parameters
    ----------
    cbm : CarbonBoxModel
        Carbon box model (e.g. :class:`~ticktack.cbm.FixedCBM`,
        :class:`~ticktack.cbm.BalancedCBM`, or :class:`~ticktack.cbm.EffectiveCBM`).
    production : ProductionTerm
        Cosmic-ray production model (e.g.
        :class:`~ticktack.production.ProductionSum`,
        :class:`~ticktack.production.MiyakeSpike`).
    solver : AbstractSolver
        ODE or exact matrix-exponential solver.  Defaults to
        :class:`~ticktack.solvers.ExactLinearSolver`.
    q_std : float
        Pre-industrial reference production rate (``atoms cm^-2 s^-1``;
        default ``1.76``).
    alpha_unit : float
        Conversion factor from ``atoms cm^-2 s^-1`` to ``kg yr^-1``
        (default CODATA value from :mod:`~ticktack.constants`).
    error_model : ErrorModel, optional
        Extra scatter, offsets and Student-t errors used by the likelihoods. If
        omitted, only the quoted errors and the configured offsets apply.
    """

    cbm: CarbonBoxModel
    production: ProductionTerm
    solver: AbstractSolver
    q_std: jax.Array
    alpha_unit: jax.Array
    error_model: ErrorModel | None

    def __init__(
        self,
        cbm: CarbonBoxModel,
        production: ProductionTerm,
        solver: AbstractSolver | None = None,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
        alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR,
        error_model: ErrorModel | None = None,
    ) -> None:
        if not isinstance(cbm, CarbonBoxModel):
            raise TypeError(f"cbm must be a CarbonBoxModel, got {type(cbm)!r}.")
        if not isinstance(production, ProductionTerm):
            raise TypeError(f"production must be a ProductionTerm, got {type(production)!r}.")
        if solver is None:
            solver = ExactLinearSolver()
        if not isinstance(solver, AbstractSolver):
            raise TypeError(f"solver must be an AbstractSolver, got {type(solver)!r}.")
        if error_model is not None and not isinstance(error_model, ErrorModel):
            raise TypeError(f"error_model must be an ErrorModel, got {type(error_model)!r}.")
        self.error_model = error_model
        self.cbm = cbm
        self.production = production
        self.solver = solver
        self.q_std = jnp.asarray(q_std, dtype=jnp.float64).reshape(())
        self.alpha_unit = jnp.asarray(alpha_unit, dtype=jnp.float64).reshape(())

    # ------------------------------------------------------------------
    # Steady-state helpers
    # ------------------------------------------------------------------

    def steady_state(self) -> jax.Array:
        """Pre-industrial steady-state ``14C`` inventory vector ``y_ss`` (``kg``).

        Returns
        -------
        jax.Array
            Shape ``(n_boxes,)`` ``float64`` steady-state ``14C`` masses in ``kg``.
        """
        return self.cbm.steady_state_c14(q_std=self.q_std, alpha_unit=self.alpha_unit)

    def reference_specific_activity(self) -> jax.Array:
        """Single global tropospheric reference specific activity ``R_ref`` (``kg GtC^-1``).

        Computed as the mass-weighted mean of steady-state ``14C / carbon`` over
        all tropospheric boxes, so a **single** ``R_ref`` is used for both NH and
        SH, preserving the ``~4.38‰`` inter-hemispheric gradient in
        ``Delta14C`` rather than normalising each hemisphere to ``0‰``.

        Returns
        -------
        jax.Array
            Scalar ``float64`` reference specific activity in ``kg GtC^-1``.
        """
        return self.cbm.reference_specific_activity(q_std=self.q_std, alpha_unit=self.alpha_unit)

    # ------------------------------------------------------------------
    # Prediction on Dataset / TreeRingSeries
    # ------------------------------------------------------------------

    def _box_index_for_series(self, series: TreeRingSeries) -> int:
        """Return the box index to project onto for a given series.

        Delegates to :meth:`~ticktack.cbm.CarbonBoxModel.box_index` with the
        series hemisphere so that CBMs with duplicate box names (e.g. two
        ``"Troposphere"`` boxes in Brehm21) route each series to the correct
        hemisphere's box rather than always returning the first match.
        """
        # Use CBM's own box_index to handle duplicate names with hemisphere routing
        try:
            return self.cbm.box_index(series.box_name, hemisphere=series.hemisphere)
        except (ValueError, AttributeError, KeyError):
            pass
        # Fallback: first tropospheric box for the hemisphere
        try:
            return self.cbm.box_index("Troposphere", hemisphere=series.hemisphere)
        except (ValueError, AttributeError, KeyError):
            pass
        trop_idx = self.cbm.topology.trop_box_indices
        return int(trop_idx[0]) if len(trop_idx) > 0 else 0

    def predict_d14c(
        self,
        dataset_or_series: Dataset | TreeRingSeries,
        *,
        offsets: jax.Array | None = None,
        concat: bool = True,
        delta_global: ArrayLike = 0.0,
    ) -> jax.Array | tuple[jax.Array, ...]:
        """Predict seasonal-window-binned ``Delta14C`` (‰).

        Routes each :class:`~ticktack.data.TreeRingSeries` to its hemisphere's
        tropospheric box. When ``offsets`` is provided, it is added per series.

        Parameters
        ----------
        dataset_or_series : Dataset or TreeRingSeries
            Observational data with precomputed seasonal windows.
        offsets : jax.Array, optional
            Per-series scalar baseline offsets of shape ``(S,)`` (‰) added to
            the predicted ``Delta14C``.  Pass ``None`` (default) for zero offsets.
        concat : bool
            When ``True`` (default) and input is a :class:`~ticktack.data.Dataset`,
            return a flat ``(N_tot,)`` array.  When ``False``, return a tuple of
            per-series ``(N_r_s,)`` arrays.
        delta_global : float or jax.Array
            Global Holocene ambient offset ``Delta_global`` (‰).  Applied
            uniformly across all series before ``offsets``.

        Returns
        -------
        jax.Array or tuple of jax.Array
            Predicted ``Delta14C`` (‰).  Shape ``(N_r,)`` for a single
            :class:`~ticktack.data.TreeRingSeries`; ``(N_tot,)`` or tuple for
            a :class:`~ticktack.data.Dataset`.
        """
        if isinstance(dataset_or_series, TreeRingSeries):
            series = dataset_or_series
            box_idx = self._box_index_for_series(series)
            delta_lab = (
                jnp.asarray(offsets, dtype=jnp.float64).reshape(-1)[0]
                if offsets is not None
                else 0.0
            )
            return self.solver.predict_d14c(
                self.cbm,
                self.production,
                series.sub_t_starts,
                series.sub_t_ends,
                sub_weights=series.sub_weights,
                box_indices=box_idx,
                q_std=self.q_std,
                alpha_unit=self.alpha_unit,
                delta_global=delta_global,
                delta_lab=delta_lab,
            )

        # Dataset: single vectorized solver pass for ExactLinearSolver / DiffraxSolver
        dataset = dataset_or_series
        if dataset.n_series == 0:
            return jnp.zeros((0,), dtype=jnp.float64) if concat else ()

        if not isinstance(self.solver, ModaxSolver):
            all_ts, all_te, all_w = dataset.padded_subwindows()
            box_indices_flat = jnp.array(
                [
                    self._box_index_for_series(s)
                    for s in dataset.series
                    for _ in range(s.n_obs)
                ],
                dtype=jnp.int32,
            )
            delta_lab_flat: ArrayLike
            if offsets is not None:
                off_arr = jnp.asarray(offsets, dtype=jnp.float64).reshape(-1)
                delta_lab_flat = off_arr[dataset.series_indices]
            else:
                delta_lab_flat = 0.0

            use_cache = not self.solver._uses_time_varying_masses(self.cbm)
            shared = dataset._shared_subwindows() if use_cache else None
            if shared is not None:
                uniq_a, uniq_b, inv_idx = shared
                dy_uniq = self.solver.solve_delta_binned(
                    self.cbm,
                    self.production,
                    jnp.asarray(uniq_a, dtype=jnp.float64),
                    jnp.asarray(uniq_b, dtype=jnp.float64),
                    q_std=self.q_std,
                    alpha_unit=self.alpha_unit,
                )
                n_tot, m_max = all_w.shape
                w_norm = all_w / jnp.sum(all_w, axis=-1, keepdims=True)
                dy_sub = dy_uniq[jnp.asarray(inv_idx, dtype=jnp.int32)].reshape(
                    n_tot, m_max, -1
                )
                dy_binned = jnp.sum(w_norm[:, :, None] * dy_sub, axis=1)
                pred_flat = _delta_y_to_d14c(
                    self.cbm,
                    dy_binned,
                    box_indices=box_indices_flat,
                    q_std=self.q_std,
                    alpha_unit=self.alpha_unit,
                    delta_global=delta_global,
                    delta_lab=delta_lab_flat,
                )
            else:
                pred_flat = self.solver.predict_d14c(
                    self.cbm,
                    self.production,
                    all_ts,
                    all_te,
                    sub_weights=all_w,
                    box_indices=box_indices_flat,
                    q_std=self.q_std,
                    alpha_unit=self.alpha_unit,
                    delta_global=delta_global,
                    delta_lab=delta_lab_flat,
                )
            if concat:
                return pred_flat
            slices: list[jax.Array] = []
            cursor = 0
            for s in dataset.series:
                slices.append(pred_flat[cursor : cursor + s.n_obs])
                cursor += s.n_obs
            return tuple(slices)

        off_modax = (
            jnp.asarray(offsets, dtype=jnp.float64).reshape(-1)
            if offsets is not None
            else None
        )
        per_series: list[jax.Array] = []
        for s_idx, series in enumerate(dataset.series):
            box_idx = self._box_index_for_series(series)
            delta_lab = (
                off_modax[min(s_idx, off_modax.shape[0] - 1)]
                if off_modax is not None
                else 0.0
            )
            pred_s = self.solver.predict_d14c(
                self.cbm,
                self.production,
                series.sub_t_starts,
                series.sub_t_ends,
                sub_weights=series.sub_weights,
                box_indices=box_idx,
                q_std=self.q_std,
                alpha_unit=self.alpha_unit,
                delta_global=delta_global,
                delta_lab=delta_lab,
            )
            per_series.append(pred_s)

        if concat:
            return jnp.concatenate(per_series, axis=0)
        return tuple(per_series)

    def predict_fine(
        self,
        t_eval: ArrayLike,
        *,
        box: int | None = None,
        hemisphere: Literal["north", "south"],
    ) -> jax.Array:
        """Predict ``Delta14C`` (‰) on a continuous time grid ``t_eval``.

        Parameters
        ----------
        t_eval : array-like
            Continuous time grid in astronomical CE years.
        box : int, optional
            Box index to project onto.  When ``None``, uses the first
            tropospheric box for the given ``hemisphere``.
        hemisphere : {"north", "south"}
            Hemisphere for box selection when ``box`` is ``None``.

        Returns
        -------
        jax.Array
            Shape ``(len(t_eval),)`` predicted ``Delta14C`` (‰).
        """
        t_arr = jnp.asarray(t_eval, dtype=jnp.float64)
        box_idx = self._resolve_box(box, hemisphere)
        y_traj = self.solver.solve_trajectory(
            self.cbm,
            self.production,
            t_arr,
            q_std=self.q_std,
            alpha_unit=self.alpha_unit,
        )  # (N_t, n_boxes)
        y_box = y_traj[:, box_idx]  # (N_t,)
        if getattr(self.solver, "has_time_varying_masses", False) or _cbm_has_nonautonomous_masses(
            self.cbm
        ):
            r_ref = self.reference_specific_activity()
            t_1d = jnp.atleast_1d(t_arr).reshape(-1)
            masses_fn = getattr(self.solver, "_masses_at", None)
            if masses_fn is not None:
                m_traj = jax.vmap(lambda ti: masses_fn(self.cbm, ti))(t_1d)
            else:
                m_traj = jax.vmap(self.cbm.reservoir_masses_at)(t_1d)
            return 1000.0 * (y_box / (r_ref * m_traj[:, box_idx]) - 1.0)
        y_ss = self.steady_state()  # (n_boxes,)
        trop_idx = jnp.asarray(self.cbm.topology.trop_box_indices, dtype=jnp.int32)
        y_trop_ss = jnp.sum(y_ss[trop_idx])
        m_rel = self.cbm.relative_reservoir_masses()
        m_box = m_rel[box_idx]
        return 1000.0 * (y_box / (y_trop_ss * m_box) - 1.0)

    def _resolve_box(
        self,
        box: int | None,
        hemisphere: Literal["north", "south"],
    ) -> int:
        """Resolve a box index by hemisphere when ``box`` is ``None``."""
        if box is not None:
            return int(box)
        hemisphere = _require_hemisphere(
            hemisphere,
            caller="RadiocarbonModel.predict_fine/impulse_response/transfer_function",
            needed_for="select the tropospheric box",
        )
        try:
            return self.cbm.box_index("Troposphere", hemisphere=hemisphere)
        except (ValueError, AttributeError, KeyError):
            pass
        topo = self.cbm.topology
        h = str(hemisphere)
        for i, (name, bh) in enumerate(zip(topo.box_names, topo.hemispheres)):
            if bh == h and "trop" in name.lower():
                return i
        # Fallback: first tropospheric box
        trop_idx = topo.trop_box_indices
        return int(trop_idx[0]) if len(trop_idx) > 0 else 0

    # ------------------------------------------------------------------
    # System identification
    # ------------------------------------------------------------------

    def impulse_response(
        self,
        t_lag: ArrayLike,
        *,
        box: int | None = None,
        hemisphere: Literal["north", "south"],
    ) -> jax.Array:
        """Tropospheric impulse response ``g_c(tau)`` = ``e_c^T exp(A tau) b`` (``yr^-1``).

        Parameters
        ----------
        t_lag : array-like
            Time lags ``tau >= 0`` (years).
        box : int, optional
            Box index.  Defaults to first tropospheric box for ``hemisphere``.
        hemisphere : {"north", "south"}
            Hemisphere for box selection.

        Returns
        -------
        jax.Array
            Shape ``(len(t_lag),)`` impulse response values.
        """
        _require_fixed_matrix(
            self.solver, "impulse_response", "Solve a short pulse with predict_fine instead.")
        A = self.cbm.matrix_A()
        b = self.cbm.production_vector()
        box_idx = self._resolve_box(box, hemisphere)
        tau_arr = jnp.asarray(t_lag, dtype=jnp.float64)

        def _g(tau: jax.Array) -> jax.Array:
            safe_tau = jnp.maximum(tau, 0.0)
            expm_At = jax.scipy.linalg.expm(A * safe_tau)
            return self.alpha_unit * expm_At[box_idx] @ b

        return jax.vmap(_g)(tau_arr.reshape(-1)).reshape(tau_arr.shape)

    def transfer_function(
        self,
        omegas: ArrayLike,
        *,
        box: int | None = None,
        hemisphere: Literal["north", "south"],
    ) -> jax.Array:
        """Complex tropospheric transfer function ``H_c(omega)`` = ``e_c^T (i omega I - A)^{-1} b``.

        Parameters
        ----------
        omegas : array-like
            Angular frequencies ``omega`` (``yr^-1 * 2 pi``).
        box : int, optional
            Box index.  Defaults to first tropospheric box for ``hemisphere``.
        hemisphere : {"north", "south"}
            Hemisphere for box selection.

        Returns
        -------
        jax.Array
            Complex ``float64`` array of shape ``(len(omegas),)`` with the
            Fourier transform of the causal impulse response.
        """
        _require_fixed_matrix(
            self.solver, "transfer_function",
            "A matrix that changes with time has no single transfer function.")
        A = self.cbm.matrix_A()
        b = self.cbm.production_vector()
        box_idx = self._resolve_box(box, hemisphere)
        w_arr = jnp.asarray(omegas, dtype=jnp.float64).reshape(-1)
        n = A.shape[0]
        eye_c = jnp.eye(n, dtype=jnp.complex128)
        A_c = A.astype(jnp.complex128)
        b_c = (self.alpha_unit * b).astype(jnp.complex128)

        def _h(w: jax.Array) -> jax.Array:
            z = jnp.linalg.solve(1j * w * eye_c - A_c, b_c)
            return z[box_idx]

        return jax.vmap(_h)(w_arr)

    # ------------------------------------------------------------------
    # Fluence reporting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def fluence_atoms_cm2(fluence: ArrayLike) -> jax.Array:
        """Convert ``MiyakeSpike.fluence`` (``atoms cm^-2 s^-1 * yr``) to ``atoms cm^-2``.

        ``MiyakeSpike.fluence`` stores the time-integrated excess production:
        ``integral delta_q(t) dt`` in units of ``atoms cm^-2 s^-1 * yr``.
        Multiplying by ``SECONDS_PER_JULIAN_YEAR`` converts to the total
        column fluence in ``atoms cm^-2``.

        Parameters
        ----------
        fluence : float or jax.Array
            :class:`~ticktack.production.MiyakeSpike` ``.fluence`` attribute
            value (``atoms cm^-2 s^-1 * yr``).

        Returns
        -------
        jax.Array
            Total fluence in ``atoms cm^-2``.
        """
        return jnp.asarray(fluence, dtype=jnp.float64) * SECONDS_PER_JULIAN_YEAR

    @staticmethod
    def fluence_q0_years(
        fluence: ArrayLike,
        *,
        q_std: ArrayLike = DEFAULT_Q_STD,
        baseline_d14c_permil: ArrayLike | None = None,
    ) -> jax.Array:
        """Express spike fluence as equivalent pre-industrial ``q_0`` years.

        Returns the spike fluence in units of equivalent pre-industrial
        production-rate-years:

        * **Pre-industrial** (``baseline_d14c_permil=None``):
          ``q0_pi_yr = fluence / q_std``
          (independent of Holocene ambient ``Delta14C``).
        * **Epoch-local** (``baseline_d14c_permil`` supplied):
          ``q0_local_yr = fluence / (q_std * (1 + Delta_0 / 1000))``
          (corrects for the ambient ``14C`` level at the event epoch, so
          the yield fraction is correctly normalized to the local ``R_ref``
          rather than the 1950 CE reference).

        Parameters
        ----------
        fluence : float or jax.Array
            :class:`~ticktack.production.MiyakeSpike` ``.fluence`` attribute
            (``atoms cm^-2 s^-1 * yr``).
        q_std : float
            Pre-industrial production rate (``atoms cm^-2 s^-1``; default ``1.76``).
        baseline_d14c_permil : float or jax.Array, optional
            Epoch-local ambient ``Delta14C_0`` in ‰ at the event time.
            When ``None``, the pre-industrial convention ``q0_pi = fluence / q_std``
            is returned.  When supplied, the epoch-local convention
            ``q0_local = fluence / (q_std * (1 + Delta_0 / 1000))`` is used.

        Returns
        -------
        jax.Array
            Scalar fluence in equivalent ``q_0`` years (pre-industrial or epoch-local).
        """
        fl = jnp.asarray(fluence, dtype=jnp.float64)
        qs = jnp.asarray(q_std, dtype=jnp.float64)
        if baseline_d14c_permil is None:
            return fl / qs
        d0 = jnp.asarray(baseline_d14c_permil, dtype=jnp.float64)
        return fl / (qs * (1.0 + d0 / 1000.0))

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"RadiocarbonModel(\n"
            f"  cbm={self.cbm!r},\n"
            f"  production={self.production!r},\n"
            f"  solver={self.solver!r},\n"
            f"  q_std={float(self.q_std):.4f},\n"
            f")"
        )
