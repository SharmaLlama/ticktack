"""Immutable ``zodiax`` / ``equinox`` Carbon Box Models (CBMs) for ``ticktack 2.0``.

Every CBM component is an immutable PyTree subclassing :class:`zodiax.Base` with
``float64`` JAX array leaves for continuous parameters and hashable static tuples
for graph topology and structural metadata:

* :class:`Topology`: directed carbon-cycle graph metadata with Tarjan strongly
  connected components (SCC) verification, hemisphere-aware box lookup, and
  :meth:`~Topology.mammillary` / :meth:`~Topology.one_box` constructors.
* :class:`CBMChart` (:class:`FixedChart`, :class:`BalancedChart`,
  :class:`ReversibleChart`, :class:`OpenChart`, :class:`EffectiveChart`,
  :class:`SubspaceChart`): coordinate charts mapping unconstrained JAX array leaves
  to physical LTI box transfer rates, steady-state ``12C`` inventories, and
  irreversible open sink rates.
* :class:`CarbonBoxModel`: concrete PyTree combining a static :class:`Topology`
  with a :class:`CBMChart` (plus :meth:`~CarbonBoxModel.from_boxes`,
  :meth:`~CarbonBoxModel.effective`, :meth:`~CarbonBoxModel.one_box`,
  :meth:`~CarbonBoxModel.to_subspace`, :meth:`~CarbonBoxModel.unproject`,
  ``steady_state_c14()``, single global tropospheric ``reference_specific_activity()``,
  and closed-form Güttler ``production_for_target_c14()``).
* :class:`FixedCBM`, :class:`BalancedCBM`, :class:`ReversibleCBM`, :class:`OpenCBM`,
  :class:`EffectiveCBM`, and :class:`SubspaceCBM` (:class:`FisherSubspaceCBM`):
  compatible ``CarbonBoxModel`` subclasses wrapping the corresponding :class:`CBMChart`
  without duplicating PyTree leaves.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, ClassVar, Literal
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
import zodiax as zdx

from .constants import (
    ALPHA_ATOMS_CM2_S_TO_KG_YR, DECAY_CAMBRIDGE, DEFAULT_Q_STD, GUTTLER15_R_REF_KG_PER_GTC, GUTTLER15_TROP_MASS_GTC,
)

__all__ = [
    "tarjan_scc", "Topology", "CBMChart", "FixedChart", "BalancedChart", "ReversibleChart",
    "OpenChart", "EffectiveChart", "SubspaceChart", "CarbonBoxModel", "FixedCBM",
    "BalancedCBM", "SubspaceCBM", "FisherSubspaceCBM", "ReversibleCBM", "OpenCBM", "EffectiveCBM",
]

_HEMI_MAP = {
    "none": "none", "": "none", "global": "none",
    "north": "north", "n": "north", "nh": "north",
    "south": "south", "s": "south", "sh": "south",
}


def _normalize_hemisphere(h: str | None) -> str:
    if h is None:
        return "none"
    out = _HEMI_MAP.get(str(h).strip().lower())
    if out is None:
        raise ValueError(f"Invalid hemisphere {h!r}; expected 'none', 'north', or 'south'.")
    return out


def _tarjan_dfs(
    v: int, adj: list[list[int]], state: tuple[list[int], list[int], list[bool], list[int], list[int]], sccs: list[tuple[int, ...]]
) -> None:
    indices, lowlink, on_stack, stack, counter = state
    indices[v] = lowlink[v] = counter[0]
    counter[0] += 1
    stack.append(v)
    on_stack[v] = True
    for w in adj[v]:
        if indices[w] == -1:
            _tarjan_dfs(w, adj, state, sccs)
            lowlink[v] = min(lowlink[v], lowlink[w])
        elif on_stack[w]:
            lowlink[v] = min(lowlink[v], indices[w])
    if lowlink[v] == indices[v]:
        comp: list[int] = []
        while True:
            w = stack.pop()
            on_stack[w] = False
            comp.append(w)
            if w == v:
                break
        sccs.append(tuple(sorted(comp)))


def tarjan_scc(n_nodes: int, edges_src: Sequence[int], edges_dst: Sequence[int]) -> list[tuple[int, ...]]:
    """Compute strongly connected components of a directed graph via Tarjan's algorithm."""
    if n_nodes < 1:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}.")
    if len(edges_src) != len(edges_dst):
        raise ValueError(f"edges_src ({len(edges_src)}) and edges_dst ({len(edges_dst)}) must have equal length.")
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for s, d in zip(edges_src, edges_dst):
        adj[int(s)].append(int(d))
    state = ([-1] * n_nodes, [0] * n_nodes, [False] * n_nodes, [], [0])
    sccs: list[tuple[int, ...]] = []
    for node in range(n_nodes):
        if state[0][node] == -1:
            _tarjan_dfs(node, adj, state, sccs)
    return sccs


def _perron_frobenius_simplex(K: jax.Array, edges_src: tuple[int, ...], k_edges: jax.Array) -> jax.Array:
    """Compute the unique positive null vector ``pi`` of irreducible Metzler ``K``."""
    n = K.shape[0]
    if n == 1:
        return jnp.ones((1,), dtype=jnp.float64)
    # Right-precondition K_hat = K @ diag(d)^{-1} by column exit rates d_j = -K_jj > 0 so
    # columns have O(1) norm across 5-decade residence-time stiffness (biota vs sediments),
    # shift by rank-1 (1/n) 1 1^T to fix sum(q), and refine once before unscaling pi_j ~ q_j / d_j.
    exit_rates = jnp.zeros((n,), dtype=jnp.float64).at[np.asarray(edges_src)].add(k_edges)
    safe_exit = jnp.where(exit_rates > 0.0, exit_rates, 1.0)
    inv_n = 1.0 / float(n)
    K_tilde = (K / safe_exit[None, :]) + inv_n
    rhs = jnp.full((n,), inv_n, dtype=jnp.float64)
    q = jnp.linalg.solve(K_tilde, rhs)
    pi_unnorm = (q - jnp.linalg.solve(K_tilde, K_tilde @ q - rhs)) / safe_exit
    return pi_unnorm / jnp.sum(pi_unnorm)


def _assemble_rate_matrix(n_boxes: int, edges_src: tuple[int, ...], edges_dst: tuple[int, ...], k_edges: jax.Array) -> jax.Array:
    """Assemble ``K`` with ``K[dst, src] = k_{src->dst}`` and zero column sums."""
    K = jnp.zeros((n_boxes, n_boxes), dtype=jnp.float64)
    if not edges_src:
        return K
    src, dst = np.asarray(edges_src, dtype=np.int64), np.asarray(edges_dst, dtype=np.int64)
    return K.at[dst, src].add(k_edges).at[src, src].add(-k_edges)


def _tie_matrix_from_groups(n_edges: int, symmetric_edge_groups: Sequence[Sequence[int]]) -> tuple[tuple[float, ...], ...]:
    grouped: dict[int, int] = {}
    cols: list[list[int]] = []
    for grp in symmetric_edge_groups:
        g_list = [int(idx) for idx in grp]
        if not g_list:
            continue
        for idx in g_list:
            if not (0 <= idx < n_edges):
                raise ValueError(f"Edge index {idx} out of range [0, {n_edges}).")
            if idx in grouped:
                raise ValueError(f"Edge index {idx} appears in multiple symmetric_edge_groups.")
            grouped[idx] = len(cols)
        cols.append(g_list)
    final_cols: list[list[int]] = []
    seen_g: set[int] = set()
    for e in range(n_edges):
        if e not in grouped:
            final_cols.append([e])
        elif grouped[e] not in seen_g:
            seen_g.add(grouped[e])
            final_cols.append(cols[grouped[e]])
    mat = np.zeros((n_edges, len(final_cols)), dtype=np.float64)
    for col_idx, edge_list in enumerate(final_cols):
        mat[edge_list, col_idx] = 1.0
    return tuple(tuple(float(v) for v in row) for row in mat)


def _build_tie_matrix(
    n_edges: int, *, tie_matrix: ArrayLike | None = None, symmetric_edge_groups: Sequence[Sequence[int]] | None = None
) -> tuple[tuple[float, ...], ...] | None:
    """Build a static hashable ``(n_edges, p_free)`` tie matrix if tying is specified."""
    if tie_matrix is not None and symmetric_edge_groups is not None:
        raise ValueError("Specify at most one of tie_matrix or symmetric_edge_groups.")
    if tie_matrix is not None:
        arr = np.asarray(tie_matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n_edges:
            raise ValueError(f"tie_matrix must have shape ({n_edges}, p_free), got {arr.shape}.")
        return tuple(tuple(float(v) for v in row) for row in arr)
    return None if symmetric_edge_groups is None else _tie_matrix_from_groups(n_edges, symmetric_edge_groups)


def _resolve_topology_hemispheres(n: int, hemispheres: Sequence[str | None] | None) -> tuple[str, ...]:
    if hemispheres is None:
        return ("none",) * n
    if len(hemispheres) != n:
        raise ValueError(f"hemispheres length ({len(hemispheres)}) must match box_names ({n}).")
    hemis = tuple(_normalize_hemisphere(h) for h in hemispheres)
    if any(h == "none" for h in hemis) and not all(h == "none" for h in hemis):
        raise ValueError("Hemisphere labels cannot mix 'none' with 'north'/'south'.")
    return hemis


def _validate_topology_edges(n: int, edges_src: Sequence[int], edges_dst: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    src_t, dst_t = tuple(int(s) for s in edges_src), tuple(int(d) for d in edges_dst)
    if len(src_t) != len(dst_t):
        raise ValueError(f"edges_src ({len(src_t)}) and edges_dst ({len(dst_t)}) must have the same length.")
    seen: set[tuple[int, int]] = set()
    for s, d in zip(src_t, dst_t):
        if not (0 <= s < n and 0 <= d < n):
            raise ValueError(f"Edge ({s} -> {d}) out of bounds for {n} boxes.")
        if s == d:
            raise ValueError(f"Self-loop edge ({s} -> {d}) is not allowed.")
        if (s, d) in seen:
            raise ValueError(f"Duplicate directed edge ({s} -> {d}).")
        seen.add((s, d))
    return src_t, dst_t


class Topology(eqx.Module):
    """Directed carbon-cycle reservoir topology with static structural metadata.

    Parameters
    ----------
    box_names : Sequence[str]
        Ordered reservoir names of length ``n``.
    edges_src, edges_dst : Sequence[int]
        Directed positive-flux edge indices ``(src -> dst)`` with ``0 <= idx < n``.
    hemispheres : Sequence[str], optional
        Per-box hemisphere labels (``"none"``, ``"north"``, or ``"south"``).
    prod_box_indices, trop_box_indices : Sequence[int], optional
        Cosmic-ray ``14C`` production box indices and tropospheric ``R_ref`` box indices.
    check_scc : bool, optional
        If ``True`` (default), verify strong connectivity via Tarjan's SCC algorithm.
    """

    box_names: tuple[str, ...] = eqx.field(static=True)
    hemispheres: tuple[str, ...] = eqx.field(static=True)
    edges_src: tuple[int, ...] = eqx.field(static=True)
    edges_dst: tuple[int, ...] = eqx.field(static=True)
    prod_box_indices: tuple[int, ...] = eqx.field(static=True)
    trop_box_indices: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self, box_names: Sequence[str], edges_src: Sequence[int], edges_dst: Sequence[int], *,
        hemispheres: Sequence[str | None] | None = None, prod_box_indices: Sequence[int] | None = None,
        trop_box_indices: Sequence[int] | None = None, check_scc: bool = True,
    ):
        names = tuple(str(b) for b in box_names)
        n = len(names)
        if n < 1:
            raise ValueError("Topology requires at least one box.")
        hemis = _resolve_topology_hemispheres(n, hemispheres)
        src_t, dst_t = _validate_topology_edges(n, edges_src, edges_dst)
        trop_t = tuple(i for i, b in enumerate(names) if "trop" in b.lower()) if trop_box_indices is None else tuple(int(i) for i in trop_box_indices)
        if not trop_t or any(i < 0 or i >= n for i in trop_t):
            raise ValueError(f"trop_box_indices must be non-empty and within [0, {n}), got {trop_t}.")
        prod_t = (
            tuple(i for i, b in enumerate(names) if ("strat" in b.lower() or "trop" in b.lower()))
            if prod_box_indices is None else tuple(int(i) for i in prod_box_indices)
        )
        if not prod_t or any(i < 0 or i >= n for i in prod_t):
            raise ValueError(f"prod_box_indices must be non-empty and within [0, {n}), got {prod_t}.")
        self.box_names, self.hemispheres, self.edges_src, self.edges_dst = names, hemis, src_t, dst_t
        self.prod_box_indices, self.trop_box_indices = prod_t, trop_t
        if check_scc:
            self.check_strongly_connected()

    @property
    def n_boxes(self) -> int:
        return len(self.box_names)

    @property
    def n_edges(self) -> int:
        return len(self.edges_src)

    @property
    def is_hemispheric(self) -> bool:
        return self.hemispheres[0] != "none"

    def strongly_connected_components(self) -> list[tuple[int, ...]]:
        return tarjan_scc(self.n_boxes, self.edges_src, self.edges_dst)

    @property
    def is_strongly_connected(self) -> bool:
        return len(self.strongly_connected_components()) == 1

    def check_strongly_connected(self) -> None:
        sccs = self.strongly_connected_components()
        if len(sccs) != 1:
            comp_desc = [[f"{i}:{self.box_names[i]}" for i in comp] for comp in sccs]
            raise ValueError(f"Carbon-box topology is not strongly connected ({len(sccs)} SCCs: {comp_desc}).")

    def box_index(self, name: str = "Troposphere", hemisphere: str | None = None) -> int:
        """Resolve a reservoir index by box name and optional hemisphere."""
        t_name = name.strip().lower()
        t_hemi = _normalize_hemisphere(hemisphere) if hemisphere is not None else None
        matches = [
            idx for idx, (bname, bhemi) in enumerate(zip(self.box_names, self.hemispheres))
            if bname.strip().lower() == t_name and (t_hemi is None or not self.is_hemispheric or t_hemi == "none" or bhemi == t_hemi)
        ]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(f"No box matching name={name!r}, hemisphere={hemisphere!r} in {list(zip(self.box_names, self.hemispheres))}.")
        raise ValueError(f"Ambiguous box lookup name={name!r}, hemisphere={hemisphere!r}; specify hemisphere ('north' or 'south').")

    @classmethod
    def from_spec(cls, spec: Any, *, check_scc: bool = True) -> Topology:
        """Construct a :class:`Topology` from a ``PresetSpec``-compatible object."""
        pos = [(int(s), int(d)) for s, d, f in spec.edges if float(f) > 0.0]
        p_idx = tuple(int(i) for i in np.flatnonzero(np.asarray(spec.prod_coefficients, dtype=np.float64) > 0.0))
        return cls(spec.box_names, [s for s, _ in pos], [d for _, d in pos], hemispheres=spec.hemispheres, prod_box_indices=p_idx or None, check_scc=check_scc)

    @classmethod
    def mammillary(cls, K: int = 3) -> Topology:
        """Construct a ``K``-box mammillary topology ``Stratosphere <-> Troposphere <-> {Sink_j}``."""
        k_int = int(K)
        if k_int < 2:
            raise ValueError(f"Mammillary topology requires K >= 2 boxes, got K={k_int}.")
        n_sinks = k_int - 2
        names = ("Stratosphere", "Troposphere") + tuple(f"Sink_{j + 1}" for j in range(n_sinks))
        src = [0, 1] + [x for j in range(n_sinks) for x in (1, 2 + j)]
        dst = [1, 0] + [x for j in range(n_sinks) for x in (2 + j, 1)]
        return cls(names, src, dst, prod_box_indices=(0, 1), trop_box_indices=(1,), check_scc=True)

    @classmethod
    def one_box(cls, name: str = "Troposphere") -> Topology:
        """Construct a single-reservoir topology ``(name,)`` with zero inter-box edges."""
        lbl = str(name).strip()
        if not lbl:
            raise ValueError("one_box reservoir name must be non-empty.")
        return cls((lbl,), (), (), prod_box_indices=(0,), trop_box_indices=(0,), check_scc=True)


def _require_topology(topology: Any) -> Topology:
    if not isinstance(topology, Topology):
        raise TypeError(f"topology must be a Topology instance, got {type(topology).__name__}.")
    return topology


def _require_decay_rate(decay_rate: Any) -> float:
    val = float(decay_rate)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"decay_rate must be finite and >= 0, got {decay_rate!r}.")
    return val


def _require_prior_sd(prior_sd: float | None, name: str = "prior_sd") -> float:
    if prior_sd is None:
        raise ValueError(f"{name} must be passed explicitly (positive finite float).")
    val = float(prior_sd)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {prior_sd!r}.")
    return val


def _resolve_prod_weights(
    topology: Topology, prod_weights: Sequence[float] | ArrayLike | None, prod_fractions: Sequence[float] | ArrayLike | None = None
) -> tuple[float, ...]:
    arg = prod_fractions if prod_fractions is not None else prod_weights
    if arg is None:
        m_p = len(topology.prod_box_indices)
        return (1.0 / m_p,) * m_p
    pw_arr = np.asarray(arg, dtype=np.float64)
    if not np.all(np.isfinite(pw_arr)) or np.any(pw_arr < 0.0):
        raise ValueError("prod_weights must be finite and non-negative.")
    if pw_arr.shape == (topology.n_boxes,):
        pw_arr = pw_arr[np.asarray(topology.prod_box_indices, dtype=np.int64)]
    if pw_arr.shape != (len(topology.prod_box_indices),):
        raise ValueError(f"prod_weights must have length {len(topology.prod_box_indices)} or {topology.n_boxes}.")
    total = float(np.sum(pw_arr))
    if total <= 0.0:
        raise ValueError("prod_weights must have positive sum.")
    return tuple(float(v / total) for v in pw_arr)


def _make_prod_vector(n_boxes: int, prod_box_indices: tuple[int, ...], prod_weights: Sequence[float] | jax.Array) -> jax.Array:
    w = jnp.asarray(prod_weights, dtype=jnp.float64)
    return jnp.zeros((n_boxes,), dtype=jnp.float64).at[np.asarray(prod_box_indices, dtype=np.int64)].set(w / jnp.sum(w))


class CBMChart(zdx.Base):
    """Abstract coordinate chart mapping unconstrained JAX leaves to LTI box quantities.

    Parameters
    ----------
    topology : Topology
        Directed carbon-cycle reservoir graph metadata (inventories in ``GtC``, rates in ``yr^-1``).

    Attributes
    ----------
    is_detailed_balance : ClassVar[bool]
        ``True`` when ``M_i k_{i->j} = M_j k_{j->i}`` holds across all parameter values.
    is_subspace : ClassVar[bool]
        ``True`` when the chart restricts rates to a low-dimensional linear subspace.
    """

    is_detailed_balance: ClassVar[bool] = False
    is_subspace: ClassVar[bool] = False

    def _validate_topology(self, topology: Topology) -> None:
        pw = getattr(self, "prod_weights", None)
        expected = (len(topology.prod_box_indices),)
        if pw is not None and np.shape(pw) != expected:
            raise ValueError(f"{type(self).__name__} prod_weights shape {np.shape(pw)} does not match expected {expected}.")

    def edge_rates(self, topology: Topology) -> jax.Array:
        raise NotImplementedError

    def rate_matrix_K(self, topology: Topology) -> jax.Array:
        return _assemble_rate_matrix(topology.n_boxes, topology.edges_src, topology.edges_dst, self.edge_rates(topology))

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        raise NotImplementedError

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        del decay_rate
        return jnp.zeros((topology.n_boxes,), dtype=jnp.float64)

    def production_vector(self, topology: Topology) -> jax.Array:
        pw = getattr(self, "prod_weights", None)
        if pw is None:
            raise NotImplementedError
        return _make_prod_vector(topology.n_boxes, topology.prod_box_indices, pw)

    def relative_reservoir_masses(self, topology: Topology) -> jax.Array:
        m_0 = self.reservoir_masses(topology)
        return m_0 / jnp.sum(m_0[jnp.asarray(topology.trop_box_indices, dtype=jnp.int32)])

    def active_parameter_mask(self) -> np.ndarray:
        leaves = jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_inexact_array))
        return np.ones((sum(int(x.size) for x in leaves),), dtype=bool)

    def param_specs(self, prefix: str = "cbm", **kwargs: Any) -> tuple[Any, ...]:
        del prefix
        if kwargs:
            raise TypeError(f"{type(self).__name__}.param_specs() got unexpected keyword argument(s): {sorted(kwargs)}")
        return ()


def _require_1d(arr: ArrayLike, expected_len: int, name: str, *, strict_pos: bool = True) -> jax.Array:
    out = jnp.asarray(arr, dtype=jnp.float64)
    if out.shape != (expected_len,):
        raise ValueError(f"{name} must have shape ({expected_len},), got {out.shape}.")
    if not isinstance(out, jax.core.Tracer):
        np_arr = np.asarray(out, dtype=np.float64)
        bad = np.any(np_arr <= 0.0) if strict_pos else np.any(np_arr < 0.0)
        if not np.all(np.isfinite(np_arr)) or bad:
            qual = "strictly positive" if strict_pos else "non-negative"
            raise ValueError(f"{name} must be finite and {qual}.")
    return out


def _prepare_masses_and_edge_fluxes(topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike) -> tuple[jax.Array, jax.Array]:
    _require_topology(topology)
    m_arr = _require_1d(masses, topology.n_boxes, "masses", strict_pos=True)
    f_raw = jnp.asarray(edge_fluxes, dtype=jnp.float64)
    src, dst = np.asarray(topology.edges_src, dtype=np.int64), np.asarray(topology.edges_dst, dtype=np.int64)
    if f_raw.ndim != 2:
        return m_arr, _require_1d(f_raw, topology.n_edges, "edge_fluxes", strict_pos=True)
    if f_raw.shape != (topology.n_boxes, topology.n_boxes):
        raise ValueError(f"2D edge_fluxes must have shape ({topology.n_boxes}, {topology.n_boxes}), got {f_raw.shape}.")
    if not isinstance(f_raw, jax.core.Tracer):
        f_mat = np.asarray(f_raw, dtype=np.float64)
        if not np.all(np.isfinite(f_mat)) or np.any(f_mat < 0.0):
            raise ValueError("2D edge_fluxes matrix must be finite and non-negative.")
        edge_mask = np.zeros_like(f_mat, dtype=bool)
        if topology.n_edges > 0:
            edge_mask[src, dst] = True
        if np.any(f_mat[~edge_mask] != 0.0):
            raise ValueError("2D edge_fluxes matrix has non-zero entries outside topology edges.")
    return m_arr, _require_1d(f_raw[src, dst], topology.n_edges, "edge_fluxes", strict_pos=True)


def _invert_perron_chart(
    topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike,
    tie_matrix: ArrayLike | None = None, symmetric_edge_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Map concrete Kirchhoff-balanced ``(masses, edge_fluxes)`` to ``(log_rates_free, log_total_mass)``."""
    m_arr, f_edges = _prepare_masses_and_edge_fluxes(topology, masses, edge_fluxes)
    if isinstance(m_arr, jax.core.Tracer) or isinstance(f_edges, jax.core.Tracer):
        raise ValueError(
            "from_masses_and_fluxes() / to_balanced() requires concrete (masses, edge_fluxes) "
            "to verify Kirchhoff balance and edge tying."
        )
    src, dst = np.asarray(topology.edges_src, dtype=np.int64), np.asarray(topology.edges_dst, dtype=np.int64)
    f_np = np.asarray(f_edges, dtype=np.float64)
    outflow, inflow = np.zeros((topology.n_boxes,), dtype=np.float64), np.zeros((topology.n_boxes,), dtype=np.float64)
    np.add.at(outflow, src, f_np)
    np.add.at(inflow, dst, f_np)
    if not np.allclose(outflow, inflow, rtol=1e-6, atol=1e-9):
        max_imb = float(np.max(np.abs(outflow - inflow)))
        raise ValueError(
            f"edge_fluxes violate Kirchhoff steady-state flux balance "
            f"(max |outflow - inflow| = {max_imb:.3e} GtC/yr; tolerance rtol=1e-6, atol=1e-9); "
            "pass chart='fixed' for unbalanced fluxes."
        )
    log_k = jnp.log(f_edges / m_arr[src]) if topology.n_edges > 0 else jnp.zeros((0,), dtype=jnp.float64)
    log_m_tot = jnp.log(jnp.sum(m_arr))
    tie_rows = _build_tie_matrix(topology.n_edges, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
    if tie_rows is None:
        return log_k, log_m_tot
    M_tie = jnp.asarray(tie_rows, dtype=jnp.float64)
    theta_free, _, _, _ = jnp.linalg.lstsq(M_tie, log_k, rcond=None)
    log_k_np, recon_np = np.asarray(log_k, dtype=np.float64), np.asarray(M_tie @ theta_free, dtype=np.float64)
    if not np.allclose(recon_np, log_k_np, rtol=1e-6, atol=1e-9):
        raise ValueError(
            f"Input (masses, edge_fluxes) are inconsistent with requested edge tying "
            f"(max |M_tie @ theta_free - log_k| = {float(np.max(np.abs(recon_np - log_k_np))):.3e})."
        )
    return theta_free, log_m_tot


class FixedChart(CBMChart):
    """Coordinate chart with directly specified reservoir masses, fluxes, and sink rates.

    Parameters
    ----------
    topology : Topology
        Directed carbon-cycle reservoir graph metadata.
    masses : ArrayLike
        Steady-state ``12C`` reservoir inventories ``M_0`` in ``GtC``, shape ``(n_boxes,)``.
    edge_fluxes : ArrayLike
        Directed gross ``12C`` inter-box fluxes in ``GtC yr^-1``, shape ``(n_edges,)``.
    prod_weights : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights.
    sink_rates : ArrayLike, optional
        First-order irreversible open loss rates ``k_sink`` in ``yr^-1``, shape ``(n_boxes,)``.
    """

    masses: jax.Array
    edge_fluxes: jax.Array
    sink_rates_arr: jax.Array
    prod_weights: tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: Sequence[float] | ArrayLike | None = None, sink_rates: ArrayLike | None = None,
    ):
        _require_topology(topology)
        self.prod_weights = _resolve_prod_weights(topology, prod_weights)
        self.masses = jnp.asarray(masses, dtype=jnp.float64)
        self.edge_fluxes = jnp.asarray(edge_fluxes, dtype=jnp.float64)
        self.sink_rates_arr = jnp.zeros((topology.n_boxes,), dtype=jnp.float64) if sink_rates is None else jnp.asarray(sink_rates, dtype=jnp.float64)
        self._validate_topology(topology)

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        _require_1d(self.masses, topology.n_boxes, "masses", strict_pos=True)
        _require_1d(self.edge_fluxes, topology.n_edges, "edge_fluxes", strict_pos=False)
        _require_1d(self.sink_rates_arr, topology.n_boxes, "sink_rates", strict_pos=False)

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        del topology
        return self.masses

    def edge_rates(self, topology: Topology) -> jax.Array:
        if topology.n_edges == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        return self.edge_fluxes / self.masses[np.asarray(topology.edges_src, dtype=np.int64)]

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        del topology, decay_rate
        return self.sink_rates_arr


class _PerronChart(CBMChart):
    """Internal base coordinate chart for Perron–Frobenius flow-balanced CBMs."""

    prod_weights: tuple[float, ...] = eqx.field(static=True)
    tie_matrix_rows: tuple[tuple[float, ...], ...] | None = eqx.field(static=True)

    def _init_perron(
        self, topology: Topology, prod_weights: Sequence[float] | ArrayLike | None = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: Sequence[Sequence[int]] | None = None,
    ) -> int:
        _require_topology(topology)
        topology.check_strongly_connected()
        self.prod_weights = _resolve_prod_weights(topology, prod_weights)
        self.tie_matrix_rows = _build_tie_matrix(topology.n_edges, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        return topology.n_edges if self.tie_matrix_rows is None else len(self.tie_matrix_rows[0])

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        topology.check_strongly_connected()
        if self.tie_matrix_rows is not None and len(self.tie_matrix_rows) != topology.n_edges:
            raise ValueError(f"tie_matrix row count ({len(self.tie_matrix_rows)}) != topology.n_edges ({topology.n_edges}).")
        expected_p = topology.n_edges if self.tie_matrix_rows is None else (len(self.tie_matrix_rows[0]) if self.tie_matrix_rows else 0)
        if np.shape(self.log_rates_free) != (expected_p,):  # type: ignore[attr-defined]
            raise ValueError(f"log_rates_free must have shape ({expected_p},), got {np.shape(self.log_rates_free)}.")  # type: ignore[attr-defined]
        if np.shape(self.log_total_mass) != ():  # type: ignore[attr-defined]
            raise ValueError(f"log_total_mass must have scalar shape (), got {np.shape(self.log_total_mass)}.")  # type: ignore[attr-defined]

    def edge_log_rates(self) -> jax.Array:
        lr = self.log_rates_free  # type: ignore[attr-defined]
        return lr if self.tie_matrix_rows is None else jnp.asarray(self.tie_matrix_rows, dtype=jnp.float64) @ lr

    def edge_rates(self, topology: Topology) -> jax.Array:
        del topology
        return jnp.exp(self.edge_log_rates())

    def _perron_simplex(self, topology: Topology) -> jax.Array:
        k_edges = self.edge_rates(topology)
        return _perron_frobenius_simplex(_assemble_rate_matrix(topology.n_boxes, topology.edges_src, topology.edges_dst, k_edges), topology.edges_src, k_edges)

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        return jnp.exp(self.log_total_mass) * self._perron_simplex(topology)  # type: ignore[attr-defined]

    def relative_reservoir_masses(self, topology: Topology) -> jax.Array:
        pi = self._perron_simplex(topology)
        return pi / jnp.sum(pi[jnp.asarray(topology.trop_box_indices, dtype=jnp.int32)])

    def active_parameter_mask(self) -> np.ndarray:
        diff_tree, _ = eqx.partition(self, eqx.is_inexact_array)
        marked = jax.tree_util.tree_map(lambda x: np.ones(x.shape, dtype=bool), diff_tree)
        if eqx.is_inexact_array(self.log_total_mass):  # type: ignore[attr-defined]
            marked = eqx.tree_at(lambda m: m.log_total_mass, marked, np.asarray(False))
        leaves = [np.ravel(x) for x in jax.tree_util.tree_leaves(marked)]
        return np.concatenate(leaves) if leaves else np.zeros((0,), dtype=bool)


class BalancedChart(_PerronChart):
    """Unconstrained equilibrium flow-balanced Perron–Frobenius coordinate chart.

    Parameters
    ----------
    topology : Topology
        Strongly connected directed reservoir graph.
    log_rates_free : ArrayLike
        Unconstrained free log transfer rates in ``ln(yr^-1)``, shape ``(p_free,)``.
    log_total_mass : ArrayLike
        Scalar log total ``12C`` inventory ``ln M_tot`` in ``ln(GtC)``, shape ``()``.
    prod_weights : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights.
    tie_matrix, symmetric_edge_groups : optional
        Linear log-rate tying specification.
    """

    log_rates_free: jax.Array
    log_total_mass: jax.Array

    def __init__(
        self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike, *,
        prod_weights: Sequence[float] | ArrayLike | None = None, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: Sequence[Sequence[int]] | None = None,
    ):
        self._init_perron(topology, prod_weights, tie_matrix, symmetric_edge_groups)
        self.log_rates_free = jnp.asarray(log_rates_free, dtype=jnp.float64)
        self.log_total_mass = jnp.asarray(log_total_mass, dtype=jnp.float64).reshape(())
        self._validate_topology(topology)

    def param_specs(self, prefix: str = "cbm", *, prior_sd: float | None = None) -> tuple[Any, ...]:
        if self.log_rates_free.size == 0:
            return ()
        from .likelihood import ParamSpec

        return (ParamSpec(f"{prefix}.log_rates_free", "identity", self.log_rates_free, _require_prior_sd(prior_sd)),)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: Sequence[float] | ArrayLike | None = None, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: Sequence[Sequence[int]] | None = None,
    ) -> BalancedChart:
        theta_free, log_m_tot = _invert_perron_chart(topology, masses, edge_fluxes, tie_matrix, symmetric_edge_groups)
        return cls(topology, theta_free, log_m_tot, prod_weights=prod_weights, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)


def _symmetric_edge_pairs(topology: Topology) -> tuple[tuple[int, ...], tuple[int, ...]]:
    edge_lookup = {(s, d): idx for idx, (s, d) in enumerate(zip(topology.edges_src, topology.edges_dst))}
    fwd_list, rev_list, visited = [], [], set()
    for idx, (s, d) in enumerate(zip(topology.edges_src, topology.edges_dst)):
        if (s, d) in visited:
            continue
        if (d, s) not in edge_lookup:
            raise ValueError(f"ReversibleCBM requires symmetric edge pairs; missing reverse edge ({d} -> {s}).")
        fwd_list.append(idx)
        rev_list.append(edge_lookup[(d, s)])
        visited.update(((s, d), (d, s)))
    return tuple(fwd_list), tuple(rev_list)


def _scatter_sym_pairs(n_edges: int, fwd: tuple[int, ...], rev: tuple[int, ...], vals: jax.Array) -> jax.Array:
    out = jnp.zeros((n_edges,), dtype=jnp.float64)
    if not fwd:
        return out
    return out.at[np.asarray(fwd, dtype=np.int64)].set(vals).at[np.asarray(rev, dtype=np.int64)].set(vals)


class ReversibleChart(CBMChart):
    """Detailed-balance coordinate chart with symmetric undirected fluxes ``F_{ij} = F_{ji}``.

    Enforces exact detailed balance ``M_i k_{i->j} = M_j k_{j->i} = F_{ij}`` across every
    undirected edge pair, with a **1D global mass–flux scale gauge** ``(1_n, 1_{n_pairs})``
    under simultaneous shifts ``log_masses + c, log_sym_fluxes + c``.

    Parameters
    ----------
    topology : Topology
        Strongly connected symmetric reservoir graph.
    log_masses : ArrayLike
        Log steady-state ``12C`` inventories ``ln M_i`` in ``ln(GtC)``, shape ``(n_boxes,)``.
    log_sym_fluxes : ArrayLike
        Log symmetric gross ``12C`` fluxes ``ln F_{ij}`` in ``ln(GtC yr^-1)``, shape ``(n_pairs,)``.
    prod_weights : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights.
    """

    is_detailed_balance: ClassVar[bool] = True
    log_masses: jax.Array
    log_sym_fluxes: jax.Array
    pair_forward_edge: tuple[int, ...] = eqx.field(static=True)
    pair_reverse_edge: tuple[int, ...] = eqx.field(static=True)
    prod_weights: tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self, topology: Topology, log_masses: ArrayLike, log_sym_fluxes: ArrayLike, *,
        prod_weights: Sequence[float] | ArrayLike | None = None,
    ):
        _require_topology(topology)
        topology.check_strongly_connected()
        self.prod_weights = _resolve_prod_weights(topology, prod_weights)
        self.pair_forward_edge, self.pair_reverse_edge = _symmetric_edge_pairs(topology)
        self.log_masses = jnp.asarray(log_masses, dtype=jnp.float64)
        self.log_sym_fluxes = jnp.asarray(log_sym_fluxes, dtype=jnp.float64)
        self._validate_topology(topology)

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        topology.check_strongly_connected()
        fwd_exp, rev_exp = _symmetric_edge_pairs(topology)
        if self.pair_forward_edge != fwd_exp or self.pair_reverse_edge != rev_exp:
            raise ValueError("ReversibleChart edge-pair indices do not match topology (edges_src, edges_dst).")
        if np.shape(self.log_masses) != (topology.n_boxes,):
            raise ValueError(f"log_masses must have shape ({topology.n_boxes},), got {np.shape(self.log_masses)}.")
        if np.shape(self.log_sym_fluxes) != (len(fwd_exp),):
            raise ValueError(f"log_sym_fluxes must have shape ({len(fwd_exp)},), got {np.shape(self.log_sym_fluxes)}.")

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        del topology
        return jnp.exp(self.log_masses)

    def edge_fluxes(self) -> jax.Array:
        return _scatter_sym_pairs(2 * len(self.pair_forward_edge), self.pair_forward_edge, self.pair_reverse_edge, jnp.exp(self.log_sym_fluxes))

    def edge_rates(self, topology: Topology) -> jax.Array:
        if topology.n_edges == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        # 1D mass-flux scale gauge (1_n, 1_{|E_undir|}): shifting log_masses + c and
        # log_sym_fluxes + c cancels identically in log(k_{src->dst}) = log(F_{src,dst}) - log(M_src).
        log_f = _scatter_sym_pairs(topology.n_edges, self.pair_forward_edge, self.pair_reverse_edge, self.log_sym_fluxes)
        return jnp.exp(log_f - self.log_masses[np.asarray(topology.edges_src, dtype=np.int64)])

    def param_specs(self, prefix: str = "cbm", *, prior_sd: float | None = None, include_masses: bool = True) -> tuple[Any, ...]:
        """Return ``ParamSpec`` entries (``include_masses=False`` holds inventories/mass ratios fixed)."""
        from .likelihood import ParamSpec

        specs: list[Any] = []
        if include_masses and self.log_masses.size > 0:
            specs.append(ParamSpec(f"{prefix}.log_masses", "identity", self.log_masses, _require_prior_sd(prior_sd)))
        if self.log_sym_fluxes.size > 0:
            specs.append(ParamSpec(f"{prefix}.log_sym_fluxes", "identity", self.log_sym_fluxes, _require_prior_sd(prior_sd)))
        return tuple(specs)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *, prod_weights: Sequence[float] | ArrayLike | None = None
    ) -> ReversibleChart:
        m_arr, f_edges = _prepare_masses_and_edge_fluxes(topology, masses, edge_fluxes)
        fwd_idx, rev_idx = _symmetric_edge_pairs(topology)
        if isinstance(m_arr, jax.core.Tracer) or isinstance(f_edges, jax.core.Tracer):
            raise ValueError("ReversibleChart.from_masses_and_fluxes() requires concrete (masses, edge_fluxes).")
        if fwd_idx:
            f_np = np.asarray(f_edges, dtype=np.float64)
            if not np.allclose(f_np[list(fwd_idx)], f_np[list(rev_idx)], rtol=1e-6, atol=1e-9):
                raise ValueError("ReversibleChart requires equal forward and reverse fluxes F_{ij} == F_{ji}.")
        return cls(topology, jnp.log(m_arr), jnp.log(f_edges[np.asarray(fwd_idx, dtype=np.int64)]), prod_weights=prod_weights)


class OpenChart(_PerronChart):
    """Perron–Frobenius coordinate chart augmented with open reservoir ``log_sink_rates``.

    Parameters
    ----------
    topology : Topology
        Strongly connected directed reservoir graph.
    log_rates_free : ArrayLike
        Free log inter-box transfer rates in ``ln(yr^-1)``, shape ``(p_free,)``.
    log_total_mass : ArrayLike
        Scalar log total ``12C`` inventory ``ln M_tot`` in ``ln(GtC)``, shape ``()``.
    log_sink_rates : ArrayLike
        Log first-order open sink loss rates ``ln k_sink`` in ``ln(yr^-1)``.
    open_box_indices : Sequence[int]
        Non-empty unique indices ``0 <= i < n_boxes`` carrying positive open loss.
    """

    log_rates_free: jax.Array
    log_total_mass: jax.Array
    log_sink_rates: jax.Array
    open_box_indices: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike, log_sink_rates: ArrayLike, *,
        open_box_indices: Sequence[int], prod_weights: Sequence[float] | ArrayLike | None = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: Sequence[Sequence[int]] | None = None,
    ):
        self.open_box_indices = tuple(int(i) for i in open_box_indices)
        self._init_perron(topology, prod_weights, tie_matrix, symmetric_edge_groups)
        self.log_rates_free = jnp.asarray(log_rates_free, dtype=jnp.float64)
        self.log_total_mass = jnp.asarray(log_total_mass, dtype=jnp.float64).reshape(())
        self.log_sink_rates = jnp.asarray(log_sink_rates, dtype=jnp.float64)
        self._validate_topology(topology)

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        open_idx = self.open_box_indices
        if not open_idx or any(i < 0 or i >= topology.n_boxes for i in open_idx):
            raise ValueError(f"open_box_indices must be non-empty and within [0, {topology.n_boxes}), got {open_idx}.")
        if len(set(open_idx)) != len(open_idx):
            raise ValueError(f"open_box_indices must not contain duplicates, got {open_idx}.")
        if np.shape(self.log_sink_rates) != (len(open_idx),):
            raise ValueError(f"log_sink_rates must have shape ({len(open_idx)},), got {np.shape(self.log_sink_rates)}.")

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        del decay_rate
        return jnp.zeros((topology.n_boxes,), dtype=jnp.float64).at[np.asarray(self.open_box_indices, dtype=np.int64)].set(jnp.exp(self.log_sink_rates))

    def param_specs(self, prefix: str = "cbm", *, prior_sd: float | None = None, sink_sd: float | None = None) -> tuple[Any, ...]:
        from .likelihood import ParamSpec

        specs: list[Any] = []
        if self.log_rates_free.size > 0:
            specs.append(ParamSpec(f"{prefix}.log_rates_free", "identity", self.log_rates_free, _require_prior_sd(prior_sd)))
        if self.log_sink_rates.size > 0:
            sd_s = _require_prior_sd(prior_sd if sink_sd is None else sink_sd, "prior_sd (or sink_sd)")
            specs.append(ParamSpec(f"{prefix}.log_sink_rates", "identity", self.log_sink_rates, sd_s))
        return tuple(specs)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, sink_rates: ArrayLike, *,
        open_box_indices: Sequence[int] | None = None, prod_weights: Sequence[float] | ArrayLike | None = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: Sequence[Sequence[int]] | None = None,
    ) -> OpenChart:
        _require_topology(topology)
        s_jax = _require_1d(sink_rates, topology.n_boxes, "sink_rates", strict_pos=False)
        if isinstance(s_jax, jax.core.Tracer):
            raise ValueError("OpenChart.from_masses_and_fluxes() requires concrete sink_rates to validate open boxes.")
        s_np = np.asarray(s_jax, dtype=np.float64)
        open_idx = tuple(int(i) for i in np.flatnonzero(s_np > 0.0)) if open_box_indices is None else tuple(int(i) for i in open_box_indices)
        if not open_idx or any(i < 0 or i >= topology.n_boxes for i in open_idx):
            raise ValueError(f"OpenChart requires non-empty open_box_indices within [0, {topology.n_boxes}), got {open_idx}.")
        if len(set(open_idx)) != len(open_idx):
            raise ValueError(f"open_box_indices must not contain duplicates, got {open_idx}.")
        if np.any(s_np[list(open_idx)] <= 0.0):
            raise ValueError("sink_rates must be strictly positive (> 0) on all open_box_indices.")
        closed_mask = np.ones((topology.n_boxes,), dtype=bool)
        closed_mask[list(open_idx)] = False
        if np.any(s_np[closed_mask] > 0.0):
            raise ValueError("sink_rates has positive entries outside explicit open_box_indices.")
        theta_free, log_m_tot = _invert_perron_chart(topology, masses, edge_fluxes, tie_matrix, symmetric_edge_groups)
        log_s = jnp.log(s_jax[jnp.asarray(open_idx, dtype=np.int64)])
        return cls(
            topology, theta_free, log_m_tot, log_s, open_box_indices=open_idx,
            prod_weights=prod_weights, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups,
        )


def _inv_softplus(y: float) -> float:
    return y if y > 20.0 else math.log(math.expm1(y))


def _nominal_effective_leaves(n_sinks: int, trop_mass: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute canonical ``Guttler15``-inspired nominal prior means for ``EffectiveChart``."""
    nom_k01, nom_k10 = math.log(45.0 / 88.5), math.log(45.0 / float(trop_mass))
    if n_sinks == 0:
        return nom_k01, nom_k10, np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    w = np.geomspace(1.0, 0.35, n_sinks)
    nom_kup = np.log((180.0 * (w / np.sum(w))) / float(trop_mass))
    log_taus = math.log(8.0) + np.arange(n_sinks) * math.log(5.5)
    nom_tau = np.array([log_taus[0], *(_inv_softplus(float(d)) for d in np.diff(log_taus))], dtype=np.float64)
    return nom_k01, nom_k10, nom_kup, nom_tau


class EffectiveChart(CBMChart):
    """Minimal gauge-free ``K``-box mammillary chart (``K >= 2``) with ``2K - 2`` parameters.

    Parameters
    ----------
    K : int, optional
        Total number of reservoirs ``K >= 2`` (default ``3``).
    log_k_strat_to_trop, log_k_trop_to_strat : ArrayLike, optional
        Scalar log atmosphere exchange rates in ``ln(yr^-1)``.
    log_k_trop_to_sinks, sink_tau_params : ArrayLike, optional
        Log uptake rates (``ln(yr^-1)``) and ordered timescale parameters, shape ``(K - 2,)``.
    eta_strat, trop_mass : float, optional
        Stratospheric production fraction and fixed tropospheric inventory in ``GtC``.
    deep_sink_rate, target_r_ref, q_std, alpha_unit : optional
        Explicit deep-sink rate (``yr^-1``) or ``R_ref`` calibration targets (``kg GtC^-1``).
    """

    is_detailed_balance: ClassVar[bool] = True
    log_k_strat_to_trop: jax.Array
    log_k_trop_to_strat: jax.Array
    log_k_trop_to_sinks: jax.Array
    sink_tau_params: jax.Array
    explicit_deep_sink_rate: jax.Array | None
    K: int = eqx.field(static=True)
    eta_strat: float = eqx.field(static=True)
    trop_mass: float = eqx.field(static=True)
    calibrate_deep_sink: bool = eqx.field(static=True)
    target_r_ref: float = eqx.field(static=True)
    q_std_cal: float = eqx.field(static=True)
    alpha_unit_cal: float = eqx.field(static=True)
    prod_weights: tuple[float, ...] = eqx.field(static=True)
    _nominal_deep_sink: float | None = eqx.field(static=True)

    # shape-exempt(carbon): public EffectiveChart constructor exposing 4 mammillary rate/timescale leaves and R_ref calibration constants
    def __init__(
        self, K: int = 3, *, log_k_strat_to_trop: ArrayLike | None = None, log_k_trop_to_strat: ArrayLike | None = None,
        log_k_trop_to_sinks: ArrayLike | None = None, sink_tau_params: ArrayLike | None = None,
        eta_strat: float = 0.70, trop_mass: float = GUTTLER15_TROP_MASS_GTC, deep_sink_rate: ArrayLike | None = None,
        target_r_ref: float = GUTTLER15_R_REF_KG_PER_GTC, q_std: float = DEFAULT_Q_STD, alpha_unit: float = ALPHA_ATOMS_CM2_S_TO_KG_YR,
    ):
        k_int, eta_f, m_trop_f = int(K), float(eta_strat), float(trop_mass)
        if k_int < 2:
            raise ValueError(f"EffectiveChart requires K >= 2 boxes, got K={k_int}.")
        if not (0.0 < eta_f < 1.0):
            raise ValueError(f"eta_strat must lie strictly in (0, 1), got {eta_strat}.")
        if not (math.isfinite(m_trop_f) and m_trop_f > 0.0):
            raise ValueError(f"trop_mass must be finite and > 0, got {trop_mass}.")
        nom_k01, nom_k10, nom_kup, nom_tau = _nominal_effective_leaves(k_int - 2, m_trop_f)
        self.K, self.eta_strat, self.trop_mass = k_int, eta_f, m_trop_f
        self.target_r_ref, self.q_std_cal, self.alpha_unit_cal = float(target_r_ref), float(q_std), float(alpha_unit)
        self.prod_weights = (eta_f, 1.0 - eta_f)
        self.log_k_strat_to_trop = jnp.asarray(nom_k01 if log_k_strat_to_trop is None else log_k_strat_to_trop, dtype=jnp.float64).reshape(())
        self.log_k_trop_to_strat = jnp.asarray(nom_k10 if log_k_trop_to_strat is None else log_k_trop_to_strat, dtype=jnp.float64).reshape(())
        self.log_k_trop_to_sinks = jnp.asarray(nom_kup if log_k_trop_to_sinks is None else log_k_trop_to_sinks, dtype=jnp.float64)
        self.sink_tau_params = jnp.asarray(nom_tau if sink_tau_params is None else sink_tau_params, dtype=jnp.float64)
        self.calibrate_deep_sink = deep_sink_rate is None
        ds_arr = None if deep_sink_rate is None else jnp.asarray(deep_sink_rate, dtype=jnp.float64).reshape(())
        self.explicit_deep_sink_rate = ds_arr
        self._nominal_deep_sink = None if (ds_arr is None or isinstance(ds_arr, jax.core.Tracer)) else float(ds_arr)
        self._validate_shapes()

    def _validate_shapes(self) -> None:
        n_s = self.K - 2
        if np.shape(self.log_k_strat_to_trop) != () or np.shape(self.log_k_trop_to_strat) != ():
            raise ValueError("log_k_strat_to_trop and log_k_trop_to_strat must be scalar ().")
        if np.shape(self.log_k_trop_to_sinks) != (n_s,) or np.shape(self.sink_tau_params) != (n_s,):
            raise ValueError(f"log_k_trop_to_sinks and sink_tau_params must have shape ({n_s},).")
        if not self.calibrate_deep_sink and np.shape(self.explicit_deep_sink_rate) != ():
            raise ValueError("explicit_deep_sink_rate must have scalar shape ().")

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        self._validate_shapes()
        exp = Topology.mammillary(self.K)
        if (topology.n_boxes, topology.edges_src, topology.edges_dst, topology.prod_box_indices, topology.trop_box_indices) != (
            self.K, exp.edges_src, exp.edges_dst, (0, 1), (1,)
        ):
            raise ValueError(f"EffectiveChart(K={self.K}) requires Topology.mammillary({self.K}).")

    @property
    def n_parameters(self) -> int:
        return (2 * self.K - 2) + (0 if self.explicit_deep_sink_rate is None else 1)

    def log_sink_timescales(self) -> jax.Array:
        """Strictly ordered log residence times ``ln tau_1 < ... < ln tau_{K-2}``."""
        if self.K == 2:
            return jnp.zeros((0,), dtype=jnp.float64)
        if self.K == 3:
            return self.sink_tau_params
        return jnp.concatenate([self.sink_tau_params[:1], self.sink_tau_params[0] + jnp.cumsum(jax.nn.softplus(self.sink_tau_params[1:]))])

    def sink_timescales(self) -> jax.Array:
        return jnp.exp(self.log_sink_timescales())

    def edge_rates(self, topology: Topology) -> jax.Array:
        del topology
        k01, k10 = jnp.exp(self.log_k_strat_to_trop), jnp.exp(self.log_k_trop_to_strat)
        if self.K == 2:
            return jnp.stack([k01, k10])
        k_up, k_ret = jnp.exp(self.log_k_trop_to_sinks), jnp.exp(-self.log_sink_timescales())
        return jnp.concatenate([jnp.stack([k01, k10]), jnp.stack([k_up, k_ret], axis=1).reshape(-1)])

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        del topology
        m_trop = jnp.asarray(self.trop_mass, dtype=jnp.float64)
        m_strat = m_trop * jnp.exp(self.log_k_trop_to_strat - self.log_k_strat_to_trop)
        if self.K == 2:
            return jnp.stack([m_strat, m_trop])
        return jnp.concatenate([jnp.stack([m_strat, m_trop]), m_trop * jnp.exp(self.log_k_trop_to_sinks + self.log_sink_timescales())])

    def _calibrate_deep_sink(self, decay_rate: float) -> jax.Array:
        lam = jnp.asarray(decay_rate, dtype=jnp.float64)
        k01, k10 = jnp.exp(self.log_k_strat_to_trop), jnp.exp(self.log_k_trop_to_strat)
        rhs_top = (1.0 - self.eta_strat) + self.eta_strat * k01 / (lam + k01)
        target_denom = rhs_top * (self.alpha_unit_cal * self.q_std_cal) / (self.trop_mass * self.target_r_ref)
        strat_term = lam * k10 / (lam + k01)
        # Smooth C^infty lower positivity barrier (k_deep >= 0) with transition width 1e-6 * lambda_14.
        eps_lo = 1e-6 * lam
        if self.K == 2:
            return eps_lo * jax.nn.softplus((target_denom - lam - strat_term) / eps_lo)
        k_up_all, inv_taus = jnp.exp(self.log_k_trop_to_sinks), jnp.exp(-self.log_sink_timescales())
        other_sinks = jnp.sum(k_up_all[:-1] * lam / (lam + inv_taus[:-1])) if self.K > 3 else jnp.asarray(0.0, dtype=jnp.float64)
        needed_last, k_up = target_denom - lam - strat_term - other_sinks, k_up_all[-1]
        # Smooth C^infty upper saturation barrier keeping eff_needed < k_up without pole crossing
        # (matches k_up - needed_last to machine precision for needed_last <= 0.95 * k_up).
        eps_hi = 1e-3 * k_up
        den = eps_hi + eps_hi * jax.nn.softplus((0.999 * k_up - needed_last) / eps_hi)
        raw_k = ((k_up - den) * (lam + inv_taus[-1]) - k_up * lam) / den
        return eps_lo * jax.nn.softplus(raw_k / eps_lo)

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        out = jnp.zeros((topology.n_boxes,), dtype=jnp.float64)
        if not self.calibrate_deep_sink:
            assert self.explicit_deep_sink_rate is not None
            return out.at[-1].set(jnp.maximum(jnp.asarray(self.explicit_deep_sink_rate, dtype=jnp.float64), 0.0))
        return out.at[-1].set(self._calibrate_deep_sink(decay_rate))

    def param_specs(
        self, prefix: str = "cbm", *, prior_sd: float | None = None, rate_sd: float | None = None,
        tau_sd: float | None = None, sink_sd: float | None = None, center: Literal["nominal", "current"] = "nominal",
    ) -> tuple[Any, ...]:
        """Return ``ParamSpec`` entries (``center='nominal'`` avoids re-centring on MAP estimates)."""
        if center not in ("nominal", "current"):
            raise ValueError(f"center must be 'nominal' or 'current', got {center!r}.")
        from .likelihood import ParamSpec

        sd_r = _require_prior_sd(prior_sd if rate_sd is None else rate_sd, "prior_sd (or rate_sd)")
        m_k01, m_k10, m_kup, m_tau = (
            _nominal_effective_leaves(self.K - 2, self.trop_mass) if center == "nominal"
            else (self.log_k_strat_to_trop, self.log_k_trop_to_strat, self.log_k_trop_to_sinks, self.sink_tau_params)
        )
        specs: list[Any] = [
            ParamSpec(f"{prefix}.log_k_strat_to_trop", "identity", m_k01, sd_r),
            ParamSpec(f"{prefix}.log_k_trop_to_strat", "identity", m_k10, sd_r),
        ]
        if self.K > 2:
            sd_t = _require_prior_sd(prior_sd if tau_sd is None else tau_sd, "prior_sd (or tau_sd)")
            specs.extend([
                ParamSpec(f"{prefix}.log_k_trop_to_sinks", "identity", m_kup, sd_r),
                ParamSpec(f"{prefix}.sink_tau_params", "identity", m_tau, sd_t),
            ])
        if not self.calibrate_deep_sink and self.explicit_deep_sink_rate is not None:
            s_val = self._nominal_deep_sink if (center == "nominal" and self._nominal_deep_sink is not None) else float(self.explicit_deep_sink_rate)
            if not math.isfinite(s_val) or s_val <= 0.0:
                raise ValueError("explicit_deep_sink_rate must be finite and > 0 to build a log-scale ParamSpec.")
            sd_s = _require_prior_sd(prior_sd if sink_sd is None else sink_sd, "prior_sd (or sink_sd)")
            specs.append(ParamSpec(f"{prefix}.explicit_deep_sink_rate", "exp", math.log(s_val), sd_s))
        return tuple(specs)


class SubspaceChart(CBMChart):
    """Universal linear subspace coordinate chart ``theta(alpha) = theta_0 + B @ alpha``.

    Parameters
    ----------
    base_chart : CBMChart
        Reference coordinate chart (inventories in ``GtC``, transfer rates in ``yr^-1``).
    basis : ArrayLike
        Subspace loading matrix ``B`` of shape ``(n_active, n_modes)``.
    alpha : ArrayLike, optional
        Subspace mode amplitudes in ``R^m``, shape ``(n_modes,)`` (sole dynamic JAX leaf).
    """

    is_subspace: ClassVar[bool] = True
    alpha: jax.Array
    theta_0: tuple[float, ...] = eqx.field(static=True)
    basis_rows: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    _full_theta_0: tuple[float, ...] = eqx.field(static=True)
    _active_indices: tuple[int, ...] = eqx.field(static=True)
    _leaf_shapes: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _treedef: Any = eqx.field(static=True)
    _static_chart: CBMChart = eqx.field(static=True)

    def __init__(self, base_chart: CBMChart, basis: ArrayLike, *, alpha: ArrayLike | None = None):
        if not isinstance(base_chart, CBMChart):
            raise TypeError(f"base_chart must be a CBMChart, got {type(base_chart).__name__}.")
        if isinstance(base_chart, SubspaceChart):
            base_chart = base_chart.materialize_chart()
        # Partition base_chart so _static_chart holds only None + hashable Python metadata
        # (zero static JAX/NumPy arrays -> zero Equinox warnings & valid filter_jit hashing),
        # while active_parameter_mask() selects the non-gauge coordinates updated by B @ alpha.
        diff_chart, static_chart = eqx.partition(base_chart, eqx.is_inexact_array)
        leaves, treedef = jax.tree_util.tree_flatten(diff_chart)
        leaf_shapes = tuple(tuple(int(d) for d in x.shape) for x in leaves)
        full_arr = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in leaves]) if leaves else np.zeros((0,), dtype=np.float64)
        act_mask = np.asarray(base_chart.active_parameter_mask(), dtype=bool).reshape(-1)
        if act_mask.shape != full_arr.shape:
            raise ValueError(f"active_parameter_mask shape {act_mask.shape} != flattened leaves {full_arr.shape}.")
        act_idx = tuple(int(i) for i in np.flatnonzero(act_mask))
        basis_arr = np.asarray(basis, dtype=np.float64)
        if basis_arr.ndim != 2 or basis_arr.shape[0] != len(act_idx):
            raise ValueError(f"basis must have shape ({len(act_idx)}, n_modes), got {basis_arr.shape}.")
        m_modes = int(basis_arr.shape[1])
        alpha_arr = jnp.zeros((m_modes,), dtype=jnp.float64) if alpha is None else jnp.asarray(alpha, dtype=jnp.float64)
        if np.shape(alpha_arr) != (m_modes,):
            raise ValueError(f"alpha must have shape ({m_modes},), got {np.shape(alpha_arr)}.")
        self.alpha = alpha_arr
        self.theta_0 = tuple(float(v) for v in full_arr[list(act_idx)])
        self.basis_rows = tuple(tuple(float(v) for v in row) for row in basis_arr)
        self._full_theta_0 = tuple(float(v) for v in full_arr)
        self._active_indices, self._leaf_shapes, self._treedef, self._static_chart = act_idx, leaf_shapes, treedef, static_chart

    @property
    def is_detailed_balance(self) -> bool:  # type: ignore[override]
        return bool(self._static_chart.is_detailed_balance)

    @property
    def n_modes(self) -> int:
        return int(np.shape(self.alpha)[0])

    @property
    def prod_weights(self) -> Any:
        return getattr(self._static_chart, "prod_weights", None)

    @property
    def tie_matrix_rows(self) -> Any:
        return getattr(self._static_chart, "tie_matrix_rows", None)

    @property
    def base_log_rates_free(self) -> tuple[float, ...]:
        if isinstance(self._static_chart, _PerronChart):
            return self._full_theta_0[: math.prod(self._leaf_shapes[0])]
        raise AttributeError(f"{type(self._static_chart).__name__} has no base_log_rates_free.")

    @property
    def base_log_total_mass(self) -> float:
        if isinstance(self._static_chart, _PerronChart):
            if len(self._leaf_shapes) >= 2 and self._leaf_shapes[1] == ():
                return float(self._full_theta_0[math.prod(self._leaf_shapes[0])])
            return float(self._static_chart.log_total_mass)  # type: ignore[attr-defined]
        raise AttributeError(f"{type(self._static_chart).__name__} has no base_log_total_mass.")

    def with_alpha(self, alpha: ArrayLike) -> SubspaceChart:
        alpha_arr = jnp.asarray(alpha, dtype=jnp.float64)
        if np.shape(alpha_arr) != (self.n_modes,):
            raise ValueError(f"alpha must have shape ({self.n_modes},), got {np.shape(alpha_arr)}.")
        return eqx.tree_at(lambda c: c.alpha, self, alpha_arr)

    def materialize_chart(self) -> CBMChart:
        """Reconstruct the underlying :class:`CBMChart` at ``theta_0 + B @ alpha``."""
        theta_act = jnp.asarray(self.theta_0, dtype=jnp.float64)
        if self.n_modes > 0:
            theta_act = theta_act + jnp.asarray(self.basis_rows, dtype=jnp.float64) @ self.alpha
        theta_full = (
            theta_act if len(self._active_indices) == len(self._full_theta_0)
            else jnp.asarray(self._full_theta_0, dtype=jnp.float64).at[np.asarray(self._active_indices, dtype=np.int64)].set(theta_act)
        )
        rebuilt, offset = [], 0
        for shape in self._leaf_shapes:
            sz = math.prod(shape)
            rebuilt.append(theta_full[offset : offset + sz].reshape(shape))
            offset += sz
        return eqx.combine(jax.tree_util.tree_unflatten(self._treedef, rebuilt), self._static_chart)

    def _validate_topology(self, topology: Topology) -> None:
        self.materialize_chart()._validate_topology(topology)

    def edge_log_rates(self) -> jax.Array:
        base = self.materialize_chart()
        if hasattr(base, "edge_log_rates"):
            return base.edge_log_rates()  # type: ignore[no-any-return]
        raise AttributeError(f"{type(base).__name__} has no attribute 'edge_log_rates'.")

    def edge_rates(self, topology: Topology) -> jax.Array:
        return self.materialize_chart().edge_rates(topology)

    def rate_matrix_K(self, topology: Topology) -> jax.Array:
        return self.materialize_chart().rate_matrix_K(topology)

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        return self.materialize_chart().reservoir_masses(topology)

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        return self.materialize_chart().sink_rates(topology, decay_rate)

    def production_vector(self, topology: Topology) -> jax.Array:
        return self.materialize_chart().production_vector(topology)

    def relative_reservoir_masses(self, topology: Topology) -> jax.Array:
        return self.materialize_chart().relative_reservoir_masses(topology)

    def active_parameter_mask(self) -> np.ndarray:
        return np.ones((self.n_modes,), dtype=bool)

    def param_specs(self, prefix: str = "cbm", *, prior_sd: float = 1.0) -> tuple[Any, ...]:
        sd = _require_prior_sd(prior_sd)
        if self.n_modes == 0:
            return ()
        from .likelihood import ParamSpec

        return (ParamSpec(f"{prefix}.alpha", "identity", 0.0, sd),)


class _ChartFlagDescriptor:
    """Non-data descriptor delegating a boolean flag to ``chart`` without blocking subclass fields."""

    def __init__(self, attr: str) -> None:
        self._attr = attr

    def __get__(self, obj: CarbonBoxModel | None, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        chart = obj.__dict__.get("chart")
        return bool(getattr(chart, self._attr)) if isinstance(chart, CBMChart) else False


def _extract_prod_weights(cbm: CarbonBoxModel) -> tuple[float, ...] | jax.Array:
    """Return reservoir-index-ordered production weights of length ``cbm.n_boxes``."""
    pw = getattr(cbm, "prod_weights", None)
    if pw is not None and not isinstance(pw, jax.core.Tracer):
        pw_arr = np.asarray(pw, dtype=np.float64)
        if pw_arr.shape == (len(cbm.topology.prod_box_indices),):
            out = [0.0] * cbm.n_boxes
            for idx, val in zip(cbm.topology.prod_box_indices, pw_arr):
                out[int(idx)] = float(val)
            return tuple(out)
        return tuple(float(v) for v in pw_arr)
    return cbm.production_vector()


def _structurally_balanced_chart(cbm: CarbonBoxModel) -> BalancedChart | None:
    """Return an equivalent :class:`BalancedChart` directly for closed Kirchhoff-balanced models."""
    chart = cbm.chart.materialize_chart() if isinstance(cbm.chart, SubspaceChart) else cbm.chart
    if isinstance(chart, BalancedChart):
        return chart
    if isinstance(chart, ReversibleChart):
        src = np.asarray(cbm.topology.edges_src, dtype=np.int64)
        log_f = _scatter_sym_pairs(cbm.topology.n_edges, chart.pair_forward_edge, chart.pair_reverse_edge, chart.log_sym_fluxes)
        return BalancedChart(cbm.topology, log_f - chart.log_masses[src], jax.scipy.special.logsumexp(chart.log_masses), prod_weights=_extract_prod_weights(cbm))
    return None


def _box_norm_key(rk: Any) -> Any:
    if isinstance(rk, tuple) and len(rk) == 2:
        return (str(rk[0]).strip().lower(), _normalize_hemisphere(rk[1]))
    return rk.strip().lower() if isinstance(rk, str) else rk


def _lookup_box(rk: Any, lookup: dict[Any, int]) -> int:
    if rk in lookup:
        return lookup[rk]
    ck = _box_norm_key(rk)
    if ck in lookup:
        return lookup[ck]
    raise KeyError(f"Unknown reservoir {rk!r}.")


def _resolve_named_vector(spec: Mapping[Any, float] | Sequence[float] | None, n: int, lookup: dict[Any, int]) -> np.ndarray | None:
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        arr = np.asarray(spec, dtype=np.float64)
        if arr.shape != (n,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Named sequence must be finite with shape ({n},), got {arr.shape}.")
        return arr
    arr, seen = np.zeros(n, dtype=np.float64), set()
    for k, v in spec.items():
        idx, val = _lookup_box(k, lookup), float(v)
        if idx in seen:
            raise ValueError(f"Duplicate reservoir key {k!r} in named vector.")
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value {v!r} for reservoir {k!r}.")
        seen.add(idx)
        arr[idx] = val
    return arr


_TROP_BOX_NAMES = frozenset({"troposphere", "trop"})
_STRAT_BOX_NAMES = frozenset({"stratosphere", "strat"})


def _norm_box_token(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def _check_hemi_prefix(rk: Any, bname: str, hemi: str, has_hemi: bool) -> None:
    tok = _norm_box_token(bname)
    pref = "north" if tok.startswith("nh_") else ("south" if tok.startswith("sh_") else None)
    if pref is not None and (not has_hemi or hemi != pref):
        raise ValueError(f"Hemispheric prefix in reservoir key {rk!r} is invalid; use 2-tuple keys ('Name', 'north'|'south').")


def _parse_reservoir_items(items: Sequence[tuple[Any, Any]]) -> tuple[bool, list[str], list[str], dict[Any, int]]:
    has_hemi = isinstance(items[0][0], tuple)
    if not all((isinstance(rk, tuple) and len(rk) == 2 and isinstance(rk[0], str)) if has_hemi else isinstance(rk, str) for rk, _ in items):
        raise ValueError("Reservoir keys must be either all str names or all (name: str, hemisphere) 2-tuples.")
    names, hemis, lookup = [], [], {}
    for idx, (rk, _) in enumerate(items):
        ck = _box_norm_key(rk)
        if ck in lookup:
            raise ValueError(f"Duplicate reservoir key {rk!r}.")
        bname = str(rk[0]) if has_hemi else str(rk)
        hemi = _normalize_hemisphere(rk[1]) if has_hemi else "none"
        _check_hemi_prefix(rk, bname, hemi, has_hemi)
        lookup[ck] = lookup[rk] = idx
        names.append(bname)
        hemis.append(hemi)
    return has_hemi, names, hemis, lookup


def _resolve_default_production(
    names: Sequence[str], hemis: Sequence[str], has_hemi: bool, trop_idx: tuple[int, ...]
) -> tuple[tuple[int, ...], np.ndarray]:
    strat_idx = tuple(i for i, bname in enumerate(names) if _norm_box_token(bname) in _STRAT_BOX_NAMES and i not in trop_idx)
    if not strat_idx:
        return trop_idx, np.full((len(trop_idx),), 1.0 / len(trop_idx), dtype=np.float64)
    strat_h = {hemis[i] for i in strat_idx}
    if len(strat_idx) != len(trop_idx) or (has_hemi and (len(strat_h) != len(strat_idx) or strat_h != {hemis[i] for i in trop_idx})):
        raise ValueError("Could not infer cosmic-ray production split unambiguously; pass production=... explicitly.")
    prod_idx = tuple(sorted((*strat_idx, *trop_idx)))
    w_s, w_t, strat_set = 0.70 / len(strat_idx), 0.30 / len(trop_idx), set(strat_idx)
    return prod_idx, np.array([w_s if i in strat_set else w_t for i in prod_idx], dtype=np.float64)


def _resolve_troposphere_indices(
    troposphere: Any | Sequence[Any] | None, names: Sequence[str], hemis: Sequence[str], has_hemi: bool, lookup: dict[Any, int]
) -> tuple[int, ...]:
    if troposphere is None:
        trop_idx = tuple(i for i, n in enumerate(names) if _norm_box_token(n) in _TROP_BOX_NAMES)
        if not trop_idx:
            raise ValueError("Could not infer tropospheric reservoir; pass troposphere=<reservoir_name> explicitly.")
        if (len(trop_idx) != 1) if not has_hemi else (len({hemis[i] for i in trop_idx}) != len(trop_idx)):
            raise ValueError(f"Ambiguous tropospheric reservoir match {[names[i] for i in trop_idx]!r}; pass troposphere=...")
        return trop_idx
    is_hemi_key = has_hemi and isinstance(troposphere, tuple) and len(troposphere) == 2 and isinstance(troposphere[0], str)
    raw_items = [troposphere] if (isinstance(troposphere, str) or is_hemi_key or not isinstance(troposphere, Sequence)) else list(troposphere)
    resolved: list[int] = []
    for item in raw_items:
        if has_hemi and isinstance(item, str):
            matches = [i for i, bname in enumerate(names) if bname.strip().lower() == item.strip().lower()]
            if not matches:
                raise KeyError(f"Unknown reservoir {item!r}.")
            resolved.extend(matches)
        else:
            resolved.append(_lookup_box(item, lookup))
    if not resolved or len(set(resolved)) != len(resolved):
        raise ValueError(f"troposphere must specify one or more unique valid reservoirs, got {troposphere!r}.")
    return tuple(resolved)


def _chart_from_state(
    topo: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, chart: str, *,
    prod_weights: Sequence[float] | ArrayLike | None = None, sink_rates: ArrayLike | None = None,
) -> CBMChart:
    """Instantiate a :class:`CBMChart` of type ``chart`` from explicit physical state."""
    if chart == "fixed":
        return FixedChart(topo, masses, edge_fluxes, prod_weights=prod_weights, sink_rates=sink_rates)
    s_jax = None if sink_rates is None else _require_1d(sink_rates, topo.n_boxes, "sink_rates", strict_pos=False)
    has_sinks = s_jax is not None and bool(np.any(np.asarray(s_jax, dtype=np.float64) > 0.0))
    if chart == "open":
        if not has_sinks:
            raise ValueError("'open' chart requires at least one positive sink rate (pass sinks=...).")
        assert s_jax is not None
        return OpenChart.from_masses_and_fluxes(topo, masses, edge_fluxes, s_jax, prod_weights=prod_weights)
    if chart in ("balanced", "reversible"):
        if has_sinks:
            raise ValueError(f"{chart!r} chart does not allow positive sinks; use chart='open'.")
        return (BalancedChart if chart == "balanced" else ReversibleChart).from_masses_and_fluxes(topo, masses, edge_fluxes, prod_weights=prod_weights)
    raise ValueError(f"Unknown chart={chart!r}; expected 'fixed', 'balanced', 'reversible', or 'open'.")


def _resolve_subspace_basis(base_chart: CBMChart, spectrum_or_basis: Any, n_modes: int | None) -> np.ndarray:
    """Resolve active-parameter subspace basis ``(d_active, m)`` from Fisher spectrum, matrix, or None."""
    act_mask = np.asarray(base_chart.active_parameter_mask(), dtype=bool).reshape(-1)
    d_full, d_act = int(act_mask.size), int(np.sum(act_mask))
    if spectrum_or_basis is None:
        mat = np.eye(d_act, dtype=np.float64)
    elif hasattr(spectrum_or_basis, "parameter_loadings"):
        loadings = np.asarray(spectrum_or_basis.parameter_loadings, dtype=np.float64)
        if loadings.ndim != 2 or loadings.shape[0] != d_full:
            raise ValueError(f"spectrum.parameter_loadings shape {loadings.shape} != flattened chart count {d_full}.")
        mat = loadings[act_mask, :]
    else:
        mat = np.asarray(spectrum_or_basis, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != d_act:
            raise ValueError(f"basis must have shape ({d_act}, n_modes), got {mat.shape}.")
    m = int(mat.shape[1]) if n_modes is None else int(n_modes)
    if not (0 <= m <= mat.shape[1]):
        raise ValueError(f"n_modes must satisfy 0 <= n_modes <= {mat.shape[1]}, got {m}.")
    return mat[:, :m]


class CarbonBoxModel(zdx.Base):
    """Concrete immutable ``zodiax`` Carbon Box Model combining :class:`Topology` and :class:`CBMChart`."""

    topology: Topology = eqx.field(static=True)
    chart: CBMChart | None = None
    decay_rate: float = eqx.field(static=True, default=DECAY_CAMBRIDGE)

    is_detailed_balance: ClassVar[Any] = _ChartFlagDescriptor("is_detailed_balance")
    is_subspace: ClassVar[Any] = _ChartFlagDescriptor("is_subspace")

    def __init__(self, topology: Topology, chart: CBMChart, *, decay_rate: float = DECAY_CAMBRIDGE):
        _require_topology(topology)
        if not isinstance(chart, CBMChart):
            raise TypeError(f"chart must be a CBMChart, got {type(chart).__name__}.")
        decay_val = _require_decay_rate(decay_rate)
        chart._validate_topology(topology)
        self.topology, self.chart, self.decay_rate = topology, chart, decay_val

    def __getattr__(self, name: str) -> Any:
        if not (name.startswith("__") and name.endswith("__")):
            chart = self.__dict__.get("chart")
            if isinstance(chart, CBMChart) and hasattr(chart, name):
                return getattr(chart, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def n_boxes(self) -> int:
        return self.topology.n_boxes

    @property
    def deep_sink_rate(self) -> jax.Array:
        base = self.chart.materialize_chart() if isinstance(self.chart, SubspaceChart) else self.chart
        if isinstance(base, EffectiveChart):
            return self.sink_rates()[-1]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute 'deep_sink_rate'")

    def active_parameter_mask(self) -> np.ndarray:
        if isinstance(self.chart, CBMChart):
            return self.chart.active_parameter_mask()
        leaves = jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_inexact_array))
        return np.ones((sum(int(x.size) for x in leaves),), dtype=bool)

    def box_index(self, name: str = "Troposphere", hemisphere: str | None = None) -> int:
        return self.topology.box_index(name=name, hemisphere=hemisphere)

    def edge_rates(self) -> jax.Array:
        if isinstance(self.chart, CBMChart):
            return self.chart.edge_rates(self.topology)
        raise NotImplementedError

    def rate_matrix_K(self) -> jax.Array:
        if isinstance(self.chart, CBMChart):
            return self.chart.rate_matrix_K(self.topology)
        return _assemble_rate_matrix(self.n_boxes, self.topology.edges_src, self.topology.edges_dst, self.edge_rates())

    def sink_rates(self) -> jax.Array:
        return self.chart.sink_rates(self.topology, self.decay_rate) if isinstance(self.chart, CBMChart) else jnp.zeros((self.n_boxes,), dtype=jnp.float64)

    def matrix_A(self) -> jax.Array:
        return self.rate_matrix_K() - jnp.diag(self.sink_rates()) - float(self.decay_rate) * jnp.eye(self.n_boxes, dtype=jnp.float64)

    def production_vector(self) -> jax.Array:
        if isinstance(self.chart, CBMChart):
            return self.chart.production_vector(self.topology)
        pw = getattr(self, "prod_weights", None)
        if pw is None:
            raise NotImplementedError
        return _make_prod_vector(self.n_boxes, self.topology.prod_box_indices, pw)

    def reservoir_masses(self) -> jax.Array:
        if isinstance(self.chart, CBMChart):
            return self.chart.reservoir_masses(self.topology)
        raise NotImplementedError

    def relative_reservoir_masses(self) -> jax.Array:
        if isinstance(self.chart, CBMChart):
            return self.chart.relative_reservoir_masses(self.topology)
        m_0 = self.reservoir_masses()
        return m_0 / jnp.sum(m_0[jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)])

    def flux_matrix(self) -> jax.Array:
        off_diag = jnp.transpose(self.rate_matrix_K()) * self.reservoir_masses()[:, None]
        return jnp.where(jnp.eye(self.n_boxes, dtype=bool), 0.0, off_diag)

    def reservoir_masses_at(self, t: ArrayLike) -> jax.Array:
        del t
        return self.reservoir_masses()

    def matrix_A_at(self, t: ArrayLike) -> jax.Array:
        del t
        return self.matrix_A()

    def kirchhoff_residual(self) -> jax.Array:
        F = self.flux_matrix()
        return jnp.sum(F, axis=1) - jnp.sum(F, axis=0)

    def _warn_if_effective_cal_mismatch(self, q_std: ArrayLike, alpha_unit: ArrayLike) -> None:
        base = self.chart.materialize_chart() if isinstance(self.chart, SubspaceChart) else self.chart
        if not (isinstance(base, EffectiveChart) and base.calibrate_deep_sink):
            return
        if isinstance(q_std, jax.core.Tracer) or isinstance(alpha_unit, jax.core.Tracer):
            return
        q_prod = float(np.asarray(q_std, dtype=np.float64)) * float(np.asarray(alpha_unit, dtype=np.float64))
        cal_prod = base.q_std_cal * base.alpha_unit_cal
        if not math.isclose(q_prod, cal_prod, rel_tol=1e-9, abs_tol=0.0):
            warnings.warn(
                f"EffectiveChart deep-sink rate was calibrated at q_std*alpha_unit={cal_prod:.6e}, "
                f"but steady_state_c14 received {q_prod:.6e}; pass matching (q_std, alpha_unit) to EffectiveChart.",
                UserWarning, stacklevel=3,
            )

    def steady_state_c14(self, q_std: ArrayLike = DEFAULT_Q_STD, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR) -> jax.Array:
        self._warn_if_effective_cal_mismatch(q_std, alpha_unit)
        scale = jnp.asarray(alpha_unit, dtype=jnp.float64) * jnp.asarray(q_std, dtype=jnp.float64)
        return jnp.linalg.solve(-self.matrix_A(), scale * self.production_vector())

    def reference_specific_activity(self, q_std: ArrayLike = DEFAULT_Q_STD, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR) -> jax.Array:
        trop_idx = jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)
        y_ss = self.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
        return jnp.sum(y_ss[trop_idx]) / jnp.sum(self.reservoir_masses()[trop_idx])

    def steady_state_d14c(self, q_std: ArrayLike = DEFAULT_Q_STD, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR) -> jax.Array:
        trop_idx = jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)
        y_ss = self.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
        return 1000.0 * ((y_ss / jnp.sum(y_ss[trop_idx])) / self.relative_reservoir_masses() - 1.0)

    def production_for_target_c14(
        self, target_c14: ArrayLike, *, box: int | str | None = None, hemisphere: str | None = None, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR
    ) -> jax.Array:
        unit_vec = jnp.linalg.solve(-self.matrix_A(), self.production_vector())
        if isinstance(box, int):
            unit_y = unit_vec[box]
        elif isinstance(box, str):
            unit_y = unit_vec[self.box_index(box, hemisphere=hemisphere)]
        elif hemisphere is not None:
            unit_y = unit_vec[self.box_index("Troposphere", hemisphere=hemisphere)]
        else:
            unit_y = jnp.sum(unit_vec[jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)])
        return jnp.asarray(target_c14, dtype=jnp.float64) / (jnp.asarray(alpha_unit, dtype=jnp.float64) * unit_y)

    def residence_times(self) -> jax.Array:
        exit_rate = -jnp.diag(self.rate_matrix_K()) + self.sink_rates()
        return jnp.where(exit_rate > 0.0, 1.0 / jnp.where(exit_rate > 0.0, exit_rate, 1.0), jnp.inf)

    def with_chart(self, chart: CBMChart) -> CarbonBoxModel:
        return CarbonBoxModel(self.topology, chart, decay_rate=self.decay_rate)

    def with_alpha(self, alpha: ArrayLike) -> CarbonBoxModel:
        if not isinstance(self.chart, SubspaceChart):
            raise TypeError(f"with_alpha() requires a SubspaceChart model, got {type(self.chart).__name__}.")
        return eqx.tree_at(lambda m: m.chart, self, self.chart.with_alpha(alpha))

    def to_subspace(self, spectrum_or_basis: Any = None, n_modes: int | None = None, *, alpha: ArrayLike | None = None) -> CarbonBoxModel:
        if not isinstance(self.chart, CBMChart):
            raise TypeError("to_subspace() requires a chart-backed CarbonBoxModel.")
        base = self.chart.materialize_chart() if isinstance(self.chart, SubspaceChart) else self.chart
        return CarbonBoxModel(self.topology, SubspaceChart(base, _resolve_subspace_basis(base, spectrum_or_basis, n_modes), alpha=alpha), decay_rate=self.decay_rate)

    def unproject(self) -> CarbonBoxModel:
        if not isinstance(self.chart, SubspaceChart):
            raise TypeError(f"unproject() requires a SubspaceChart model, got {type(self.chart).__name__}.")
        return CarbonBoxModel(self.topology, self.chart.materialize_chart(), decay_rate=self.decay_rate)

    def to_fixed(self) -> CarbonBoxModel:
        masses = self.reservoir_masses()
        edge_fluxes = jnp.zeros((0,), dtype=jnp.float64) if self.topology.n_edges == 0 else self.edge_rates() * masses[np.asarray(self.topology.edges_src, dtype=np.int64)]
        return CarbonBoxModel(self.topology, FixedChart(self.topology, masses, edge_fluxes, prod_weights=_extract_prod_weights(self), sink_rates=self.sink_rates()), decay_rate=self.decay_rate)

    def to_balanced(self, *, tie_matrix: ArrayLike | None = None, symmetric_edge_groups: Sequence[Sequence[int]] | None = None) -> CarbonBoxModel:
        if tie_matrix is None and symmetric_edge_groups is None:
            fast_chart = _structurally_balanced_chart(self)
            if fast_chart is not None:
                return CarbonBoxModel(self.topology, fast_chart, decay_rate=self.decay_rate)
        base = self.chart.materialize_chart() if isinstance(self.chart, SubspaceChart) else self.chart
        if isinstance(base, OpenChart) or (isinstance(base, EffectiveChart) and base.calibrate_deep_sink):
            raise ValueError("balanced chart does not allow positive sinks; use chart='open'.")
        sinks = self.sink_rates()
        if isinstance(sinks, jax.core.Tracer):
            raise ValueError("to_balanced() cannot verify zero sink_rates on traced arrays under jax.jit.")
        if np.any(np.asarray(sinks, dtype=np.float64) > 0.0):
            raise ValueError("balanced chart does not allow positive sinks; use chart='open'.")
        masses = self.reservoir_masses()
        flx = self.edge_rates() * masses[np.asarray(self.topology.edges_src, dtype=np.int64)] if self.topology.n_edges > 0 else jnp.zeros((0,), dtype=jnp.float64)
        chart = BalancedChart.from_masses_and_fluxes(self.topology, masses, flx, prod_weights=_extract_prod_weights(self), tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        return CarbonBoxModel(self.topology, chart, decay_rate=self.decay_rate)

    def param_specs(self, prefix: str = "cbm", **kwargs: Any) -> tuple[Any, ...]:
        if isinstance(self.chart, CBMChart):
            return self.chart.param_specs(prefix=prefix, **kwargs)
        if any(int(x.size) > 0 for x in jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_inexact_array))):
            raise NotImplementedError(f"{type(self).__name__} must implement param_specs().")
        if kwargs:
            raise TypeError(f"{type(self).__name__}.param_specs() got unexpected keyword argument(s): {sorted(kwargs)}")
        return ()

    def summary(self) -> str:
        cname = type(self.chart).__name__ if isinstance(self.chart, CBMChart) else type(self).__name__
        masses, taus, sinks = np.asarray(self.reservoir_masses()), np.asarray(self.residence_times()), np.asarray(self.sink_rates())
        prod, d14c = np.asarray(self.production_vector()), np.asarray(self.steady_state_d14c())
        r_ref, max_imb = float(self.reference_specific_activity()), float(jnp.max(jnp.abs(self.kirchhoff_residual())))
        lines = [
            f"CarbonBoxModel (chart={cname}, n_boxes={self.n_boxes}, n_edges={self.topology.n_edges}, R_ref={r_ref:.4f} kg/GtC, max|dF|={max_imb:.2e} GtC/yr)",
            f"{'Idx':>3}  {'Reservoir':<28} {'Mass [GtC]':>12} {'Tau [yr]':>10} {'Sink [yr^-1]':>12} {'Prod':>6} {'d14C_ss [permil]':>16}",
            "-" * 95,
        ]
        for i, (bname, bhemi) in enumerate(zip(self.topology.box_names, self.topology.hemispheres)):
            lbl = f"{bname} ({bhemi[0].upper()})" if self.topology.is_hemispheric else bname
            lines.append(f"{i:>3d}  {lbl:<28.28} {masses[i]:>12.2f} {taus[i]:>10.2f} {sinks[i]:>12.4e} {prod[i]:>6.2f} {d14c[i]:>+16.2f}")
        return "\n".join(lines)

    @classmethod
    def effective(cls, K: int = 3, *, decay_rate: float = DECAY_CAMBRIDGE, **chart_kwargs: Any) -> CarbonBoxModel:
        """Construct a ``K``-box mammillary :class:`CarbonBoxModel` backed by :class:`EffectiveChart`."""
        return CarbonBoxModel(Topology.mammillary(K), EffectiveChart(K=K, **chart_kwargs), decay_rate=decay_rate)

    @classmethod
    def one_box(
        cls, mass: float = GUTTLER15_TROP_MASS_GTC, sink_rate: float = 0.088, *,
        name: str = "Troposphere", chart: Literal["open", "fixed"] = "open", decay_rate: float = DECAY_CAMBRIDGE,
    ) -> CarbonBoxModel:
        """Construct a 1-box :class:`CarbonBoxModel` (``chart='open'`` or ``'fixed'``)."""
        m_val, s_val = float(mass), float(sink_rate)
        if not (math.isfinite(m_val) and m_val > 0.0):
            raise ValueError(f"mass must be finite and > 0, got {mass!r}.")
        topo = Topology.one_box(name=name)
        if chart == "open":
            if not (math.isfinite(s_val) and s_val > 0.0):
                raise ValueError(f"sink_rate must be finite and > 0 for chart='open', got {sink_rate!r}.")
            chart_obj: CBMChart = OpenChart(topo, jnp.zeros((0,), dtype=jnp.float64), math.log(m_val), jnp.asarray([math.log(s_val)], dtype=jnp.float64), open_box_indices=(0,))
        elif chart == "fixed":
            if not (math.isfinite(s_val) and s_val >= 0.0):
                raise ValueError(f"sink_rate must be finite and >= 0 for chart='fixed', got {sink_rate!r}.")
            chart_obj = FixedChart(topo, [m_val], [], sink_rates=[s_val])
        else:
            raise ValueError(f"chart must be 'open' or 'fixed' for one_box(), got {chart!r}.")
        return CarbonBoxModel(topo, chart_obj, decay_rate=decay_rate)

    @classmethod
    def from_flux_matrix(
        cls, box_names: Sequence[str], masses: ArrayLike, flux_matrix: ArrayLike, *,
        hemispheres: Sequence[str | None] | None = None, prod_coefficients: ArrayLike | None = None,
        sink_rates: ArrayLike | None = None, decay_rate: float = DECAY_CAMBRIDGE, check_scc: bool = True,
    ) -> CarbonBoxModel:
        """Construct a :class:`FixedChart` model from a dense ``(n, n)`` gross flux matrix."""
        F = np.asarray(flux_matrix, dtype=np.float64)
        src_idx, dst_idx = np.nonzero(F > 0.0)
        prod_idx = None if prod_coefficients is None else tuple(int(i) for i in np.flatnonzero(np.asarray(prod_coefficients, dtype=np.float64) > 0.0))
        topo = Topology(box_names, src_idx.tolist(), dst_idx.tolist(), hemispheres=hemispheres, prod_box_indices=prod_idx, check_scc=check_scc)
        return CarbonBoxModel(topo, FixedChart(topo, masses, F[src_idx, dst_idx], prod_weights=prod_coefficients, sink_rates=sink_rates), decay_rate=decay_rate)

    @classmethod
    def from_boxes(
        cls, masses: Mapping[Any, float] | Sequence[tuple[Any, float]], fluxes: Sequence[tuple[Any, Any, float]], *,
        production: Mapping[Any, float] | Sequence[float] | None = None, sinks: Mapping[Any, float] | Sequence[float] | None = None,
        troposphere: Any | Sequence[Any] | None = None, chart: Literal["fixed", "balanced", "reversible", "open"] = "fixed",
        decay_rate: float = DECAY_CAMBRIDGE,
    ) -> CarbonBoxModel:
        """Construct a :class:`CarbonBoxModel` by reservoir name rather than 0-based indices.

        Parameters
        ----------
        masses : Mapping[key, float] | Sequence[tuple[key, float]]
            Steady-state ``12C`` reservoir inventories ``M_0`` in ``GtC`` (strictly positive).
        fluxes : Sequence[tuple[key, key, float]]
            Directed gross ``12C`` inter-box fluxes in ``GtC yr^-1`` (strictly positive).
        production, sinks : Mapping[key, float] | Sequence[float], optional
            Cosmic-ray ``14C`` weights and open loss rates ``k_sink`` in ``yr^-1``.
        troposphere : key | Sequence[key], optional
            Reservoir key(s) defining global reference tropospheric box(es) ``T``.
        chart : {"fixed", "balanced", "reversible", "open"}, optional
            Coordinate chart class to instantiate (default ``"fixed"``).
        decay_rate : float, optional
            Radiocarbon decay constant ``lambda_14`` in ``yr^-1``.
        """
        items = list(masses.items()) if isinstance(masses, Mapping) else list(masses)
        if not items:
            raise ValueError("masses must be non-empty with finite strictly positive values.")
        has_hemi, names, hemis, lookup = _parse_reservoir_items(items)
        m_arr = np.asarray(_require_1d([float(m) for _, m in items], len(names), "masses", strict_pos=True), dtype=np.float64)
        flx_arr = np.asarray(_require_1d([float(f) for _, _, f in fluxes], len(fluxes), "fluxes", strict_pos=True), dtype=np.float64)
        src_l, dst_l = [_lookup_box(s_k, lookup) for s_k, _, _ in fluxes], [_lookup_box(d_k, lookup) for _, d_k, _ in fluxes]
        trop_idx = _resolve_troposphere_indices(troposphere, names, hemis, has_hemi, lookup)
        p_arr = _resolve_named_vector(production, len(names), lookup)
        if p_arr is not None and (np.any(p_arr < 0.0) or float(np.sum(p_arr)) <= 0.0):
            raise ValueError("production weights must be finite, non-negative, and have positive sum.")
        prod_idx, prod_w = (
            _resolve_default_production(names, hemis, has_hemi, trop_idx) if p_arr is None
            else (pts := tuple(int(i) for i in np.flatnonzero(p_arr > 0.0)), p_arr[list(pts)])
        )
        s_vec = _resolve_named_vector(sinks, len(names), lookup)
        s_arr = np.zeros(len(names), dtype=np.float64) if s_vec is None else s_vec
        if np.any(s_arr < 0.0):
            raise ValueError("sinks must be finite and non-negative.")
        topo = Topology(names, src_l, dst_l, hemispheres=(tuple(hemis) if has_hemi else None), prod_box_indices=prod_idx, trop_box_indices=trop_idx, check_scc=True)
        return CarbonBoxModel(topo, _chart_from_state(topo, m_arr, flx_arr, chart, prod_weights=prod_w, sink_rates=s_arr), decay_rate=decay_rate)


def _split_cbm_kw(kw: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    out = dict(kw)
    pf = out.pop("prod_fractions", None)
    if pf is not None:
        out["prod_weights"] = pf
    return float(out.pop("decay_rate", DECAY_CAMBRIDGE)), out


class FixedCBM(CarbonBoxModel):
    """Carbon Box Model wrapping :class:`FixedChart`."""

    def __init__(self, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, **kwargs: Any):
        dr, ckw = _split_cbm_kw(kwargs)
        super().__init__(topology, FixedChart(topology, masses, edge_fluxes, **ckw), decay_rate=dr)

    @classmethod
    def from_flux_matrix(cls, box_names: Sequence[str], masses: ArrayLike, flux_matrix: ArrayLike, **kwargs: Any) -> FixedCBM:
        m = CarbonBoxModel.from_flux_matrix(box_names, masses, flux_matrix, **kwargs)
        fc: FixedChart = m.chart  # type: ignore[assignment]
        return cls(m.topology, fc.masses, fc.edge_fluxes, prod_weights=fc.prod_weights, sink_rates=fc.sink_rates_arr, decay_rate=m.decay_rate)

    @classmethod
    def from_spec(cls, spec: Any, *, decay_rate: float = DECAY_CAMBRIDGE) -> FixedCBM:
        return cls(Topology.from_spec(spec), spec.masses, [float(f) for _, _, f in spec.edges if float(f) > 0.0], prod_weights=spec.prod_coefficients, sink_rates=spec.sink_rates, decay_rate=decay_rate)


class BalancedCBM(CarbonBoxModel):
    """Unconstrained equilibrium flow-balanced CBM wrapping :class:`BalancedChart`."""

    def __init__(self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike, **kwargs: Any):
        dr, ckw = _split_cbm_kw(kwargs)
        super().__init__(topology, BalancedChart(topology, log_rates_free, log_total_mass, **ckw), decay_rate=dr)

    @classmethod
    def from_masses_and_fluxes(cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, **kwargs: Any) -> BalancedCBM:
        dr, ckw = _split_cbm_kw(kwargs)
        c = BalancedChart.from_masses_and_fluxes(topology, masses, edge_fluxes, **ckw)
        return cls(topology, c.log_rates_free, c.log_total_mass, decay_rate=dr, **ckw)

    @classmethod
    def from_spec(cls, spec: Any, *, tie_symmetric: bool = False, decay_rate: float = DECAY_CAMBRIDGE) -> BalancedCBM:
        flx = [float(f) for _, _, f in spec.edges if float(f) > 0.0]
        return cls.from_masses_and_fluxes(Topology.from_spec(spec), spec.masses, flx, prod_weights=spec.prod_coefficients, symmetric_edge_groups=(spec.symmetric_edge_groups if tie_symmetric else None), decay_rate=decay_rate)


class ReversibleCBM(CarbonBoxModel):
    """Detailed-balance CBM wrapping :class:`ReversibleChart`."""

    def __init__(self, topology: Topology, log_masses: ArrayLike, log_sym_fluxes: ArrayLike, **kwargs: Any):
        dr, ckw = _split_cbm_kw(kwargs)
        super().__init__(topology, ReversibleChart(topology, log_masses, log_sym_fluxes, **ckw), decay_rate=dr)

    @classmethod
    def from_masses_and_fluxes(cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, **kwargs: Any) -> ReversibleCBM:
        dr, ckw = _split_cbm_kw(kwargs)
        c = ReversibleChart.from_masses_and_fluxes(topology, masses, edge_fluxes, **ckw)
        return cls(topology, c.log_masses, c.log_sym_fluxes, decay_rate=dr, **ckw)


class OpenCBM(CarbonBoxModel):
    """Perron–Frobenius CBM with explicit open deep-reservoir loss wrapping :class:`OpenChart`."""

    def __init__(self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike, log_sink_rates: ArrayLike, **kwargs: Any):
        dr, ckw = _split_cbm_kw(kwargs)
        super().__init__(topology, OpenChart(topology, log_rates_free, log_total_mass, log_sink_rates, **ckw), decay_rate=dr)

    @classmethod
    def from_masses_and_fluxes(cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, sink_rates: ArrayLike, **kwargs: Any) -> OpenCBM:
        dr, ckw = _split_cbm_kw(kwargs)
        c = OpenChart.from_masses_and_fluxes(topology, masses, edge_fluxes, sink_rates, **ckw)
        ckw["open_box_indices"] = c.open_box_indices
        return cls(topology, c.log_rates_free, c.log_total_mass, c.log_sink_rates, decay_rate=dr, **ckw)

    @classmethod
    def from_spec(cls, spec: Any, *, tie_symmetric: bool = False, decay_rate: float = DECAY_CAMBRIDGE) -> OpenCBM:
        flx = [float(f) for _, _, f in spec.edges if float(f) > 0.0]
        return cls.from_masses_and_fluxes(Topology.from_spec(spec), spec.masses, flx, spec.sink_rates, prod_weights=spec.prod_coefficients, symmetric_edge_groups=(spec.symmetric_edge_groups if tie_symmetric else None), decay_rate=decay_rate)


class EffectiveCBM(CarbonBoxModel):
    """Minimal gauge-free ``K``-box mammillary CBM wrapping :class:`EffectiveChart`."""

    def __init__(self, K: int = 3, *, decay_rate: float = DECAY_CAMBRIDGE, **chart_kwargs: Any):
        super().__init__(Topology.mammillary(K), EffectiveChart(K=K, **chart_kwargs), decay_rate=decay_rate)


class SubspaceCBM(CarbonBoxModel):
    """Flow-balanced Perron–Frobenius CBM restricted to a linear log-rate subspace via :class:`SubspaceChart`."""

    def __init__(
        self, topology: Topology, base_log_rates_free: Sequence[float] | ArrayLike, basis: ArrayLike, base_log_total_mass: float, **kwargs: Any
    ):
        alpha = kwargs.pop("alpha", None)
        dr, ckw = _split_cbm_kw(kwargs)
        base_chart = BalancedChart(topology, np.asarray(base_log_rates_free, dtype=np.float64).reshape(-1), float(base_log_total_mass), **ckw)
        super().__init__(topology, SubspaceChart(base_chart, basis, alpha=alpha), decay_rate=dr)

    def log_rates_free(self) -> jax.Array:
        return self.chart.materialize_chart().log_rates_free  # type: ignore[union-attr,no-any-return]

    def to_balanced_cbm(self) -> BalancedCBM:
        bal: BalancedChart = self.chart.materialize_chart()  # type: ignore[union-attr,assignment]
        return BalancedCBM(self.topology, bal.log_rates_free, bal.log_total_mass, prod_weights=_extract_prod_weights(self), tie_matrix=bal.tie_matrix_rows, decay_rate=self.decay_rate)

    @classmethod
    def from_fisher(cls, base_cbm: CarbonBoxModel, spectrum: Any, n_modes: int) -> SubspaceCBM:
        if not (isinstance(base_cbm, BalancedCBM) or (isinstance(base_cbm, CarbonBoxModel) and isinstance(base_cbm.chart, BalancedChart))):
            raise TypeError(f"SubspaceCBM.from_fisher expects a BalancedCBM or BalancedChart CarbonBoxModel, got {type(base_cbm).__name__}.")
        m = int(n_modes)
        if m < 1:
            raise ValueError(f"n_modes must be >= 1, got {m}.")
        bal: BalancedChart = base_cbm.chart  # type: ignore[assignment]
        basis = _resolve_subspace_basis(bal, spectrum, m)
        return cls(
            base_cbm.topology, np.asarray(bal.log_rates_free, dtype=np.float64), basis, float(bal.log_total_mass),
            alpha=jnp.zeros((m,), dtype=jnp.float64), prod_weights=_extract_prod_weights(base_cbm),
            tie_matrix=bal.tie_matrix_rows, decay_rate=base_cbm.decay_rate,
        )


FisherSubspaceCBM = SubspaceCBM
