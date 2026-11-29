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
import copy
import dataclasses
import itertools
import math
from typing import Any, ClassVar, Literal, NamedTuple
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
import zodiax as zdx

from ._utils import _concrete, _concrete_scalar_f64
from .constants import (
    ALPHA_ATOMS_CM2_S_TO_KG_YR, DECAY_CAMBRIDGE, DEFAULT_Q_STD,
    GUTTLER15_R_REF_KG_PER_GTC, GUTTLER15_TROP_MASS_GTC)

__all__ = [
    "tarjan_scc", "Topology", "CBMChart", "FixedChart", "BalancedChart", "ReversibleChart",
    "OpenChart", "EffectiveChart", "SubspaceChart", "CarbonBoxModel", "FixedCBM", "BalancedCBM",
    "SubspaceCBM", "FisherSubspaceCBM", "ReversibleCBM", "OpenCBM", "EffectiveCBM"]

ProdWeightsArg = Sequence[float] | ArrayLike | None
TieGroupsArg = Sequence[Sequence[int]] | None

_HEMI_MAP = {"none": "none", "": "none", "global": "none", "north": "north", "n": "north",
             "nh": "north", "south": "south", "s": "south", "sh": "south"}
_TROP_BOX_NAMES = frozenset({"troposphere", "trop"})
_STRAT_BOX_NAMES = frozenset({"stratosphere", "strat"})
_DEFAULT_PROD_BOX_NAMES = _STRAT_BOX_NAMES | _TROP_BOX_NAMES


def _norm_box_token(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def _normalize_hemisphere(h: str | None) -> str:
    if h is None:
        return "none"
    out = _HEMI_MAP.get(str(h).strip().lower())
    if out is None:
        raise ValueError(f"Invalid hemisphere {h!r}; expected 'none', 'north', or 'south'.")
    return out


def _make_spec(prefix: str, leaf: str, bijector: str, mean: Any, sd: float) -> Any:
    from .likelihood import ParamSpec

    stripped = str(prefix).strip().rstrip(".")
    path = f"{stripped}.{leaf}" if stripped else leaf
    return ParamSpec(path, bijector, mean, sd)  # type: ignore[arg-type]


def _prior_mean(center: str, nominal: Any, current: Any) -> Any:
    if center not in ("nominal", "current"):
        raise ValueError(f"center must be 'nominal' or 'current', got {center!r}.")
    if center == "nominal" and nominal is not None:
        return nominal if isinstance(nominal, float) else np.asarray(nominal, dtype=np.float64)
    return current


def tarjan_scc(
    n_nodes: int, edges_src: Sequence[int], edges_dst: Sequence[int]) -> list[tuple[int, ...]]:
    """Compute strongly connected components of a directed graph via Tarjan's algorithm.

    Parameters
    ----------
    n_nodes : int
        Number of graph vertices ``n >= 1``.
    edges_src, edges_dst : Sequence[int]
        0-based source and destination vertex index sequences of equal length.

    Returns
    -------
    list[tuple[int, ...]]
        Strongly connected components in reverse topological order (sorted vertex indices).
    """
    if n_nodes < 1:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}.")
    if len(edges_src) != len(edges_dst):
        raise ValueError(f"edges_src ({len(edges_src)}) != edges_dst ({len(edges_dst)}).")
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for s, d in zip(edges_src, edges_dst):
        adj[int(s)].append(int(d))
    indices, lowlink, on_stack = [-1] * n_nodes, [0] * n_nodes, [False] * n_nodes
    stack: list[int] = []
    sccs: list[tuple[int, ...]] = []
    counter = 0

    def _visit(v: int) -> None:
        nonlocal counter
        indices[v] = lowlink[v] = counter
        counter += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                _visit(w)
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

    for node in range(n_nodes):
        if indices[node] == -1:
            _visit(node)
    return sccs


def _perron_frobenius_simplex(
    K: jax.Array, edges_src: tuple[int, ...], k_edges: jax.Array) -> jax.Array:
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


def _assemble_rate_matrix(
    n_boxes: int, edges_src: tuple[int, ...], edges_dst: tuple[int, ...], k_edges: jax.Array
) -> jax.Array:
    """Assemble ``K`` with ``K[dst, src] = k_{src->dst}`` and zero column sums."""
    K = jnp.zeros((n_boxes, n_boxes), dtype=jnp.float64)
    if not edges_src:
        return K
    src, dst = np.asarray(edges_src, dtype=np.int64), np.asarray(edges_dst, dtype=np.int64)
    return K.at[dst, src].add(k_edges).at[src, src].add(-k_edges)


def _tie_matrix_from_groups(
    n_edges: int, symmetric_edge_groups: Sequence[Sequence[int]]) -> tuple[tuple[float, ...], ...]:
    covered: set[int] = set()
    by_anchor: dict[int, list[int]] = {}
    for grp in symmetric_edge_groups:
        g_list = [int(idx) for idx in grp]
        if not g_list:
            continue
        for idx in g_list:
            if not (0 <= idx < n_edges):
                raise ValueError(f"Edge index {idx} out of range [0, {n_edges}).")
            if idx in covered:
                raise ValueError(f"Edge index {idx} appears in multiple symmetric_edge_groups.")
            covered.add(idx)
        by_anchor[min(g_list)] = g_list
    cols = [by_anchor.get(e, [e]) for e in range(n_edges) if e not in covered or e in by_anchor]
    mat = np.zeros((n_edges, len(cols)), dtype=np.float64)
    for col_idx, edge_list in enumerate(cols):
        mat[edge_list, col_idx] = 1.0
    return tuple(tuple(float(v) for v in row) for row in mat)


def _build_tie_matrix(
    n_edges: int, *, tie_matrix: ArrayLike | None = None,
    symmetric_edge_groups: TieGroupsArg = None) -> tuple[tuple[float, ...], ...] | None:
    """Build a static hashable ``(n_edges, p_free)`` tie matrix if tying is specified."""
    if tie_matrix is not None and symmetric_edge_groups is not None:
        raise ValueError("Specify at most one of tie_matrix or symmetric_edge_groups.")
    if tie_matrix is not None:
        arr = np.asarray(_no_bool(tie_matrix, "tie_matrix"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n_edges or not np.all(np.isfinite(arr)):
            raise ValueError(f"tie_matrix must be finite ({n_edges}, p_free), got {arr.shape}.")
        return tuple(tuple(float(v) for v in row) for row in arr)
    return None if symmetric_edge_groups is None else _tie_matrix_from_groups(
        n_edges, symmetric_edge_groups)


def _resolve_topology_hemispheres(
    n: int, hemispheres: Sequence[str | None] | None) -> tuple[str, ...]:
    if hemispheres is None:
        return ("none",) * n
    if len(hemispheres) != n:
        raise ValueError(f"hemispheres length ({len(hemispheres)}) must match box_names ({n}).")
    hemis = tuple(_normalize_hemisphere(h) for h in hemispheres)
    if any(h == "none" for h in hemis) and not all(h == "none" for h in hemis):
        raise ValueError("Hemisphere labels cannot mix 'none' with 'north'/'south'.")
    return hemis


def _validate_topology_edges(
    n: int, edges_src: Sequence[int], edges_dst: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    src_t, dst_t = tuple(int(s) for s in edges_src), tuple(int(d) for d in edges_dst)
    if len(src_t) != len(dst_t):
        raise ValueError(f"edges_src ({len(src_t)}) != edges_dst ({len(dst_t)}).")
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


def _resolve_topo_indices(
    indices: Sequence[int] | None, names: tuple[str, ...], defaults: frozenset[str], label: str
) -> tuple[int, ...]:
    out = (
        tuple(i for i, b in enumerate(names) if _norm_box_token(b) in defaults)
        if indices is None else tuple(int(i) for i in indices))
    if not out or any(i < 0 or i >= len(names) for i in out) or len(set(out)) != len(out):
        raise ValueError(f"{label} must be unique and non-empty in [0, {len(names)}), got {out}.")
    return out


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
        hemispheres: Sequence[str | None] | None = None,
        prod_box_indices: Sequence[int] | None = None,
        trop_box_indices: Sequence[int] | None = None, check_scc: bool = True):
        names = tuple(str(b) for b in box_names)
        n = len(names)
        if n < 1:
            raise ValueError("Topology requires at least one box.")
        self.box_names = names
        self.hemispheres = _resolve_topology_hemispheres(n, hemispheres)
        self.edges_src, self.edges_dst = _validate_topology_edges(n, edges_src, edges_dst)
        self.trop_box_indices = _resolve_topo_indices(
            trop_box_indices, names, _TROP_BOX_NAMES, "trop_box_indices")
        self.prod_box_indices = _resolve_topo_indices(
            prod_box_indices, names, _DEFAULT_PROD_BOX_NAMES, "prod_box_indices")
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
            desc = [[f"{i}:{self.box_names[i]}" for i in comp] for comp in sccs]
            raise ValueError(f"Topology is not strongly connected ({len(sccs)} SCCs: {desc}).")

    def box_index(self, name: str = "Troposphere", hemisphere: str | None = None) -> int:
        """Resolve a 0-based reservoir index by box name and optional hemisphere.

        Parameters
        ----------
        name : str, optional
            Case-insensitive reservoir name (default ``"Troposphere"``).
        hemisphere : {"north", "south", "none"} | None, optional
            Hemispheric tag disambiguating two-hemisphere topologies.

        Returns
        -------
        int
            Matching 0-based reservoir index in ``[0, n_boxes)``.
        """
        t_name = name.strip().lower()
        t_hemi = _normalize_hemisphere(hemisphere) if hemisphere is not None else None
        matches = [
            idx for idx, (bname, bhemi) in enumerate(zip(self.box_names, self.hemispheres))
            if bname.strip().lower() == t_name
            and (t_hemi in (None, "none") or not self.is_hemispheric or bhemi == t_hemi)]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(f"No box matching name={name!r}, hemisphere={hemisphere!r}.")
        raise ValueError(f"Ambiguous box lookup: {name!r}; specify hemisphere ('north'/'south').")

    @classmethod
    def from_spec(cls, spec: Any, *, check_scc: bool = True) -> Topology:
        """Construct a :class:`Topology` from a ``PresetSpec``-compatible object."""
        pos = [(int(s), int(d)) for s, d, f in spec.edges if float(f) > 0.0]
        prod_c = np.asarray(spec.prod_coefficients, dtype=np.float64)
        p_idx = tuple(int(i) for i in np.flatnonzero(prod_c > 0.0))
        return cls(
            spec.box_names, [s for s, _ in pos], [d for _, d in pos],
            hemispheres=spec.hemispheres, prod_box_indices=p_idx or None,
            trop_box_indices=getattr(spec, "trop_box_indices", None), check_scc=check_scc)

    @classmethod
    def mammillary(cls, K: int = 3) -> Topology:
        """Construct a ``K``-box mammillary topology ``Stratosphere <-> Troposphere <-> {Sink_j}``.

        Parameters
        ----------
        K : int, optional
            Total reservoir count ``K >= 2`` (``Stratosphere``, ``Troposphere``, and ``K - 2`` sinks).

        Returns
        -------
        Topology
            Strongly connected star topology with ``prod_box_indices=(0, 1)`` and ``trop_box_indices=(1,)``.
        """
        k_int = _require_int(K, "K")
        if k_int < 2:
            raise ValueError(f"Mammillary topology requires K >= 2 boxes, got K={k_int}.")
        n_sinks = k_int - 2
        names = ("Stratosphere", "Troposphere") + tuple(f"Sink_{j + 1}" for j in range(n_sinks))
        src = [0, 1] + [x for j in range(n_sinks) for x in (1, 2 + j)]
        dst = [1, 0] + [x for j in range(n_sinks) for x in (2 + j, 1)]
        return cls(names, src, dst, prod_box_indices=(0, 1), trop_box_indices=(1,), check_scc=True)

    @classmethod
    def one_box(cls, name: str = "Troposphere") -> Topology:
        """Construct a single-reservoir topology ``(name,)`` with zero inter-box edges.

        Parameters
        ----------
        name : str, optional
            Non-empty reservoir label (default ``"Troposphere"``).

        Returns
        -------
        Topology
            Single-box ``Topology`` with ``prod_box_indices=(0,)`` and ``trop_box_indices=(0,)``.
        """
        lbl = str(name).strip()
        if not lbl:
            raise ValueError("one_box reservoir name must be non-empty.")
        return cls((lbl,), (), (), prod_box_indices=(0,), trop_box_indices=(0,), check_scc=True)


def _require_topology(topology: Any) -> Topology:
    if not isinstance(topology, Topology):
        raise TypeError(f"topology must be a Topology instance, got {type(topology).__name__}.")
    return topology


def _require_decay_rate(decay_rate: Any) -> float:
    val = _concrete_scalar_f64(decay_rate, "decay_rate", owner="CarbonBoxModel")
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"decay_rate must be finite and >= 0, got {decay_rate!r}.")
    return val


def _require_pos_scalar(value: Any, name: str, owner: str = "CarbonBoxModel") -> float:
    val = _concrete_scalar_f64(value, name, owner=owner)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return val


def _require_prior_sd(prior_sd: Any, name: str = "prior_sd") -> float:
    if prior_sd is None:
        raise ValueError(f"{name} must be passed explicitly (positive finite float).")
    return _require_pos_scalar(prior_sd, name, "CBMChart")


def _resolve_legacy_prod_kw(
    prod_weights: ProdWeightsArg, prod_fractions: ProdWeightsArg) -> ProdWeightsArg:
    if prod_weights is not None and prod_fractions is not None:
        raise ValueError("Specify at most one of prod_weights or prod_fractions.")
    return prod_fractions if prod_fractions is not None else prod_weights


def _resolve_prod_weights(topology: Topology, prod_weights: ProdWeightsArg) -> tuple[float, ...]:
    if prod_weights is None:
        return (1.0 / len(topology.prod_box_indices),) * len(topology.prod_box_indices)
    pw_arr = np.asarray(_no_bool(prod_weights, "prod_weights"), dtype=np.float64)
    if not np.all(np.isfinite(pw_arr)) or np.any(pw_arr < 0.0):
        raise ValueError("prod_weights must be finite and non-negative.")
    if pw_arr.shape == (topology.n_boxes,):
        pw_arr = pw_arr[np.asarray(topology.prod_box_indices, dtype=np.int64)]
    if pw_arr.shape != (len(topology.prod_box_indices),):
        raise ValueError(f"prod_weights length must match prod_box_indices or {topology.n_boxes}.")
    total = float(np.sum(pw_arr))
    if total <= 0.0:
        raise ValueError("prod_weights must have positive sum.")
    return tuple(float(v / total) for v in pw_arr)


def _make_prod_vector(
    n_boxes: int, prod_box_indices: tuple[int, ...], prod_weights: Sequence[float] | jax.Array
) -> jax.Array:
    w = jnp.asarray(prod_weights, dtype=jnp.float64)
    idx = np.asarray(prod_box_indices, dtype=np.int64)
    return jnp.zeros((n_boxes,), dtype=jnp.float64).at[idx].set(w / jnp.sum(w))


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (not bool/float), got {val!r}.")
    return int(val)


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return True
    if hasattr(val, "dtype"):
        return bool(np.dtype(val.dtype).kind == "b")
    return isinstance(val, (list, tuple)) and any(_is_bool_like(x) for x in val)


def _no_bool(val: Any, name: str) -> Any:
    if _is_bool_like(val):
        raise ValueError(f"Boolean value {val!r} is not valid for {name}.")
    return val


def _f64(val: Any, name: str) -> jax.Array:
    return jnp.asarray(_no_bool(val, name), dtype=jnp.float64)


def _coerce_dynamic_leaves(module: eqx.Module) -> eqx.Module:
    """Cast updated non-static numeric fields on ``module`` to ``float64`` JAX arrays."""
    out = module
    for f in dataclasses.fields(out):  # type: ignore[arg-type]
        if f.metadata.get("static", False):
            continue
        val = getattr(out, f.name)
        if val is None or isinstance(val, eqx.Module):
            continue
        if _is_bool_like(val):
            raise ValueError(f"Boolean value {val!r} is not valid for numeric leaf {f.name!r}.")
        if not isinstance(val, jax.Array) or val.dtype != jnp.float64:
            arr = jnp.asarray(val, dtype=jnp.float64)
            out = eqx.tree_at(lambda m, fn=f.name: getattr(m, fn), out, arr)
    return out


def _check_chart_leaf_shapes(old_chart: CBMChart, new_chart: CBMChart) -> None:
    for f in dataclasses.fields(old_chart):  # type: ignore[arg-type]
        if f.metadata.get("static", False):
            continue
        old_v, new_v = getattr(old_chart, f.name), getattr(new_chart, f.name)
        if old_v is None and new_v is not None:
            raise ValueError(f"Optional leaf {f.name!r} is inactive (None) on this chart.")
        if old_v is not None and new_v is None:
            raise ValueError(f"Active leaf {f.name!r} cannot be cleared to None.")
        if old_v is not None and np.shape(old_v) != np.shape(new_v):
            raise ValueError(f"{f.name} shape {np.shape(new_v)} != {np.shape(old_v)}.")


_ZDX_OPS: dict[str, Any] = {
    "add": lambda a, b: a + b, "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b, "power": lambda a, b: a ** b,
    "min": jnp.minimum, "max": jnp.maximum}


def _leaf_count(tree: Any) -> int:
    lvs = jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_inexact_array))
    return sum(int(x.size) for x in lvs)


class _ValidatedCBMBase(zdx.Base):
    """``zodiax.Base`` subclass routing arithmetic and min/max operations through ``.set``."""

    def _apply_op(
        self, method: str, parameters: Any, values: Any, updates: dict[str, Any]) -> Any:
        import zodiax.base as _zb

        p_n, v_n = _zb._normalise_mutation_inputs(
            parameters, values, updates=updates, method_name=method, require_values=True)
        paths, vals = _zb._format(p_n, v_n)
        acc: dict[str, Any] = {}
        for parts, val in zip(paths, vals):
            if _is_bool_like(val):
                raise ValueError(f"Boolean value {val!r} is not valid in {method}().")
            key = ".".join(parts)
            cur = acc[key] if key in acc else self.get(key, to_array=False)
            if cur is None or isinstance(cur, eqx.Module):
                raise ValueError(f"Cannot apply {method}() to non-array leaf {key!r}.")
            acc[key] = _ZDX_OPS[method](cur, jnp.asarray(val, dtype=jnp.float64))
        return self.set(acc)

    def add(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        return self._apply_op("add", parameters, values, updates)

    def multiply(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        return self._apply_op("multiply", parameters, values, updates)

    def divide(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        return self._apply_op("divide", parameters, values, updates)

    def power(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        return self._apply_op("power", parameters, values, updates)

    def min(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        return self._apply_op("min", parameters, values, updates)

    def max(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        return self._apply_op("max", parameters, values, updates)


class CBMChart(_ValidatedCBMBase):
    """Abstract coordinate chart mapping unconstrained JAX leaves to LTI box quantities.

    Concrete subclasses evaluate steady-state ``12C`` inventories in ``GtC`` and
    inter-box transfer and open sink rates in ``yr^-1`` on a compatible :class:`Topology`.

    Attributes
    ----------
    is_detailed_balance : ClassVar[bool]
        ``True`` when ``M_i k_{i->j} = M_j k_{j->i}`` holds across all parameter values.
    is_subspace : ClassVar[bool]
        ``True`` when the chart restricts rates to a low-dimensional linear subspace.
    """

    is_detailed_balance: ClassVar[bool] = False
    is_subspace: ClassVar[bool] = False

    def set(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        """Update leaves via ``zodiax``, preserving ``float64`` JAX array shapes and invariants."""
        updated = _coerce_dynamic_leaves(super().set(parameters, values, **updates))
        _check_chart_leaf_shapes(self, updated)
        updated._validate_leaves()
        return updated

    def _validate_leaves(self) -> None:
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            if f.metadata.get("static", False):
                continue
            val = getattr(self, f.name)
            if val is not None and not isinstance(val, (eqx.Module, jax.core.Tracer)):
                if not np.all(np.isfinite(np.asarray(val, dtype=np.float64))):
                    raise ValueError(f"{f.name} must contain only finite values.")

    def _validate_topology(self, topology: Topology) -> None:
        self._validate_leaves()
        pw = getattr(self, "prod_weights", None)
        exp = (len(topology.prod_box_indices),)
        if pw is not None and np.shape(pw) != exp:
            raise ValueError(f"{type(self).__name__} prod_weights shape {np.shape(pw)} != {exp}.")

    def edge_rates(self, topology: Topology) -> jax.Array:
        raise NotImplementedError

    def rate_matrix_K(self, topology: Topology) -> jax.Array:
        return _assemble_rate_matrix(
            topology.n_boxes, topology.edges_src, topology.edges_dst, self.edge_rates(topology))

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        raise NotImplementedError

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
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
        """Boolean mask excluding coordinate-aligned gauge leaves (``_PerronChart.log_total_mass``) and frozen ``FixedChart`` leaves."""
        return np.ones((_leaf_count(self),), dtype=bool)

    def param_specs(self, prefix: str = "cbm", **kwargs: Any) -> tuple[Any, ...]:
        if kwargs:
            bad = sorted(kwargs)
            raise TypeError(f"{type(self).__name__}.param_specs() got unexpected keyword(s): {bad}")
        return ()


def _require_1d(
    arr: ArrayLike, expected_len: int, name: str, *, strict_pos: bool = True) -> jax.Array:
    out = _f64(arr, name)
    if out.shape != (expected_len,):
        raise ValueError(f"{name} must have shape ({expected_len},), got {out.shape}.")
    if not isinstance(out, jax.core.Tracer):
        np_arr = np.asarray(out, dtype=np.float64)
        bad = np.any(np_arr <= 0.0) if strict_pos else np.any(np_arr < 0.0)
        if not np.all(np.isfinite(np_arr)) or bad:
            qual = "strictly positive" if strict_pos else "non-negative"
            raise ValueError(f"{name} must be finite and {qual}.")
    return out


def _prepare_masses_and_edge_fluxes(
    topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike) -> tuple[jax.Array, jax.Array]:
    _require_topology(topology)
    n = topology.n_boxes
    m_arr = _require_1d(masses, n, "masses", strict_pos=True)
    f_raw = _f64(edge_fluxes, "edge_fluxes")
    src, dst = np.asarray(topology.edges_src, np.int64), np.asarray(topology.edges_dst, np.int64)
    if f_raw.ndim != 2:
        return m_arr, _require_1d(f_raw, topology.n_edges, "edge_fluxes", strict_pos=True)
    if f_raw.shape != (n, n):
        raise ValueError(f"2D edge_fluxes must be ({n}, {n}), got {f_raw.shape}.")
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
    tie_matrix: ArrayLike | None = None,
    symmetric_edge_groups: TieGroupsArg = None) -> tuple[jax.Array, jax.Array]:
    """Map concrete Kirchhoff-balanced ``(masses, edge_fluxes)`` to ``(log_rates_free, log_total_mass)``."""
    m_arr, f_edges = _prepare_masses_and_edge_fluxes(topology, masses, edge_fluxes)
    if isinstance(m_arr, jax.core.Tracer) or isinstance(f_edges, jax.core.Tracer):
        raise ValueError("from_masses_and_fluxes() / to_balanced() requires concrete inputs.")
    src, dst = np.asarray(topology.edges_src, np.int64), np.asarray(topology.edges_dst, np.int64)
    f_np = np.asarray(f_edges, dtype=np.float64)
    outflow, inflow = np.zeros(topology.n_boxes), np.zeros(topology.n_boxes)
    np.add.at(outflow, src, f_np)
    np.add.at(inflow, dst, f_np)
    if not np.allclose(outflow, inflow, rtol=1e-6, atol=1e-9):
        imb = float(np.max(np.abs(outflow - inflow)))
        raise ValueError(
            f"edge_fluxes violate Kirchhoff balance (max |dF| = {imb:.3e} GtC/yr; "
            "rtol=1e-6, atol=1e-9); pass chart='fixed' for unbalanced fluxes.")
    z0 = jnp.zeros((0,), dtype=jnp.float64)
    log_k = jnp.log(f_edges / m_arr[src]) if topology.n_edges > 0 else z0
    log_m_tot = jnp.log(jnp.sum(m_arr))
    tie_rows = _build_tie_matrix(
        topology.n_edges, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
    if tie_rows is None:
        return log_k, log_m_tot
    if not tie_rows:
        p_f = int(np.asarray(tie_matrix).shape[1]) if tie_matrix is not None else 0
        return jnp.zeros((p_f,), dtype=jnp.float64), log_m_tot
    M_tie = jnp.asarray(tie_rows, dtype=jnp.float64)
    theta_free, _, _, _ = jnp.linalg.lstsq(M_tie, log_k, rcond=None)
    log_k_np, recon_np = np.asarray(log_k, np.float64), np.asarray(M_tie @ theta_free, np.float64)
    if not np.allclose(recon_np, log_k_np, rtol=1e-6, atol=1e-9):
        max_err = float(np.max(np.abs(recon_np - log_k_np)))
        raise ValueError(f"Input fluxes inconsistent with edge tying (max err = {max_err:.3e}).")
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
        prod_weights: ProdWeightsArg = None, sink_rates: ArrayLike | None = None):
        _require_topology(topology)
        self.prod_weights = _resolve_prod_weights(topology, prod_weights)
        self.masses = _f64(masses, "masses")
        self.edge_fluxes = _f64(edge_fluxes, "edge_fluxes")
        s_in = np.zeros(topology.n_boxes) if sink_rates is None else sink_rates
        self.sink_rates_arr = _f64(s_in, "sink_rates")
        self._validate_topology(topology)

    def _validate_leaves(self) -> None:
        _require_1d(self.masses, self.masses.size, "masses", strict_pos=True)
        _require_1d(self.edge_fluxes, self.edge_fluxes.size, "edge_fluxes", strict_pos=False)
        _require_1d(self.sink_rates_arr, self.sink_rates_arr.size, "sink_rates", strict_pos=False)

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        _require_1d(self.masses, topology.n_boxes, "masses", strict_pos=True)
        _require_1d(self.edge_fluxes, topology.n_edges, "edge_fluxes", strict_pos=False)
        _require_1d(self.sink_rates_arr, topology.n_boxes, "sink_rates", strict_pos=False)

    def active_parameter_mask(self) -> np.ndarray:
        return np.zeros((_leaf_count(self),), dtype=bool)

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        return self.masses

    def edge_rates(self, topology: Topology) -> jax.Array:
        if topology.n_edges == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        return self.edge_fluxes / self.masses[np.asarray(topology.edges_src, dtype=np.int64)]

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        return self.sink_rates_arr


class _PerronChart(CBMChart):
    """Internal base coordinate chart for Perron–Frobenius flow-balanced CBMs."""

    prod_weights: tuple[float, ...] = eqx.field(static=True)
    tie_matrix_rows: tuple[tuple[float, ...], ...] | None = eqx.field(static=True)
    _tie_p_free: int | None = eqx.field(static=True)

    def _init_perron(
        self, topology: Topology, prod_weights: ProdWeightsArg = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: TieGroupsArg = None) -> None:
        _require_topology(topology)
        topology.check_strongly_connected()
        self.prod_weights = _resolve_prod_weights(topology, prod_weights)
        rows = _build_tie_matrix(
            topology.n_edges, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        self.tie_matrix_rows = rows
        p_in = int(np.asarray(tie_matrix).shape[1]) if tie_matrix is not None else 0
        self._tie_p_free = None if rows is None else (len(rows[0]) if rows else p_in)

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        topology.check_strongly_connected()
        rows = self.tie_matrix_rows
        if rows is not None and len(rows) != topology.n_edges:
            raise ValueError(f"tie_matrix rows ({len(rows)}) != n_edges ({topology.n_edges}).")
        expected_p = topology.n_edges if self._tie_p_free is None else self._tie_p_free
        if np.shape(self.log_rates_free) != (expected_p,):  # type: ignore[attr-defined]
            raise ValueError(f"log_rates_free must have shape ({expected_p},).")
        if np.shape(self.log_total_mass) != ():  # type: ignore[attr-defined]
            raise ValueError("log_total_mass must have scalar shape ().")

    def edge_log_rates(self) -> jax.Array:
        lr = jnp.asarray(self.log_rates_free, dtype=jnp.float64)  # type: ignore[attr-defined]
        rows = self.tie_matrix_rows
        if rows is None:
            return lr
        return jnp.asarray(rows, dtype=jnp.float64).reshape(len(rows), lr.size) @ lr

    def edge_rates(self, topology: Topology) -> jax.Array:
        return jnp.exp(self.edge_log_rates())

    def _perron_simplex(self, topology: Topology) -> jax.Array:
        k_e = self.edge_rates(topology)
        K = _assemble_rate_matrix(topology.n_boxes, topology.edges_src, topology.edges_dst, k_e)
        return _perron_frobenius_simplex(K, topology.edges_src, k_e)

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        m_tot = jnp.exp(self.log_total_mass)  # type: ignore[attr-defined]
        return m_tot * self._perron_simplex(topology)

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
    _nominal_rates: Any = eqx.field(static=True)

    def __init__(
        self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: TieGroupsArg = None):
        self._init_perron(topology, prod_weights, tie_matrix, symmetric_edge_groups)
        self.log_rates_free = _f64(log_rates_free, "log_rates_free")
        self.log_total_mass = _f64(log_total_mass, "log_total_mass").reshape(())
        self._validate_topology(topology)
        self._nominal_rates = _snap_nom(self.log_rates_free)

    def param_specs(
        self, prefix: str = "cbm", *, prior_sd: float | None = None,
        center: Literal["nominal", "current"] = "nominal") -> tuple[Any, ...]:
        mean = _prior_mean(center, self._nominal_rates, self.log_rates_free)
        if self.log_rates_free.size == 0:
            return ()
        sd = _require_prior_sd(prior_sd)
        return (_make_spec(prefix, "log_rates_free", "identity", mean, sd),)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: TieGroupsArg = None) -> BalancedChart:
        theta_free, log_m_tot = _invert_perron_chart(
            topology, masses, edge_fluxes, tie_matrix, symmetric_edge_groups)
        return cls(
            topology, theta_free, log_m_tot, prod_weights=prod_weights,
            tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)


def _symmetric_edge_pairs(topology: Topology) -> tuple[tuple[int, ...], tuple[int, ...]]:
    edge_lookup = {
        (s, d): idx for idx, (s, d) in enumerate(zip(topology.edges_src, topology.edges_dst))}
    fwd_list: list[int] = []
    rev_list: list[int] = []
    visited: set[tuple[int, int]] = set()
    for idx, (s, d) in enumerate(zip(topology.edges_src, topology.edges_dst)):
        if (s, d) in visited:
            continue
        if (d, s) not in edge_lookup:
            raise ValueError(f"ReversibleCBM requires symmetric edge pairs; missing ({d} -> {s}).")
        fwd_list.append(idx)
        rev_list.append(edge_lookup[(d, s)])
        visited.update(((s, d), (d, s)))
    return tuple(fwd_list), tuple(rev_list)


def _scatter_sym_pairs(
    n_edges: int, fwd: tuple[int, ...], rev: tuple[int, ...], vals: jax.Array) -> jax.Array:
    out = jnp.zeros((n_edges,), dtype=jnp.float64)
    if not fwd:
        return out
    f_idx = np.asarray(fwd, dtype=np.int64)
    r_idx = np.asarray(rev, dtype=np.int64)
    return out.at[f_idx].set(vals).at[r_idx].set(vals)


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
    _nominal_leaves: tuple[Any, Any] = eqx.field(static=True)

    def __init__(
        self, topology: Topology, log_masses: ArrayLike, log_sym_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None):
        _require_topology(topology)
        topology.check_strongly_connected()
        self.prod_weights = _resolve_prod_weights(topology, prod_weights)
        self.pair_forward_edge, self.pair_reverse_edge = _symmetric_edge_pairs(topology)
        self.log_masses = _f64(log_masses, "log_masses")
        self.log_sym_fluxes = _f64(log_sym_fluxes, "log_sym_fluxes")
        self._validate_topology(topology)
        self._nominal_leaves = (_snap_nom(self.log_masses), _snap_nom(self.log_sym_fluxes))

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        topology.check_strongly_connected()
        fwd_exp, rev_exp = _symmetric_edge_pairs(topology)
        if self.pair_forward_edge != fwd_exp or self.pair_reverse_edge != rev_exp:
            raise ValueError("ReversibleChart edge-pair indices do not match topology.")
        if np.shape(self.log_masses) != (topology.n_boxes,):
            raise ValueError(f"log_masses must have shape ({topology.n_boxes},).")
        if np.shape(self.log_sym_fluxes) != (len(fwd_exp),):
            raise ValueError(f"log_sym_fluxes must have shape ({len(fwd_exp)},).")

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        return jnp.exp(self.log_masses)

    def edge_fluxes(self) -> jax.Array:
        fwd, rev = self.pair_forward_edge, self.pair_reverse_edge
        return _scatter_sym_pairs(2 * len(fwd), fwd, rev, jnp.exp(self.log_sym_fluxes))

    def edge_rates(self, topology: Topology) -> jax.Array:
        if topology.n_edges == 0:
            return jnp.zeros((0,), dtype=jnp.float64)
        # 1D mass-flux scale gauge (1_n, 1_{|E_undir|}): shifting log_masses + c and
        # log_sym_fluxes + c cancels identically in log(k_{src->dst}) = log(F_{src,dst}) - log(M_src).
        fwd, rev = self.pair_forward_edge, self.pair_reverse_edge
        log_f = _scatter_sym_pairs(topology.n_edges, fwd, rev, self.log_sym_fluxes)
        return jnp.exp(log_f - self.log_masses[np.asarray(topology.edges_src, dtype=np.int64)])

    def param_specs(
        self, prefix: str = "cbm", *, prior_sd: float | None = None, include_masses: bool = True,
        center: Literal["nominal", "current"] = "nominal") -> tuple[Any, ...]:
        """Return ``ParamSpec`` entries (``include_masses=False`` holds inventories/mass ratios fixed)."""
        nm, nf = self._nominal_leaves
        lm = _prior_mean(center, nm, self.log_masses)
        lf = _prior_mean(center, nf, self.log_sym_fluxes)
        specs: list[Any] = []
        if include_masses and self.log_masses.size > 0:
            sd_m = _require_prior_sd(prior_sd)
            specs.append(_make_spec(prefix, "log_masses", "identity", lm, sd_m))
        if self.log_sym_fluxes.size > 0:
            sd_f = _require_prior_sd(prior_sd)
            specs.append(_make_spec(prefix, "log_sym_fluxes", "identity", lf, sd_f))
        return tuple(specs)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None) -> ReversibleChart:
        m_arr, f_edges = _prepare_masses_and_edge_fluxes(topology, masses, edge_fluxes)
        fwd_idx, rev_idx = _symmetric_edge_pairs(topology)
        if isinstance(m_arr, jax.core.Tracer) or isinstance(f_edges, jax.core.Tracer):
            raise ValueError("ReversibleChart.from_masses_and_fluxes() requires concrete inputs.")
        if fwd_idx:
            f_np = np.asarray(f_edges, dtype=np.float64)
            if not np.allclose(f_np[list(fwd_idx)], f_np[list(rev_idx)], rtol=1e-6, atol=1e-9):
                raise ValueError("ReversibleChart requires equal forward and reverse fluxes.")
        sym_f = f_edges[np.asarray(fwd_idx, dtype=np.int64)]
        return cls(topology, jnp.log(m_arr), jnp.log(sym_f), prod_weights=prod_weights)


def _validate_open_indices(open_idx: tuple[int, ...], n_boxes: int) -> None:
    if not open_idx or any(i < 0 or i >= n_boxes for i in open_idx):
        raise ValueError(f"open_box_indices must be non-empty in [0, {n_boxes}).")
    if len(set(open_idx)) != len(open_idx):
        raise ValueError(f"open_box_indices must not contain duplicates, got {open_idx}.")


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
    _nominal_leaves: tuple[Any, Any] = eqx.field(static=True)

    def __init__(
        self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike,
        log_sink_rates: ArrayLike, *, open_box_indices: Sequence[int],
        prod_weights: ProdWeightsArg = None, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: TieGroupsArg = None):
        self.open_box_indices = tuple(int(i) for i in open_box_indices)
        self._init_perron(topology, prod_weights, tie_matrix, symmetric_edge_groups)
        self.log_rates_free = _f64(log_rates_free, "log_rates_free")
        self.log_total_mass = _f64(log_total_mass, "log_total_mass").reshape(())
        self.log_sink_rates = _f64(log_sink_rates, "log_sink_rates")
        self._validate_topology(topology)
        self._nominal_leaves = (_snap_nom(self.log_rates_free), _snap_nom(self.log_sink_rates))

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        _validate_open_indices(self.open_box_indices, topology.n_boxes)
        if np.shape(self.log_sink_rates) != (len(self.open_box_indices),):
            raise ValueError(f"log_sink_rates must have shape ({len(self.open_box_indices)},).")

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        z = jnp.zeros((topology.n_boxes,), dtype=jnp.float64)
        return z.at[np.asarray(self.open_box_indices, np.int64)].set(jnp.exp(self.log_sink_rates))

    def param_specs(
        self, prefix: str = "cbm", *, prior_sd: float | None = None, sink_sd: float | None = None,
        center: Literal["nominal", "current"] = "nominal") -> tuple[Any, ...]:
        nr, ns = self._nominal_leaves
        lr = _prior_mean(center, nr, self.log_rates_free)
        ls = _prior_mean(center, ns, self.log_sink_rates)
        specs: list[Any] = []
        if self.log_rates_free.size > 0:
            sd_r = _require_prior_sd(prior_sd)
            specs.append(_make_spec(prefix, "log_rates_free", "identity", lr, sd_r))
        if self.log_sink_rates.size > 0:
            raw_s = prior_sd if sink_sd is None else sink_sd
            sd_s = _require_prior_sd(raw_s, "prior_sd (or sink_sd)")
            specs.append(_make_spec(prefix, "log_sink_rates", "identity", ls, sd_s))
        return tuple(specs)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike,
        sink_rates: ArrayLike, *, open_box_indices: Sequence[int] | None = None,
        prod_weights: ProdWeightsArg = None, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: TieGroupsArg = None) -> OpenChart:
        _require_topology(topology)
        s_jax = _require_1d(sink_rates, topology.n_boxes, "sink_rates", strict_pos=False)
        if isinstance(s_jax, jax.core.Tracer):
            raise ValueError("OpenChart.from_masses_and_fluxes() requires concrete sink_rates.")
        s_np = np.asarray(s_jax, dtype=np.float64)
        open_idx = (
            tuple(int(i) for i in np.flatnonzero(s_np > 0.0))
            if open_box_indices is None else tuple(int(i) for i in open_box_indices))
        _validate_open_indices(open_idx, topology.n_boxes)
        if np.any(s_np[list(open_idx)] <= 0.0):
            raise ValueError("sink_rates must be strictly positive (> 0) on all open_box_indices.")
        closed_mask = np.ones((topology.n_boxes,), dtype=bool)
        closed_mask[list(open_idx)] = False
        if np.any(s_np[closed_mask] > 0.0):
            raise ValueError("sink_rates has positive entries outside explicit open_box_indices.")
        theta_free, log_m_tot = _invert_perron_chart(
            topology, masses, edge_fluxes, tie_matrix, symmetric_edge_groups)
        log_s = jnp.log(s_jax[jnp.asarray(open_idx, dtype=np.int64)])
        return cls(
            topology, theta_free, log_m_tot, log_s, open_box_indices=open_idx,
            prod_weights=prod_weights, tie_matrix=tie_matrix,
            symmetric_edge_groups=symmetric_edge_groups)


# Güttler et al. (2015) nominal atmosphere/sink scales and smooth barrier widths for EffectiveChart
_EFF_NOM_STRAT_FLUX_GTC_YR: float = 45.0
_EFF_NOM_STRAT_MASS_GTC: float = 88.5
_EFF_NOM_SINK_UPTAKE_GTC_YR: float = 180.0
_EFF_NOM_SINK_WEIGHT_MIN: float = 0.35
_EFF_NOM_TAU0_YR: float = 8.0
_EFF_NOM_TAU_RATIO: float = 5.5
_EFF_BARRIER_LO_FRAC: float = 1e-6
_EFF_BARRIER_HI_FRAC: float = 1e-3
_EFF_BARRIER_HI_CAP: float = 0.999
DeepSinkMode = Literal["calibrated", "frozen_zero", "explicit"]


class _EffectiveNominals(NamedTuple):
    k_strat_to_trop: float | None
    k_trop_to_strat: float | None
    k_trop_to_sinks: tuple[float, ...] | None
    sink_tau_params: tuple[float, ...] | None
    log_deep_sink_rate: float | None = None


def _nominal_effective_leaves(n_sinks: int, trop_mass: float) -> _EffectiveNominals:
    """Compute canonical ``Guttler15``-inspired nominal prior means for ``EffectiveChart``."""
    nom_k01 = math.log(_EFF_NOM_STRAT_FLUX_GTC_YR / _EFF_NOM_STRAT_MASS_GTC)
    nom_k10 = math.log(_EFF_NOM_STRAT_FLUX_GTC_YR / float(trop_mass))
    if n_sinks == 0:
        return _EffectiveNominals(nom_k01, nom_k10, (), ())
    w = np.geomspace(1.0, _EFF_NOM_SINK_WEIGHT_MIN, n_sinks)
    kup = np.log((_EFF_NOM_SINK_UPTAKE_GTC_YR * (w / np.sum(w))) / float(trop_mass))
    log_taus = math.log(_EFF_NOM_TAU0_YR) + np.arange(n_sinks) * math.log(_EFF_NOM_TAU_RATIO)
    incs = [float(d) if d > 20.0 else math.log(math.expm1(float(d))) for d in np.diff(log_taus)]
    return _EffectiveNominals(
        nom_k01, nom_k10, tuple(float(x) for x in kup), (float(log_taus[0]), *incs))


def _cal_val(val: float | None, cur: float, name: str) -> float:
    return cur if val is None else _require_pos_scalar(val, name, "EffectiveChart")


def _snap_nom(arr: jax.Array) -> Any:
    if isinstance(arr, jax.core.Tracer):
        return None
    v = np.asarray(arr, dtype=np.float64)
    return float(v) if v.ndim == 0 else tuple(float(x) for x in v)


def _resolve_deep_sink_init(
    deep_sink_rate: ArrayLike | None) -> tuple[DeepSinkMode, jax.Array | None]:
    if deep_sink_rate is None:
        return "calibrated", None
    ds_v = _concrete_scalar_f64(deep_sink_rate, "deep_sink_rate", owner="EffectiveChart")
    if ds_v < 0.0:
        raise ValueError(f"deep_sink_rate must be finite and >= 0, got {ds_v!r}.")
    if ds_v == 0.0:
        return "frozen_zero", None
    return "explicit", jnp.asarray(math.log(ds_v), dtype=jnp.float64)


class EffectiveChart(CBMChart):
    """Minimal gauge-free ``K``-box mammillary chart (``K >= 2``) with ``2K - 2`` parameters.

    Use :meth:`with_calibration` to customize ``(target_r_ref, q_std, alpha_unit)``
    away from pre-industrial ``Guttler15`` defaults.

    Parameters
    ----------
    K : int, optional
        Total number of reservoirs ``K >= 2`` (default ``3``).
    log_k_strat_to_trop, log_k_trop_to_strat : ArrayLike, optional
        Scalar log atmosphere exchange rates in ``ln(yr^-1)``.
    log_k_trop_to_sinks, sink_tau_params : ArrayLike, optional
        Log uptake rates (``ln(yr^-1)``) and ordered timescale parameters, shape ``(K - 2,)``.
    eta_strat : float, optional
        Cosmic-ray stratospheric production fraction in ``(0, 1)`` (default ``0.70``).
    trop_mass : float, optional
        Fixed tropospheric ``12C`` inventory in ``GtC`` (default ``GUTTLER15_TROP_MASS_GTC``).
    deep_sink_rate : ArrayLike, optional
        Explicit non-negative deep-sink rate in ``yr^-1``. Passing ``0.0`` (frozen closed sink) or
        ``> 0`` (stored in unconstrained log space as ``log_deep_sink_rate``) fixes the sink rate
        directly without calibrating to ``target_r_ref``; ``None`` (default) calibrates to
        ``target_r_ref`` (emitting a ``UserWarning`` on concrete infeasible targets).
    """

    is_detailed_balance: ClassVar[bool] = True
    log_k_strat_to_trop: jax.Array
    log_k_trop_to_strat: jax.Array
    log_k_trop_to_sinks: jax.Array
    sink_tau_params: jax.Array
    log_deep_sink_rate: jax.Array | None
    K: int = eqx.field(static=True)
    eta_strat: float = eqx.field(static=True)
    trop_mass: float = eqx.field(static=True)
    deep_sink_mode: DeepSinkMode = eqx.field(static=True)
    target_r_ref: float = eqx.field(static=True)
    q_std_cal: float = eqx.field(static=True)
    alpha_unit_cal: float = eqx.field(static=True)
    prod_weights: tuple[float, ...] = eqx.field(static=True)
    _nominals: _EffectiveNominals = eqx.field(static=True)

    def __init__(
        self, K: int = 3, *, log_k_strat_to_trop: ArrayLike | None = None,
        log_k_trop_to_strat: ArrayLike | None = None, log_k_trop_to_sinks: ArrayLike | None = None,
        sink_tau_params: ArrayLike | None = None, eta_strat: float = 0.70,
        trop_mass: float = GUTTLER15_TROP_MASS_GTC, deep_sink_rate: ArrayLike | None = None):
        k_int = _require_int(K, "K")
        if k_int < 2:
            raise ValueError(f"EffectiveChart requires integer K >= 2, got {K!r}.")
        eta_f = _concrete_scalar_f64(eta_strat, "eta_strat", owner="EffectiveChart")
        if not (0.0 < eta_f < 1.0):
            raise ValueError(f"eta_strat must lie strictly in (0, 1), got {eta_strat!r}.")
        m_trop_f = _require_pos_scalar(trop_mass, "trop_mass", owner="EffectiveChart")
        nom = _nominal_effective_leaves(k_int - 2, m_trop_f)

        self.K, self.eta_strat, self.trop_mass = k_int, eta_f, m_trop_f
        self.target_r_ref = float(GUTTLER15_R_REF_KG_PER_GTC)
        self.q_std_cal = float(DEFAULT_Q_STD)
        self.alpha_unit_cal = float(ALPHA_ATOMS_CM2_S_TO_KG_YR)
        self.prod_weights = (eta_f, 1.0 - eta_f)
        k01_in = nom.k_strat_to_trop if log_k_strat_to_trop is None else log_k_strat_to_trop
        k10_in = nom.k_trop_to_strat if log_k_trop_to_strat is None else log_k_trop_to_strat
        kup_in = nom.k_trop_to_sinks if log_k_trop_to_sinks is None else log_k_trop_to_sinks
        tau_in = nom.sink_tau_params if sink_tau_params is None else sink_tau_params
        self.log_k_strat_to_trop = _f64(k01_in, "log_k_strat_to_trop").reshape(())
        self.log_k_trop_to_strat = _f64(k10_in, "log_k_trop_to_strat").reshape(())
        self.log_k_trop_to_sinks = _f64(kup_in, "log_k_trop_to_sinks")
        self.sink_tau_params = _f64(tau_in, "sink_tau_params")
        self.deep_sink_mode, self.log_deep_sink_rate = _resolve_deep_sink_init(deep_sink_rate)
        self._validate_leaves()
        nom_ds = None if self.log_deep_sink_rate is None else _snap_nom(self.log_deep_sink_rate)
        self._nominals = _EffectiveNominals(
            _snap_nom(self.log_k_strat_to_trop), _snap_nom(self.log_k_trop_to_strat),
            _snap_nom(self.log_k_trop_to_sinks), _snap_nom(self.sink_tau_params), nom_ds)

    @property
    def calibrate_deep_sink(self) -> bool:
        return self.deep_sink_mode == "calibrated"

    def with_calibration(
        self, *, target_r_ref: float | None = None, q_std: float | None = None,
        alpha_unit: float | None = None) -> EffectiveChart:
        """Return a copy of ``self`` with updated positive finite ``R_ref`` calibration constants."""
        if (target_r_ref, q_std, alpha_unit) == (None, None, None):
            return self
        if not self.calibrate_deep_sink:
            raise ValueError(
                f"Cannot set R_ref calibration when deep_sink_mode={self.deep_sink_mode!r}; "
                "omit deep_sink_rate to calibrate.")
        r_v = _cal_val(target_r_ref, self.target_r_ref, "target_r_ref")
        q_v = _cal_val(q_std, self.q_std_cal, "q_std")
        a_v = _cal_val(alpha_unit, self.alpha_unit_cal, "alpha_unit")
        if (r_v, q_v, a_v) == (self.target_r_ref, self.q_std_cal, self.alpha_unit_cal):
            return self
        out = copy.copy(self)
        for k, v in (("target_r_ref", r_v), ("q_std_cal", q_v), ("alpha_unit_cal", a_v)):
            object.__setattr__(out, k, v)
        return out

    def _validate_leaves(self) -> None:
        super()._validate_leaves()
        n_s = self.K - 2
        if np.shape(self.log_k_strat_to_trop) != () or np.shape(self.log_k_trop_to_strat) != ():
            raise ValueError("log_k_strat_to_trop and log_k_trop_to_strat must be scalar ().")
        if np.shape(self.log_k_trop_to_sinks) != (n_s,) or np.shape(self.sink_tau_params) != (n_s,):
            raise ValueError(f"log_k_trop_to_sinks and sink_tau_params must have shape ({n_s},).")
        if (self.deep_sink_mode == "explicit") != (self.log_deep_sink_rate is not None):
            raise ValueError("log_deep_sink_rate requires deep_sink_mode == 'explicit'.")
        if self.log_deep_sink_rate is not None and np.shape(self.log_deep_sink_rate) != ():
            raise ValueError("log_deep_sink_rate must have scalar shape ().")

    def _validate_topology(self, topology: Topology) -> None:
        super()._validate_topology(topology)
        exp = Topology.mammillary(self.K)
        got = (topology.n_boxes, topology.edges_src, topology.edges_dst)
        if got != (self.K, exp.edges_src, exp.edges_dst) or (
            topology.prod_box_indices, topology.trop_box_indices) != ((0, 1), (1,)):
            raise ValueError(f"EffectiveChart(K={self.K}) requires Topology.mammillary({self.K}).")

    @property
    def n_parameters(self) -> int:
        return (2 * self.K - 2) + (0 if self.log_deep_sink_rate is None else 1)

    def log_sink_timescales(self) -> jax.Array:
        """Strictly ordered log residence times ``ln tau_1 < ... < ln tau_{K-2}``."""
        if self.K == 2:
            return jnp.zeros((0,), dtype=jnp.float64)
        if self.K == 3:
            return self.sink_tau_params
        t0 = self.sink_tau_params[:1]
        return jnp.concatenate([t0, t0 + jnp.cumsum(jax.nn.softplus(self.sink_tau_params[1:]))])

    def sink_timescales(self) -> jax.Array:
        return jnp.exp(self.log_sink_timescales())

    def edge_rates(self, topology: Topology) -> jax.Array:
        atm = jnp.stack([jnp.exp(self.log_k_strat_to_trop), jnp.exp(self.log_k_trop_to_strat)])
        if self.K == 2:
            return atm
        k_up = jnp.exp(self.log_k_trop_to_sinks)
        k_ret = jnp.exp(-self.log_sink_timescales())
        return jnp.concatenate([atm, jnp.stack([k_up, k_ret], axis=1).reshape(-1)])

    def reservoir_masses(self, topology: Topology) -> jax.Array:
        m_trop = jnp.asarray(self.trop_mass, dtype=jnp.float64)
        m_strat = m_trop * jnp.exp(self.log_k_trop_to_strat - self.log_k_strat_to_trop)
        if self.K == 2:
            return jnp.stack([m_strat, m_trop])
        m_sinks = m_trop * jnp.exp(self.log_k_trop_to_sinks + self.log_sink_timescales())
        return jnp.concatenate([jnp.stack([m_strat, m_trop]), m_sinks])

    def _calibrate_deep_sink(self, decay_rate: float) -> jax.Array:
        lam = jnp.asarray(decay_rate, dtype=jnp.float64)
        k01, k10 = jnp.exp(self.log_k_strat_to_trop), jnp.exp(self.log_k_trop_to_strat)
        rhs_top = (1.0 - self.eta_strat) + self.eta_strat * k01 / (lam + k01)
        target_denom = rhs_top * (self.alpha_unit_cal * self.q_std_cal) / (
            self.trop_mass * self.target_r_ref)
        strat_term = lam * k10 / (lam + k01)
        # Smooth C^infty lower positivity barrier (k_deep >= 0) floored at DECAY_CAMBRIDGE scale
        eps_lo = _EFF_BARRIER_LO_FRAC * jnp.maximum(lam, DECAY_CAMBRIDGE)
        if self.K == 2:
            raw_k = target_denom - lam - strat_term
            infeas = (c_rk := _concrete(raw_k)) is not None and float(c_rk) <= 0.0
        else:
            k_up_all = jnp.exp(self.log_k_trop_to_sinks)
            inv_taus = jnp.exp(-self.log_sink_timescales())
            other = jnp.sum(k_up_all[:-1] * lam / (lam + inv_taus[:-1])) if self.K > 3 else 0.0
            needed_last = target_denom - lam - strat_term - other
            k_up = k_up_all[-1]
            # Smooth C^infty upper saturation barrier keeping eff_needed < k_up without pole
            eps_hi = _EFF_BARRIER_HI_FRAC * k_up
            den = eps_hi + eps_hi * jax.nn.softplus(
                (_EFF_BARRIER_HI_CAP * k_up - needed_last) / eps_hi)
            raw_k = ((k_up - den) * (lam + inv_taus[-1]) - k_up * lam) / den
            c_nl, c_ku, c_rk = _concrete(needed_last), _concrete(k_up), _concrete(raw_k)
            infeas = c_nl is not None and c_ku is not None and c_rk is not None and (
                float(c_nl) >= _EFF_BARRIER_HI_CAP * float(c_ku) or float(c_rk) <= 0.0)
        if infeas:
            warnings.warn(
                f"EffectiveChart(K={self.K}) deep-sink calibration hit feasibility barrier for "
                f"target_r_ref={self.target_r_ref:.4f} kg/GtC; reference_specific_activity() will "
                "deviate from target_r_ref (increase sink uptake rate or adjust target_r_ref).",
                UserWarning, stacklevel=3)
        return eps_lo * jax.nn.softplus(raw_k / eps_lo)

    def sink_rates(self, topology: Topology, decay_rate: float = DECAY_CAMBRIDGE) -> jax.Array:
        out = jnp.zeros((topology.n_boxes,), dtype=jnp.float64)
        if self.calibrate_deep_sink:
            return out.at[-1].set(self._calibrate_deep_sink(decay_rate))
        if self.deep_sink_mode == "frozen_zero" or self.log_deep_sink_rate is None:
            return out
        return out.at[-1].set(jnp.exp(jnp.asarray(self.log_deep_sink_rate, dtype=jnp.float64)))

    def param_specs(
        self, prefix: str = "cbm", *, prior_sd: float | None = None,
        tau_sd: float | None = None, sink_sd: float | None = None,
        center: Literal["nominal", "current"] = "nominal") -> tuple[Any, ...]:
        """Return ``ParamSpec`` entries (``center='nominal'`` retains pre-fit constructor values)."""
        sd_r, nom = _require_prior_sd(prior_sd, "prior_sd"), self._nominals
        m_k01 = _prior_mean(center, nom.k_strat_to_trop, self.log_k_strat_to_trop)
        m_k10 = _prior_mean(center, nom.k_trop_to_strat, self.log_k_trop_to_strat)
        specs: list[Any] = [
            _make_spec(prefix, "log_k_strat_to_trop", "identity", m_k01, sd_r),
            _make_spec(prefix, "log_k_trop_to_strat", "identity", m_k10, sd_r)]
        if self.K > 2:
            sd_t = _require_prior_sd(prior_sd if tau_sd is None else tau_sd, "prior_sd (or tau_sd)")
            m_kup = _prior_mean(center, nom.k_trop_to_sinks, self.log_k_trop_to_sinks)
            m_tau = _prior_mean(center, nom.sink_tau_params, self.sink_tau_params)
            specs.append(_make_spec(prefix, "log_k_trop_to_sinks", "identity", m_kup, sd_r))
            specs.append(_make_spec(prefix, "sink_tau_params", "identity", m_tau, sd_t))
        if self.deep_sink_mode == "frozen_zero" and sink_sd is not None:
            raise ValueError("deep_sink_rate=0.0 is frozen; pass deep_sink_rate > 0 for sink_sd.")
        if self.log_deep_sink_rate is not None:
            m_ds = _prior_mean(center, nom.log_deep_sink_rate, self.log_deep_sink_rate)
            raw_s = prior_sd if sink_sd is None else sink_sd
            sd_s = _require_prior_sd(raw_s, "prior_sd (or sink_sd)")
            specs.append(_make_spec(prefix, "log_deep_sink_rate", "identity", m_ds, sd_s))
        return tuple(specs)


class SubspaceChart(CBMChart):
    """Universal linear subspace coordinate chart ``theta(alpha) = theta_0 + B @ alpha``.

    Parameters
    ----------
    base_chart : CBMChart
        Mutable coordinate chart mapping unconstrained leaves to inventories in ``GtC`` and
        transfer/sink rates in ``yr^-1`` (``FixedChart`` is rejected).
    basis : ArrayLike
        Subspace loading matrix ``B`` of shape ``(n_active, n_modes)``.
    alpha : ArrayLike, optional
        Subspace mode amplitudes in ``R^m``, shape ``(n_modes,)`` (sole dynamic JAX leaf).
    """

    is_subspace: ClassVar[bool] = True
    alpha: jax.Array
    n_modes: int = eqx.field(static=True)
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
        basis_arr = np.asarray(_no_bool(basis, "basis"), dtype=np.float64)
        if basis_arr.ndim != 2 or not np.all(np.isfinite(basis_arr)):
            raise ValueError(f"basis must be a finite 2D matrix, got shape {basis_arr.shape}.")
        if isinstance(base_chart, SubspaceChart):
            if basis_arr.shape[0] != base_chart.n_modes:
                raise ValueError(f"basis shape {basis_arr.shape} != ({base_chart.n_modes}, m).")
            b1 = np.asarray(base_chart.basis_rows, dtype=np.float64).reshape(
                len(base_chart._active_indices), base_chart.n_modes)
            basis_arr = b1 @ basis_arr
            base_chart = base_chart.materialize_chart()
        if isinstance(base_chart, FixedChart):
            raise ValueError("SubspaceChart cannot wrap FixedChart; call .to_balanced() first.")
        # Partition base_chart so _static_chart holds only None + hashable Python metadata
        # (zero static JAX/NumPy arrays -> zero Equinox warnings & valid filter_jit hashing),
        # while active_parameter_mask() selects the non-gauge coordinates updated by B @ alpha.
        diff_chart, static_chart = eqx.partition(base_chart, eqx.is_inexact_array)
        leaves, treedef = jax.tree_util.tree_flatten(diff_chart)
        leaf_shapes = tuple(tuple(int(d) for d in x.shape) for x in leaves)
        parts = [np.asarray(x, dtype=np.float64).reshape(-1) for x in leaves]
        full_arr = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float64)
        if not np.all(np.isfinite(full_arr)):
            raise ValueError("base_chart leaves must contain only finite values.")
        act_mask = np.asarray(base_chart.active_parameter_mask(), dtype=bool).reshape(-1)
        if act_mask.shape != full_arr.shape:
            raise ValueError(f"active_parameter_mask {act_mask.shape} != leaves {full_arr.shape}.")
        act_idx = tuple(int(i) for i in np.flatnonzero(act_mask))
        if basis_arr.shape[0] != len(act_idx):
            raise ValueError(f"basis shape {basis_arr.shape} != ({len(act_idx)}, n_modes).")
        m_modes = int(basis_arr.shape[1])
        self.n_modes = m_modes
        self.alpha = jnp.zeros((m_modes,), jnp.float64) if alpha is None else _f64(alpha, "alpha")
        self.theta_0 = tuple(float(v) for v in full_arr[list(act_idx)])
        self.basis_rows = tuple(tuple(float(v) for v in row) for row in basis_arr)
        self._full_theta_0 = tuple(float(v) for v in full_arr)
        self._active_indices, self._leaf_shapes = act_idx, leaf_shapes
        self._treedef, self._static_chart = treedef, static_chart
        self._validate_leaves()

    def _validate_leaves(self) -> None:
        super()._validate_leaves()
        if np.shape(self.alpha) != (self.n_modes,):
            raise ValueError(f"alpha shape {np.shape(self.alpha)} != ({self.n_modes},).")

    def with_calibration(self, **cal_kwargs: Any) -> SubspaceChart:
        if not isinstance(self._static_chart, EffectiveChart):
            cname = type(self._static_chart).__name__
            raise TypeError(f"with_calibration() requires EffectiveChart, got {cname}.")
        z = jnp.zeros((self.n_modes,), dtype=jnp.float64)
        cal_base = self.with_alpha(z).materialize_chart().with_calibration(**cal_kwargs)
        b_mat = np.asarray(self.basis_rows).reshape(len(self._active_indices), self.n_modes)
        return SubspaceChart(cal_base, b_mat, alpha=self.alpha)

    def _unflatten_base(self, flat: Any) -> CBMChart:
        offs = [0, *itertools.accumulate(math.prod(s) for s in self._leaf_shapes)]
        lvs = [flat[a:b].reshape(s) for a, b, s in zip(offs, offs[1:], self._leaf_shapes)]
        return eqx.combine(jax.tree_util.tree_unflatten(self._treedef, lvs), self._static_chart)

    def _anchor_perron(self) -> Any:
        if not isinstance(self._static_chart, _PerronChart):
            raise AttributeError(f"{type(self._static_chart).__name__} is not a Perron chart.")
        return self._unflatten_base(np.asarray(self._full_theta_0, dtype=np.float64))

    @property
    def is_detailed_balance(self) -> bool:  # type: ignore[override]
        return bool(self._static_chart.is_detailed_balance)

    @property
    def prod_weights(self) -> Any:
        return getattr(self._static_chart, "prod_weights", None)

    @property
    def tie_matrix_rows(self) -> Any:
        return getattr(self._static_chart, "tie_matrix_rows", None)

    @property
    def base_log_rates_free(self) -> tuple[float, ...]:
        return tuple(float(v) for v in self._anchor_perron().log_rates_free)

    @property
    def base_log_total_mass(self) -> float:
        return float(self._anchor_perron().log_total_mass)

    def with_alpha(self, alpha: ArrayLike) -> SubspaceChart:
        out = eqx.tree_at(lambda c: c.alpha, self, _f64(alpha, "alpha"))
        out._validate_leaves()
        return out

    def materialize_chart(self) -> CBMChart:
        """Reconstruct the underlying :class:`CBMChart` at ``theta_0 + B @ alpha``."""
        theta_act = jnp.asarray(self.theta_0, dtype=jnp.float64)
        if self.n_modes > 0:
            b_mat = jnp.asarray(self.basis_rows, dtype=jnp.float64).reshape(
                len(self._active_indices), self.n_modes)
            theta_act = theta_act + b_mat @ jnp.asarray(self.alpha, dtype=jnp.float64)
        if len(self._active_indices) == len(self._full_theta_0):
            return self._unflatten_base(theta_act)
        act_i = np.asarray(self._active_indices, dtype=np.int64)
        full = jnp.asarray(self._full_theta_0, dtype=jnp.float64).at[act_i].set(theta_act)
        return self._unflatten_base(full)

    def _validate_topology(self, topology: Topology) -> None:
        self._validate_leaves()
        self.materialize_chart()._validate_topology(topology)

    def edge_log_rates(self) -> jax.Array:
        base = self.materialize_chart()
        if hasattr(base, "edge_log_rates"):
            return base.edge_log_rates()  # type: ignore[no-any-return]
        raise AttributeError(f"{type(base).__name__} has no attribute 'edge_log_rates'.")

    def edge_rates(self, topology: Topology) -> jax.Array:
        return self.materialize_chart().edge_rates(topology)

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
        return () if self.n_modes == 0 else (_make_spec(prefix, "alpha", "identity", 0.0, sd),)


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
    if pw is None or isinstance(pw, jax.core.Tracer):
        return cbm.production_vector()
    pw_arr = np.asarray(pw, dtype=np.float64)
    if pw_arr.shape != (len(cbm.topology.prod_box_indices),):
        return tuple(float(v) for v in pw_arr)
    out = np.zeros(cbm.n_boxes, dtype=np.float64)
    out[list(cbm.topology.prod_box_indices)] = pw_arr
    return tuple(float(v) for v in out)


def _structurally_balanced_chart(cbm: CarbonBoxModel) -> BalancedChart | None:
    """Return an equivalent :class:`BalancedChart` directly for closed Kirchhoff-balanced models."""
    chart = cbm._base_chart()
    if isinstance(chart, BalancedChart):
        return chart
    if isinstance(chart, ReversibleChart):
        src = np.asarray(cbm.topology.edges_src, dtype=np.int64)
        fwd, rev = chart.pair_forward_edge, chart.pair_reverse_edge
        log_f = _scatter_sym_pairs(cbm.topology.n_edges, fwd, rev, chart.log_sym_fluxes)
        return BalancedChart(
            cbm.topology, log_f - chart.log_masses[src],
            jax.scipy.special.logsumexp(chart.log_masses), prod_weights=_extract_prod_weights(cbm))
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


def _resolve_named_vector(
    spec: Mapping[Any, float] | Sequence[float] | None, n: int, lookup: dict[Any, int]
) -> np.ndarray | None:
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        if _is_bool_like(spec):
            raise ValueError("Boolean values are not valid in named vector.")
        arr = np.asarray(spec, dtype=np.float64)
        if arr.shape != (n,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Named sequence must be finite with shape ({n},), got {arr.shape}.")
        return arr
    arr = np.zeros(n, dtype=np.float64)
    seen: set[int] = set()
    for k, v in spec.items():
        if _is_bool_like(v):
            raise ValueError(f"Boolean value {v!r} is not valid for reservoir {k!r}.")
        idx = _lookup_box(k, lookup)
        val = float(v)
        if idx in seen:
            raise ValueError(f"Duplicate reservoir key {k!r} in named vector.")
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value {v!r} for reservoir {k!r}.")
        seen.add(idx)
        arr[idx] = val
    return arr


def _check_hemi_prefix(rk: Any, bname: str, hemi: str, has_hemi: bool) -> None:
    tok = _norm_box_token(bname)
    pref = "north" if tok.startswith("nh_") else ("south" if tok.startswith("sh_") else None)
    if pref is not None and (not has_hemi or hemi != pref):
        raise ValueError(
            f"Invalid hemispheric prefix in {rk!r}; use 2-tuple keys ('Name', 'north'|'south').")


def _parse_reservoir_items(
    items: Sequence[tuple[Any, Any]]) -> tuple[bool, list[str], list[str], dict[Any, int]]:
    has_hemi = isinstance(items[0][0], tuple)
    valid = all(
        (isinstance(rk, tuple) and len(rk) == 2 and isinstance(rk[0], str))
        if has_hemi else isinstance(rk, str) for rk, _ in items)
    if not valid:
        raise ValueError("Reservoir keys must be all str names or all (name, hemisphere) 2-tuples.")
    names: list[str] = []
    hemis: list[str] = []
    lookup: dict[Any, int] = {}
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
    names: Sequence[str], hemis: Sequence[str], has_hemi: bool,
    trop_idx: tuple[int, ...]) -> tuple[tuple[int, ...], np.ndarray]:
    strat_idx = tuple(
        i for i, bname in enumerate(names)
        if _norm_box_token(bname) in _STRAT_BOX_NAMES and i not in trop_idx)
    if not strat_idx:
        return trop_idx, np.full((len(trop_idx),), 1.0 / len(trop_idx), dtype=np.float64)
    strat_h = {hemis[i] for i in strat_idx}
    hemi_bad = has_hemi and (
        len(strat_h) != len(strat_idx) or strat_h != {hemis[i] for i in trop_idx})
    if len(strat_idx) != len(trop_idx) or hemi_bad:
        raise ValueError("Cannot infer cosmic-ray production split; pass production=...")
    prod_idx = tuple(sorted((*strat_idx, *trop_idx)))
    w_s, w_t, strat_set = 0.70 / len(strat_idx), 0.30 / len(trop_idx), set(strat_idx)
    return prod_idx, np.array([w_s if i in strat_set else w_t for i in prod_idx], dtype=np.float64)


def _resolve_troposphere_indices(
    troposphere: Any | Sequence[Any] | None, names: Sequence[str], hemis: Sequence[str],
    has_hemi: bool, lookup: dict[Any, int]) -> tuple[int, ...]:
    if troposphere is None:
        trop_idx = tuple(i for i, n in enumerate(names) if _norm_box_token(n) in _TROP_BOX_NAMES)
        if not trop_idx:
            raise ValueError("Cannot infer tropospheric reservoir; pass troposphere=...")
        is_ambig = (
            len({hemis[i] for i in trop_idx}) != len(trop_idx) if has_hemi else len(trop_idx) != 1)
        if is_ambig:
            t_names = [names[i] for i in trop_idx]
            raise ValueError(f"Ambiguous troposphere {t_names!r}; pass troposphere=... explicitly.")
        return trop_idx
    is_hkey = has_hemi and isinstance(troposphere, tuple) and len(troposphere) == 2
    is_single = isinstance(troposphere, str) or (is_hkey and isinstance(troposphere[0], str))
    raw_items = [troposphere] if is_single or not isinstance(troposphere, Sequence) else troposphere
    resolved: list[int] = []
    for item in raw_items:
        if has_hemi and isinstance(item, str):
            target = item.strip().lower()
            matches = [i for i, bname in enumerate(names) if bname.strip().lower() == target]
            if not matches:
                raise KeyError(f"Unknown reservoir {item!r}.")
            resolved.extend(matches)
        else:
            resolved.append(_lookup_box(item, lookup))
    if not resolved or len(set(resolved)) != len(resolved):
        raise ValueError(f"troposphere must specify unique valid reservoirs, got {troposphere!r}.")
    return tuple(resolved)


def _chart_from_state(
    topo: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, chart: str, *,
    prod_weights: ProdWeightsArg = None, sink_rates: ArrayLike | None = None) -> CBMChart:
    """Instantiate a :class:`CBMChart` of type ``chart`` from explicit physical state."""
    if chart == "fixed":
        return FixedChart(
            topo, masses, edge_fluxes, prod_weights=prod_weights, sink_rates=sink_rates)
    s_jax = (
        None if sink_rates is None
        else _require_1d(sink_rates, topo.n_boxes, "sink_rates", strict_pos=False))
    has_sinks = s_jax is not None and bool(np.any(np.asarray(s_jax, dtype=np.float64) > 0.0))
    if chart == "open":
        if not has_sinks:
            raise ValueError("'open' chart requires positive sink rates (pass sinks=...).")
        assert s_jax is not None
        return OpenChart.from_masses_and_fluxes(
            topo, masses, edge_fluxes, s_jax, prod_weights=prod_weights)
    if chart in ("balanced", "reversible"):
        if has_sinks:
            raise ValueError(f"{chart!r} chart does not allow positive sinks; use chart='open'.")
        cls = BalancedChart if chart == "balanced" else ReversibleChart
        return cls.from_masses_and_fluxes(topo, masses, edge_fluxes, prod_weights=prod_weights)
    raise ValueError(f"Unknown chart={chart!r}; expected fixed/balanced/reversible/open.")


def _resolve_subspace_basis(
    base_chart: CBMChart, spectrum_or_basis: Any, n_modes: int | None) -> np.ndarray:
    """Resolve active-parameter subspace basis ``(d_active, m)`` from Fisher spectrum, matrix, or None."""
    act_mask = np.asarray(base_chart.active_parameter_mask(), dtype=bool).reshape(-1)
    d_full = int(act_mask.size)
    d_act = int(np.sum(act_mask))
    if spectrum_or_basis is None:
        mat = np.eye(d_act, dtype=np.float64)
    elif hasattr(spectrum_or_basis, "parameter_loadings"):
        loadings = np.asarray(spectrum_or_basis.parameter_loadings, dtype=np.float64)
        if loadings.ndim != 2 or loadings.shape[0] != d_full:
            raise ValueError(f"parameter_loadings {loadings.shape} != chart count {d_full}.")
        mat = loadings[act_mask, :]
    else:
        mat = np.asarray(spectrum_or_basis, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != d_act:
            raise ValueError(f"basis must have shape ({d_act}, n_modes), got {mat.shape}.")
    m = int(mat.shape[1]) if n_modes is None else _require_int(n_modes, "n_modes")
    if not (0 <= m <= mat.shape[1]):
        raise ValueError(f"n_modes must satisfy 0 <= n_modes <= {mat.shape[1]}, got {m}.")
    return mat[:, :m]


class CarbonBoxModel(_ValidatedCBMBase):
    """Concrete immutable ``zodiax`` Carbon Box Model combining :class:`Topology` and :class:`CBMChart`.

    Parameters
    ----------
    topology : Topology
        Static directed carbon-cycle reservoir graph metadata.
    chart : CBMChart
        Coordinate chart mapping unconstrained JAX array leaves to physical box
        inventories (``GtC``), transfer rates (``yr^-1``), and sink rates (``yr^-1``).
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (``>= 0``, finite).
    """

    topology: Topology = eqx.field(static=True)
    chart: CBMChart | None = None
    decay_rate: float = eqx.field(static=True, default=DECAY_CAMBRIDGE)

    is_detailed_balance: ClassVar[Any] = _ChartFlagDescriptor("is_detailed_balance")
    is_subspace: ClassVar[Any] = _ChartFlagDescriptor("is_subspace")
    _expected_chart_cls: ClassVar[type[CBMChart] | None] = None

    def __init__(self, topology: Topology, chart: CBMChart, *, decay_rate: float = DECAY_CAMBRIDGE):
        _require_topology(topology)
        if not isinstance(chart, CBMChart):
            raise TypeError(f"chart must be a CBMChart, got {type(chart).__name__}.")
        decay_val = _require_decay_rate(decay_rate)
        chart._validate_topology(topology)
        self.topology, self.chart, self.decay_rate = topology, chart, decay_val

    def set(self, parameters: Any = None, values: Any = None, /, **updates: Any) -> Any:
        """Update model or chart leaves via ``zodiax``, casting numeric leaves to ``float64`` JAX arrays."""
        raw = super().set(parameters, values, **updates)
        if self.chart is not None and not isinstance(raw.chart, CBMChart):
            raise TypeError(f"chart must be a CBMChart, got {type(raw.chart).__name__}.")
        updated = _coerce_dynamic_leaves(raw)
        _require_topology(updated.topology)
        object.__setattr__(updated, "decay_rate", _require_decay_rate(updated.decay_rate))
        if isinstance(updated.chart, CBMChart):
            coerced = _coerce_dynamic_leaves(updated.chart)
            seq_t = (Mapping, list, tuple)
            roots = list(updates) if updates else (
                list(parameters) if isinstance(parameters, seq_t) else [parameters])
            chart_replaced = any(
                k == "chart" or (isinstance(k, (list, tuple)) and "chart" in k) for k in roots)
            if isinstance(self.chart, CBMChart) and not chart_replaced:
                _check_chart_leaf_shapes(self.chart, coerced)
            coerced._validate_topology(updated.topology)
            exp_cls = updated._expected_chart_cls
            if exp_cls is not None and not isinstance(coerced, exp_cls):
                raise TypeError(f"{type(updated).__name__} requires {exp_cls.__name__}.")
            if isinstance(updated, SubspaceCBM) and not isinstance(
                coerced.materialize_chart(), BalancedChart):  # type: ignore[attr-defined]
                raise TypeError("SubspaceCBM requires a BalancedChart-backed SubspaceChart.")
            if coerced is not updated.chart:
                updated = eqx.tree_at(lambda m: m.chart, updated, coerced)
        return updated

    def __getattr__(self, name: str) -> Any:
        if not (name.startswith("__") and name.endswith("__")):
            chart = self.__dict__.get("chart")
            if isinstance(chart, CBMChart) and hasattr(chart, name):
                return getattr(chart, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _require_chart(self) -> CBMChart:
        if isinstance(self.chart, CBMChart):
            return self.chart
        raise NotImplementedError

    def _base_chart(self) -> CBMChart | None:
        c = self.chart
        return c.materialize_chart() if isinstance(c, SubspaceChart) else c

    def _state_masses_and_fluxes(self) -> tuple[jax.Array, jax.Array]:
        masses = self.reservoir_masses()
        if self.topology.n_edges == 0:
            return masses, jnp.zeros((0,), dtype=jnp.float64)
        src = np.asarray(self.topology.edges_src, dtype=np.int64)
        return masses, self.edge_rates() * masses[src]

    @property
    def n_boxes(self) -> int:
        """Number of reservoirs ``n`` in ``self.topology``."""
        return self.topology.n_boxes

    @property
    def deep_sink_rate(self) -> jax.Array:
        """Active open loss rate ``k_deep`` in ``yr^-1`` on the slowest ``EffectiveChart`` reservoir."""
        if isinstance(self._base_chart(), EffectiveChart):
            return self.sink_rates()[-1]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute 'deep_sink_rate'")

    def active_parameter_mask(self) -> np.ndarray:
        """Boolean mask of shape ``(p_full,)`` excluding coordinate-aligned gauge leaves.

        Masks out ``log_total_mass`` on ``BalancedChart`` and ``OpenChart`` (and all constrained
        physical leaves on ``FixedChart``); ``ReversibleChart``'s diagonal ``(1_n, 1_{|E_undir|})``
        mass–flux scale gauge is not coordinate-aligned, so all ``n + |E_undir|`` leaves stay ``True``.
        """
        if isinstance(self.chart, CBMChart):
            return self.chart.active_parameter_mask()
        return np.ones((_leaf_count(self),), dtype=bool)

    def box_index(self, name: str = "Troposphere", hemisphere: str | None = None) -> int:
        """Return integer reservoir index matching ``name`` and optional ``hemisphere``."""
        return self.topology.box_index(name=name, hemisphere=hemisphere)

    def edge_rates(self) -> jax.Array:
        """Directed inter-box transfer rates ``k_{src->dst}`` in ``yr^-1``, shape ``(n_edges,)``."""
        return self._require_chart().edge_rates(self.topology)

    def rate_matrix_K(self) -> jax.Array:
        """Column-conserving Metzler transfer matrix ``K`` in ``yr^-1``, shape ``(n_boxes, n_boxes)``."""
        return _assemble_rate_matrix(
            self.n_boxes, self.topology.edges_src, self.topology.edges_dst, self.edge_rates())

    def sink_rates(self) -> jax.Array:
        """Non-negative open reservoir loss rates ``k_sink`` in ``yr^-1``, shape ``(n_boxes,)``."""
        if isinstance(self.chart, CBMChart):
            return self.chart.sink_rates(self.topology, self.decay_rate)
        return jnp.zeros((self.n_boxes,), dtype=jnp.float64)

    def matrix_A(self) -> jax.Array:
        """Hurwitz LTI generator ``A = K - diag(k_sink) - lambda_14 * I`` in ``yr^-1``, shape ``(n_boxes, n_boxes)``."""
        eye = jnp.eye(self.n_boxes, dtype=jnp.float64)
        return self.rate_matrix_K() - jnp.diag(self.sink_rates()) - float(self.decay_rate) * eye

    def production_vector(self) -> jax.Array:
        """Normalized cosmic-ray ``14C`` allocation ``b`` summing to ``1.0``, shape ``(n_boxes,)``."""
        return self._require_chart().production_vector(self.topology)

    def reservoir_masses(self) -> jax.Array:
        """Steady-state ``12C`` reservoir inventories ``M_0`` in ``GtC``, shape ``(n_boxes,)``."""
        return self._require_chart().reservoir_masses(self.topology)

    def relative_reservoir_masses(self) -> jax.Array:
        """Reservoir ``12C`` inventories normalized by global tropospheric mass, shape ``(n_boxes,)``."""
        if isinstance(self.chart, CBMChart):
            return self.chart.relative_reservoir_masses(self.topology)
        m_0 = self.reservoir_masses()
        return m_0 / jnp.sum(m_0[jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)])

    def flux_matrix(self) -> jax.Array:
        """Steady-state gross ``12C`` flux matrix ``F[src, dst]`` in ``GtC yr^-1``, shape ``(n_boxes, n_boxes)``."""
        base = self._base_chart()
        if isinstance(base, ReversibleChart) and self.topology.n_edges > 0:
            s, d = np.asarray(self.topology.edges_src), np.asarray(self.topology.edges_dst)
            z = jnp.zeros((self.n_boxes, self.n_boxes), dtype=jnp.float64)
            return z.at[s, d].set(base.edge_fluxes())
        off_diag = jnp.transpose(self.rate_matrix_K()) * self.reservoir_masses()[:, None]
        return jnp.where(jnp.eye(self.n_boxes, dtype=bool), 0.0, off_diag)

    def reservoir_masses_at(self, t: ArrayLike) -> jax.Array:
        """Reservoir ``12C`` masses ``M(t)`` in ``GtC`` at epoch ``t``, shape ``(n_boxes,)``."""
        return self.reservoir_masses()

    def matrix_A_at(self, t: ArrayLike) -> jax.Array:
        """State generator ``A(t)`` in ``yr^-1`` at epoch ``t``, shape ``(n_boxes, n_boxes)``."""
        return self.matrix_A()

    def kirchhoff_residual(self) -> jax.Array:
        """Per-box net ``12C`` outflow minus inflow in ``GtC yr^-1``, shape ``(n_boxes,)``."""
        return jnp.sum(F := self.flux_matrix(), axis=1) - jnp.sum(F, axis=0)

    def _warn_if_effective_cal_mismatch(self, q_std: ArrayLike, alpha_unit: ArrayLike) -> None:
        base = self._base_chart()
        is_traced = isinstance(q_std, jax.core.Tracer) or isinstance(alpha_unit, jax.core.Tracer)
        if not (isinstance(base, EffectiveChart) and base.calibrate_deep_sink) or is_traced:
            return
        q_prod = float(np.asarray(q_std)) * float(np.asarray(alpha_unit))
        cal_prod = base.q_std_cal * base.alpha_unit_cal
        if not math.isclose(q_prod, cal_prod, rel_tol=1e-9, abs_tol=0.0):
            warnings.warn(
                f"EffectiveChart deep-sink rate was calibrated at q_std*alpha_unit={cal_prod:.6e}, "
                f"but steady_state_c14 received {q_prod:.6e}; use .with_calibration(...) to match.",
                UserWarning, stacklevel=3)

    def steady_state_c14(
        self, q_std: ArrayLike = DEFAULT_Q_STD, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR
    ) -> jax.Array:
        """Equilibrium ``14C`` inventory ``y_ss = alpha_unit * q_std * (-A)^{-1} b`` in ``kg``, shape ``(n_boxes,)``."""
        self._warn_if_effective_cal_mismatch(q_std, alpha_unit)
        scale = jnp.asarray(alpha_unit, dtype=jnp.float64) * jnp.asarray(q_std, dtype=jnp.float64)
        return jnp.linalg.solve(-self.matrix_A(), scale * self.production_vector())

    def reference_specific_activity(
        self, q_std: ArrayLike = DEFAULT_Q_STD, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR
    ) -> jax.Array:
        """Single global tropospheric reference specific activity ``R_ref`` in ``kg GtC^-1``, scalar ``()``."""
        trop_idx = jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)
        y_ss = self.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
        return jnp.sum(y_ss[trop_idx]) / jnp.sum(self.reservoir_masses()[trop_idx])

    def steady_state_d14c(
        self, q_std: ArrayLike = DEFAULT_Q_STD, alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR
    ) -> jax.Array:
        """Steady-state ``Delta14C`` in ``permil`` relative to global ``R_ref``, shape ``(n_boxes,)``."""
        trop_idx = jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)
        y_ss = self.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
        return 1000.0 * ((y_ss / jnp.sum(y_ss[trop_idx])) / self.relative_reservoir_masses() - 1.0)

    def _resolve_target_box(self, box: int | str | None, hemisphere: str | None) -> int | None:
        if box is None:
            return None if hemisphere is None else self.box_index("Troposphere", hemisphere)
        if isinstance(box, str):
            return self.box_index(box, hemisphere=hemisphere)
        idx = _require_int(box, "box")
        if hemisphere is not None or not (0 <= idx < self.n_boxes):
            raise ValueError(f"Invalid integer box={idx!r} (hemisphere={hemisphere!r}).")
        return idx

    def production_for_target_c14(
        self, target_c14: ArrayLike, *, box: int | str | None = None,
        hemisphere: str | None = None,
        alpha_unit: ArrayLike = ALPHA_ATOMS_CM2_S_TO_KG_YR) -> jax.Array:
        """Closed-form Güttler production rate ``Q_std`` in ``atoms cm^-2 s^-1`` yielding ``target_c14`` (``kg``)."""
        unit_vec = jnp.linalg.solve(-self.matrix_A(), self.production_vector())
        idx = self._resolve_target_box(box, hemisphere)
        trop = jnp.asarray(self.topology.trop_box_indices, dtype=jnp.int32)
        unit_y = jnp.sum(unit_vec[trop]) if idx is None else unit_vec[idx]
        return _f64(target_c14, "target_c14") / (_f64(alpha_unit, "alpha_unit") * unit_y)

    def residence_times(self) -> jax.Array:
        """Reservoir carbon turnover times ``tau_i = 1 / (-K_ii + k_sink_i)`` in ``yr``, shape ``(n_boxes,)``."""
        exit_rate = -jnp.diag(self.rate_matrix_K()) + self.sink_rates()
        return jnp.where(exit_rate > 0.0, 1.0 / jnp.where(exit_rate > 0.0, exit_rate, 1.0), jnp.inf)

    def with_chart(self, chart: CBMChart) -> CarbonBoxModel:
        """Return a new :class:`CarbonBoxModel` pairing ``self.topology`` with ``chart``."""
        return CarbonBoxModel(self.topology, chart, decay_rate=self.decay_rate)

    def with_calibration(
        self, *, target_r_ref: float | None = None, q_std: float | None = None,
        alpha_unit: float | None = None) -> CarbonBoxModel:
        """Return a copy of an ``EffectiveChart`` model with updated ``R_ref`` calibration constants.

        Parameters
        ----------
        target_r_ref : float, optional
            Target global tropospheric specific activity ``R_ref`` in ``kg GtC^-1`` (``> 0``).
        q_std : float, optional
            Reference production rate ``Q_std`` in ``atoms cm^-2 s^-1`` (``> 0``).
        alpha_unit : float, optional
            Conversion factor from ``atoms cm^-2 s^-1`` to ``kg yr^-1`` (``> 0``).

        Returns
        -------
        CarbonBoxModel
            Copy of ``self`` calibrated to the updated ``(target_r_ref, q_std, alpha_unit)``.
        """
        if isinstance(self.chart, (EffectiveChart, SubspaceChart)):
            new_c = self.chart.with_calibration(
                target_r_ref=target_r_ref, q_std=q_std, alpha_unit=alpha_unit)
            return _wrap_chart(type(self), self.topology, new_c, self.decay_rate)
        cname = type(self.chart).__name__
        raise TypeError(f"with_calibration() requires EffectiveChart, got {cname}.")

    def with_alpha(self, alpha: ArrayLike) -> CarbonBoxModel:
        """Return a copy of a subspace-backed model evaluated at mode vector ``alpha`` (shape ``(m,)``)."""
        if not isinstance(self.chart, SubspaceChart):
            cname = type(self.chart).__name__
            raise TypeError(f"with_alpha() requires SubspaceChart, got {cname}.")
        return eqx.tree_at(lambda m: m.chart, self, self.chart.with_alpha(alpha))

    def to_subspace(
        self, spectrum_or_basis: Any = None, n_modes: int | None = None, *,
        alpha: ArrayLike | None = None) -> CarbonBoxModel:
        """Project ``self`` onto a linear :class:`SubspaceChart` ``theta(alpha) = theta_0 + B @ alpha``.

        Parameters
        ----------
        spectrum_or_basis : FisherSpectrumResult | ArrayLike | None, optional
            Fisher spectrum, basis matrix ``B`` of shape ``(n_active, m_full)``, or ``None`` (identity).
        n_modes : int, optional
            Number of leading subspace modes ``0 <= m <= m_full`` to retain.
        alpha : ArrayLike, optional
            Initial dimensionless mode amplitude vector of shape ``(m,)`` (default zeros).

        Returns
        -------
        CarbonBoxModel
            :class:`SubspaceCBM` when projecting ``BalancedChart``, else :class:`CarbonBoxModel`
            wrapping :class:`SubspaceChart` (raises ``ValueError`` on ``FixedChart``).
        """
        chart, base = self._require_chart(), self._base_chart()
        if isinstance(base, FixedChart):
            raise ValueError("to_subspace() cannot wrap FixedChart; call .to_balanced() first.")
        sub_chart = SubspaceChart(
            chart, _resolve_subspace_basis(chart, spectrum_or_basis, n_modes), alpha=alpha)
        if isinstance(base, BalancedChart):
            return _wrap_chart(SubspaceCBM, self.topology, sub_chart, self.decay_rate)
        return CarbonBoxModel(self.topology, sub_chart, decay_rate=self.decay_rate)

    def unproject(self) -> CarbonBoxModel:
        """Materialize a :class:`SubspaceChart` model back to its underlying base chart at ``alpha``."""
        if not isinstance(self.chart, SubspaceChart):
            raise TypeError(f"unproject() requires SubspaceChart, got {type(self.chart).__name__}.")
        return self.with_chart(self.chart.materialize_chart())

    def to_fixed(self) -> CarbonBoxModel:
        """Materialize the current box state into a ``jit``-safe :class:`FixedChart` model."""
        masses, flx = self._state_masses_and_fluxes()
        chart = FixedChart(
            self.topology, masses, flx,
            prod_weights=_extract_prod_weights(self), sink_rates=self.sink_rates())
        return CarbonBoxModel(self.topology, chart, decay_rate=self.decay_rate)

    def to_balanced(
        self, *, tie_matrix: ArrayLike | None = None,
        symmetric_edge_groups: TieGroupsArg = None) -> CarbonBoxModel:
        """Project a closed Kirchhoff-balanced CBM onto an equivalent :class:`BalancedChart` model.

        Parameters
        ----------
        tie_matrix : ArrayLike, optional
            Binary or linear log-rate tying matrix of shape ``(n_edges, p_free)``.
        symmetric_edge_groups : Sequence[Sequence[int]], optional
            Groups of directed edge indices constrained to share identical transfer rates ``yr^-1``.

        Returns
        -------
        CarbonBoxModel
            Closed flow-balanced model backed by :class:`BalancedChart`.
        """
        if tie_matrix is None and symmetric_edge_groups is None:
            fast_chart = _structurally_balanced_chart(self)
            if fast_chart is not None:
                return CarbonBoxModel(self.topology, fast_chart, decay_rate=self.decay_rate)
        base = self._base_chart()
        if isinstance(base, OpenChart) or (
            isinstance(base, EffectiveChart) and base.calibrate_deep_sink):
            raise ValueError("balanced chart does not allow positive sinks; use chart='open'.")
        sinks = self.sink_rates()
        if isinstance(sinks, jax.core.Tracer):
            raise ValueError("to_balanced() cannot verify zero sink_rates on traced arrays.")
        if np.any(np.asarray(sinks, dtype=np.float64) > 0.0):
            raise ValueError("balanced chart does not allow positive sinks; use chart='open'.")
        masses, flx = self._state_masses_and_fluxes()
        chart = BalancedChart.from_masses_and_fluxes(
            self.topology, masses, flx, prod_weights=_extract_prod_weights(self),
            tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        return CarbonBoxModel(self.topology, chart, decay_rate=self.decay_rate)

    def param_specs(self, prefix: str = "cbm", **kwargs: Any) -> tuple[Any, ...]:
        """Return default :class:`~ticktack.likelihood.ParamSpec` tuple for ``ParameterSpace``.

        Parameters
        ----------
        prefix : str, optional
            Dot-separated Zodiax path prefix (default ``"cbm"``; ``""`` emits bare leaf names).
        **kwargs : Any
            Chart-specific prior standard deviations in unconstrained log/mode units (``prior_sd``,
            ``tau_sd``, ``sink_sd``) and options (``include_masses``, ``center``).

        Returns
        -------
        tuple[ParamSpec, ...]
            Ordered prior specifications covering the active chart leaves.
        """
        if isinstance(self.chart, CBMChart):
            return self.chart.param_specs(prefix=prefix, **kwargs)
        if _leaf_count(self) > 0:
            raise NotImplementedError(f"{type(self).__name__} must implement param_specs().")
        return CBMChart.param_specs(self, prefix=prefix, **kwargs)  # type: ignore[arg-type]

    def summary(self) -> str:
        """Format a plain-text reservoir summary table (mass, residence time, sink, steady-state ``Delta14C``)."""
        cname = type(self.chart if isinstance(self.chart, CBMChart) else self).__name__
        masses, taus = np.asarray(self.reservoir_masses()), np.asarray(self.residence_times())
        sinks, prod = np.asarray(self.sink_rates()), np.asarray(self.production_vector())
        d14c = np.asarray(self.steady_state_d14c())
        r_ref = float(self.reference_specific_activity())
        max_imb = float(jnp.max(jnp.abs(self.kirchhoff_residual())))
        hdr = (
            f"{'Idx':>3}  {'Reservoir':<28} {'Mass [GtC]':>12} {'Tau [yr]':>10} "
            f"{'Sink [yr^-1]':>12} {'Prod':>6} {'d14C_ss [permil]':>16}")
        title = (
            f"CarbonBoxModel (chart={cname}, n_boxes={self.n_boxes}, "
            f"n_edges={self.topology.n_edges}, R_ref={r_ref:.4f} kg/GtC, "
            f"max|dF|={max_imb:.2e} GtC/yr)")
        lines = [title, hdr, "-" * 95]
        for i, (bname, bhemi) in enumerate(zip(self.topology.box_names, self.topology.hemispheres)):
            lbl = f"{bname} ({bhemi[0].upper()})" if self.topology.is_hemispheric else bname
            lines.append(
                f"{i:>3d}  {lbl:<28.28} {masses[i]:>12.2f} {taus[i]:>10.2f} "
                f"{sinks[i]:>12.4e} {prod[i]:>6.2f} {d14c[i]:>+16.2f}")
        return "\n".join(lines)

    @classmethod
    def effective(
        cls, K: int = 3, *, decay_rate: float = DECAY_CAMBRIDGE,
        target_r_ref: float | None = None, q_std: float | None = None,
        alpha_unit: float | None = None, **chart_kwargs: Any) -> CarbonBoxModel:
        """Construct a ``K``-box mammillary :class:`CarbonBoxModel` backed by :class:`EffectiveChart`.

        Parameters
        ----------
        K : int, optional
            Total reservoir count ``K >= 2`` (default ``3``).
        decay_rate : float, optional
            Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
        target_r_ref, q_std, alpha_unit : float, optional
            Calibration constants in ``kg GtC^-1``, ``atoms cm^-2 s^-1``, and
            ``kg yr^-1 (atoms cm^-2 s^-1)^-1`` when ``deep_sink_rate`` is ``None`` (passing
            explicit ``deep_sink_rate`` fixes the sink rate directly without calibrating to
            ``target_r_ref`` and rejects calibration overrides).
        **chart_kwargs : Any
            Forwarded to :class:`EffectiveChart` (``log_k_*``, ``sink_tau_params``, ``eta_strat``,
            ``trop_mass`` in ``GtC``, and ``deep_sink_rate`` in ``yr^-1``).

        Returns
        -------
        CarbonBoxModel
            Mammillary ``CarbonBoxModel`` pairing ``Topology.mammillary(K)`` with ``EffectiveChart``.
        """
        chart = EffectiveChart(K=K, **chart_kwargs).with_calibration(
            target_r_ref=target_r_ref, q_std=q_std, alpha_unit=alpha_unit)
        return CarbonBoxModel(Topology.mammillary(K), chart, decay_rate=decay_rate)

    @classmethod
    def one_box(
        cls, mass: float = GUTTLER15_TROP_MASS_GTC, sink_rate: float | None = None, *,
        target_r_ref: float | None = None, q_std: float = DEFAULT_Q_STD,
        alpha_unit: float = ALPHA_ATOMS_CM2_S_TO_KG_YR, name: str = "Troposphere",
        chart: Literal["open", "fixed"] = "open",
        decay_rate: float = DECAY_CAMBRIDGE) -> CarbonBoxModel:
        """Construct a 1-box :class:`CarbonBoxModel` calibrated to pre-industrial ``R_ref`` by default.

        In a single-reservoir model with no ocean/biosphere return flux, ``R_ref = alpha_unit *
        q_std / (mass * (sink_rate + decay_rate))``, trading off steady-state ``R_ref`` (``tau ~
        102 yr`` at ``GUTTLER15_R_REF_KG_PER_GTC``) against fast decadal post-spike relaxation
        (use ``CarbonBoxModel.effective(K=3)`` when both are required simultaneously).

        Parameters
        ----------
        mass : float, optional
            Reservoir ``12C`` inventory in ``GtC`` (``> 0``; default ``GUTTLER15_TROP_MASS_GTC``).
        sink_rate : float, optional
            Explicit first-order open loss rate in ``yr^-1`` (``> 0`` for ``'open'``, ``>= 0`` for
            ``'fixed'``). Mutually exclusive with ``target_r_ref``; when ``None``, calibrated from
            ``target_r_ref`` (default ``GUTTLER15_R_REF_KG_PER_GTC``).
        target_r_ref : float, optional
            Target specific activity ``R_ref`` in ``kg GtC^-1`` used when ``sink_rate`` is ``None``.
        q_std, alpha_unit : float, optional
            Reference production (``atoms cm^-2 s^-1``) and conversion factor
            (``kg yr^-1 (atoms cm^-2 s^-1)^-1``) for calibration.
        name : str, optional
            Reservoir name (default ``"Troposphere"``).
        chart : {"open", "fixed"}, optional
            Coordinate chart type (default ``"open"``).
        decay_rate : float, optional
            Radiocarbon decay constant ``lambda_14`` in ``yr^-1``.

        Returns
        -------
        CarbonBoxModel
            Single-box ``CarbonBoxModel`` on ``Topology.one_box(name)``.
        """
        fn = "CarbonBoxModel.one_box"
        m_val, lam = _require_pos_scalar(mass, "mass", fn), _require_decay_rate(decay_rate)
        if sink_rate is not None and target_r_ref is not None:
            raise ValueError("Specify at most one of sink_rate or target_r_ref in one_box().")
        if sink_rate is None:
            r_in = GUTTLER15_R_REF_KG_PER_GTC if target_r_ref is None else target_r_ref
            a_v, q_v = _require_pos_scalar(alpha_unit, "alpha_unit", fn), _require_pos_scalar(
                q_std, "q_std", fn)
            s_val = (a_v * q_v) / (m_val * _require_pos_scalar(r_in, "target_r_ref", fn)) - lam
            if s_val <= 0.0:
                raise ValueError(f"Calibrated 1-box sink_rate={s_val:.3e} yr^-1 must be > 0.")
        else:
            s_val = _concrete_scalar_f64(sink_rate, "sink_rate", owner=fn)
        topo = Topology.one_box(name=name)
        if chart not in ("open", "fixed"):
            raise ValueError(f"chart must be 'open' or 'fixed' for one_box(), got {chart!r}.")
        if not math.isfinite(s_val) or (s_val <= 0.0 if chart == "open" else s_val < 0.0):
            raise ValueError(f"Invalid sink_rate={sink_rate!r} for chart={chart!r}.")
        chart_obj: CBMChart = (
            OpenChart(topo, [], math.log(m_val), [math.log(s_val)], open_box_indices=(0,))
            if chart == "open" else FixedChart(topo, [m_val], [], sink_rates=[s_val]))
        return CarbonBoxModel(topo, chart_obj, decay_rate=lam)

    @classmethod
    def from_flux_matrix(
        cls, box_names: Sequence[str], masses: ArrayLike, flux_matrix: ArrayLike, *,
        hemispheres: Sequence[str | None] | None = None,
        prod_coefficients: ArrayLike | None = None, sink_rates: ArrayLike | None = None,
        decay_rate: float = DECAY_CAMBRIDGE, check_scc: bool = True) -> CarbonBoxModel:
        """Construct a :class:`FixedChart` model from a dense ``(n, n)`` gross flux matrix in ``GtC yr^-1``."""
        n = len(box_names)
        F = np.asarray(_no_bool(flux_matrix, "flux_matrix"), dtype=np.float64)
        if F.shape != (n, n):
            raise ValueError(f"flux_matrix must have 2D shape ({n}, {n}), got {F.shape}.")
        if not np.all(np.isfinite(F)) or np.any(F < 0.0):
            raise ValueError("flux_matrix entries must be finite and non-negative (>= 0).")
        src_idx, dst_idx = np.nonzero(F > 0.0)
        p_idx = None
        if prod_coefficients is not None:
            p_1d = _require_1d(prod_coefficients, n, "prod_coefficients", strict_pos=False)
            p_arr = np.asarray(p_1d, dtype=np.float64)
            if float(np.sum(p_arr)) <= 0.0:
                raise ValueError("prod_coefficients must have positive sum (> 0).")
            p_idx = tuple(int(i) for i in np.flatnonzero(p_arr > 0.0))
        topo = Topology(
            box_names, src_idx.tolist(), dst_idx.tolist(),
            hemispheres=hemispheres, prod_box_indices=p_idx, check_scc=check_scc)
        c = FixedChart(
            topo, masses, F[src_idx, dst_idx], prod_weights=prod_coefficients,
            sink_rates=sink_rates)
        return CarbonBoxModel(topo, c, decay_rate=decay_rate)

    @classmethod
    def from_boxes(
        cls, masses: Mapping[Any, float] | Sequence[tuple[Any, float]],
        fluxes: Sequence[tuple[Any, Any, float]], *,
        production: Mapping[Any, float] | Sequence[float] | None = None,
        sinks: Mapping[Any, float] | Sequence[float] | None = None,
        troposphere: Any | Sequence[Any] | None = None,
        chart: Literal["fixed", "balanced", "reversible", "open"] = "fixed",
        decay_rate: float = DECAY_CAMBRIDGE) -> CarbonBoxModel:
        """Construct a :class:`CarbonBoxModel` by reservoir name rather than 0-based indices.

        Parameters
        ----------
        masses : Mapping[key, float] | Sequence[tuple[key, float]]
            Steady-state ``12C`` reservoir inventories ``M_0`` in ``GtC`` (strictly positive).
        fluxes : Sequence[tuple[key, key, float]]
            Directed gross ``12C`` inter-box fluxes in ``GtC yr^-1`` (strictly positive).
        production, sinks : Mapping[key, float] | Sequence[float], optional
            Cosmic-ray ``14C`` weights (defaulting when ``production=None`` to a ``0.70 / 0.30``
            stratosphere–troposphere split if matching stratosphere reservoir(s) exist, else
            uniform across ``troposphere``) and open loss rates ``k_sink`` in ``yr^-1``.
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
        m_arr = np.asarray(_require_1d([m for _, m in items], len(names), "masses"))
        flx_arr = np.asarray(_require_1d([f for _, _, f in fluxes], len(fluxes), "fluxes"))
        src_l = [_lookup_box(s_k, lookup) for s_k, _, _ in fluxes]
        dst_l = [_lookup_box(d_k, lookup) for _, d_k, _ in fluxes]
        trop_idx = _resolve_troposphere_indices(troposphere, names, hemis, has_hemi, lookup)
        p_arr = _resolve_named_vector(production, len(names), lookup)
        if p_arr is not None and (np.any(p_arr < 0.0) or float(np.sum(p_arr)) <= 0.0):
            raise ValueError("production weights must be finite, non-negative, and positive-sum.")
        if p_arr is None:
            prod_idx, prod_w = _resolve_default_production(names, hemis, has_hemi, trop_idx)
        else:
            prod_idx = tuple(int(i) for i in np.flatnonzero(p_arr > 0.0))
            prod_w = p_arr[list(prod_idx)]
        s_vec = _resolve_named_vector(sinks, len(names), lookup)
        s_arr = np.zeros(len(names), dtype=np.float64) if s_vec is None else s_vec
        if np.any(s_arr < 0.0):
            raise ValueError("sinks must be finite and non-negative.")
        topo = Topology(
            names, src_l, dst_l, hemispheres=(tuple(hemis) if has_hemi else None),
            prod_box_indices=prod_idx, trop_box_indices=trop_idx, check_scc=True)
        c_obj = _chart_from_state(
            topo, m_arr, flx_arr, chart, prod_weights=prod_w, sink_rates=s_arr)
        return CarbonBoxModel(topo, c_obj, decay_rate=decay_rate)


def _wrap_chart(cls: type[Any], topology: Topology, chart: Any, decay_rate: float) -> Any:
    _require_topology(topology)
    decay_val = _require_decay_rate(decay_rate)
    chart._validate_topology(topology)
    obj = object.__new__(cls)
    object.__setattr__(obj, "topology", topology)
    object.__setattr__(obj, "chart", chart)
    object.__setattr__(obj, "decay_rate", decay_val)
    return obj


def _spec_parts(spec: Any) -> tuple[Topology, Any, list[float]]:
    flx = [float(f) for _, _, f in spec.edges if float(f) > 0.0]
    return Topology.from_spec(spec), spec.masses, flx


class FixedCBM(CarbonBoxModel):
    """Carbon Box Model wrapping :class:`FixedChart` with directly specified physical inventories and fluxes.

    Parameters
    ----------
    topology : Topology
        Directed carbon-cycle reservoir graph metadata.
    masses : ArrayLike
        Strictly positive steady-state ``12C`` reservoir inventories ``M_0`` in ``GtC``, shape ``(n_boxes,)``.
    edge_fluxes : ArrayLike
        Non-negative gross inter-box ``12C`` fluxes in ``GtC yr^-1``, 1D shape ``(n_edges,)``
        (use :meth:`FixedCBM.from_flux_matrix` for a dense 2D ``(n_boxes, n_boxes)`` matrix).
    prod_weights, prod_fractions : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights (``prod_fractions`` is a deprecated alias).
    sink_rates : ArrayLike, optional
        Non-negative first-order open loss rates ``k_sink`` in ``yr^-1``, shape ``(n_boxes,)``.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    """

    _expected_chart_cls = FixedChart

    def __init__(
        self, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        sink_rates: ArrayLike | None = None, decay_rate: float = DECAY_CAMBRIDGE):
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        chart = FixedChart(topology, masses, edge_fluxes, prod_weights=pw, sink_rates=sink_rates)
        super().__init__(topology, chart, decay_rate=decay_rate)

    @classmethod
    def from_flux_matrix(
        cls, box_names: Sequence[str], masses: ArrayLike, flux_matrix: ArrayLike, *,
        hemispheres: Sequence[str | None] | None = None,
        prod_coefficients: ArrayLike | None = None, sink_rates: ArrayLike | None = None,
        decay_rate: float = DECAY_CAMBRIDGE, check_scc: bool = True) -> FixedCBM:
        """Construct a :class:`FixedCBM` from a dense ``(n, n)`` gross flux matrix in ``GtC yr^-1``."""
        m = CarbonBoxModel.from_flux_matrix(
            box_names, masses, flux_matrix, hemispheres=hemispheres,
            prod_coefficients=prod_coefficients, sink_rates=sink_rates,
            decay_rate=decay_rate, check_scc=check_scc)
        return _wrap_chart(cls, m.topology, m.chart, m.decay_rate)  # type: ignore[arg-type]

    @classmethod
    def from_spec(cls, spec: Any, *, decay_rate: float = DECAY_CAMBRIDGE) -> FixedCBM:
        """Construct a :class:`FixedCBM` from a :class:`~ticktack.presets.PresetSpec`."""
        topo, masses, flx = _spec_parts(spec)
        return cls(
            topo, masses, flx, prod_weights=spec.prod_coefficients,
            sink_rates=spec.sink_rates, decay_rate=decay_rate)


class BalancedCBM(CarbonBoxModel):
    """Unconstrained equilibrium flow-balanced CBM wrapping :class:`BalancedChart`.

    Parameters
    ----------
    topology : Topology
        Strongly connected directed reservoir graph.
    log_rates_free : ArrayLike
        Unconstrained free log transfer rates in ``ln(yr^-1)``, shape ``(p_free,)``.
    log_total_mass : ArrayLike
        Scalar log total ``12C`` inventory ``ln M_tot`` in ``ln(GtC)``, shape ``()``.
    prod_weights, prod_fractions : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights (``prod_fractions`` is a deprecated alias).
    tie_matrix : ArrayLike, optional
        Linear log-rate tying matrix of shape ``(n_edges, p_free)``.
    symmetric_edge_groups : Sequence[Sequence[int]], optional
        Groups of directed edge indices constrained to share identical transfer rates ``yr^-1``.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    """

    _expected_chart_cls = BalancedChart

    def __init__(
        self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: TieGroupsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE):
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        chart = BalancedChart(
            topology, log_rates_free, log_total_mass, prod_weights=pw,
            tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        super().__init__(topology, chart, decay_rate=decay_rate)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: TieGroupsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE) -> BalancedCBM:
        """Invert Kirchhoff-balanced ``masses`` (``GtC``) and ``edge_fluxes`` (``GtC yr^-1``) into a :class:`BalancedCBM`."""
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        c = BalancedChart.from_masses_and_fluxes(
            topology, masses, edge_fluxes, prod_weights=pw,
            tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        return _wrap_chart(cls, topology, c, decay_rate)

    @classmethod
    def from_spec(
        cls, spec: Any, *, tie_symmetric: bool = False,
        decay_rate: float = DECAY_CAMBRIDGE) -> BalancedCBM:
        """Construct a :class:`BalancedCBM` from a closed :class:`~ticktack.presets.PresetSpec`."""
        topo, masses, flx = _spec_parts(spec)
        sym = spec.symmetric_edge_groups if tie_symmetric else None
        return cls.from_masses_and_fluxes(
            topo, masses, flx, prod_weights=spec.prod_coefficients,
            symmetric_edge_groups=sym, decay_rate=decay_rate)


class ReversibleCBM(CarbonBoxModel):
    """Detailed-balance CBM wrapping :class:`ReversibleChart` with symmetric undirected fluxes.

    Parameters
    ----------
    topology : Topology
        Strongly connected symmetric reservoir graph.
    log_masses : ArrayLike
        Log steady-state ``12C`` reservoir inventories ``ln M_i`` in ``ln(GtC)``, shape ``(n_boxes,)``.
    log_sym_fluxes : ArrayLike
        Log symmetric undirected fluxes ``ln F_{ij}`` in ``ln(GtC yr^-1)``, shape ``(n_edges // 2,)``.
    prod_weights, prod_fractions : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights (``prod_fractions`` is a deprecated alias).
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    """

    _expected_chart_cls = ReversibleChart

    def __init__(
        self, topology: Topology, log_masses: ArrayLike, log_sym_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE):
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        chart = ReversibleChart(topology, log_masses, log_sym_fluxes, prod_weights=pw)
        super().__init__(topology, chart, decay_rate=decay_rate)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike, *,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE) -> ReversibleCBM:
        """Invert symmetric ``masses`` (``GtC``) and ``edge_fluxes`` (``GtC yr^-1``) into a :class:`ReversibleCBM`."""
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        c = ReversibleChart.from_masses_and_fluxes(topology, masses, edge_fluxes, prod_weights=pw)
        return _wrap_chart(cls, topology, c, decay_rate)

    @classmethod
    def from_spec(cls, spec: Any, *, decay_rate: float = DECAY_CAMBRIDGE) -> ReversibleCBM:
        """Construct a :class:`ReversibleCBM` from a symmetric :class:`~ticktack.presets.PresetSpec`."""
        topo, masses, flx = _spec_parts(spec)
        return cls.from_masses_and_fluxes(
            topo, masses, flx, prod_weights=spec.prod_coefficients, decay_rate=decay_rate)


class OpenCBM(CarbonBoxModel):
    """Perron–Frobenius CBM with explicit open deep-reservoir loss wrapping :class:`OpenChart`.

    Parameters
    ----------
    topology : Topology
        Strongly connected directed reservoir graph.
    log_rates_free : ArrayLike
        Unconstrained free log inter-box transfer rates in ``ln(yr^-1)``, shape ``(p_free,)``.
    log_total_mass : ArrayLike
        Scalar log total ``12C`` inventory ``ln M_tot`` in ``ln(GtC)``, shape ``()``.
    log_sink_rates : ArrayLike
        Log open first-order loss rates ``ln k_sink`` in ``ln(yr^-1)``, shape ``(len(open_box_indices),)``.
    open_box_indices : Sequence[int]
        Unique 0-based reservoir indices carrying open sinks.
    prod_weights, prod_fractions : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights (``prod_fractions`` is a deprecated alias).
    tie_matrix, symmetric_edge_groups : optional
        Linear or group-wise log-rate tying specification.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    """

    _expected_chart_cls = OpenChart

    def __init__(
        self, topology: Topology, log_rates_free: ArrayLike, log_total_mass: ArrayLike,
        log_sink_rates: ArrayLike, *, open_box_indices: Sequence[int],
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: TieGroupsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE):
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        chart = OpenChart(
            topology, log_rates_free, log_total_mass, log_sink_rates,
            open_box_indices=open_box_indices, prod_weights=pw,
            tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        super().__init__(topology, chart, decay_rate=decay_rate)

    @classmethod
    def from_masses_and_fluxes(
        cls, topology: Topology, masses: ArrayLike, edge_fluxes: ArrayLike,
        sink_rates: ArrayLike, *, open_box_indices: Sequence[int] | None = None,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: TieGroupsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE) -> OpenCBM:
        """Invert ``masses`` (``GtC``), ``edge_fluxes`` (``GtC yr^-1``), and ``sink_rates`` (``yr^-1``) into an :class:`OpenCBM`."""
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        c = OpenChart.from_masses_and_fluxes(
            topology, masses, edge_fluxes, sink_rates, open_box_indices=open_box_indices,
            prod_weights=pw, tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        return _wrap_chart(cls, topology, c, decay_rate)

    @classmethod
    def from_spec(
        cls, spec: Any, *, tie_symmetric: bool = False,
        decay_rate: float = DECAY_CAMBRIDGE) -> OpenCBM:
        """Construct an :class:`OpenCBM` from an open :class:`~ticktack.presets.PresetSpec`."""
        topo, masses, flx = _spec_parts(spec)
        sym = spec.symmetric_edge_groups if tie_symmetric else None
        return cls.from_masses_and_fluxes(
            topo, masses, flx, spec.sink_rates, prod_weights=spec.prod_coefficients,
            symmetric_edge_groups=sym, decay_rate=decay_rate)


class EffectiveCBM(CarbonBoxModel):
    """Thin backwards-compatibility subclass wrapper around :meth:`CarbonBoxModel.effective`.

    Per Decision 5.3/5.4, :class:`CarbonBoxModel` (via :meth:`CarbonBoxModel.effective`) is the
    primary ``ticktack 2.0`` interface; :class:`EffectiveCBM` is retained as a convenience subclass
    wrapper delegating directly to :class:`Topology` (``mammillary(K)``) and :class:`EffectiveChart`.

    Parameters
    ----------
    K : int, optional
        Total reservoir count ``K >= 2`` (``Stratosphere``, ``Troposphere``, and ``K - 2`` sinks; default ``3``).
    log_k_strat_to_trop, log_k_trop_to_strat : ArrayLike, optional
        Scalar log atmosphere exchange rates in ``ln(yr^-1)``.
    log_k_trop_to_sinks, sink_tau_params : ArrayLike, optional
        Log uptake rates (``ln(yr^-1)``) and ordered timescale parameters, shape ``(K - 2,)``.
    eta_strat : float, optional
        Cosmic-ray stratospheric production fraction in ``(0, 1)`` (default ``0.70``).
    trop_mass : float, optional
        Fixed tropospheric ``12C`` inventory in ``GtC`` (default ``GUTTLER15_TROP_MASS_GTC``).
    target_r_ref, q_std, alpha_unit : float, optional
        Optional calibration constants in ``kg GtC^-1``, ``atoms cm^-2 s^-1``, and
        ``kg yr^-1 (atoms cm^-2 s^-1)^-1``.
    deep_sink_rate : ArrayLike, optional
        Explicit non-negative deep-sink rate in ``yr^-1`` (``None`` calibrates to ``target_r_ref``).
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    """

    _expected_chart_cls = EffectiveChart

    def __init__(
        self, K: int = 3, *, log_k_strat_to_trop: ArrayLike | None = None,
        log_k_trop_to_strat: ArrayLike | None = None,
        log_k_trop_to_sinks: ArrayLike | None = None,
        sink_tau_params: ArrayLike | None = None, eta_strat: float = 0.70,
        trop_mass: float = GUTTLER15_TROP_MASS_GTC, target_r_ref: float | None = None,
        deep_sink_rate: ArrayLike | None = None, decay_rate: float = DECAY_CAMBRIDGE,
        q_std: float | None = None, alpha_unit: float | None = None):
        m = CarbonBoxModel.effective(
            K, decay_rate=decay_rate, target_r_ref=target_r_ref, q_std=q_std,
            alpha_unit=alpha_unit, log_k_strat_to_trop=log_k_strat_to_trop,
            log_k_trop_to_strat=log_k_trop_to_strat, log_k_trop_to_sinks=log_k_trop_to_sinks,
            sink_tau_params=sink_tau_params, eta_strat=eta_strat, trop_mass=trop_mass,
            deep_sink_rate=deep_sink_rate)
        super().__init__(m.topology, m.chart, decay_rate=m.decay_rate)  # type: ignore[arg-type]


class SubspaceCBM(CarbonBoxModel):
    """Flow-balanced Perron–Frobenius CBM restricted to a linear log-rate subspace via :class:`SubspaceChart`.

    Parameters
    ----------
    topology : Topology
        Strongly connected directed reservoir graph.
    base_log_rates_free : Sequence[float] | ArrayLike
        Anchor free log transfer rates ``theta_0`` in ``ln(yr^-1)``, shape ``(p_free,)``.
    basis : ArrayLike
        Linear subspace basis matrix ``B`` of shape ``(p_free, n_modes)``.
    base_log_total_mass : float
        Fixed total ``12C`` inventory ``ln M_tot`` in ``ln(GtC)``.
    alpha : ArrayLike, optional
        Dimensionless subspace mode amplitudes of shape ``(n_modes,)`` (default zeros).
    prod_weights, prod_fractions : Sequence[float] | ArrayLike, optional
        Non-negative cosmic-ray ``14C`` production weights (``prod_fractions`` is a deprecated alias).
    tie_matrix, symmetric_edge_groups : optional
        Linear or group-wise log-rate tying specification.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    """

    _expected_chart_cls = SubspaceChart

    def __init__(
        self, topology: Topology, base_log_rates_free: Sequence[float] | ArrayLike,
        basis: ArrayLike, base_log_total_mass: float, *, alpha: ArrayLike | None = None,
        prod_weights: ProdWeightsArg = None, prod_fractions: ProdWeightsArg = None,
        tie_matrix: ArrayLike | None = None, symmetric_edge_groups: TieGroupsArg = None,
        decay_rate: float = DECAY_CAMBRIDGE):
        pw = _resolve_legacy_prod_kw(prod_weights, prod_fractions)
        m_tot = _concrete_scalar_f64(
            base_log_total_mass, "base_log_total_mass", owner="SubspaceCBM")
        base_chart = BalancedChart(
            topology, base_log_rates_free, m_tot, prod_weights=pw,
            tie_matrix=tie_matrix, symmetric_edge_groups=symmetric_edge_groups)
        super().__init__(
            topology, SubspaceChart(base_chart, basis, alpha=alpha), decay_rate=decay_rate)

    def log_rates_free(self) -> jax.Array:
        """Current free log transfer rates ``ln k_free(alpha) = ln k_0 + B @ alpha`` in ``ln(yr^-1)``."""
        return self._base_chart().log_rates_free  # type: ignore[union-attr,no-any-return]

    def to_balanced_cbm(self) -> BalancedCBM:
        """Convert the current subspace point into an equivalent :class:`BalancedCBM`."""
        return _wrap_chart(BalancedCBM, self.topology, self._base_chart(), self.decay_rate)

    @classmethod
    def from_fisher(cls, base_cbm: CarbonBoxModel, spectrum: Any, n_modes: int) -> SubspaceCBM:
        """Construct a :class:`SubspaceCBM` spanned by the leading ``n_modes`` Fisher loadings.

        Parameters
        ----------
        base_cbm : CarbonBoxModel
            Flow-balanced model backed by :class:`BalancedChart` (including :class:`BalancedCBM`).
        spectrum : FisherSpectrumResult
            Fisher eigenspectrum providing ``parameter_loadings`` around ``base_cbm``.
        n_modes : int
            Number of leading modes ``n_modes >= 1`` to retain.

        Returns
        -------
        SubspaceCBM
            Subspace-restricted flow-balanced CBM initialized at ``alpha = 0``.
        """
        if not (isinstance(base_cbm, CarbonBoxModel) and isinstance(base_cbm.chart, BalancedChart)):
            got = (
                f"{type(base_cbm).__name__}({type(base_cbm.chart).__name__})"
                if isinstance(base_cbm, CarbonBoxModel) else type(base_cbm).__name__)
            raise TypeError(f"from_fisher expects BalancedCBM/BalancedChart, got {got}.")
        if not hasattr(spectrum, "parameter_loadings"):
            sname = type(spectrum).__name__
            raise TypeError(f"from_fisher expects FisherSpectrumResult, got {sname}.")
        m = _require_int(n_modes, "n_modes")
        if m < 1:
            raise ValueError(f"n_modes must be >= 1, got {m}.")
        return base_cbm.to_subspace(spectrum, m)  # type: ignore[return-value]


FisherSubspaceCBM = SubspaceCBM
