"""Literature carbon-box model (CBM) presets and HDF5 serialization helpers.

Provides pure-Python/JAX :class:`PresetSpec` definitions and constructors for
the four standard radiocarbon cycle topologies:

* ``"Guttler15"`` — Güttler et al. (2015) 11-box global carbon cycle.
* ``"Brehm21"`` — Brehm et al. (2021) 22-box two-hemisphere carbon cycle.
* ``"Buntgen18"`` — Büntgen et al. (2018) 22-box two-hemisphere carbon cycle
  (with the zero-flux placeholder edge ``SwN -> SwS = 0`` filtered out).
* ``"Miyake17"`` — Miyake et al. (2017) 4-box carbon cycle, with both v1.x
  defects corrected by default (``legacy_v1_units=False``):
  1. Removes the erroneous ``14.003242 / 12`` transfer-rate inflation.
  2. Calibrates an open deep-ocean loss rate ``k_sink`` on ``Marine surface``
     so the steady-state tropospheric specific activity ``R_ref`` matches
     pre-industrial ``Guttler15`` (~1.3195 kg/GtC), preventing the 16x
     shallow-box steady-state inventory suppression. Passing
     ``legacy_v1_units=True`` reproduces exact ``ticktack 1.x`` numbers for
     regression comparisons.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
import dataclasses
from importlib import resources
import math
from pathlib import Path
from typing import Any, Literal
import warnings

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from .cbm import (
    CarbonBoxModel, FixedChart, Topology, _TROP_BOX_NAMES, _build_tie_matrix,
    _norm_box_token, _require_decay_rate, _require_pos_scalar)
from .constants import (
    ALPHA_ATOMS_CM2_S_TO_KG_YR as _DEFAULT_ALPHA_UNIT, DECAY_CAMBRIDGE as _DECAY_CAMBRIDGE,
    DECAY_KUTSCHERA as _DECAY_KUTSCHERA, DEFAULT_Q_STD as _DEFAULT_Q_STD)

LEGACY_V1_C14_OVER_C12_RATIO: float = 14.003242 / 12.0
PresetName = Literal["Guttler15", "Brehm21", "Buntgen18", "Miyake17"]
Miyake17Closure = Literal["open_ocean_sink", "closed_shallow"]
PRESET_NAMES: tuple[PresetName, ...] = ("Guttler15", "Brehm21", "Buntgen18", "Miyake17")


def _trop_indices(names: tuple[str, ...]) -> tuple[int, ...]:
    return tuple(i for i, b in enumerate(names) if _norm_box_token(b) in _TROP_BOX_NAMES)


@dataclasses.dataclass(frozen=True)
class PresetSpec:
    """Immutable specification of a carbon-box model preset.

    Attributes
    ----------
    name : str
        Canonical preset identifier.
    box_names : tuple[str, ...]
        Reservoir names in canonical index order ``0 .. n - 1``.
    hemispheres : tuple[str, ...]
        Per-box hemisphere tag (``"north"``, ``"south"``, or ``"None"``).
    masses : tuple[float, ...]
        Pre-industrial steady-state 12C inventories ``M_0`` in GtC.
    edges : tuple[tuple[int, int, float], ...]
        Directed positive 12C fluxes ``(src_idx, dst_idx, flux_gtc_yr)``.
    prod_coefficients : tuple[float, ...]
        Normalized cosmic-ray 14C allocation vector ``b`` summing to ``1.0``.
    sink_rates : tuple[float, ...]
        Per-box open deep-reservoir loss rates ``k_sink`` in ``yr^-1``.
    symmetric_edge_groups : tuple[tuple[int, ...], ...] | None
        Optional groups of edge indices sharing equal transfer rates ``k_e``.
    """

    name: str
    box_names: tuple[str, ...]
    hemispheres: tuple[str, ...]
    masses: tuple[float, ...]
    edges: tuple[tuple[int, int, float], ...]
    prod_coefficients: tuple[float, ...]
    sink_rates: tuple[float, ...]
    symmetric_edge_groups: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        n = len(self.box_names)
        for fname in ("hemispheres", "masses", "prod_coefficients", "sink_rates"):
            if len(getattr(self, fname)) != n:
                raise ValueError(f"{fname} length must match box_names.")
        if any(not math.isfinite(m) or m <= 0.0 for m in self.masses):
            raise ValueError("All reservoir masses must be finite and strictly positive.")
        if any(not math.isfinite(s) or s < 0.0 for s in self.sink_rates):
            raise ValueError("All sink_rates must be finite and non-negative.")
        if any(not math.isfinite(p) or p < 0.0 for p in self.prod_coefficients):
            raise ValueError("All prod_coefficients must be finite and non-negative.")
        for idx, (src, dst, flux) in enumerate(self.edges):
            if not (0 <= src < n and 0 <= dst < n) or src == dst:
                raise ValueError(f"Invalid edge endpoints at index {idx}: {(src, dst)}.")
            if not math.isfinite(flux) or flux <= 0.0:
                raise ValueError(f"Non-positive edge flux at index {idx}: {flux}.")

    @property
    def n_boxes(self) -> int:
        """Number of carbon reservoirs ``n``."""
        return len(self.box_names)

    @property
    def n_edges(self) -> int:
        """Number of strictly positive directed edges ``|E|``."""
        return len(self.edges)

    @property
    def trop_box_indices(self) -> tuple[int, ...]:
        """Indices of tropospheric boxes used to define global ``R_ref``."""
        idx = _trop_indices(self.box_names)
        if not idx:
            raise ValueError(f"Preset {self.name!r} has no Troposphere box.")
        return idx

    @property
    def prod_box_indices(self) -> tuple[int, ...]:
        """Indices of boxes receiving non-zero direct cosmic-ray production."""
        return tuple(i for i, c in enumerate(self.prod_coefficients) if c > 0.0)

    def box_index(self, box_name: str = "Troposphere", hemisphere: str | None = None) -> int:
        """Look up the integer index of a reservoir by name and optional hemisphere."""
        target = box_name.lower()
        for i, (bname, hem) in enumerate(zip(self.box_names, self.hemispheres)):
            hemi_ok = hemisphere is None or hem == "None" or hem.lower() == hemisphere.lower()
            if bname.lower() == target and hemi_ok:
                return i
        raise KeyError(f"No box matching {box_name!r} ({hemisphere!r}) in {self.name!r}.")

    def _to_cbm(self, decay_rate: float = _DECAY_CAMBRIDGE, *, req_trop: bool = False) -> Any:
        t_idx = self.trop_box_indices if req_trop else (_trop_indices(self.box_names) or (0,))
        p_idx = self.prod_box_indices
        topo = Topology(
            self.box_names, [s for s, _, _ in self.edges], [d for _, d, _ in self.edges],
            hemispheres=self.hemispheres, prod_box_indices=p_idx or (0,),
            trop_box_indices=t_idx, check_scc=False)
        c = FixedChart(
            topo, self.masses, [float(f) for _, _, f in self.edges],
            prod_weights=(self.prod_coefficients if p_idx else (1.0,)), sink_rates=self.sink_rates)
        return CarbonBoxModel(topo, c, decay_rate=decay_rate)

    def flux_matrix(self) -> jax.Array:
        """Return dense ``(n, n)`` 12C flux matrix ``F`` in GtC/yr (``F[i, j]`` is ``i -> j``)."""
        F = np.zeros((self.n_boxes, self.n_boxes), dtype=np.float64)
        for s, d, flx in self.edges:
            F[s, d] = flx
        return jnp.asarray(F, dtype=jnp.float64)

    def kirchhoff_imbalance(self) -> jax.Array:
        """Return per-box net outgoing minus incoming 12C flux ``sum_j F_ij - sum_j F_ji``."""
        F = self.flux_matrix()
        return jnp.sum(F, axis=1) - jnp.sum(F, axis=0)

    def rate_matrix_K(self) -> jax.Array:
        """Return ``(n, n)`` Metzler transfer-rate matrix ``K`` in ``yr^-1``."""
        return self._to_cbm().rate_matrix_K()

    def matrix_A(self, decay_rate: float = _DECAY_CAMBRIDGE) -> jax.Array:
        """Return full LTI system matrix ``A = K - diag(k_sink) - decay_rate * I``."""
        return self._to_cbm(decay_rate).matrix_A()

    def steady_state_c14(
        self, q_std: float = _DEFAULT_Q_STD, alpha_unit: float = _DEFAULT_ALPHA_UNIT,
        decay_rate: float = _DECAY_CAMBRIDGE) -> jax.Array:
        """Return steady-state 14C reservoir masses ``y_ss = alpha_unit * q_std * (-A)^-1 b``."""
        y = self._to_cbm(decay_rate).steady_state_c14(q_std=q_std, alpha_unit=alpha_unit)
        return float(sum(self.prod_coefficients)) * y

    def reference_specific_activity(
        self, q_std: float = _DEFAULT_Q_STD, alpha_unit: float = _DEFAULT_ALPHA_UNIT,
        decay_rate: float = _DECAY_CAMBRIDGE) -> jax.Array:
        """Return global tropospheric reference specific activity ``R_ref`` in kg/GtC."""
        r = self._to_cbm(decay_rate, req_trop=True).reference_specific_activity(q_std, alpha_unit)
        return float(sum(self.prod_coefficients)) * r

    def edge_tie_matrix(self, tie_symmetric_edges: bool = True) -> jax.Array:
        """Build ``(|E|, p_free)`` binary symmetry-tying matrix ``M_tie``."""
        if not tie_symmetric_edges or not self.symmetric_edge_groups:
            return jnp.eye(self.n_edges, dtype=jnp.float64)
        rows = _build_tie_matrix(self.n_edges, symmetric_edge_groups=self.symmetric_edge_groups)
        return jnp.asarray(rows, dtype=jnp.float64)


def _find_symmetric_rate_groups(
    masses: tuple[float, ...], hemispheres: tuple[str, ...], box_names: tuple[str, ...],
    edges: tuple[tuple[int, int, float], ...], *, rtol: float = 1e-12,
) -> tuple[tuple[int, ...], ...]:
    """Identify N/S homologous and symmetric inter-hemispheric edge pairs with equal ``k_e``."""
    edge_lookup = {(src, dst): idx for idx, (src, dst, _) in enumerate(edges)}
    norm_names = [b.lower().replace("&", "and") for b in box_names]
    box_by_hem = {(hem, norm_names[idx]): idx for idx, hem in enumerate(hemispheres)}
    groups: list[tuple[int, int]] = []
    visited: set[int] = set()

    for idx, (src, dst, flux) in enumerate(edges):
        if idx in visited:
            continue
        src_hem, dst_hem = hemispheres[src], hemispheres[dst]
        pair_idx: int | None = None
        if src_hem == "south" and dst_hem == "south":
            n_src = box_by_hem.get(("north", norm_names[src]))
            n_dst = box_by_hem.get(("north", norm_names[dst]))
            if n_src is not None and n_dst is not None:
                pair_idx = edge_lookup.get((n_src, n_dst))
        elif src_hem != dst_hem:
            pair_idx = edge_lookup.get((dst, src))
        if pair_idx is not None and pair_idx not in visited:
            p_src, _, p_flux = edges[pair_idx]
            if math.isclose(flux / masses[src], p_flux / masses[p_src], rel_tol=rtol, abs_tol=0.0):
                groups.append((idx, pair_idx))
                visited.update((idx, pair_idx))
    return tuple(groups)


_ELEVEN_BOX_NAMES: tuple[str, ...] = (
    "Stratosphere", "Troposphere", "Surface Water", "Surface Biota", "Intermediate & Deep water",
    "Short-lived biota", "Long-lived Biota", "Litter", "Soil", "Peat", "Sedimentary Sink")


def _build_guttler15_spec() -> PresetSpec:
    masses = (88.5, 501.5, 900.0, 3.0, 37800.0, 110.0, 450.0, 300.0, 1350.0, 500.0, 378000.0)
    edges = (
        (10, 1, 0.7), (0, 1, 45.0), (1, 0, 45.0), (1, 2, 60.5), (2, 1, 61.0), (2, 3, 40.0),
        (3, 2, 36.0), (3, 4, 4.0), (4, 2, 42.0), (2, 4, 38.2), (2, 10, 0.3), (4, 10, 0.2),
        (1, 5, 115.0), (5, 1, 60.0), (5, 6, 15.0), (6, 7, 15.0), (5, 7, 40.0), (7, 8, 3.0),
        (7, 9, 1.0), (7, 2, 1.0), (7, 1, 50.0), (8, 1, 3.0), (9, 1, 0.8), (9, 10, 0.2))
    prod = (0.7, 0.3) + (0.0,) * 9
    return PresetSpec(
        "Guttler15", _ELEVEN_BOX_NAMES, ("None",) * 11, masses, edges, prod, (0.0,) * 11)


_TWO_HEM_BOX_NAMES: tuple[str, ...] = (
    *_ELEVEN_BOX_NAMES[:4], "Intermediate and Deep water", *_ELEVEN_BOX_NAMES[5:],
    *_ELEVEN_BOX_NAMES)
_TWO_HEM_TAGS: tuple[str, ...] = ("south",) * 11 + ("north",) * 11
_TWO_HEM_MASSES: tuple[float, ...] = (
    44.5, 250.5, 540.0, 1.8, 22680.0, 33.0, 135.0, 90.0, 405.0, 150.0, 189000.0,
    44.5, 250.5, 360.0, 1.2, 15120.0, 77.0, 315.0, 210.0, 945.0, 350.0, 189000.0)
_TWO_HEM_PROD: tuple[float, ...] = (0.35, 0.15) + (0.0,) * 9 + (0.35, 0.15) + (0.0,) * 9

_BREHM21_EDGES: tuple[tuple[int, int, float], ...] = (
    (0, 1, 22.5), (1, 0, 22.5), (1, 5, 34.5), (5, 1, 18.0), (1, 2, 36.6), (2, 1, 36.6), (5, 6, 4.5),
    (6, 7, 4.5), (5, 7, 12.0), (7, 1, 15.0), (7, 2, 0.3), (7, 9, 0.3), (7, 8, 0.9), (9, 1, 0.24),
    (9, 10, 0.06), (8, 1, 0.9), (2, 10, 0.18), (4, 10, 0.12), (2, 3, 22.6), (2, 4, 37.92),
    (2, 13, 13.0), (3, 2, 20.2), (3, 4, 2.4), (4, 2, 43.2), (4, 15, 15.12), (10, 1, 0.36),
    (0, 11, 44.1), (1, 12, 71.0), (11, 0, 44.1), (12, 1, 71.0), (11, 12, 22.5), (12, 11, 22.5),
    (12, 13, 24.4), (12, 16, 80.5), (13, 12, 24.89), (13, 2, 10.0), (13, 14, 16.0), (13, 15, 28.29),
    (16, 12, 42.0), (16, 17, 10.5), (16, 18, 28.0), (17, 18, 10.5), (14, 13, 14.4), (14, 15, 1.6),
    (13, 21, 0.12), (15, 13, 26.8), (15, 21, 0.09), (15, 4, 18.12), (18, 13, 0.7), (18, 19, 2.1),
    (18, 12, 35.0), (18, 20, 0.7), (19, 12, 2.1), (20, 12, 0.56), (20, 21, 0.14), (21, 12, 0.35))

# Büntgen et al. (2018) overrides 24 Brehm21 edges (including zero-flux SwN -> SwS = (13, 2): 0.0).
_BUNTGEN18_EDGE_OVERRIDES: dict[tuple[int, int], float] = {
    (0, 1): 23.8, (1, 0): 23.8, (1, 5): 35.36, (5, 1): 18.86, (1, 2): 38.25, (2, 1): 38.25,
    (2, 4): 8.52, (2, 13): 28.8, (4, 2): 39.6, (4, 15): 0.72, (0, 11): 22.25, (1, 12): 71.6,
    (11, 0): 22.25, (12, 1): 71.6, (11, 12): 23.8, (12, 11): 23.8, (12, 13): 29.16, (12, 16): 80.51,
    (13, 12): 29.65, (13, 2): 0.0, (13, 15): 49.69, (16, 12): 42.01, (15, 13): 22.4, (15, 4): 29.52}


def _build_two_hem_spec(
    name: str, flux_overrides: Mapping[tuple[int, int], float] | None = None) -> PresetSpec:
    """Build a 22-box two-hemisphere ``PresetSpec`` (``Brehm21`` or ``Buntgen18``)."""
    ov = {} if flux_overrides is None else flux_overrides
    edges = tuple(
        (s, d, ov.get((s, d), f)) for s, d, f in _BREHM21_EDGES if ov.get((s, d), f) > 0.0)
    sym = _find_symmetric_rate_groups(_TWO_HEM_MASSES, _TWO_HEM_TAGS, _TWO_HEM_BOX_NAMES, edges)
    return PresetSpec(
        name, _TWO_HEM_BOX_NAMES, _TWO_HEM_TAGS, _TWO_HEM_MASSES, edges,
        _TWO_HEM_PROD, (0.0,) * 22, sym)


def calibrate_miyake17_ms_sink_rate(
    *, decay_rate: float = _DECAY_CAMBRIDGE, target_r_ref_per_q_tilde: float | None = None,
    rate_scale: float = 1.0) -> float:
    """Closed-form ``Marine surface`` deep-ocean loss rate ``k_sink`` (``yr^-1``) for ``Miyake17``.

    Parameters
    ----------
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` (default ``DECAY_CAMBRIDGE``).
    target_r_ref_per_q_tilde : float, optional
        Target unit-production tropospheric specific activity ``R_ref / (alpha_unit * Q_std)`` in
        ``yr GtC^-1``; ``None`` matches ``Guttler15`` at ``decay_rate``.
    rate_scale : float, optional
        Multiplicative scaling applied to inter-box exchange rates (default ``1.0``).

    Returns
    -------
    float
        Calibrated open loss rate ``k_sink`` on ``Marine surface`` in ``yr^-1``.
    """
    fn = "calibrate_miyake17_ms_sink_rate"
    lam, scale = _require_decay_rate(decay_rate), _require_pos_scalar(rate_scale, "rate_scale", fn)
    m0, m1, m2, m3 = 112.5, 637.5, 900.0, 1600.0
    k01, k10 = 0.5 * scale, (m0 * 0.5 * scale) / m1
    k12, k21 = scale / 11.0, (m1 * scale / 11.0) / m2
    k13, k31 = scale / 23.0, (m1 * scale / 23.0) / m3
    if target_r_ref_per_q_tilde is None:
        g15 = _build_guttler15_spec()
        t_r = float(g15.reference_specific_activity(q_std=1.0, alpha_unit=1.0, decay_rate=lam))
    else:
        t_r = _require_pos_scalar(target_r_ref_per_q_tilde, "target_r_ref_per_q_tilde", fn)
    y1_tilde = m1 * t_r
    loss_terms = 1.0 + k10 / (k01 + lam) + k13 / (k31 + lam)
    net_ms = 0.3 + (k01 / (k01 + lam)) * 0.7 - lam * y1_tilde * loss_terms
    denom = k12 * y1_tilde - net_ms
    if denom <= 0.0:
        raise ValueError(f"Unphysical target R_ref prevents positive MS inventory (denom={denom}).")
    k_sink = (k21 * net_ms) / denom - lam
    if k_sink < 0.0:
        raise ValueError(f"Target R_ref exceeds closed 4-box steady state (k_sink={k_sink}).")
    return float(k_sink)


def _check_miyake17_closure(closure: str) -> None:
    if closure not in ("open_ocean_sink", "closed_shallow"):
        raise ValueError(f"Invalid miyake17_closure={closure!r}.")


def _build_miyake17_spec(
    *, legacy_v1_units: bool = False, miyake17_closure: Miyake17Closure = "open_ocean_sink",
    decay_rate: float | None = None, target_per_q: float | None = None) -> PresetSpec:
    _check_miyake17_closure(miyake17_closure)
    eff_decay = _DECAY_CAMBRIDGE if decay_rate is None else _require_decay_rate(decay_rate)
    scale = LEGACY_V1_C14_OVER_C12_RATIO if legacy_v1_units else 1.0
    f01, f12, f13 = 112.5 * 0.5 * scale, (637.5 / 11.0) * scale, (637.5 / 23.0) * scale
    edges = ((0, 1, f01), (1, 0, f01), (1, 2, f12), (2, 1, f12), (1, 3, f13), (3, 1, f13))
    if legacy_v1_units or miyake17_closure == "closed_shallow":
        sinks = (0.0, 0.0, 0.0, 0.0)
    else:
        k_ms = calibrate_miyake17_ms_sink_rate(
            decay_rate=eff_decay, target_r_ref_per_q_tilde=target_per_q, rate_scale=scale)
        sinks = (0.0, 0.0, k_ms, 0.0)
    names = ("Stratosphere", "Troposphere", "Marine surface", "Biosphere")
    return PresetSpec(
        "Miyake17", names, ("None",) * 4, (112.5, 637.5, 900.0, 1600.0), edges,
        (0.7, 0.3, 0.0, 0.0), sinks)


def get_preset_spec(
    name: PresetName | str, *, legacy_v1_units: bool = False,
    miyake17_closure: Miyake17Closure = "open_ocean_sink", decay_rate: float | None = None,
    target_r_ref: float | None = None, q_std: float = _DEFAULT_Q_STD,
    alpha_unit: float | None = None) -> PresetSpec:
    """Return the immutable :class:`PresetSpec` for a named literature CBM.

    Parameters
    ----------
    name : PresetName | str
        Preset identifier (``"Guttler15"``, ``"Brehm21"``, ``"Buntgen18"``, or ``"Miyake17"``).
    legacy_v1_units : bool, optional
        If ``True``, apply legacy ``ticktack 1.x`` ``Miyake17`` rate scaling and closed sinks.
    miyake17_closure : {"open_ocean_sink", "closed_shallow"}, optional
        Closure mode for ``"Miyake17"`` when ``legacy_v1_units=False``.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` used when calibrating ``Miyake17``.
    target_r_ref : float, optional
        Optional target tropospheric specific activity ``R_ref`` in ``kg GtC^-1`` for ``Miyake17``.
    q_std : float, optional
        Reference production rate in ``atoms cm^-2 s^-1`` paired with ``target_r_ref``.
    alpha_unit : float, optional
        Conversion factor from ``atoms cm^-2 s^-1`` to ``kg yr^-1`` paired with ``target_r_ref``.

    Returns
    -------
    PresetSpec
        Immutable reservoir specification for ``name``.
    """
    if decay_rate is not None:
        _require_decay_rate(decay_rate)
    if name == "Guttler15":
        return _build_guttler15_spec()
    if name == "Brehm21":
        return _build_two_hem_spec("Brehm21")
    if name == "Buntgen18":
        return _build_two_hem_spec("Buntgen18", _BUNTGEN18_EDGE_OVERRIDES)
    if name == "Miyake17":
        t_per_q = None
        if target_r_ref is not None:
            r_v = _require_pos_scalar(target_r_ref, "target_r_ref", "get_preset_spec")
            q_v = _require_pos_scalar(q_std, "q_std", "get_preset_spec")
            a_in = _DEFAULT_ALPHA_UNIT if alpha_unit is None else alpha_unit
            t_per_q = r_v / (_require_pos_scalar(a_in, "alpha_unit", "get_preset_spec") * q_v)
        return _build_miyake17_spec(
            legacy_v1_units=legacy_v1_units, miyake17_closure=miyake17_closure,
            decay_rate=decay_rate, target_per_q=t_per_q)
    raise ValueError(f"Unknown preset {name!r}; expected one of {PRESET_NAMES}.")


def _decode_hdf5_strings(arr: np.ndarray) -> tuple[str, ...]:
    is_b = (bytes, np.bytes_)
    return tuple(x.decode("utf-8") if isinstance(x, is_b) else str(x) for x in arr.flat)


def load_preset_hdf5(
    name_or_path: str | Path, *, legacy_v1_units: bool = False,
    miyake17_closure: Miyake17Closure = "open_ocean_sink",
    decay_rate: float | None = None) -> PresetSpec:
    """Load a :class:`PresetSpec` from a bundled preset name or ``.hd5`` file path.

    Parameters
    ----------
    name_or_path : str | Path
        Bundled preset name (``"Guttler15"``, ``"Brehm21"``, ``"Buntgen18"``, ``"Miyake17"``) or
        filesystem path to an HDF5 box-model file.
    legacy_v1_units : bool, optional
        If ``True``, retain legacy ``ticktack 1.x`` ``Miyake17`` flux inflation and zero sinks.
    miyake17_closure : {"open_ocean_sink", "closed_shallow"}, optional
        Closure mode applied when loading bundled v1 ``Miyake17.hd5`` with ``legacy_v1_units=False``.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1`` used when calibrating ``Miyake17``.

    Returns
    -------
    PresetSpec
        Immutable reservoir specification loaded from HDF5.
    """
    _check_miyake17_closure(miyake17_closure)
    if decay_rate is not None:
        _require_decay_rate(decay_rate)
    with ExitStack() as stack:
        if isinstance(name_or_path, str) and name_or_path in PRESET_NAMES:
            default_name = name_or_path
            res = resources.files("ticktack").joinpath("data", f"{default_name}.hd5")
            resolved = stack.enter_context(resources.as_file(res))
        else:
            resolved = Path(name_or_path)
            default_name = resolved.stem
        undo_v1 = default_name == "Miyake17" and not legacy_v1_units
        return _read_hdf5_file(
            resolved, default_name=default_name, undo_v1_miyake_inflation=undo_v1,
            calibrate_miyake_sink=(undo_v1 and miyake17_closure == "open_ocean_sink"),
            decay_rate=decay_rate)


def _read_hdf5_file(
    path: Path, *, default_name: str, undo_v1_miyake_inflation: bool,
    calibrate_miyake_sink: bool, decay_rate: float | None) -> PresetSpec:
    with h5py.File(path, "r") as f:
        name = str(f.attrs.get("name", default_name))
        has_v2 = bool(f.attrs.get("ticktack_format_version", 1) >= 2)
        box_names = _decode_hdf5_strings(np.asarray(f["nodes"]))
        hemispheres = _decode_hdf5_strings(np.asarray(f["hemispheres"]))
        masses_arr = np.asarray(f["reservoir content"], dtype=np.float64).reshape(-1)
        prod_arr = np.asarray(f["production coefficients"], dtype=np.float64).reshape(-1)
        prod_sum = float(np.sum(prod_arr))
        if prod_sum <= 0.0:
            raise ValueError(f"Non-positive total production coefficient in {path}.")
        prod_arr = prod_arr / prod_sum
        flux_mat = np.asarray(f["fluxes"], dtype=np.float64)
        if undo_v1_miyake_inflation and not has_v2:
            flux_mat = flux_mat / LEGACY_V1_C14_OVER_C12_RATIO
        s_idx, d_idx = np.nonzero(flux_mat > 0.0)
        edges = tuple((int(s), int(d), float(flux_mat[s, d])) for s, d in zip(s_idx, d_idx))
        if "sink_rates" in f:
            sinks = tuple(float(x) for x in np.asarray(f["sink_rates"], dtype=np.float64).flat)
        elif calibrate_miyake_sink:
            eff_decay = _DECAY_CAMBRIDGE if decay_rate is None else _require_decay_rate(decay_rate)
            sinks = (0.0, 0.0, calibrate_miyake17_ms_sink_rate(decay_rate=eff_decay), 0.0)
        else:
            sinks = (0.0,) * len(box_names)
    masses = tuple(float(x) for x in masses_arr)
    has_hemi = any(h in ("north", "south") for h in hemispheres)
    sym = _find_symmetric_rate_groups(masses, hemispheres, box_names, edges) if has_hemi else None
    return PresetSpec(
        name, box_names, hemispheres, masses, edges,
        tuple(float(x) for x in prod_arr), sinks, sym or None)


def save_preset_hdf5(spec: PresetSpec, path: str | Path) -> None:
    """Serialize a :class:`PresetSpec` to HDF5 in v1/v2-compatible dataset layout."""
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(Path(path), "w") as f:
        f.attrs["name"], f.attrs["ticktack_format_version"] = spec.name, 2
        f.create_dataset("fluxes", data=np.asarray(spec.flux_matrix(), dtype=np.float64))
        f.create_dataset("reservoir content", data=np.asarray(spec.masses, dtype=np.float64)[None])
        f.create_dataset("production coefficients", data=np.asarray(spec.prod_coefficients, float))
        f.create_dataset("sink_rates", data=np.asarray(spec.sink_rates, dtype=np.float64))
        f.create_dataset("nodes", data=np.asarray(spec.box_names, dtype=object), dtype=str_dt)
        f.create_dataset("hemispheres", data=np.asarray(spec.hemispheres, object), dtype=str_dt)


def load_preset(
    name: PresetName | str, kind: Literal["fixed", "balanced", "open", "reversible"] | None = None,
    *, chart: Literal["fixed", "balanced", "open", "reversible"] | None = None,
    legacy_v1_units: bool = False, miyake17_closure: Miyake17Closure = "open_ocean_sink",
    tie_symmetric_edges: bool = False, decay_rate: float | None = None) -> Any:
    """Instantiate a :class:`~ticktack.cbm.CarbonBoxModel` PyTree for a named preset.

    Parameters
    ----------
    name : PresetName | str
        Preset identifier (``"Guttler15"``, ``"Brehm21"``, ``"Buntgen18"``, or ``"Miyake17"``).
    kind : {"fixed", "balanced", "open", "reversible"}, optional
        Deprecated alias for ``chart`` returning the legacy ``*CBM`` wrapper subclass
        (emits :class:`DeprecationWarning` and will be removed in a future release).
    chart : {"fixed", "balanced", "open", "reversible"}, optional
        Coordinate chart name returning a concrete :class:`~ticktack.cbm.CarbonBoxModel`
        backed by the corresponding :class:`~ticktack.cbm.CBMChart`.
    legacy_v1_units : bool, optional
        If ``True``, reproduce legacy ``ticktack 1.x`` rate inflation and Kutschera decay.
    miyake17_closure : {"open_ocean_sink", "closed_shallow"}, optional
        Closure mode for ``"Miyake17"`` when ``legacy_v1_units=False``.
    tie_symmetric_edges : bool, optional
        If ``True``, tie equal-rate N/S homologous edge pairs on ``BalancedChart`` / ``BalancedCBM``.
    decay_rate : float, optional
        Radiocarbon decay constant ``lambda_14`` in ``yr^-1``.

    Returns
    -------
    CarbonBoxModel
        Instantiated carbon-box model PyTree for ``name``.
    """
    from . import cbm as cbm_mod

    if chart is not None and kind is not None and chart != kind:
        raise ValueError(f"Conflicting preset chart={chart!r} and kind={kind!r}.")
    if kind is not None:
        warnings.warn(
            "load_preset(..., kind=...) is deprecated and will be removed in a future release; "
            "pass chart=... instead.", DeprecationWarning, stacklevel=2)
    use_chart = chart is not None
    eff_kind = chart if use_chart else ("fixed" if kind is None else kind)
    default_decay = _DECAY_KUTSCHERA if legacy_v1_units else _DECAY_CAMBRIDGE
    eff_decay = default_decay if decay_rate is None else cbm_mod._require_decay_rate(decay_rate)
    spec = get_preset_spec(
        name, legacy_v1_units=legacy_v1_units,
        miyake17_closure=miyake17_closure, decay_rate=eff_decay)
    m = _build_preset_model(cbm_mod, spec, eff_kind, eff_decay, tie_symmetric_edges)
    return cbm_mod.CarbonBoxModel(m.topology, m.chart, decay_rate=m.decay_rate) if use_chart else m


_PRESET_CBM_CLS = {
    "fixed": "FixedCBM", "open": "OpenCBM",
    "balanced": "BalancedCBM", "reversible": "ReversibleCBM"}


def _build_preset_model(
    cbm_mod: Any, spec: PresetSpec, kind: str, decay_rate: float, tie_sym: bool) -> Any:
    """Build the ``*CBM`` model of type ``kind`` for a preset ``spec``."""
    if kind not in _PRESET_CBM_CLS:
        raise ValueError(f"Unknown chart/kind={kind!r}; expected fixed/balanced/open/reversible.")
    if kind in ("balanced", "reversible") and any(s > 0.0 for s in spec.sink_rates):
        raise ValueError(
            f"Preset {spec.name!r} has open sink_rates; pass chart='open' or "
            "miyake17_closure='closed_shallow' for closed charts.")
    kw = {"tie_symmetric": tie_sym} if kind in ("balanced", "open") else {}
    return getattr(cbm_mod, _PRESET_CBM_CLS[kind]).from_spec(spec, decay_rate=decay_rate, **kw)
