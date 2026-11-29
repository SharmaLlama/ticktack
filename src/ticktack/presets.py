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

from .constants import (
    ALPHA_ATOMS_CM2_S_TO_KG_YR as _DEFAULT_ALPHA_UNIT,
    DECAY_CAMBRIDGE as _DECAY_CAMBRIDGE,
    DECAY_KUTSCHERA as _DECAY_KUTSCHERA,
    DEFAULT_Q_STD as _DEFAULT_Q_STD,
)

LEGACY_V1_C14_OVER_C12_RATIO: float = 14.003242 / 12.0
PresetName = Literal["Guttler15", "Brehm21", "Buntgen18", "Miyake17"]
Miyake17Closure = Literal["open_ocean_sink", "closed_shallow"]
PRESET_NAMES: tuple[PresetName, ...] = ("Guttler15", "Brehm21", "Buntgen18", "Miyake17")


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
        if any(m <= 0.0 for m in self.masses):
            raise ValueError("All reservoir masses must be strictly positive.")
        if any(s < 0.0 for s in self.sink_rates):
            raise ValueError("All sink_rates must be non-negative.")
        for idx, (src, dst, flux) in enumerate(self.edges):
            if not (0 <= src < n and 0 <= dst < n) or src == dst:
                raise ValueError(f"Invalid edge endpoints at index {idx}: {(src, dst)}.")
            if flux <= 0.0:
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
        indices = tuple(i for i, bname in enumerate(self.box_names) if bname.lower() == "troposphere")
        if not indices:
            raise ValueError(f"Preset {self.name!r} has no Troposphere box.")
        return indices

    @property
    def prod_box_indices(self) -> tuple[int, ...]:
        """Indices of boxes receiving non-zero direct cosmic-ray production."""
        return tuple(i for i, c in enumerate(self.prod_coefficients) if c > 0.0)

    def box_index(self, box_name: str = "Troposphere", hemisphere: str | None = None) -> int:
        """Look up the integer index of a reservoir by name and optional hemisphere."""
        target = box_name.lower()
        for i, (bname, hem) in enumerate(zip(self.box_names, self.hemispheres)):
            if bname.lower() == target and (hemisphere is None or hem == "None" or hem.lower() == hemisphere.lower()):
                return i
        raise KeyError(f"No box matching name={box_name!r}, hemisphere={hemisphere!r} in {self.name!r}.")

    def flux_matrix(self) -> jax.Array:
        """Return dense ``(n, n)`` 12C flux matrix ``F`` in GtC/yr (``F[i, j]`` is ``i -> j``)."""
        mat = np.zeros((self.n_boxes, self.n_boxes), dtype=np.float64)
        for src, dst, flux in self.edges:
            mat[src, dst] += flux
        return jnp.asarray(mat, dtype=jnp.float64)

    def kirchhoff_imbalance(self) -> jax.Array:
        """Return per-box net outgoing minus incoming 12C flux ``sum_j F_ij - sum_j F_ji``."""
        f_mat = self.flux_matrix()
        return jnp.sum(f_mat, axis=1) - jnp.sum(f_mat, axis=0)

    def rate_matrix_K(self) -> jax.Array:
        """Return ``(n, n)`` Metzler transfer-rate matrix ``K`` in ``yr^-1``."""
        rates_out = self.flux_matrix() / jnp.asarray(self.masses, dtype=jnp.float64)[:, None]
        return rates_out.T - jnp.diag(jnp.sum(rates_out, axis=1))

    def matrix_A(self, decay_rate: float = _DECAY_CAMBRIDGE) -> jax.Array:
        """Return full LTI system matrix ``A = K - diag(k_sink) - decay_rate * I``."""
        sinks = jnp.asarray(self.sink_rates, dtype=jnp.float64)
        return self.rate_matrix_K() - jnp.diag(sinks) - float(decay_rate) * jnp.eye(self.n_boxes, dtype=jnp.float64)

    def steady_state_c14(
        self, q_std: float = _DEFAULT_Q_STD, alpha_unit: float = _DEFAULT_ALPHA_UNIT, decay_rate: float = _DECAY_CAMBRIDGE
    ) -> jax.Array:
        """Return steady-state 14C reservoir masses ``y_ss = alpha_unit * q_std * (-A)^-1 b``."""
        b_vec = jnp.asarray(self.prod_coefficients, dtype=jnp.float64)
        return jnp.linalg.solve(-self.matrix_A(decay_rate=decay_rate), float(alpha_unit) * float(q_std) * b_vec)

    def reference_specific_activity(
        self, q_std: float = _DEFAULT_Q_STD, alpha_unit: float = _DEFAULT_ALPHA_UNIT, decay_rate: float = _DECAY_CAMBRIDGE
    ) -> jax.Array:
        """Return global tropospheric reference specific activity ``R_ref`` in kg/GtC."""
        y_ss = self.steady_state_c14(q_std=q_std, alpha_unit=alpha_unit, decay_rate=decay_rate)
        t_idx = jnp.asarray(self.trop_box_indices, dtype=jnp.int32)
        return jnp.sum(y_ss[t_idx]) / jnp.sum(jnp.asarray(self.masses, dtype=jnp.float64)[t_idx])

    def edge_tie_matrix(self, tie_symmetric_edges: bool = True) -> jax.Array:
        """Build ``(|E|, p_free)`` binary symmetry-tying matrix ``M_tie``."""
        if not tie_symmetric_edges or not self.symmetric_edge_groups:
            return jnp.eye(self.n_edges, dtype=jnp.float64)
        from .cbm import _build_tie_matrix

        return jnp.asarray(_build_tie_matrix(self.n_edges, symmetric_edge_groups=self.symmetric_edge_groups), dtype=jnp.float64)


def _find_symmetric_rate_groups(
    masses: tuple[float, ...],
    hemispheres: tuple[str, ...],
    box_names: tuple[str, ...],
    edges: tuple[tuple[int, int, float], ...],
    *,
    rtol: float = 1e-12,
) -> tuple[tuple[int, ...], ...]:
    """Identify N/S homologous and symmetric inter-hemispheric edge pairs with equal ``k_e``."""
    edge_lookup = {(src, dst): idx for idx, (src, dst, _) in enumerate(edges)}
    norm_names = [b.lower().replace("&", "and") for b in box_names]
    box_by_hem_name = {(hem, norm_names[idx]): idx for idx, hem in enumerate(hemispheres)}
    groups: list[tuple[int, int]] = []
    visited: set[int] = set()

    for idx, (src, dst, flux) in enumerate(edges):
        if idx in visited:
            continue
        src_hem, dst_hem, rate = hemispheres[src], hemispheres[dst], flux / masses[src]
        pair_idx: int | None = None
        if src_hem == "south" and dst_hem == "south":
            n_src = box_by_hem_name.get(("north", norm_names[src]))
            n_dst = box_by_hem_name.get(("north", norm_names[dst]))
            if n_src is not None and n_dst is not None:
                pair_idx = edge_lookup.get((n_src, n_dst))
        elif src_hem != dst_hem:
            pair_idx = edge_lookup.get((dst, src))
        if pair_idx is not None and pair_idx not in visited:
            p_src, _, p_flux = edges[pair_idx]
            if math.isclose(rate, p_flux / masses[p_src], rel_tol=rtol, abs_tol=0.0):
                groups.append((idx, pair_idx))
                visited.update((idx, pair_idx))
    return tuple(groups)


_ELEVEN_BOX_NAMES: tuple[str, ...] = (
    "Stratosphere", "Troposphere", "Surface Water", "Surface Biota", "Intermediate & Deep water",
    "Short-lived biota", "Long-lived Biota", "Litter", "Soil", "Peat", "Sedimentary Sink",
)


def _build_guttler15_spec() -> PresetSpec:
    masses = (88.5, 501.5, 900.0, 3.0, 37800.0, 110.0, 450.0, 300.0, 1350.0, 500.0, 378000.0)
    edges = (
        (10, 1, 0.7), (0, 1, 45.0), (1, 0, 45.0), (1, 2, 60.5), (2, 1, 61.0), (2, 3, 40.0),
        (3, 2, 36.0), (3, 4, 4.0), (4, 2, 42.0), (2, 4, 38.2), (2, 10, 0.3), (4, 10, 0.2),
        (1, 5, 115.0), (5, 1, 60.0), (5, 6, 15.0), (6, 7, 15.0), (5, 7, 40.0), (7, 8, 3.0),
        (7, 9, 1.0), (7, 2, 1.0), (7, 1, 50.0), (8, 1, 3.0), (9, 1, 0.8), (9, 10, 0.2),
    )
    return PresetSpec("Guttler15", _ELEVEN_BOX_NAMES, ("None",) * 11, masses, edges, (0.7, 0.3) + (0.0,) * 9, (0.0,) * 11)


_TWO_HEM_BOX_NAMES: tuple[str, ...] = (*_ELEVEN_BOX_NAMES[:4], "Intermediate and Deep water", *_ELEVEN_BOX_NAMES[5:], *_ELEVEN_BOX_NAMES)
_TWO_HEM_TAGS: tuple[str, ...] = ("south",) * 11 + ("north",) * 11
_TWO_HEM_MASSES: tuple[float, ...] = (
    44.5, 250.5, 540.0, 1.8, 22680.0, 33.0, 135.0, 90.0, 405.0, 150.0, 189000.0,
    44.5, 250.5, 360.0, 1.2, 15120.0, 77.0, 315.0, 210.0, 945.0, 350.0, 189000.0,
)
_TWO_HEM_PROD: tuple[float, ...] = (0.35, 0.15) + (0.0,) * 9 + (0.35, 0.15) + (0.0,) * 9

_BREHM21_EDGES: tuple[tuple[int, int, float], ...] = (
    (0, 1, 22.5), (1, 0, 22.5), (1, 5, 34.5), (5, 1, 18.0), (1, 2, 36.6), (2, 1, 36.6), (5, 6, 4.5),
    (6, 7, 4.5), (5, 7, 12.0), (7, 1, 15.0), (7, 2, 0.3), (7, 9, 0.3), (7, 8, 0.9), (9, 1, 0.24),
    (9, 10, 0.06), (8, 1, 0.9), (2, 10, 0.18), (4, 10, 0.12), (2, 3, 22.6), (2, 4, 37.92), (2, 13, 13.0),
    (3, 2, 20.2), (3, 4, 2.4), (4, 2, 43.2), (4, 15, 15.12), (10, 1, 0.36), (0, 11, 44.1), (1, 12, 71.0),
    (11, 0, 44.1), (12, 1, 71.0), (11, 12, 22.5), (12, 11, 22.5), (12, 13, 24.4), (12, 16, 80.5),
    (13, 12, 24.89), (13, 2, 10.0), (13, 14, 16.0), (13, 15, 28.29), (16, 12, 42.0), (16, 17, 10.5),
    (16, 18, 28.0), (17, 18, 10.5), (14, 13, 14.4), (14, 15, 1.6), (13, 21, 0.12), (15, 13, 26.8),
    (15, 21, 0.09), (15, 4, 18.12), (18, 13, 0.7), (18, 19, 2.1), (18, 12, 35.0), (18, 20, 0.7),
    (19, 12, 2.1), (20, 12, 0.56), (20, 21, 0.14), (21, 12, 0.35),
)

# Büntgen et al. (2018) overrides 24 Brehm21 edges (including zero-flux SwN -> SwS = (13, 2): 0.0).
_BUNTGEN18_EDGE_OVERRIDES: dict[tuple[int, int], float] = {
    (0, 1): 23.8, (1, 0): 23.8, (1, 5): 35.36, (5, 1): 18.86, (1, 2): 38.25, (2, 1): 38.25,
    (2, 4): 8.52, (2, 13): 28.8, (4, 2): 39.6, (4, 15): 0.72, (0, 11): 22.25, (1, 12): 71.6,
    (11, 0): 22.25, (12, 1): 71.6, (11, 12): 23.8, (12, 11): 23.8, (12, 13): 29.16, (12, 16): 80.51,
    (13, 12): 29.65, (13, 2): 0.0, (13, 15): 49.69, (16, 12): 42.01, (15, 13): 22.4, (15, 4): 29.52,
}


def _build_two_hem_spec(name: str, flux_overrides: Mapping[tuple[int, int], float] | None = None) -> PresetSpec:
    """Build a 22-box two-hemisphere ``PresetSpec`` (``Brehm21`` or ``Buntgen18``)."""
    ov = {} if flux_overrides is None else flux_overrides
    edges = tuple((s, d, ov.get((s, d), f)) for s, d, f in _BREHM21_EDGES if ov.get((s, d), f) > 0.0)
    sym = _find_symmetric_rate_groups(_TWO_HEM_MASSES, _TWO_HEM_TAGS, _TWO_HEM_BOX_NAMES, edges)
    return PresetSpec(name, _TWO_HEM_BOX_NAMES, _TWO_HEM_TAGS, _TWO_HEM_MASSES, edges, _TWO_HEM_PROD, (0.0,) * 22, sym)


def _build_brehm21_spec() -> PresetSpec:
    return _build_two_hem_spec("Brehm21")


def _build_buntgen18_spec() -> PresetSpec:
    return _build_two_hem_spec("Buntgen18", _BUNTGEN18_EDGE_OVERRIDES)


def calibrate_miyake17_ms_sink_rate(
    *, decay_rate: float = _DECAY_CAMBRIDGE, target_r_ref_per_q_tilde: float | None = None, rate_scale: float = 1.0
) -> float:
    """Closed-form ``Marine surface`` deep-ocean loss rate ``k_sink`` for ``Miyake17``."""
    lam = float(decay_rate)
    m0, m1, m2, m3 = 112.5, 637.5, 900.0, 1600.0
    k01, k10 = 0.5 * rate_scale, (m0 * 0.5 * rate_scale) / m1
    k12, k21 = rate_scale / 11.0, (m1 * rate_scale / 11.0) / m2
    k13, k31 = rate_scale / 23.0, (m1 * rate_scale / 23.0) / m3
    if target_r_ref_per_q_tilde is None:
        target_r_ref_per_q_tilde = float(_build_guttler15_spec().reference_specific_activity(q_std=1.0, alpha_unit=1.0, decay_rate=lam))
    y1_tilde = m1 * float(target_r_ref_per_q_tilde)
    net_ms = 0.3 + (k01 / (k01 + lam)) * 0.7 - lam * y1_tilde * (1.0 + k10 / (k01 + lam) + k13 / (k31 + lam))
    denom = k12 * y1_tilde - net_ms
    if denom <= 0.0:
        raise ValueError(f"Unphysical target R_ref prevents positive MS inventory (denom={denom}).")
    k_sink = (k21 * net_ms) / denom - lam
    if k_sink < 0.0:
        raise ValueError(f"Target R_ref exceeds closed shallow 4-box steady state (k_sink={k_sink}).")
    return float(k_sink)


def _build_miyake17_spec(
    *,
    legacy_v1_units: bool = False,
    miyake17_closure: Miyake17Closure = "open_ocean_sink",
    decay_rate: float | None = None,
    target_r_ref: float | None = None,
    q_std: float = _DEFAULT_Q_STD,
    alpha_unit: float | None = None,
) -> PresetSpec:
    if miyake17_closure not in ("open_ocean_sink", "closed_shallow"):
        raise ValueError(f"miyake17_closure must be 'open_ocean_sink' or 'closed_shallow', got {miyake17_closure!r}.")
    scale = LEGACY_V1_C14_OVER_C12_RATIO if legacy_v1_units else 1.0
    f01, f12, f13 = 112.5 * 0.5 * scale, (637.5 / 11.0) * scale, (637.5 / 23.0) * scale
    edges = ((0, 1, f01), (1, 0, f01), (1, 2, f12), (2, 1, f12), (1, 3, f13), (3, 1, f13))
    if legacy_v1_units or miyake17_closure == "closed_shallow":
        sinks = (0.0, 0.0, 0.0, 0.0)
    else:
        eff_decay = _DECAY_CAMBRIDGE if decay_rate is None else float(decay_rate)
        eff_alpha = _DEFAULT_ALPHA_UNIT if alpha_unit is None else float(alpha_unit)
        target_per_q = None if target_r_ref is None else float(target_r_ref) / (eff_alpha * float(q_std))
        sinks = (0.0, 0.0, calibrate_miyake17_ms_sink_rate(decay_rate=eff_decay, target_r_ref_per_q_tilde=target_per_q, rate_scale=scale), 0.0)
    return PresetSpec("Miyake17", ("Stratosphere", "Troposphere", "Marine surface", "Biosphere"), ("None",) * 4, (112.5, 637.5, 900.0, 1600.0), edges, (0.7, 0.3, 0.0, 0.0), sinks)


def get_preset_spec(
    name: PresetName | str,
    *,
    legacy_v1_units: bool = False,
    miyake17_closure: Miyake17Closure = "open_ocean_sink",
    decay_rate: float | None = None,
    target_r_ref: float | None = None,
    q_std: float = _DEFAULT_Q_STD,
    alpha_unit: float | None = None,
) -> PresetSpec:
    """Return the immutable :class:`PresetSpec` for a named literature CBM."""
    if name == "Guttler15":
        return _build_guttler15_spec()
    if name == "Brehm21":
        return _build_brehm21_spec()
    if name == "Buntgen18":
        return _build_buntgen18_spec()
    if name == "Miyake17":
        return _build_miyake17_spec(
            legacy_v1_units=legacy_v1_units, miyake17_closure=miyake17_closure,
            decay_rate=decay_rate, target_r_ref=target_r_ref, q_std=q_std, alpha_unit=alpha_unit,
        )
    raise ValueError(f"Unknown preset {name!r}; expected one of {PRESET_NAMES}.")


def _decode_hdf5_strings(arr: np.ndarray) -> tuple[str, ...]:
    return tuple(x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.reshape(-1))


def load_preset_hdf5(
    name_or_path: str | Path,
    *,
    legacy_v1_units: bool = False,
    miyake17_closure: Miyake17Closure = "open_ocean_sink",
    decay_rate: float | None = None,
) -> PresetSpec:
    """Load a :class:`PresetSpec` from a bundled preset name or ``.hd5`` file path."""
    with ExitStack() as stack:
        if isinstance(name_or_path, str) and name_or_path in PRESET_NAMES:
            default_name = name_or_path
            resolved = stack.enter_context(resources.as_file(resources.files("ticktack").joinpath("data", f"{default_name}.hd5")))
        else:
            resolved = Path(name_or_path)
            default_name = resolved.stem
        is_m17 = default_name == "Miyake17"
        return _read_hdf5_file(
            resolved, default_name=default_name, undo_v1_miyake_inflation=is_m17 and not legacy_v1_units,
            calibrate_miyake_sink=is_m17 and not legacy_v1_units and miyake17_closure == "open_ocean_sink",
            decay_rate=decay_rate,
        )


def _read_hdf5_file(
    path: Path, *, default_name: str, undo_v1_miyake_inflation: bool, calibrate_miyake_sink: bool, decay_rate: float | None
) -> PresetSpec:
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
        n = len(box_names)
        edges = tuple((s, d, float(flux_mat[s, d])) for s in range(n) for d in range(n) if float(flux_mat[s, d]) > 0.0)
        if "sink_rates" in f:
            sinks = tuple(float(x) for x in np.asarray(f["sink_rates"], dtype=np.float64).reshape(-1))
        elif calibrate_miyake_sink:
            sinks = (0.0, 0.0, calibrate_miyake17_ms_sink_rate(decay_rate=_DECAY_CAMBRIDGE if decay_rate is None else float(decay_rate)), 0.0)
        else:
            sinks = (0.0,) * n
    masses = tuple(float(x) for x in masses_arr)
    sym = _find_symmetric_rate_groups(masses, hemispheres, box_names, edges) if any(h in ("north", "south") for h in hemispheres) else None
    return PresetSpec(name, box_names, hemispheres, masses, edges, tuple(float(x) for x in prod_arr), sinks, sym or None)


def save_preset_hdf5(spec: PresetSpec, path: str | Path) -> None:
    """Serialize a :class:`PresetSpec` to HDF5 in v1/v2-compatible dataset layout."""
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(Path(path), "w") as f:
        f.attrs["name"] = spec.name
        f.attrs["ticktack_format_version"] = 2
        f.create_dataset("fluxes", data=np.asarray(spec.flux_matrix(), dtype=np.float64))
        f.create_dataset("reservoir content", data=np.asarray(spec.masses, dtype=np.float64)[None, :])
        f.create_dataset("production coefficients", data=np.asarray(spec.prod_coefficients, dtype=np.float64))
        f.create_dataset("sink_rates", data=np.asarray(spec.sink_rates, dtype=np.float64))
        f.create_dataset("nodes", data=np.asarray(spec.box_names, dtype=object), dtype=str_dt)
        f.create_dataset("hemispheres", data=np.asarray(spec.hemispheres, dtype=object), dtype=str_dt)


def load_preset(
    name: PresetName | str,
    kind: Literal["fixed", "balanced", "open", "reversible"] | None = None,
    *,
    chart: Literal["fixed", "balanced", "open", "reversible"] | None = None,
    legacy_v1_units: bool = False,
    miyake17_closure: Miyake17Closure = "open_ocean_sink",
    tie_symmetric_edges: bool = False,
    decay_rate: float | None = None,
) -> Any:
    """Instantiate a ``ticktack.cbm.CarbonBoxModel`` PyTree for a named preset."""
    from . import cbm as cbm_mod

    if chart is not None and kind is not None and chart != kind:
        raise ValueError(f"Conflicting preset chart={chart!r} and kind={kind!r}.")
    if kind is not None:
        warnings.warn(
            "load_preset(..., kind=...) is deprecated and will be removed in Wave 6; pass chart=... instead.",
            DeprecationWarning, stacklevel=2,
        )
    use_chart = chart is not None
    eff_kind = chart if use_chart else ("fixed" if kind is None else kind)
    eff_decay = (_DECAY_KUTSCHERA if legacy_v1_units else _DECAY_CAMBRIDGE) if decay_rate is None else float(decay_rate)
    spec = get_preset_spec(name, legacy_v1_units=legacy_v1_units, miyake17_closure=miyake17_closure, decay_rate=eff_decay)
    model = _build_preset_model(cbm_mod, spec, eff_kind, eff_decay, tie_symmetric_edges)
    return cbm_mod.CarbonBoxModel(model.topology, model.chart, decay_rate=model.decay_rate) if use_chart else model


def _build_preset_model(cbm_mod: Any, spec: PresetSpec, kind: str, decay_rate: float, tie_symmetric_edges: bool) -> Any:
    """Build the ``*CBM`` model of type ``kind`` for a preset ``spec``."""
    topology = cbm_mod.Topology.from_spec(spec)
    masses = jnp.asarray(spec.masses, dtype=jnp.float64)
    edge_fluxes = jnp.asarray([f for _, _, f in spec.edges], dtype=jnp.float64)
    prod_vec, sink_rates = jnp.asarray(spec.prod_coefficients, dtype=jnp.float64), jnp.asarray(spec.sink_rates, dtype=jnp.float64)
    if kind == "fixed":
        return cbm_mod.FixedCBM(topology, masses, edge_fluxes, prod_fractions=prod_vec, sink_rates=sink_rates, decay_rate=decay_rate)
    if kind == "open":
        return cbm_mod.OpenCBM.from_masses_and_fluxes(topology, masses, edge_fluxes, sink_rates, prod_fractions=prod_vec, decay_rate=decay_rate)
    if kind not in ("balanced", "reversible"):
        raise ValueError(f"Unknown chart/kind={kind!r}; expected 'fixed', 'balanced', 'open', or 'reversible'.")
    if any(s > 0.0 for s in spec.sink_rates):
        label = "BalancedChart/BalancedCBM" if kind == "balanced" else "ReversibleChart/ReversibleCBM"
        raise ValueError(f"Preset {spec.name!r} has open sink_rates; pass chart='open' or miyake17_closure='closed_shallow' for closed {label}.")
    if kind == "reversible":
        return cbm_mod.ReversibleCBM.from_masses_and_fluxes(topology, masses, edge_fluxes, prod_fractions=prod_vec, decay_rate=decay_rate)
    tie_mat = spec.edge_tie_matrix(tie_symmetric_edges=True) if tie_symmetric_edges else None
    return cbm_mod.BalancedCBM.from_masses_and_fluxes(topology, masses, edge_fluxes, prod_fractions=prod_vec, decay_rate=decay_rate, tie_matrix=tie_mat)
