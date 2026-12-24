"""Reference model for seasonally varying exchange between atmospheric boxes.

Off unless you ask for it, and not yet calibrated: use it to see how much a season *could*
matter, not to date an event.

A box model normally exchanges carbon between boxes at fixed rates. Here a chosen two-way
exchange is made faster in one season and slower in the opposite one, multiplying its rate by

    1 + S cos(2 pi (t - phase))

where ``t`` is the calendar year (CE, decimal), ``S`` the ``amplitude`` (0.5 means the rate
swings from 50 % above to 50 % below its yearly mean) and ``phase`` the fraction of the year
at which the exchange is fastest (0.37 is mid-May).

What the model cannot represent:

* Every box keeps a fixed mass of carbon. Both directions of an exchange speed up and slow
  down together, so no air or carbon piles up anywhere. In particular, the seasonal filling
  and emptying of the lowermost stratosphere cannot be modelled.
* ``amplitude`` is therefore an effective rate of tracer exchange, fitted or assumed for
  radiocarbon. It is not a flux of air, and published air fluxes do not convert into it.
* There is no latitude within a hemisphere and only one stratospheric box in each.
* The published evidence is from after 1950; using it for earlier centuries is an assumption.

Evidence tiers
--------------
``"A"``: size and timing both supported for radiocarbon (no term reaches this).
``"B"``: sign and rough timing supported, size not.
``"C"``: no usable published value; needs ``experimental=True``.

Starting a calculation
----------------------
A solve starts from the equilibrium of the *unmodulated* model, which is not the repeating
yearly cycle of the seasonal one. Set ``t_equilibrium`` some decades before the first data
so that the difference dies away. In ``Brehm21`` with a northern amplitude of 0.5, the
atmosphere starts several permil off the cycle and is within 0.002 permil after 50 years;
for other settings, check that an earlier year changes nothing. Do not pass ``t0`` or ``y0``
as well, because ``t_equilibrium`` is then ignored::

    exchange = SeasonalExchange((SeasonalTerm("north_stratosphere", 0.5, 0.37),))
    solver = DiffraxSolver(matrix_A_fn=exchange.matrix_A_fn(cbm), t_equilibrium=1850.0)
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from ._utils import _concrete
from .cbm import CarbonBoxModel

__all__ = ["SeasonalTerm", "SeasonalExchange"]

_Box = tuple[str, str]  # (box name, hemisphere)


class _Kind(NamedTuple):
    boxes: tuple[_Box, _Box]
    tier: str
    citation: str


_STRAT_N, _STRAT_S = ("Stratosphere", "north"), ("Stratosphere", "south")
_TROP_N, _TROP_S = ("Troposphere", "north"), ("Troposphere", "south")
_STRAT_CITATION = (
    "Randerson et al. 2002, doi:10.1029/2002GB001876; "
    "Appenzeller et al. 1996, doi:10.1029/96JD00821")
_AIR_SEA_CITATION = "Levin et al. 2010, doi:10.1111/j.1600-0889.2009.00446.x"

_KINDS: dict[str, _Kind] = {
    # Randerson et al. applied a northern cycle of amplitude about 0.7 (read from their
    # Fig. 3), fastest in April-May, and matched the timing of bomb radiocarbon.
    "north_stratosphere": _Kind((_STRAT_N, _TROP_N), "B", _STRAT_CITATION),
    "south_stratosphere": _Kind((_STRAT_S, _TROP_S), "C", _STRAT_CITATION),
    # The yearly mean exchange time between hemispheres is measured; its season is not.
    "interhemispheric": _Kind(
        (_TROP_N, _TROP_S), "C",
        "Geller et al. 1997, doi:10.1029/97GL00523; "
        "Patra et al. 2011, doi:10.5194/acp-11-12813-2011"),
    "north_air_sea": _Kind((_TROP_N, ("Surface Water", "north")), "C", _AIR_SEA_CITATION),
    "south_air_sea": _Kind((_TROP_S, ("Surface Water", "south")), "C", _AIR_SEA_CITATION),
}

_REFUSED = {
    "biosphere": (
        "A seasonal biosphere is not available: photosynthesis and respiration move carbon "
        "one way at a time, so the box masses would change through the year, which needs a "
        "model of the yearly carbon-12 cycle that ticktack does not have."),
    "polar_production": (
        "Polar production is where radiocarbon is made, not an exchange between boxes. "
        "Put it in the production term instead."),
}


class SeasonalTerm(eqx.Module):
    """One seasonally varying two-way exchange.

    Parameters
    ----------
    kind : str
        ``"north_stratosphere"``, ``"south_stratosphere"`` (stratosphere-troposphere),
        ``"interhemispheric"`` (the two tropospheres), ``"north_air_sea"`` or
        ``"south_air_sea"`` (troposphere-surface ocean).
    amplitude : float
        Fractional swing ``S`` of the exchange rate, between -1 and 1 (dimensionless).
    phase : float
        Time of fastest exchange, as a fraction of the calendar year.
    """

    kind: str = eqx.field(static=True)
    amplitude: jax.Array
    phase: jax.Array

    def __init__(self, kind: str, amplitude: ArrayLike, phase: ArrayLike):
        if kind in _REFUSED:
            raise ValueError(_REFUSED[kind])
        if kind not in _KINDS:
            raise ValueError(f"Unknown seasonal term {kind!r}; choose one of {sorted(_KINDS)}.")
        self.kind = kind
        self.amplitude = jnp.asarray(amplitude, dtype=jnp.float64)
        self.phase = jnp.asarray(phase, dtype=jnp.float64)
        # A rate multiplier must stay positive. Traced values (inside jit) are not checked.
        if (s := _concrete(self.amplitude)) is not None and not np.all(np.abs(s) < 1.0):
            raise ValueError(f"amplitude must lie between -1 and 1, got {amplitude}.")
        if (p := _concrete(self.phase)) is not None and not np.all(np.isfinite(p)):
            raise ValueError(f"phase must be a finite fraction of a year, got {phase}.")

    @property
    def tier(self) -> str:
        """Evidence tier, ``"B"`` or ``"C"``."""
        return _KINDS[self.kind].tier

    @property
    def citation(self) -> str:
        """Published work behind this term."""
        return _KINDS[self.kind].citation


class SeasonalExchange(eqx.Module):
    """The seasonal terms to apply to a two-hemisphere carbon box model.

    Parameters
    ----------
    terms : tuple of SeasonalTerm, optional
        At most one of each kind. Empty (the default) leaves the model unchanged.
    experimental : bool, optional
        Must be ``True`` to use any tier ``"C"`` term.
    """

    terms: tuple[SeasonalTerm, ...]
    experimental: bool = eqx.field(static=True)

    def __init__(self, terms: tuple[SeasonalTerm, ...] = (), *, experimental: bool = False):
        self.terms = tuple(terms)
        self.experimental = bool(experimental)
        kinds = [term.kind for term in self.terms]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"Give each kind of seasonal term once, got {kinds}.")
        unsupported = [term.kind for term in self.terms if term.tier == "C"]
        if unsupported and not self.experimental:
            raise ValueError(
                f"{unsupported} have no usable published value (tier C). To try them anyway, "
                "pass SeasonalExchange(..., experimental=True).")

    def matrix_A_fn(self, cbm: CarbonBoxModel) -> SeasonalMatrix:
        """The ``A(t)`` callable for ``DiffraxSolver(matrix_A_fn=...)``.

        Parameters
        ----------
        cbm : CarbonBoxModel
            A two-hemisphere model, such as ``load_preset("Brehm21")``.

        Returns
        -------
        SeasonalMatrix
            Maps a year (CE) to the ``(n_boxes, n_boxes)`` matrix in yr^-1. A solver rebuilds
            it from the model being solved, so the two cannot disagree.
        """
        matrix = SeasonalMatrix(self, cbm)
        matrix.check(cbm)
        return matrix


class SeasonalMatrix:
    """``A(t)`` for one `SeasonalExchange`; build it with `SeasonalExchange.matrix_A_fn`."""

    def __init__(self, exchange: SeasonalExchange, cbm: CarbonBoxModel):
        self.exchange = exchange
        self.cbm = cbm
        self.pairs = tuple(_box_pair(cbm, term.kind) for term in exchange.terms)

    def __call__(self, t: ArrayLike) -> jax.Array:
        return self.matrix(self.cbm, t)

    def matrix(self, cbm: CarbonBoxModel, t: ArrayLike) -> jax.Array:
        """``A(t)`` built on the rates of `cbm`."""
        A0 = cbm.matrix_A()
        A = A0
        for term, (i, j) in zip(self.exchange.terms, self.pairs):
            swing = term.amplitude * jnp.cos(2.0 * jnp.pi * (t - term.phase))
            # Change both directions, taking from each box what the other gains.
            to_j, to_i = swing * A0[j, i], swing * A0[i, j]
            A = A.at[j, i].add(to_j).at[i, i].add(-to_j)
            A = A.at[i, j].add(to_i).at[j, j].add(-to_i)
        return A

    def check(self, cbm: CarbonBoxModel) -> None:
        """Raise `ValueError` unless each modulated exchange carries equal carbon both ways.

        Otherwise speeding it up would move carbon from one box to the other. Skipped when
        the model's values are traced (inside ``jit``).
        """
        A0, M = _concrete(cbm.matrix_A()), _concrete(cbm.reservoir_masses())
        if A0 is None or M is None:
            return
        for term, (i, j) in zip(self.exchange.terms, self.pairs):
            there, back = A0[j, i] * M[i], A0[i, j] * M[j]
            if not (there > 0.0 and abs(there - back) <= 1e-9 * there):
                raise ValueError(
                    f"{term.kind} cannot be seasonal in this model: it carries {there:.4g} "
                    f"GtC/yr one way and {back:.4g} the other, so modulating it would change "
                    "the box masses. Leave this term out.")


def _box_pair(cbm: CarbonBoxModel, kind: str) -> tuple[int, int]:
    """Indices of the two boxes that `kind` connects in `cbm`."""
    if not cbm.topology.is_hemispheric:
        raise ValueError(
            f"{kind} needs a model with northern and southern boxes, such as Brehm21.")
    i, j = (cbm.topology.box_index(name, hemi) for name, hemi in _KINDS[kind].boxes)
    return i, j
