"""Golden entries: carbon box models, presets, production terms and solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import fixtures as F
import ticktack as tt
from generate import entry

T_LAG = np.array([0.0, 0.25, 1.0, 2.5, 5.0, 12.0, 40.0])
OMEGAS = np.array([0.05, 0.5, 2.0, 6.0])
T_FINE = np.linspace(772.0, 780.0, 9)


def forward_outputs(model, dataset=None):
    """Matrices, steady state, binned prediction and continuous responses of ``model``."""
    ds = dataset or F.dataset()
    cbm = model.cbm
    return dict(
        matrix_A=cbm.matrix_A(),
        steady_state=model.steady_state(),
        r_ref=model.reference_specific_activity(),
        d14c_binned=model.predict_d14c(ds, offsets=jnp.asarray(F.TRUE_OFFSETS)),
        d14c_nh=model.predict_fine(T_FINE),
        d14c_sh=model.predict_fine(T_FINE, hemisphere="south"),
        impulse=model.impulse_response(T_LAG),
        transfer=model.transfer_function(OMEGAS),
    )


def _preset_entry(preset):
    @entry(f"forward.{preset}")
    def run():
        """``Brehm21``-style spike model on the preset's fixed chart.

        Inputs: ``load_preset(preset)``; steady production plus the boxcar spike in
        ``fixtures.SPIKE``; the synthetic two-series dataset; ``T_LAG``, ``OMEGAS``, ``T_FINE``.
        """
        return forward_outputs(F.model(preset))


for _preset in F.PRESETS:
    _preset_entry(_preset)


@entry("forward.legacy_v1_units")
def _legacy_units():
    """``load_preset("Guttler15", legacy_v1_units=True)`` forward model (v1 unit conventions)."""
    return forward_outputs(F.model("Guttler15", legacy_v1_units=True))


@entry("forward.miyake17_closed_shallow")
def _miyake_closed():
    """``load_preset("Miyake17", miyake17_closure="closed_shallow")`` forward model."""
    return forward_outputs(F.model("Miyake17", miyake17_closure="closed_shallow"))


def _chart_entry(kind, preset):
    @entry(f"forward.chart_{kind}")
    def run():
        """``load_preset(preset, chart=kind)``: balanced on Brehm21, open on Miyake17."""
        return forward_outputs(F.model(preset, chart=kind))


for _kind, _preset in (("balanced", "Brehm21"), ("open", "Miyake17")):
    _chart_entry(_kind, _preset)


def single_series_model(cbm):
    """Spike model on ``cbm`` and a one-series NH dataset (for hemisphere-free topologies)."""
    model = tt.RadiocarbonModel(cbm, F.spike_production())
    ds = tt.Dataset([F.series(np.zeros(len(F.YEARS)), name="nh")])
    out = forward_outputs(model, ds)
    out.pop("d14c_sh")  # no southern box
    return out


@entry("forward.chart_reversible")
def _reversible():
    """``ReversibleCBM`` on a 3-box symmetric topology (stratosphere, troposphere, ocean).

    Inputs: edges 0<->1, 1<->2; masses (1, 2, 50) GtC; symmetric fluxes (10, 20) GtC/yr.
    """
    topology = tt.Topology(
        ["Stratosphere", "Troposphere", "Ocean"],
        [0, 1, 1, 2],
        [1, 0, 2, 1],
        prod_box_indices=[0, 1],
        trop_box_indices=[1],
    )
    cbm = tt.ReversibleCBM(topology, np.log([1.0, 2.0, 50.0]), np.log([10.0, 20.0]))
    return single_series_model(cbm)


@entry("forward.effective_k3")
def _effective():
    """``CarbonBoxModel.effective(K=3)`` with default chart parameters, one NH series."""
    return single_series_model(tt.CarbonBoxModel.effective(K=3))


@entry("forward.one_box")
def _one_box():
    """``CarbonBoxModel.one_box()`` with default mass and calibrated sink, one NH series."""
    return single_series_model(tt.CarbonBoxModel.one_box())


@entry("forward.subspace_balanced")
def _subspace():
    """``to_subspace`` of balanced Brehm21 with a fixed 2-column basis and alpha=(0.1, -0.2).

    Basis columns are ``cos``/``sin`` ramps over the free log-rates (see code).
    """
    base = tt.load_preset("Brehm21", chart="balanced")
    n = int(base.chart.active_parameter_mask().sum())
    idx = np.arange(n)
    basis = np.stack([np.cos(idx), np.sin(idx)], axis=1) * 0.1
    sub = base.to_subspace(basis, alpha=np.array([0.1, -0.2]))
    out = forward_outputs(tt.RadiocarbonModel(sub, F.spike_production()))
    out["unprojected_A"] = sub.unproject().matrix_A()
    out["basis"] = basis
    return out


# ---------------------------------------------------------------------------
# Production terms
# ---------------------------------------------------------------------------

T_PROD = np.linspace(765.0, 785.0, 41)
COEFFS_16 = 0.3 * np.cos(np.arange(16)) / (1.0 + np.arange(16))
PROFILES = ("boxcar", "supergaussian", "skewgaussian", "gamma")


def matern(scale=4.0, sigma=0.3):
    import tinygp.kernels as tk

    return sigma**2 * tk.Matern32(scale)


def production_terms():
    """Every production term with fixed parameters (see the keys of the returned dict)."""
    knots = np.linspace(765.0, 785.0, 6)
    terms = dict(
        steady=tt.SteadyProduction(rate=1.9),
        trend=tt.LinearTrend(slope=0.01, t_ref=775.0, switched_on=True),
        solar=tt.HarmonicSolar(
            periods=[11.0, 22.0], c_cos=[0.12, 0.05], c_sin=[-0.08, 0.03], t_ref=775.0
        ),
        gridded=tt.GriddedProduction(knots, [0.0, 0.2, -0.1, 0.4, 0.0, 0.1]),
        gp=tt.GPProduction(matern(), n_modes=16, coefficients=COEFFS_16, domain=(765.0, 785.0)),
        log_gp=tt.LogGPProduction(matern(), COEFFS_16, domain=(765.0, 785.0)),
    )
    for profile in PROFILES:
        terms[f"spike_{profile}"] = tt.MiyakeSpike(
            t_start=774.4, duration=0.5, fluence=7.0, profile=profile
        )
    return terms


@entry("production.terms")
def _production_terms():
    """``delta_q`` and ``Q`` of every production term on ``T_PROD`` (41 points, 765-785 CE).

    Inputs: see ``production_terms``; matern-3/2 kernel (scale 4 yr, sigma 0.3) for GP terms,
    16 modes with ``COEFFS_16``.  Also the ``ProductionSum`` of steady + trend + solar + spike.
    """
    out = {}
    for name, term in production_terms().items():
        out[f"{name}.delta_q"] = term.delta_q(T_PROD)
        out[f"{name}.Q"] = term(T_PROD)
    terms = production_terms()
    total = tt.ProductionSum(
        steady=terms["steady"],
        trend=terms["trend"],
        solar=terms["solar"],
        spike=terms["spike_gamma"],
    )
    out["sum.Q"] = total(T_PROD)
    return out


@entry("production.solin_sarkka_eigenpairs")
def _eigenpairs():
    """``solin_sarkka_eigenpairs(a=-10, b=10, n_modes=12, matern-3/2 kernel)``."""
    omegas, weights, scale = tt.solin_sarkka_eigenpairs(-10.0, 10.0, 12, matern())
    return dict(omegas=omegas, weights=weights, scale=scale)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


def solver_outputs(solver):
    """Binned prediction and trajectory of Guttler15 under ``solver``."""
    cbm = tt.load_preset("Guttler15")
    prod = F.spike_production()
    model = tt.RadiocarbonModel(cbm, prod, solver=solver)
    ds = tt.Dataset([F.series(np.zeros(len(F.YEARS)), name="nh")])
    return dict(
        d14c_binned=model.predict_d14c(ds),
        trajectory=solver.solve_trajectory(cbm, prod, T_FINE),
        delta_binned=solver.solve_delta_binned(cbm, prod, ds.t_starts_flat, ds.t_ends_flat),
    )


@entry("solvers.exact_linear")
def _exact_linear():
    """Guttler15 + boxcar spike under ``ExactLinearSolver()``: binned d14C, trajectory, delta."""
    return solver_outputs(tt.ExactLinearSolver())


@entry("solvers.diffrax_tsit5")
def _diffrax():
    """As ``solvers.exact_linear`` under ``DiffraxSolver("Tsit5")`` (rtol=atol=1e-10)."""
    return solver_outputs(tt.DiffraxSolver("Tsit5"))


@entry("solvers.diffrax_kvaerno5")
def _kvaerno():
    """As ``solvers.exact_linear`` under the stiff ``DiffraxSolver("Kvaerno5")`` (rtol=atol=1e-10).

    ``ModaxSolver`` is not covered: it needs the optional CUDA package ``modax-solvers``.
    """
    return solver_outputs(tt.DiffraxSolver("Kvaerno5"))


@entry("solvers.wrap_jvp_only_scalar_fn")
def _wrap_jvp():
    """Value and ``jax.grad`` of the wrapped ``sum(p**3)`` at ``p=(1, 2)`` (expected 9; 3, 12)."""
    fn = tt.wrap_jvp_only_scalar_fn(lambda p: jnp.sum(p**3))
    p = jnp.array([1.0, 2.0])
    return dict(value=fn(p), grad=jax.grad(fn)(p))


# ---------------------------------------------------------------------------
# Bundled data
# ---------------------------------------------------------------------------


@entry("data.bundled_events")
def _bundled_events():
    """``load_bundled_event`` for ``775CE``, ``993CE`` and ``660BCE`` (package data only).

    Stores, per event, the concatenated years, ``Delta14C``, errors and series indices, plus the
    catalogue size and ``load_bundled_series`` for one series of each event.
    """
    out = dict(catalogue_size=len(tt.BUNDLED_DATASET_CATALOGUE))
    for event in ("775CE", "993CE", "660BCE"):
        ds = tt.load_bundled_event(event)
        out[f"{event}.t_mid"] = ds.t_midpoints_flat
        out[f"{event}.d14c"] = ds.d14c_flat
        out[f"{event}.sigma"] = ds.sigma_flat
        out[f"{event}.series"] = ds.series_indices
    series = tt.load_bundled_series("775AD-early-S/Büntgen18_TAS01.csv")
    out["tas01.years"], out["tas01.d14c"] = series.t_midpoints, series.d14c
    return out
