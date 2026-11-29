"""Tests for Decision 5.4 Part 1: CarbonBoxModel + core CBMChart hierarchy."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

jax.config.update("jax_enable_x64", True)

from jax.typing import ArrayLike  # noqa: E402
from ticktack.cbm import (  # noqa: E402
    BalancedCBM,
    BalancedChart,
    CBMChart,
    CarbonBoxModel,
    EffectiveCBM,
    EffectiveChart,
    FixedCBM,
    FixedChart,
    OpenCBM,
    OpenChart,
    ReversibleCBM,
    ReversibleChart,
    SubspaceCBM,
    SubspaceChart,
    Topology,
    tarjan_scc,
)
from ticktack.fisher import cbm_fisher_spectrum  # noqa: E402
from ticktack.likelihood import ParamSpec, ParameterSpace  # noqa: E402
from ticktack.model import RadiocarbonModel  # noqa: E402
from ticktack.presets import (  # noqa: E402
    calibrate_miyake17_ms_sink_rate,
    load_preset,
    load_preset_hdf5,
)
from ticktack.production import HarmonicSolar, MiyakeSpike, SteadyProduction  # noqa: E402
from ticktack.solvers import ExactLinearSolver  # noqa: E402


def _asym_3box_topo() -> Topology:
    return Topology(
        box_names=("Stratosphere", "Troposphere", "DeepOcean"),
        edges_src=(0, 1, 1, 2, 2),
        edges_dst=(1, 0, 2, 1, 0),
        prod_box_indices=(0, 1),
        trop_box_indices=(1,),
    )


def _sym_3box_topo() -> Topology:
    return Topology(
        box_names=("Stratosphere", "Troposphere", "Ocean"),
        edges_src=(0, 1, 1, 2),
        edges_dst=(1, 0, 2, 1),
        prod_box_indices=(0, 1),
        trop_box_indices=(1,),
    )


def test_cbm_chart_abstract_interface_and_flags() -> None:
    """Verify abstract CBMChart defaults, TypeError guard, and detailed-balance/subspace flags."""
    topo_sym = _sym_3box_topo()
    topo_asym = _asym_3box_topo()

    class _MinimalChart(CBMChart):
        pass

    chart0 = _MinimalChart()
    assert chart0.is_detailed_balance is False
    assert chart0.is_subspace is False
    assert chart0.param_specs() == ()
    np.testing.assert_array_equal(chart0.sink_rates(topo_sym), np.zeros(3))
    np.testing.assert_array_equal(chart0.active_parameter_mask(), np.zeros(0, dtype=bool))
    with pytest.raises(NotImplementedError):
        chart0.edge_rates(topo_sym)
    with pytest.raises(NotImplementedError):
        chart0.rate_matrix_K(topo_sym)
    with pytest.raises(NotImplementedError):
        chart0.reservoir_masses(topo_sym)
    with pytest.raises(NotImplementedError):
        chart0.production_vector(topo_sym)
    with pytest.raises(NotImplementedError):
        chart0.relative_reservoir_masses(topo_sym)

    with pytest.raises(TypeError, match="CBMChart"):
        CarbonBoxModel(topo_sym, "not_a_chart")  # type: ignore[arg-type]

    c_fix = CarbonBoxModel(
        topo_asym,
        FixedChart(
            topo_asym,
            [91.0, 520.0, 3400.0],
            [46.0, 38.0, 82.0, 74.0, 8.0],
            prod_weights=(0.69, 0.31),
        ),
    )
    c_bal = CarbonBoxModel(
        topo_asym,
        BalancedChart(
            topo_asym, [-0.62, -2.55, -1.84, -3.72, -5.91], 8.31, prod_weights=(0.69, 0.31)
        ),
    )
    c_rev = CarbonBoxModel(
        topo_sym,
        ReversibleChart(
            topo_sym, np.log([93.0, 515.0, 2950.0]), np.log([46.5, 92.0]), prod_weights=(0.71, 0.29)
        ),
    )
    c_opn = CarbonBoxModel(
        topo_asym,
        OpenChart(
            topo_asym,
            [-0.62, -2.55, -1.84, -3.72, -5.91],
            8.31,
            [-8.15],
            open_box_indices=(2,),
            prod_weights=(0.69, 0.31),
        ),
    )
    c_eff = EffectiveCBM(K=3)
    c_sub = SubspaceCBM(
        topo_asym,
        [-0.62, -2.55, -1.84, -3.72, -5.91],
        np.ones((5, 2)) * 0.2,
        8.31,
        prod_weights=(0.69, 0.31),
    )

    assert ReversibleChart.is_detailed_balance is True
    assert c_rev.is_detailed_balance is True
    assert (
        ReversibleCBM(
            topo_sym, np.log([93.0, 515.0, 2950.0]), np.log([46.5, 92.0])
        ).is_detailed_balance
        is True
    )
    assert c_eff.is_detailed_balance is True
    for m in (c_fix, c_bal, c_opn, c_sub):
        assert m.is_detailed_balance is False

    assert c_sub.is_subspace is True
    for m in (c_fix, c_bal, c_rev, c_opn, c_eff):
        assert m.is_subspace is False


def test_single_leaf_uniqueness_and_dual_zodiax_paths() -> None:
    """Verify zero duplicate leaves and identical 'cbm.<leaf>' vs 'cbm.chart.<leaf>' autodiff/updates."""
    topo_asym = _asym_3box_topo()
    topo_sym = _sym_3box_topo()
    prod = SteadyProduction(1.83) + MiyakeSpike(
        t_start=774.58, duration=0.27, fluence=6.7, profile="boxcar"
    )
    t_s = jnp.array([773.3, 774.3, 775.3, 777.3], dtype=jnp.float64)
    t_e = t_s + 0.45
    solver = ExactLinearSolver()
    weights = jnp.array([1.2, -0.85, 0.65, 1.4], dtype=jnp.float64)

    pairs = [
        (
            CarbonBoxModel(
                topo_asym,
                FixedChart(
                    topo_asym,
                    [92.0, 535.0, 3150.0],
                    [47.0, 39.0, 84.0, 76.0, 8.0],
                    prod_weights=(0.68, 0.32),
                    sink_rates=[0.0, 0.0, 1.5e-4],
                ),
            ),
            FixedCBM(
                topo_asym,
                [92.0, 535.0, 3150.0],
                [47.0, 39.0, 84.0, 76.0, 8.0],
                prod_weights=(0.68, 0.32),
                sink_rates=[0.0, 0.0, 1.5e-4],
            ),
            "masses",
            jnp.array([96.0, 548.0, 3220.0], dtype=jnp.float64),
            3,
        ),
        (
            CarbonBoxModel(
                topo_asym,
                BalancedChart(
                    topo_asym, [-0.61, -2.48, -1.87, -3.68, -5.77], 8.24, prod_weights=(0.68, 0.32)
                ),
            ),
            BalancedCBM(
                topo_asym, [-0.61, -2.48, -1.87, -3.68, -5.77], 8.24, prod_weights=(0.68, 0.32)
            ),
            "log_rates_free",
            jnp.array([-0.49, -2.31, -1.95, -3.52, -5.61], dtype=jnp.float64),
            2,
        ),
        (
            CarbonBoxModel(
                topo_sym,
                ReversibleChart(
                    topo_sym,
                    np.log([91.0, 528.0, 2890.0]),
                    np.log([45.5, 96.0]),
                    prod_weights=(0.73, 0.27),
                ),
            ),
            ReversibleCBM(
                topo_sym,
                np.log([91.0, 528.0, 2890.0]),
                np.log([45.5, 96.0]),
                prod_weights=(0.73, 0.27),
            ),
            "log_sym_fluxes",
            jnp.log(jnp.array([51.0, 88.5], dtype=jnp.float64)),
            2,
        ),
        (
            CarbonBoxModel(
                topo_asym,
                OpenChart(
                    topo_asym,
                    [-0.61, -2.48, -1.87, -3.68, -5.77],
                    8.24,
                    [-8.35],
                    open_box_indices=(2,),
                    prod_weights=(0.68, 0.32),
                ),
            ),
            OpenCBM(
                topo_asym,
                [-0.61, -2.48, -1.87, -3.68, -5.77],
                8.24,
                [-8.35],
                open_box_indices=(2,),
                prod_weights=(0.68, 0.32),
            ),
            "log_sink_rates",
            jnp.array([-7.65], dtype=jnp.float64),
            3,
        ),
    ]

    for cbm_direct, cbm_wrap, leaf_name, new_val, expected_n_leaves in pairs:
        for cbm in (cbm_direct, cbm_wrap):
            # Confirm leaf appears strictly once in PyTree and not duplicated in cbm.__dict__.
            leaves = jax.tree_util.tree_leaves(eqx.filter(cbm, eqx.is_inexact_array))
            assert len(leaves) == expected_n_leaves
            assert leaf_name not in cbm.__dict__
            assert not hasattr(cbm, "__nonexistent_dunder__")
            with pytest.raises(AttributeError):
                _ = cbm.nonexistent_attr_xyz

            rm = RadiocarbonModel(cbm, prod)
            np.testing.assert_array_equal(
                rm.get(f"cbm.{leaf_name}"), rm.get(f"cbm.chart.{leaf_name}")
            )

            rm_short = rm.set(f"cbm.{leaf_name}", new_val)
            rm_long = rm.set(f"cbm.chart.{leaf_name}", new_val)
            np.testing.assert_array_equal(rm_short.get(f"cbm.{leaf_name}"), new_val)
            np.testing.assert_array_equal(rm_short.cbm.matrix_A(), rm_long.cbm.matrix_A())
            assert (
                len(jax.tree_util.tree_leaves(eqx.filter(rm_short.cbm, eqx.is_inexact_array)))
                == expected_n_leaves
            )

            # Verify eqx.filter_grad matches central finite differences and forwards via __getattr__.
            def _loss(m: RadiocarbonModel) -> jax.Array:
                pred = solver.predict_d14c(m.cbm, m.production, t_s, t_e, box_indices=1, q_std=1.83)
                return jnp.sum(weights * pred)

            g_rm = eqx.filter_grad(_loss)(rm)
            g_short = np.asarray(getattr(g_rm.cbm, leaf_name), dtype=np.float64)
            g_chart = np.asarray(getattr(g_rm.cbm.chart, leaf_name), dtype=np.float64)
            np.testing.assert_array_equal(g_short, g_chart)

            base_leaf = np.asarray(rm.get(f"cbm.{leaf_name}"), dtype=np.float64)
            eps = 1e-6 * np.maximum(np.abs(base_leaf), 1.0)
            fd = np.empty_like(base_leaf)
            for idx in range(base_leaf.size):
                p_vec = base_leaf.reshape(-1).copy()
                m_vec = base_leaf.reshape(-1).copy()
                step = float(eps.reshape(-1)[idx])
                p_vec[idx] += step
                m_vec[idx] -= step
                f_p = float(
                    _loss(rm.set(f"cbm.{leaf_name}", jnp.asarray(p_vec.reshape(base_leaf.shape))))
                )
                f_m = float(
                    _loss(rm.set(f"cbm.{leaf_name}", jnp.asarray(m_vec.reshape(base_leaf.shape))))
                )
                fd.reshape(-1)[idx] = (f_p - f_m) / (2.0 * step)
            np.testing.assert_allclose(g_short, fd, rtol=1e-5, atol=1e-6)
            assert np.linalg.norm(g_short) > 0.0


@pytest.mark.parametrize(
    ("preset_name", "chart_kind", "closure", "tie_sym", "expected_chart_cls"),
    [
        ("Guttler15", "fixed", "open_ocean_sink", False, FixedChart),
        ("Guttler15", "balanced", "open_ocean_sink", False, BalancedChart),
        ("Brehm21", "fixed", "open_ocean_sink", False, FixedChart),
        ("Brehm21", "balanced", "open_ocean_sink", False, BalancedChart),
        ("Brehm21", "balanced", "open_ocean_sink", True, BalancedChart),
        ("Buntgen18", "balanced", "open_ocean_sink", True, BalancedChart),
        ("Miyake17", "fixed", "open_ocean_sink", False, FixedChart),
        ("Miyake17", "open", "open_ocean_sink", False, OpenChart),
        ("Miyake17", "reversible", "closed_shallow", False, ReversibleChart),
        ("Miyake17", "balanced", "closed_shallow", False, BalancedChart),
    ],
)
def test_load_preset_chart_vs_kind_parity_and_kirchhoff(
    preset_name: str,
    chart_kind: str,
    closure: str,
    tie_sym: bool,
    expected_chart_cls: type[CBMChart],
) -> None:
    """Verify load_preset(chart=...) returns concrete CarbonBoxModel matching kind=... and ExactLinearSolver."""
    cbm_chart = load_preset(
        preset_name,
        chart=chart_kind,  # type: ignore[arg-type]
        miyake17_closure=closure,  # type: ignore[arg-type]
        tie_symmetric_edges=tie_sym,
    )
    with pytest.warns(DeprecationWarning, match=r"future release.*chart="):
        cbm_kind = load_preset(
            preset_name,
            kind=chart_kind,  # type: ignore[arg-type]
            miyake17_closure=closure,  # type: ignore[arg-type]
            tie_symmetric_edges=tie_sym,
        )
    assert type(cbm_chart) is CarbonBoxModel
    assert isinstance(cbm_chart.chart, expected_chart_cls)
    assert isinstance(cbm_kind, CarbonBoxModel)
    assert type(cbm_kind) is not CarbonBoxModel

    np.testing.assert_array_equal(cbm_chart.reservoir_masses(), cbm_kind.reservoir_masses())
    np.testing.assert_array_equal(cbm_chart.rate_matrix_K(), cbm_kind.rate_matrix_K())
    np.testing.assert_array_equal(cbm_chart.sink_rates(), cbm_kind.sink_rates())
    np.testing.assert_array_equal(cbm_chart.matrix_A(), cbm_kind.matrix_A())
    np.testing.assert_array_equal(cbm_chart.steady_state_d14c(), cbm_kind.steady_state_d14c())

    if chart_kind in ("balanced", "reversible", "open"):
        assert float(jnp.max(jnp.abs(cbm_chart.kirchhoff_residual()))) < 1e-12

    solver = ExactLinearSolver()
    profile = "supergaussian" if preset_name == "Miyake17" else "boxcar"
    prod = (
        SteadyProduction(1.79)
        + MiyakeSpike(t_start=774.62, duration=0.31, fluence=6.4, profile=profile)  # type: ignore[arg-type]
        + HarmonicSolar(periods=(11.0,), c_cos=(0.18,), c_sin=(-0.11,))
    )
    t_s = jnp.arange(772.0, 779.0, dtype=jnp.float64) + 0.28
    t_e = t_s + 0.48
    trop_box = cbm_chart.topology.trop_box_indices[0]
    d14c_chart = solver.predict_d14c(cbm_chart, prod, t_s, t_e, box_indices=trop_box, q_std=1.79)
    d14c_kind = solver.predict_d14c(cbm_kind, prod, t_s, t_e, box_indices=trop_box, q_std=1.79)
    np.testing.assert_allclose(d14c_chart, d14c_kind, rtol=1e-13, atol=1e-13)


def test_load_preset_error_guards_and_random_kirchhoff_invariance() -> None:
    """Verify conflicting chart/kind errors and <1e-12 Kirchhoff residual at random off-origin draws."""
    with pytest.raises(ValueError, match="Conflicting"):
        load_preset("Brehm21", "fixed", chart="balanced")
    with pytest.raises(ValueError, match="open sink_rates"):
        load_preset("Miyake17", chart="balanced")
    with pytest.raises(ValueError, match="open sink_rates"):
        load_preset("Miyake17", chart="reversible")
    with pytest.raises(ValueError, match="Unknown chart/kind"):
        load_preset("Brehm21", chart="bogus")  # type: ignore[arg-type]

    rng = np.random.default_rng(5401)
    b21 = load_preset("Brehm21", chart="balanced")
    pert = b21.set(
        "log_rates_free", b21.log_rates_free + 0.45 * rng.standard_normal(b21.log_rates_free.shape)
    )
    assert float(jnp.max(jnp.abs(pert.kirchhoff_residual()))) < 1e-12


def test_active_parameter_mask_fisher_spectrum_and_subspace_compat() -> None:
    """Verify gauge-mask auto-detection in cbm_fisher_spectrum and SubspaceCBM.from_fisher compatibility."""
    cbm_bal_chart = load_preset("Guttler15", chart="balanced")
    with pytest.warns(DeprecationWarning, match=r"future release.*chart="):
        cbm_bal_kind = load_preset("Guttler15", kind="balanced")
    cbm_open_chart = load_preset("Miyake17", chart="open")

    expected_bal_mask = np.array([True] * 24 + [False], dtype=bool)
    expected_open_mask = np.array([True] * 6 + [False, True], dtype=bool)
    np.testing.assert_array_equal(cbm_bal_chart.active_parameter_mask(), expected_bal_mask)
    np.testing.assert_array_equal(cbm_open_chart.active_parameter_mask(), expected_open_mask)

    solver = ExactLinearSolver()
    t_s = jnp.arange(770.0, 784.0, dtype=jnp.float64) + 0.33
    t_e = t_s + 0.42
    sigma = jnp.full(t_s.shape, 1.35, dtype=jnp.float64)
    psi0 = {"spike": MiyakeSpike(774.55, 0.32, 6.6, profile="boxcar"), "offset": jnp.asarray(-0.75)}

    def _fwd(c: CarbonBoxModel, psi: dict[str, jax.Array | MiyakeSpike]) -> jax.Array:
        p = SteadyProduction(1.76) + psi["spike"]  # type: ignore[operator]
        return solver.predict_d14c(c, p, t_s, t_e, box_indices=1) + psi["offset"]  # type: ignore[operator]

    spec_chart = cbm_fisher_spectrum(
        _fwd, cbm_bal_chart, sigma, psi_nuisance=psi0, prior_cbm_sd=0.37
    )
    spec_kind = cbm_fisher_spectrum(_fwd, cbm_bal_kind, sigma, psi_nuisance=psi0, prior_cbm_sd=0.37)
    np.testing.assert_array_equal(np.asarray(spec_chart.active_mask), expected_bal_mask)
    np.testing.assert_allclose(
        spec_chart.eigenvalues, spec_kind.eigenvalues, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(spec_chart.d_eff, spec_kind.d_eff, rtol=1e-13, atol=1e-14)

    spec_open = cbm_fisher_spectrum(
        _fwd, cbm_open_chart, sigma, psi_nuisance=psi0, prior_cbm_sd=0.37
    )
    np.testing.assert_array_equal(np.asarray(spec_open.active_mask), expected_open_mask)

    # Confirm test sensitivity: disabling gauge exclusion adds the exact zero-Fisher log_total_mass mode.
    spec_unmasked = cbm_fisher_spectrum(
        _fwd,
        cbm_bal_chart,
        sigma,
        psi_nuisance=psi0,
        prior_cbm_sd=jnp.full((25,), 0.37),
        exclude_total_mass=False,
    )
    assert int(jnp.sum(spec_unmasked.active_mask)) == 25
    assert float(spec_unmasked.eigenvalues[-1]) < 1e-24

    sub = SubspaceCBM.from_fisher(cbm_bal_chart, spec_chart, n_modes=3)
    assert sub.n_modes == 3
    np.testing.assert_allclose(
        sub.steady_state_d14c(), cbm_bal_chart.steady_state_d14c(), rtol=1e-13, atol=1e-13
    )
    with pytest.raises(TypeError, match="BalancedCBM"):
        SubspaceCBM.from_fisher(load_preset("Guttler15", chart="fixed"), spec_chart, n_modes=2)  # type: ignore[arg-type]


def test_from_boxes_conversions_residence_times_summary_and_param_specs() -> None:
    """Verify CarbonBoxModel.from_boxes, to_fixed/to_balanced/with_chart, residence_times, summary, and param_specs."""
    masses_asym = {"Stratosphere": 94.0, "Troposphere": 525.0, "DeepOcean": 3600.0}
    fluxes_asym = [
        ("Stratosphere", "Troposphere", 47.0),
        ("Troposphere", "Stratosphere", 39.0),
        ("Troposphere", "DeepOcean", 84.0),
        ("DeepOcean", "Troposphere", 76.0),
        ("DeepOcean", "Stratosphere", 8.0),
    ]
    cbm_bal = CarbonBoxModel.from_boxes(
        masses=masses_asym,
        fluxes=fluxes_asym,
        production={"Stratosphere": 0.72, "Troposphere": 0.28},
        chart="balanced",
    )
    assert type(cbm_bal) is CarbonBoxModel
    assert isinstance(cbm_bal.chart, BalancedChart)
    assert float(jnp.max(jnp.abs(cbm_bal.kirchhoff_residual()))) < 1e-12
    np.testing.assert_allclose(cbm_bal.reservoir_masses(), [94.0, 525.0, 3600.0], rtol=1e-13)
    np.testing.assert_allclose(
        cbm_bal.residence_times(), [94.0 / 47.0, 525.0 / 123.0, 3600.0 / 84.0], rtol=1e-13
    )

    cbm_open = CarbonBoxModel.from_boxes(
        masses=masses_asym,
        fluxes=fluxes_asym,
        production=[0.72, 0.28, 0.0],
        sinks={"DeepOcean": 2.5e-4},
        chart="open",
    )
    assert isinstance(cbm_open.chart, OpenChart)
    expected_tau_open = [94.0 / 47.0, 525.0 / 123.0, 1.0 / (84.0 / 3600.0 + 2.5e-4)]
    np.testing.assert_allclose(cbm_open.residence_times(), expected_tau_open, rtol=1e-13)
    with pytest.raises(ValueError, match="positive sinks"):
        cbm_open.to_balanced()

    # Round-trip conversions: Balanced -> Fixed -> Balanced and with_chart
    cbm_fix = cbm_bal.to_fixed()
    assert isinstance(cbm_fix.chart, FixedChart)
    cbm_bal2 = cbm_fix.to_balanced()
    assert isinstance(cbm_bal2.chart, BalancedChart)
    np.testing.assert_allclose(cbm_bal2.matrix_A(), cbm_bal.matrix_A(), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(
        cbm_fix.with_chart(cbm_bal.chart).matrix_A(), cbm_bal.matrix_A(), rtol=0.0, atol=0.0
    )

    # Symmetric reversible custom model + asymmetric flux rejection
    cbm_rev = CarbonBoxModel.from_boxes(
        masses={"Stratosphere": 90.0, "Troposphere": 510.0, "Ocean": 38000.0},
        fluxes=[
            ("Stratosphere", "Troposphere", 45.0),
            ("Troposphere", "Stratosphere", 45.0),
            ("Troposphere", "Ocean", 60.0),
            ("Ocean", "Troposphere", 60.0),
        ],
        production={"Stratosphere": 0.7, "Troposphere": 0.3},
        chart="reversible",
    )
    assert cbm_rev.is_detailed_balance is True
    assert float(jnp.max(jnp.abs(cbm_rev.kirchhoff_residual()))) < 1e-12
    with pytest.raises(ValueError, match="equal forward and reverse"):
        CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 90.0, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Troposphere", 45.0), ("Troposphere", "Stratosphere", 41.0)],
            chart="reversible",
        )
    with pytest.raises(ValueError, match="positive sinks"):
        CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 90.0, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Troposphere", 45.0), ("Troposphere", "Stratosphere", 45.0)],
            sinks={"Troposphere": 0.01},
            chart="balanced",
        )
    with pytest.raises(KeyError):
        CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 90.0, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Mars", 10.0)],
        )
    # Mixed or malformed reservoir keys must raise ValueError instead of silent corruption
    for bad_masses in (
        {"Stratosphere": 45.0, ("Troposphere", "north"): 250.0},
        {("Troposphere", "north"): 250.0, "Snow": 45.0},
        {("Troposphere", "north", "extra"): 250.0, ("Stratosphere", "north", "extra"): 45.0},
    ):
        with pytest.raises(ValueError, match="Reservoir keys"):
            CarbonBoxModel.from_boxes(masses=bad_masses, fluxes=[])

    # Custom CBMChart with multi-element ndarray prod_weights must not trigger bool(ndarray) in to_fixed/to_balanced
    class _ArrayPWChart(CBMChart):
        prod_weights: jax.Array

        def __init__(self) -> None:
            self.prod_weights = jnp.array([0.72, 0.28], dtype=jnp.float64)

        def reservoir_masses(self, topology: Topology) -> jax.Array:
            return jnp.array([90.0, 510.0, 38000.0], dtype=jnp.float64)

        def edge_rates(self, topology: Topology) -> jax.Array:
            return jnp.array(
                [45.0 / 90.0, 45.0 / 510.0, 60.0 / 510.0, 60.0 / 38000.0], dtype=jnp.float64
            )

    custom_cbm = CarbonBoxModel(_sym_3box_topo(), _ArrayPWChart())
    np.testing.assert_allclose(
        custom_cbm.to_fixed().production_vector(), [0.72, 0.28, 0.0], rtol=1e-14
    )
    np.testing.assert_allclose(
        custom_cbm.to_balanced().production_vector(), [0.72, 0.28, 0.0], rtol=1e-14
    )

    # Hemispheric custom model via (name, hemisphere) keys + summary()
    cbm_hemi = CarbonBoxModel.from_boxes(
        masses={
            ("Stratosphere", "south"): 45.0,
            ("Troposphere", "south"): 250.0,
            ("Stratosphere", "north"): 45.0,
            ("Troposphere", "north"): 250.0,
        },
        fluxes=[
            (("Stratosphere", "south"), ("Troposphere", "south"), 22.0),
            (("Troposphere", "south"), ("Stratosphere", "south"), 22.0),
            (("Troposphere", "south"), ("Troposphere", "north"), 70.0),
            (("Troposphere", "north"), ("Troposphere", "south"), 70.0),
            (("Stratosphere", "north"), ("Troposphere", "north"), 22.0),
            (("Troposphere", "north"), ("Stratosphere", "north"), 22.0),
        ],
        chart="balanced",
    )
    table = cbm_hemi.summary()
    assert "BalancedChart" in table and "Troposphere (N)" in table and "Troposphere (S)" in table

    # param_specs() + ParameterSpace round-trip, explicit prior_sd enforcement (Decision 5.6), and Gaussian log-prior
    spike = MiyakeSpike(774.5, 0.3, 6.2)
    sp_spec = ParamSpec("production.spike.fluence", "exp", math.log(6.2), 0.45)
    assert cbm_fix.param_specs() == ()
    for c_req in (cbm_bal, cbm_rev, cbm_open):
        with pytest.raises(ValueError, match="prior_sd"):
            c_req.param_specs()
    with pytest.raises(ValueError, match="prior_sd"):
        cbm_bal.param_specs(prior_sd=0.0)
    with pytest.raises(ValueError, match="prior_sd"):
        cbm_bal.param_specs(prior_sd=float("inf"))
    sub_nonzero = SubspaceCBM(
        _asym_3box_topo(),
        cbm_bal.log_rates_free,
        np.ones((5, 2)) * 0.1,
        float(cbm_bal.log_total_mass),
        alpha=np.array([0.8, -0.6], dtype=np.float64),
    )
    sub_spec = sub_nonzero.param_specs()[0]
    assert sub_spec.prior_sd == pytest.approx(1.0)
    assert float(np.asarray(sub_spec.prior_mean)) == pytest.approx(0.0, abs=0.0)
    rm_sub = RadiocarbonModel(sub_nonzero, SteadyProduction(1.76) + spike)
    ps_sub = ParameterSpace(rm_sub, list(sub_nonzero.param_specs(prior_sd=1.25)))
    u_sub = ps_sub.unconstrain(rm_sub)
    np.testing.assert_allclose(u_sub, [0.8, -0.6], rtol=1e-14)
    np.testing.assert_allclose(ps_sub.prior_means, [0.0, 0.0], atol=0.0)
    expected_sub_lp = float(
        np.sum(
            -0.5 * (np.array([0.8, -0.6]) / 1.25) ** 2
            - math.log(1.25)
            - 0.5 * math.log(2.0 * math.pi)
        )
    )
    assert float(ps_sub.log_prior_unconstrained(u_sub)) == pytest.approx(
        expected_sub_lp, rel=1e-14, abs=1e-14
    )

    for cbm_case, kwargs, expected_cbm_dim in [
        (cbm_bal, {"prior_sd": 0.37}, 5),
        (cbm_rev, {"prior_sd": 0.41, "include_masses": True}, 5),
        (cbm_rev, {"prior_sd": 0.41, "include_masses": False}, 2),
        (cbm_open, {"prior_sd": 0.33, "sink_sd": 0.52}, 6),
    ]:
        rm0 = RadiocarbonModel(cbm_case, SteadyProduction(1.76) + spike)
        ps = ParameterSpace(rm0, [*cbm_case.param_specs(**kwargs), sp_spec])
        assert ps.n_params == expected_cbm_dim + 1
        u0 = ps.unconstrain(rm0)
        u_step = u0 + jnp.linspace(0.11, -0.23, ps.n_params, dtype=jnp.float64)
        rm_step = ps.constrain(u_step)
        np.testing.assert_allclose(ps.unconstrain(rm_step), u_step, rtol=1e-13, atol=1e-14)

        # Compare unconstrained log-prior against independent analytical normal log-density
        z = (np.asarray(u_step) - np.asarray(ps.prior_means)) / np.asarray(ps.prior_sds)
        expected_lp = float(
            np.sum(-0.5 * z**2 - np.log(np.asarray(ps.prior_sds)) - 0.5 * math.log(2.0 * math.pi))
        )
        assert float(ps.log_prior_unconstrained(u_step)) == pytest.approx(
            expected_lp, rel=1e-14, abs=1e-14
        )


def test_perron_kirchhoff_tying_and_open_sink_validation() -> None:
    """Threads 1 & 2: reject imbalanced fluxes, inconsistent tying, and invalid sink_rates."""
    topo_asym = _asym_3box_topo()
    masses = [94.0, 525.0, 3600.0]
    balanced_fluxes = [47.0, 39.0, 84.0, 76.0, 8.0]
    imbalanced_fluxes = [47.0, 35.0, 84.0, 76.0, 8.0]  # box 0 outflow 47 != inflow 43

    # Kirchhoff imbalance rejected across BalancedChart, OpenChart, from_boxes, and to_balanced
    with pytest.raises(ValueError, match="Kirchhoff"):
        BalancedChart.from_masses_and_fluxes(topo_asym, masses, imbalanced_fluxes)
    with pytest.raises(ValueError, match="Kirchhoff"):
        OpenChart.from_masses_and_fluxes(topo_asym, masses, imbalanced_fluxes, [0.0, 0.0, 2e-4])
    with pytest.raises(ValueError, match="Kirchhoff"):
        CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 90.0, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Troposphere", 45.0), ("Troposphere", "Stratosphere", 41.0)],
            chart="balanced",
        )
    unbal_fixed = FixedCBM(topo_asym, masses, imbalanced_fluxes)
    with pytest.raises(ValueError, match="Kirchhoff"):
        unbal_fixed.to_balanced()

    # Non-positive or non-finite masses/fluxes and off-topology 2D matrix entries rejected
    for bad_m in ([0.0, 525.0, 3600.0], [-5.0, 525.0, 3600.0], [float("nan"), 525.0, 3600.0]):
        with pytest.raises(ValueError, match="masses"):
            BalancedChart.from_masses_and_fluxes(topo_asym, bad_m, balanced_fluxes)
    for bad_f in ([0.0, 39.0, 84.0, 76.0, 8.0], [float("inf"), 39.0, 84.0, 76.0, 8.0]):
        with pytest.raises(ValueError, match="edge_fluxes"):
            BalancedChart.from_masses_and_fluxes(topo_asym, masses, bad_f)
    bad_mat = np.zeros((3, 3), dtype=np.float64)
    for s, d, f in zip(topo_asym.edges_src, topo_asym.edges_dst, balanced_fluxes):
        bad_mat[s, d] = f
    bad_mat[0, 2] = 1.5  # edge (0 -> 2) is not in topo_asym
    with pytest.raises(ValueError, match="outside topology"):
        BalancedChart.from_masses_and_fluxes(topo_asym, masses, bad_mat)

    # Inconsistent edge tying rejected; consistent edge tying accepted
    with pytest.raises(ValueError, match="tying"):
        BalancedChart.from_masses_and_fluxes(
            topo_asym, masses, balanced_fluxes, symmetric_edge_groups=[[0, 1]]
        )
    topo_sym = _sym_3box_topo()
    tied_ok = BalancedChart.from_masses_and_fluxes(
        topo_sym, [120.0, 120.0, 2400.0], [48.0, 48.0, 60.0, 60.0], symmetric_edge_groups=[[0, 1]]
    )
    assert tied_ok.log_rates_free.shape == (3,)

    # OpenChart / OpenCBM sink_rates validation across ALL boxes and open_box_indices
    for bad_sinks in (
        [-1e-5, 0.0, 2.5e-4],  # negative on closed box
        [0.0, float("nan"), 2.5e-4],
        [0.0, float("inf"), 2.5e-4],
        [0.0, 2.5e-4],  # wrong shape
    ):
        with pytest.raises(ValueError, match="sink_rates"):
            OpenChart.from_masses_and_fluxes(topo_asym, masses, balanced_fluxes, bad_sinks)
    with pytest.raises(ValueError, match="strictly positive"):
        OpenChart.from_masses_and_fluxes(
            topo_asym, masses, balanced_fluxes, [0.0, 0.0, 2.5e-4], open_box_indices=(1, 2)
        )
    with pytest.raises(ValueError, match="duplicates"):
        OpenChart.from_masses_and_fluxes(
            topo_asym, masses, balanced_fluxes, [0.0, 0.0, 2.5e-4], open_box_indices=(2, 2)
        )


def test_topology_chart_compatibility_and_decay_rate_validation() -> None:
    """Thread 3: validate Topology, decay_rate, and chart._validate_topology in __init__/with_chart."""
    topo_sym = _sym_3box_topo()
    topo_asym = _asym_3box_topo()
    fix_3 = FixedChart(topo_sym, [90.0, 510.0, 3200.0], [45.0, 45.0, 60.0, 60.0])
    bal_5 = BalancedChart(topo_asym, [-0.6, -2.5, -1.9, -3.7, -5.8], 8.3)
    rev_2 = ReversibleChart(topo_sym, np.log([90.0, 510.0, 3200.0]), np.log([45.0, 60.0]))
    opn_3 = OpenChart(topo_asym, [-0.6, -2.5, -1.9, -3.7, -5.8], 8.3, [-8.1], open_box_indices=(2,))

    with pytest.raises(TypeError, match="Topology"):
        CarbonBoxModel("not_a_topology", fix_3)  # type: ignore[arg-type]
    for bad_decay in (-1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="decay_rate"):
            CarbonBoxModel(topo_sym, fix_3, decay_rate=bad_decay)
    assert CarbonBoxModel(topo_sym, fix_3, decay_rate=0.0).decay_rate == 0.0

    # Box-count, edge-count, and prod_box_indices mismatches rejected in CarbonBoxModel / with_chart
    topo_4box = Topology(
        box_names=("Stratosphere", "Troposphere", "Surface", "Deep"),
        edges_src=(0, 1, 1, 2, 2, 3),
        edges_dst=(1, 0, 2, 1, 3, 2),
    )
    cbm_4 = CarbonBoxModel(
        topo_4box,
        FixedChart(topo_4box, [90.0, 510.0, 900.0, 35000.0], [45.0, 45.0, 60.0, 60.0, 40.0, 40.0]),
    )
    for bad_chart in (fix_3, bal_5, rev_2, opn_3):
        with pytest.raises(ValueError):
            cbm_4.with_chart(bad_chart)

    # Edge-count mismatch (4-edge topo_sym vs 5-edge bal_5) and prod_weights length mismatch
    with pytest.raises(ValueError, match="log_rates_free"):
        CarbonBoxModel(topo_sym, bal_5)
    topo_1prod = Topology(
        box_names=("Stratosphere", "Troposphere", "Ocean"),
        edges_src=(0, 1, 1, 2),
        edges_dst=(1, 0, 2, 1),
        prod_box_indices=(1,),
        trop_box_indices=(1,),
    )
    with pytest.raises(ValueError, match="prod_weights"):
        CarbonBoxModel(topo_1prod, fix_3)

    # Reducible 3-box, 4-edge topology rejected by Perron/Reversible charts via with_chart
    topo_reducible = Topology(
        box_names=("Stratosphere", "Troposphere", "Sink"),
        edges_src=(0, 1, 0, 1),
        edges_dst=(1, 0, 2, 2),
        check_scc=False,
    )
    with pytest.raises(ValueError, match="strongly connected"):
        CarbonBoxModel(topo_reducible, rev_2)

    # Non-reversible strongly connected 3-box, 4-edge topology rejected by ReversibleChart
    topo_nonrev_4e = Topology(
        box_names=("Stratosphere", "Troposphere", "Ocean"),
        edges_src=(0, 1, 2, 0),
        edges_dst=(1, 2, 0, 2),
    )
    with pytest.raises(ValueError, match="symmetric edge pairs"):
        CarbonBoxModel(topo_nonrev_4e, rev_2)

    # Reordered symmetric 3-box, 4-edge topology with mismatched pair indices rejected
    topo_reordered_4e = Topology(
        box_names=("Stratosphere", "Troposphere", "Ocean"),
        edges_src=(0, 1, 1, 2),
        edges_dst=(1, 2, 0, 1),
    )
    with pytest.raises(ValueError, match="edge-pair indices"):
        CarbonBoxModel(topo_reordered_4e, rev_2)


def test_to_fixed_jit_to_balanced_tying_overflow_and_chart_from_state() -> None:
    """Threads 4 & 5: jit-safe to_fixed(), unpacked _chart_from_state, and tie/overflow-safe to_balanced()."""
    from ticktack.cbm import _chart_from_state

    topo_asym = _asym_3box_topo()
    topo_sym = _sym_3box_topo()

    # Direct verification of unpacked _chart_from_state signature
    c_f = _chart_from_state(
        topo_asym, [94.0, 525.0, 3600.0], [47.0, 39.0, 84.0, 76.0, 8.0], "fixed"
    )
    assert isinstance(c_f, FixedChart)
    c_b = _chart_from_state(
        topo_asym, [94.0, 525.0, 3600.0], [47.0, 39.0, 84.0, 76.0, 8.0], "balanced"
    )
    assert isinstance(c_b, BalancedChart)

    # Verify to_fixed() under both eqx.filter_jit and jax.jit + autodiff across all CBM types
    models: list[CarbonBoxModel] = [
        load_preset("Guttler15", chart="fixed"),
        load_preset("Guttler15", chart="balanced"),
        load_preset("Miyake17", chart="open"),
        CarbonBoxModel(
            topo_sym, ReversibleChart(topo_sym, np.log([92.0, 520.0, 3100.0]), np.log([46.0, 62.0]))
        ),
        EffectiveCBM(K=3),
        SubspaceCBM(topo_asym, [-0.6, -2.5, -1.9, -3.7, -5.8], np.ones((5, 2)) * 0.15, 8.3),
    ]
    jit_to_fixed = eqx.filter_jit(lambda m: m.to_fixed())
    for m in models:
        m_fix = jit_to_fixed(m)
        assert type(m_fix) is CarbonBoxModel and isinstance(m_fix.chart, FixedChart)
        np.testing.assert_allclose(m_fix.matrix_A(), m.matrix_A(), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(
            m_fix.steady_state_d14c(), m.steady_state_d14c(), rtol=1e-12, atol=1e-10
        )

    # Raw jax.jit and eqx.filter_grad through to_fixed() on OpenChart & EffectiveCBM
    opn = load_preset("Miyake17", chart="open")
    raw_jit_d14c = jax.jit(lambda m: m.to_fixed().steady_state_d14c())(opn)
    np.testing.assert_allclose(raw_jit_d14c, opn.steady_state_d14c(), rtol=1e-12, atol=1e-12)
    eff = EffectiveCBM(K=3)
    g_via_fix = eqx.filter_grad(lambda m: jnp.sum(m.to_fixed().steady_state_d14c() ** 2))(eff)
    g_direct = eqx.filter_grad(lambda m: jnp.sum(m.steady_state_d14c() ** 2))(eff)
    np.testing.assert_allclose(
        g_via_fix.log_k_trop_to_sinks, g_direct.log_k_trop_to_sinks, rtol=1e-12
    )
    assert float(jnp.linalg.norm(g_via_fix.log_k_trop_to_sinks)) > 0.0

    # Thread 5: to_balanced() preserves tie_matrix_rows and avoids exp(800.0) overflow
    with pytest.warns(DeprecationWarning, match=r"future release.*chart="):
        b21_tied_kind = load_preset("Brehm21", kind="balanced", tie_symmetric_edges=True)
    for b21_tied in (
        load_preset("Brehm21", chart="balanced", tie_symmetric_edges=True),
        b21_tied_kind,
    ):
        assert b21_tied.log_rates_free.shape == (39,)
        assert b21_tied.tie_matrix_rows is not None
        b21_hi = b21_tied.set("log_total_mass", jnp.asarray(800.0, dtype=jnp.float64))
        proj = b21_hi.to_balanced()
        assert type(proj) is CarbonBoxModel and isinstance(proj.chart, BalancedChart)
        assert proj.tie_matrix_rows == b21_tied.tie_matrix_rows
        assert proj.log_rates_free.shape == (39,)
        assert float(proj.log_total_mass) == 800.0
        assert np.all(np.isfinite(np.asarray(proj.steady_state_d14c())))
        np.testing.assert_array_equal(proj.steady_state_d14c(), b21_tied.steady_state_d14c())

    # Single collapsed fallback in to_balanced() with explicit symmetric_edge_groups
    sym_fix = FixedCBM(topo_sym, [120.0, 120.0, 2400.0], [48.0, 48.0, 60.0, 60.0])
    sym_bal_tied = sym_fix.to_balanced(symmetric_edge_groups=[[0, 1]])
    assert sym_bal_tied.log_rates_free.shape == (3,)


def test_from_boxes_subclasses_finiteness_troposphere_and_duplicate_keys() -> None:
    """Threads 6, 7 & 8: subclass from_boxes, NaN/inf guards, troposphere=..., and duplicate keys."""
    masses_ok = {"Stratosphere": 94.0, "Troposphere": 525.0, "DeepOcean": 3600.0}
    fluxes_ok = [
        ("Stratosphere", "Troposphere", 47.0),
        ("Troposphere", "Stratosphere", 39.0),
        ("Troposphere", "DeepOcean", 84.0),
        ("DeepOcean", "Troposphere", 76.0),
        ("DeepOcean", "Stratosphere", 8.0),
    ]

    # Thread 6: calling from_boxes on *CBM subclasses returns concrete CarbonBoxModel without TypeError
    for sub_cls, chart_arg in [
        (FixedCBM, "fixed"),
        (BalancedCBM, "balanced"),
        (OpenCBM, "open"),
    ]:
        kw = {"sinks": {"DeepOcean": 2e-4}} if chart_arg == "open" else {}
        built = sub_cls.from_boxes(masses_ok, fluxes_ok, chart=chart_arg, **kw)  # type: ignore[arg-type]
        assert type(built) is CarbonBoxModel
    rev_sub = ReversibleCBM.from_boxes(
        {"Stratosphere": 90.0, "Troposphere": 510.0},
        [("Stratosphere", "Troposphere", 45.0), ("Troposphere", "Stratosphere", 45.0)],
        chart="reversible",
    )
    assert type(rev_sub) is CarbonBoxModel and isinstance(rev_sub.chart, ReversibleChart)

    # Thread 6: NaN / inf rejected in masses, fluxes, production, sinks, and decay_rate
    for nonfinite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            CarbonBoxModel.from_boxes(
                {"Troposphere": nonfinite, "Stratosphere": 90.0}, fluxes_ok[:2]
            )
        with pytest.raises(ValueError):
            CarbonBoxModel.from_boxes(
                {"Stratosphere": 90.0, "Troposphere": 510.0},
                [("Stratosphere", "Troposphere", nonfinite), ("Troposphere", "Stratosphere", 45.0)],
            )
        with pytest.raises(ValueError):
            CarbonBoxModel.from_boxes(masses_ok, fluxes_ok, production={"Troposphere": nonfinite})
        with pytest.raises(ValueError):
            CarbonBoxModel.from_boxes(masses_ok, fluxes_ok, production=[0.7, nonfinite, 0.3])
        with pytest.raises(ValueError):
            CarbonBoxModel.from_boxes(masses_ok, fluxes_ok, sinks={"DeepOcean": nonfinite})
        with pytest.raises(ValueError):
            CarbonBoxModel.from_boxes(masses_ok, fluxes_ok, decay_rate=nonfinite)

    # Thread 7: custom reservoir names without "trop" require troposphere=... and succeed when given
    custom_masses = {"UpperAir": 90.0, "Atmosphere": 510.0, "Abyss": 36000.0}
    custom_fluxes = [
        ("UpperAir", "Atmosphere", 45.0),
        ("Atmosphere", "UpperAir", 45.0),
        ("Atmosphere", "Abyss", 60.0),
        ("Abyss", "Atmosphere", 60.0),
    ]
    with pytest.raises(ValueError, match="troposphere"):
        CarbonBoxModel.from_boxes(custom_masses, custom_fluxes, chart="balanced")

    cbm_atm = CarbonBoxModel.from_boxes(
        custom_masses, custom_fluxes, troposphere="Atmosphere", chart="balanced"
    )
    assert cbm_atm.topology.trop_box_indices == (1,)
    assert float(cbm_atm.steady_state_d14c()[1]) == pytest.approx(0.0, abs=1e-12)

    # Hemispheric custom names with troposphere="Atmosphere"
    cbm_hemi_atm = CarbonBoxModel.from_boxes(
        masses={("Atmosphere", "south"): 255.0, ("Atmosphere", "north"): 255.0},
        fluxes=[
            (("Atmosphere", "south"), ("Atmosphere", "north"), 65.0),
            (("Atmosphere", "north"), ("Atmosphere", "south"), 65.0),
        ],
        troposphere="Atmosphere",
        chart="balanced",
    )
    assert cbm_hemi_atm.topology.trop_box_indices == (0, 1)

    # Thread 8: duplicate normalized reservoir keys rejected in named vectors
    with pytest.raises(ValueError, match="Duplicate"):
        CarbonBoxModel.from_boxes(
            masses_ok, fluxes_ok, production={"Troposphere": 0.3, "troposphere": 0.7}
        )
    with pytest.raises(ValueError, match="Duplicate"):
        CarbonBoxModel.from_boxes(
            masses_ok, fluxes_ok, sinks={"DeepOcean": 1e-4, " DeepOcean ": 2e-4}
        )
    with pytest.raises(ValueError, match="Duplicate"):
        CarbonBoxModel.from_boxes(
            masses={("Troposphere", "south"): 250.0, ("Troposphere", "north"): 250.0},
            fluxes=[
                (("Troposphere", "south"), ("Troposphere", "north"), 70.0),
                (("Troposphere", "north"), ("Troposphere", "south"), 70.0),
            ],
            production={("Troposphere", "north"): 0.4, ("Troposphere", "nh"): 0.6},
        )


def test_reversible_scale_gauge_docstrings_and_getattr_leafwrapper_guard() -> None:
    """Threads 7, 9 & 10: unit/gauge docstrings, ReversibleChart 1D gauge, and _LeafWrapper(None) guard."""
    for obj in (
        CarbonBoxModel.from_boxes,
        CBMChart,
        FixedChart,
        BalancedChart,
        ReversibleChart,
        OpenChart,
        EffectiveChart,
        SubspaceChart,
    ):
        doc = obj.__doc__ or ""
        assert "Parameters" in doc or "Attributes" in doc
        assert "yr^-1" in doc and "GtC" in doc
    assert "scale" in (ReversibleChart.__doc__ or "")
    assert "include_masses=False" in (ReversibleChart.param_specs.__doc__ or "")

    # Thread 9: verify exact 1D global scale gauge (1_n, 1_m) invariance on ReversibleChart
    topo_sym = _sym_3box_topo()
    rev0 = CarbonBoxModel(
        topo_sym,
        ReversibleChart(
            topo_sym, np.log([91.0, 523.0, 3150.0]), np.log([46.5, 63.0]), prod_weights=(0.71, 0.29)
        ),
    )
    shift = 1.73
    rev_scaled = rev0.set("log_masses", rev0.log_masses + shift).set(
        "log_sym_fluxes", rev_scaled_flux := rev0.log_sym_fluxes + shift
    )
    del rev_scaled_flux
    np.testing.assert_allclose(rev_scaled.edge_rates(), rev0.edge_rates(), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(rev_scaled.matrix_A(), rev0.matrix_A(), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(
        rev_scaled.relative_reservoir_masses(),
        rev0.relative_reservoir_masses(),
        rtol=1e-14,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        rev_scaled.steady_state_d14c(), rev0.steady_state_d14c(), rtol=1e-12, atol=1e-12
    )

    # Thread 10: _LeafWrapper(None) inside eqx.tree_at / zodiax .set() on both chart-backed and chartless subclasses
    class _ChartlessCBM(CarbonBoxModel):
        theta: jax.Array

        def __init__(self) -> None:
            self.topology = topo_sym
            self.decay_rate = 1.2e-4
            self.theta = jnp.asarray(1.5, dtype=jnp.float64)

    eff = EffectiveCBM(K=3)
    sub = SubspaceCBM(_asym_3box_topo(), [-0.6, -2.5, -1.9, -3.7, -5.8], np.ones((5, 2)) * 0.2, 8.3)
    bare_dyn = _ChartlessCBM()
    eff2 = eff.set("log_k_strat_to_trop", jnp.asarray(-0.55, dtype=jnp.float64))
    sub2 = sub.set("alpha", jnp.array([0.15, -0.25], dtype=jnp.float64))
    assert float(eff2.log_k_strat_to_trop) == pytest.approx(-0.55)
    np.testing.assert_allclose(sub2.alpha, [0.15, -0.25])

    for target_obj, target_fn, repl in [
        (eff, lambda m: m.log_k_strat_to_trop, jnp.asarray(-0.5)),
        (sub, lambda m: m.alpha, jnp.zeros((2,))),
        (bare_dyn, lambda m: m.theta, jnp.asarray(2.0)),
    ]:
        assert eqx.tree_at(target_fn, target_obj, repl) is not None
        with pytest.raises(AttributeError, match="leaf"):
            eqx.tree_at(lambda m: m.leaf, target_obj, repl)


def test_effective_param_specs_jit_open_sink_guards_and_fixed_validation() -> None:
    """Verify EffectiveCBM.param_specs, SubspaceCBM kwargs, jit to_balanced sink rejection, and FixedChart guards."""
    topo_asym = _asym_3box_topo()
    masses = [94.0, 525.0, 3600.0]
    fluxes = [47.0, 39.0, 84.0, 76.0, 8.0]
    spike = MiyakeSpike(774.5, 0.3, 6.2)

    # 1. EffectiveCBM.param_specs covers all 2K - 2 (or 2K - 1) leaves and round-trips ParameterSpace
    for eff_case, expected_dim in [
        (EffectiveCBM(K=2), 2),
        (EffectiveCBM(K=3), 4),
        (EffectiveCBM(K=4), 6),
        (EffectiveCBM(K=3, deep_sink_rate=0.015), 5),
    ]:
        with pytest.raises(ValueError, match="prior_sd"):
            eff_case.param_specs()
        rm = RadiocarbonModel(eff_case, SteadyProduction(1.76) + spike)
        ps = ParameterSpace(rm, list(eff_case.param_specs(prior_sd=0.35)))
        assert ps.n_params == expected_dim
        u0 = ps.unconstrain(rm)
        u_pert = u0 + jnp.linspace(0.08, -0.14, ps.n_params, dtype=jnp.float64)
        np.testing.assert_allclose(ps.unconstrain(ps.constrain(u_pert)), u_pert, rtol=1e-13, atol=1e-14)

    eff_closed = EffectiveCBM(K=3, deep_sink_rate=0.0)
    assert len(eff_closed.param_specs(prior_sd=0.35)) == 4
    with pytest.raises(ValueError, match="deep_sink_rate=0.0"):
        eff_closed.param_specs(prior_sd=0.35, sink_sd=0.35)

    # SubspaceCBM rejects unexpected kwargs; custom chartless subclass with leaves raises NotImplementedError
    sub = SubspaceCBM(topo_asym, [-0.6, -2.5, -1.9, -3.7, -5.8], np.ones((5, 2)) * 0.2, 8.3)
    with pytest.raises(TypeError, match="unexpected keyword"):
        sub.param_specs(bogus_kwarg=0.35)

    class _CustomDynamicCBM(CarbonBoxModel):
        theta: jax.Array

        def __init__(self, topology: Topology) -> None:
            self.topology = topology
            self.decay_rate = 1.2e-4
            self.theta = jnp.array([1.0, 2.0], dtype=jnp.float64)

    with pytest.raises(NotImplementedError, match="param_specs"):
        _CustomDynamicCBM(topo_asym).param_specs(prior_sd=0.35)

    # 2. to_balanced() rejects OpenChart, OpenCBM, and calibrated EffectiveCBM under eqx.filter_jit / jax.jit
    with pytest.warns(DeprecationWarning, match=r"future release.*chart="):
        miyake_open_kind = load_preset("Miyake17", kind="open")
    for open_model in (
        load_preset("Miyake17", chart="open"),
        miyake_open_kind,
        EffectiveCBM(K=3),
    ):
        with pytest.raises(ValueError, match="positive sinks"):
            eqx.filter_jit(lambda m: m.to_balanced())(open_model)
        with pytest.raises(ValueError, match="positive sinks"):
            jax.jit(lambda m: m.to_balanced().matrix_A())(open_model)

    # OpenChart / OpenCBM rejects positive sinks outside explicit open_box_indices
    with pytest.raises(ValueError, match="outside explicit open_box_indices"):
        OpenChart.from_masses_and_fluxes(
            topo_asym, masses, fluxes, [0.0, 1e-3, 2.5e-4], open_box_indices=(2,)
        )

    # 3. FixedChart / FixedCBM rejects non-positive/non-finite masses and negative/non-finite fluxes & sinks
    for bad_m in ([0.0, 525.0, 3600.0], [-10.0, 525.0, 3600.0], [float("nan"), 525.0, 3600.0]):
        with pytest.raises(ValueError, match="masses"):
            FixedChart(topo_asym, bad_m, fluxes)
    for bad_f in ([-1.0, 39.0, 84.0, 76.0, 8.0], [float("inf"), 39.0, 84.0, 76.0, 8.0]):
        with pytest.raises(ValueError, match="edge_fluxes"):
            FixedChart(topo_asym, masses, bad_f)
    for bad_s in ([0.0, -1e-4, 0.0], [0.0, float("nan"), 0.0]):
        with pytest.raises(ValueError, match="sink_rates"):
            FixedChart(topo_asym, masses, fluxes, sink_rates=bad_s)
    # Zero edge_fluxes / sink_rates remain valid on FixedChart
    assert FixedChart(topo_asym, masses, [0.0, 39.0, 84.0, 76.0, 8.0], sink_rates=[0.0, 0.0, 0.0]) is not None


def test_flag_descriptors_jit_to_balanced_guards_non_identity_prod_and_open_from_boxes() -> None:
    """Verify non-data flag descriptors, jit to_balanced/inversion guards, permuted prod_box_indices, and open from_boxes."""

    # 1. Thread PRRT_kwDOFwVIdc68J9m6: static eqx.field subclasses can set is_detailed_balance / is_subspace
    class _StaticFlagCBM(CarbonBoxModel):
        log_masses: jax.Array
        is_detailed_balance: bool = eqx.field(static=True)
        is_subspace: bool = eqx.field(static=True)

        def __init__(self, *, is_detailed_balance: bool, is_subspace: bool = False) -> None:
            self.topology = _sym_3box_topo()
            self.decay_rate = 1.2e-4
            self.log_masses = jnp.log(jnp.array([90.0, 510.0, 3200.0], dtype=jnp.float64))
            self.is_detailed_balance = bool(is_detailed_balance)
            self.is_subspace = bool(is_subspace)

        def reservoir_masses(self) -> jax.Array:
            return jnp.exp(self.log_masses)

    m_true = _StaticFlagCBM(is_detailed_balance=True, is_subspace=True)
    m_false = _StaticFlagCBM(is_detailed_balance=False, is_subspace=False)
    assert m_true.is_detailed_balance is True and m_true.is_subspace is True
    assert m_false.is_detailed_balance is False and m_false.is_subspace is False
    # Round-trip through Equinox PyTree flatten/unflatten and filter_jit
    m_rt = eqx.filter_jit(lambda m: m)(m_true)
    assert m_rt.is_detailed_balance is True and m_rt.is_subspace is True

    class _OptOutRev(ReversibleCBM):
        @property
        def is_detailed_balance(self) -> bool:
            return False

    opt_out = _OptOutRev(_sym_3box_topo(), np.log([90.0, 510.0, 3200.0]), np.log([45.0, 60.0]))
    assert opt_out.is_detailed_balance is False

    # 2. Thread PRRT_kwDOFwVIdc68J9nC: no silent sink drop, Kirchhoff bypass, or tying bypass under jit
    topo_asym = _asym_3box_topo()
    for traced_open in (
        load_preset("Miyake17", chart="fixed"),
        EffectiveCBM(K=3, deep_sink_rate=0.015),
        FixedCBM(topo_asym, [94.0, 525.0, 3600.0], [47.0, 35.0, 84.0, 76.0, 8.0]),
    ):
        with pytest.raises(ValueError, match="traced|positive sinks|concrete"):
            eqx.filter_jit(lambda m: m.to_balanced())(traced_open)
        with pytest.raises(ValueError, match="traced|positive sinks|concrete"):
            jax.jit(lambda m: m.to_balanced().matrix_A())(traced_open)

    with pytest.raises(ValueError, match="concrete"):
        jax.jit(
            lambda flx: BalancedChart.from_masses_and_fluxes(
                topo_asym, [94.0, 525.0, 3600.0], flx, symmetric_edge_groups=[[0, 1]]
            )
        )(jnp.array([47.0, 39.0, 84.0, 76.0, 8.0], dtype=jnp.float64))

    # Structurally closed ReversibleChart / BalancedChart / SubspaceCBM remain jit-safe for untied to_balanced()
    rev_base = CarbonBoxModel(
        _sym_3box_topo(),
        ReversibleChart(_sym_3box_topo(), np.log([90.0, 510.0, 3200.0]), np.log([45.0, 60.0])),
    )
    rev_hi = CarbonBoxModel(
        _sym_3box_topo(),
        ReversibleChart(
            _sym_3box_topo(), np.log([90.0, 510.0, 3200.0]) + 790.0, np.log([45.0, 60.0]) + 790.0
        ),
    )
    rev_to_bal = eqx.filter_jit(lambda m: m.to_balanced())(rev_hi)
    assert isinstance(rev_to_bal.chart, BalancedChart)
    np.testing.assert_allclose(rev_to_bal.matrix_A(), rev_base.matrix_A(), rtol=1e-13, atol=1e-15)
    assert np.all(np.isfinite(np.asarray(rev_to_bal.steady_state_d14c())))

    # 3. Thread PRRT_kwDOFwVIdc68J9nN: non-identity prod_box_indices with len == n_boxes is idempotent
    topo_perm = Topology(
        ("Troposphere", "Stratosphere"),
        edges_src=(0, 1),
        edges_dst=(1, 0),
        prod_box_indices=(1, 0),
        trop_box_indices=(0,),
    )
    expected_b = np.array([0.27, 0.73], dtype=np.float64)
    perm_models: list[CarbonBoxModel] = [
        CarbonBoxModel(
            topo_perm, FixedChart(topo_perm, [510.0, 90.0], [45.0, 45.0], prod_weights=(0.27, 0.73))
        ),
        CarbonBoxModel(
            topo_perm, BalancedChart(topo_perm, [-2.4, -0.7], 6.4, prod_weights=(0.27, 0.73))
        ),
        CarbonBoxModel(
            topo_perm,
            ReversibleChart(
                topo_perm, np.log([510.0, 90.0]), np.log([45.0]), prod_weights=(0.27, 0.73)
            ),
        ),
        SubspaceCBM(
            topo_perm, [-2.4, -0.7], np.array([[0.1], [0.2]]), 6.4, prod_weights=(0.27, 0.73)
        ),
    ]
    for pm in perm_models:
        assert pm.prod_weights == pytest.approx((0.73, 0.27))
        np.testing.assert_allclose(pm.production_vector(), expected_b, rtol=1e-14)
        np.testing.assert_allclose(pm.to_fixed().production_vector(), expected_b, rtol=1e-14)
        np.testing.assert_allclose(pm.to_balanced().production_vector(), expected_b, rtol=1e-14)
    np.testing.assert_allclose(
        perm_models[-1].to_balanced_cbm().production_vector(), expected_b, rtol=1e-14
    )  # type: ignore[union-attr]

    # 4. Thread PRRT_kwDOFwVIdc68J9nS: from_boxes(..., chart="open") without positive sinks names sinks
    masses_ok = {"Stratosphere": 94.0, "Troposphere": 525.0, "DeepOcean": 3600.0}
    fluxes_ok = [
        ("Stratosphere", "Troposphere", 47.0),
        ("Troposphere", "Stratosphere", 39.0),
        ("Troposphere", "DeepOcean", 84.0),
        ("DeepOcean", "Troposphere", 76.0),
        ("DeepOcean", "Stratosphere", 8.0),
    ]
    with pytest.raises(ValueError, match="sinks"):
        CarbonBoxModel.from_boxes(masses_ok, fluxes_ok, chart="open")
    with pytest.raises(ValueError, match="sinks"):
        CarbonBoxModel.from_boxes(masses_ok, fluxes_ok, sinks={"DeepOcean": 0.0}, chart="open")

    # 5. Round-3 & Round-4 threads: .set("log_total_mass", 9.5) coerces Python float to float64 Array,
    # while raw Python float via eqx.tree_at stays guarded in _validate_topology & active_parameter_mask.
    cbm_bal_base = load_preset("Guttler15", chart="balanced")
    cbm_bal_float = cbm_bal_base.set("log_total_mass", 9.5)
    assert isinstance(cbm_bal_float.log_total_mass, jax.Array)
    assert cbm_bal_float.log_total_mass.dtype == jnp.float64
    assert isinstance(cbm_bal_float.to_balanced().chart, BalancedChart)
    assert isinstance(cbm_bal_float.with_chart(cbm_bal_float.chart).chart, BalancedChart)
    assert cbm_bal_float.active_parameter_mask().shape == (25,)
    assert list(cbm_bal_float.active_parameter_mask()) == [True] * 24 + [False]

    cbm_raw_float = eqx.tree_at(lambda c: c.chart.log_total_mass, cbm_bal_base, 9.5)
    assert cbm_raw_float.active_parameter_mask().shape == (24,)
    assert bool(np.all(cbm_raw_float.active_parameter_mask()))

    solver = ExactLinearSolver()
    t_s = jnp.arange(770.0, 776.0, dtype=jnp.float64) + 0.3
    t_e = t_s + 0.4
    spec_float = cbm_fisher_spectrum(
        lambda c: solver.predict_d14c(
            c, SteadyProduction(1.76) + MiyakeSpike(774.5, 0.3, 6.2), t_s, t_e, box_indices=1
        ),
        cbm_raw_float,
        jnp.full(t_s.shape, 1.5, dtype=jnp.float64),
        prior_cbm_sd=0.35,
    )
    assert spec_float.active_mask.shape == (24,)

    # 0-edge 1-box BalancedChart with raw Python float log_total_mass returns empty mask cleanly
    topo_1box = Topology(("Troposphere",), (), (), prod_box_indices=(0,), trop_box_indices=(0,))
    cbm_1box_raw = eqx.tree_at(
        lambda c: c.chart.log_total_mass,
        CarbonBoxModel(topo_1box, BalancedChart(topo_1box, [], 6.2)),
        6.5,
    )
    assert cbm_1box_raw.with_chart(cbm_1box_raw.chart).active_parameter_mask().shape == (0,)
    assert SubspaceCBM.from_fisher.__annotations__["base_cbm"] == "CarbonBoxModel"


def test_claude_gate5_exact_box_matching_default_prod_kirchhoff_msg_and_kind_deprecation() -> None:
    """Verify Claude Gate 5 fixes: exact trop/strat matching, 70/30 default prod, Kirchhoff wording, and kind= deprecation."""
    import warnings

    # 1. Exact normalized whole-name matching excludes "Tropical Surface Ocean" and "Stratified Ocean"
    cbm_ocean = CarbonBoxModel.from_boxes(
        masses={
            "Stratosphere": 90.0,
            "Troposphere": 510.0,
            "Tropical Surface Ocean": 800.0,
            "Stratified Ocean": 3500.0,
        },
        fluxes=[
            ("Stratosphere", "Troposphere", 45.0),
            ("Troposphere", "Stratosphere", 45.0),
            ("Troposphere", "Tropical Surface Ocean", 60.0),
            ("Tropical Surface Ocean", "Troposphere", 60.0),
            ("Tropical Surface Ocean", "Stratified Ocean", 40.0),
            ("Stratified Ocean", "Tropical Surface Ocean", 40.0),
        ],
        chart="balanced",
    )
    assert cbm_ocean.topology.trop_box_indices == (1,)
    assert cbm_ocean.topology.prod_box_indices == (0, 1)
    np.testing.assert_allclose(cbm_ocean.production_vector(), [0.70, 0.30, 0.0, 0.0], rtol=1e-14)
    d14c_ss = np.asarray(cbm_ocean.steady_state_d14c(), dtype=np.float64)
    assert d14c_ss[1] == pytest.approx(0.0, abs=1e-12)
    assert d14c_ss[2] < -1.0  # Tropical Surface Ocean is depleted, not merged into R_ref

    # Without an exact troposphere name, "Tropical Surface Ocean" must not match
    with pytest.raises(ValueError, match="troposphere"):
        CarbonBoxModel.from_boxes(
            masses={"Tropical Surface Ocean": 800.0, "Stratified Ocean": 3500.0},
            fluxes=[
                ("Tropical Surface Ocean", "Stratified Ocean", 40.0),
                ("Stratified Ocean", "Tropical Surface Ocean", 40.0),
            ],
            chart="balanced",
        )

    # Ambiguous single-globe troposphere names or mismatched strat/trop counts must raise ValueError
    with pytest.raises(ValueError, match="Ambiguous.*troposphere"):
        CarbonBoxModel.from_boxes(
            masses={"Troposphere": 255.0, "Trop": 255.0, "Ocean": 3500.0},
            fluxes=[
                ("Troposphere", "Trop", 50.0),
                ("Trop", "Troposphere", 50.0),
                ("Troposphere", "Ocean", 40.0),
                ("Ocean", "Troposphere", 40.0),
            ],
            chart="balanced",
        )
    with pytest.raises(ValueError, match="production="):
        CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 45.0, "Strat": 45.0, "Troposphere": 510.0},
            fluxes=[
                ("Stratosphere", "Troposphere", 22.0),
                ("Troposphere", "Stratosphere", 22.0),
                ("Strat", "Troposphere", 22.0),
                ("Troposphere", "Strat", 22.0),
            ],
            chart="balanced",
        )

    # Hemispheric default production assigns 70% strat / 30% trop split evenly across hemispheres
    cbm_hemi = CarbonBoxModel.from_boxes(
        masses={
            ("Stratosphere", "south"): 45.0,
            ("Troposphere", "south"): 250.0,
            ("Stratosphere", "north"): 45.0,
            ("Troposphere", "north"): 250.0,
        },
        fluxes=[
            (("Stratosphere", "south"), ("Troposphere", "south"), 22.0),
            (("Troposphere", "south"), ("Stratosphere", "south"), 22.0),
            (("Troposphere", "south"), ("Troposphere", "north"), 70.0),
            (("Troposphere", "north"), ("Troposphere", "south"), 70.0),
            (("Stratosphere", "north"), ("Troposphere", "north"), 22.0),
            (("Troposphere", "north"), ("Stratosphere", "north"), 22.0),
        ],
        chart="balanced",
    )
    np.testing.assert_allclose(cbm_hemi.production_vector(), [0.35, 0.15, 0.35, 0.15], rtol=1e-14)

    # 2. Kirchhoff imbalance ValueError recommends chart='fixed' and quotes rtol=1e-6, atol=1e-9
    with pytest.raises(ValueError, match=r"rtol=1e-6.*chart='fixed'"):
        CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 90.0, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Troposphere", 45.0), ("Troposphere", "Stratosphere", 41.0)],
            chart="balanced",
        )

    # 3. load_preset(..., kind=...) emits DeprecationWarning; chart=... and default do not
    with pytest.warns(DeprecationWarning, match=r"future release.*chart="):
        _ = load_preset("Guttler15", kind="balanced")
    with pytest.warns(DeprecationWarning, match=r"future release.*chart="):
        _ = load_preset("Guttler15", "fixed")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        _ = load_preset("Guttler15", chart="balanced")
        _ = load_preset("Guttler15")
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    # 4. 0D scalar and 2D prod_weights rejected cleanly by CBMChart._validate_topology
    class _BadShapePWChart(CBMChart):
        prod_weights: jax.Array

        def __init__(self, pw: jax.Array) -> None:
            self.prod_weights = pw

    topo_sym = _sym_3box_topo()
    for bad_pw in (jnp.asarray(1.0), jnp.ones((2, 2), dtype=jnp.float64)):
        with pytest.raises(ValueError, match="prod_weights shape"):
            CarbonBoxModel(topo_sym, _BadShapePWChart(bad_pw))

    # 5. Hemispheric default production rejects mismatched hemispheres & NH/SH string prefixes
    with pytest.raises(ValueError, match="production="):
        CarbonBoxModel.from_boxes(
            masses={
                ("Stratosphere", "north"): 45.0,
                ("Strat", "north"): 45.0,
                ("Upper Air", "south"): 45.0,
                ("Troposphere", "north"): 250.0,
                ("Troposphere", "south"): 250.0,
            },
            fluxes=[
                (("Stratosphere", "north"), ("Troposphere", "north"), 22.0),
                (("Troposphere", "north"), ("Stratosphere", "north"), 22.0),
                (("Strat", "north"), ("Troposphere", "north"), 22.0),
                (("Troposphere", "north"), ("Strat", "north"), 22.0),
                (("Upper Air", "south"), ("Troposphere", "south"), 22.0),
                (("Troposphere", "south"), ("Upper Air", "south"), 22.0),
                (("Troposphere", "north"), ("Troposphere", "south"), 70.0),
                (("Troposphere", "south"), ("Troposphere", "north"), 70.0),
            ],
            chart="balanced",
        )
    with pytest.raises(ValueError, match="production="):
        CarbonBoxModel.from_boxes(
            masses={("Stratosphere", "north"): 45.0, ("Surface Air", "south"): 250.0},
            fluxes=[
                (("Stratosphere", "north"), ("Surface Air", "south"), 22.0),
                (("Surface Air", "south"), ("Stratosphere", "north"), 22.0),
            ],
            troposphere=("Surface Air", "south"),
            chart="balanced",
        )
    with pytest.raises(ValueError, match=r"2-tuple keys"):
        CarbonBoxModel.from_boxes(
            masses={
                "NH Stratosphere": 45.0,
                "NH Troposphere": 250.0,
                "SH Stratosphere": 45.0,
                "SH Troposphere": 250.0,
            },
            fluxes=[
                ("NH Stratosphere", "NH Troposphere", 22.0),
                ("NH Troposphere", "NH Stratosphere", 22.0),
                ("NH Troposphere", "SH Troposphere", 70.0),
                ("SH Troposphere", "NH Troposphere", 70.0),
                ("SH Stratosphere", "SH Troposphere", 22.0),
                ("SH Troposphere", "SH Stratosphere", 22.0),
            ],
            chart="balanced",
        )
    with pytest.raises(ValueError, match=r"2-tuple keys"):
        CarbonBoxModel.from_boxes(
            masses={("NH_Troposphere", "south"): 250.0, ("Troposphere", "north"): 250.0},
            fluxes=[
                (("NH_Troposphere", "south"), ("Troposphere", "north"), 70.0),
                (("Troposphere", "north"), ("NH_Troposphere", "south"), 70.0),
            ],
            chart="balanced",
        )


def test_topology_mammillary_one_box_and_effective_chart_invariants() -> None:
    """Decision 5.4 Part 2: Topology.{mammillary, one_box}, CarbonBoxModel.{effective, one_box, from_flux_matrix}, and EffectiveChart."""
    import warnings

    with pytest.raises(ValueError, match="K >= 2"):
        Topology.mammillary(1)
    with pytest.raises(ValueError, match="non-empty"):
        Topology.one_box("   ")

    t_mam4 = Topology.mammillary(4)
    assert t_mam4.box_names == ("Stratosphere", "Troposphere", "Sink_1", "Sink_2")
    assert t_mam4.edges_src == (0, 1, 1, 2, 1, 3)
    assert t_mam4.edges_dst == (1, 0, 2, 1, 3, 1)

    # 1-box constructors & ParameterSpace round-trip
    c1_open = CarbonBoxModel.one_box(mass=512.0, sink_rate=0.091, name="Atmosphere", chart="open")
    assert type(c1_open) is CarbonBoxModel and isinstance(c1_open.chart, OpenChart)
    assert c1_open.topology.box_names == ("Atmosphere",)
    assert float(c1_open.reservoir_masses()[0]) == pytest.approx(512.0, rel=1e-14)
    assert float(c1_open.sink_rates()[0]) == pytest.approx(0.091, rel=1e-14)
    assert float(c1_open.steady_state_d14c()[0]) == pytest.approx(0.0, abs=1e-13)
    rm1 = RadiocarbonModel(c1_open, SteadyProduction(1.78))
    ps1 = ParameterSpace(rm1, list(c1_open.param_specs(prior_sd=0.4)))
    assert ps1.n_params == 1
    np.testing.assert_allclose(ps1.unconstrain(rm1), [math.log(0.091)], rtol=1e-14)

    c1_fix = CarbonBoxModel.one_box(mass=512.0, sink_rate=0.0, chart="fixed")
    assert isinstance(c1_fix.chart, FixedChart) and c1_fix.param_specs() == ()
    with pytest.raises(ValueError, match="mass"):
        CarbonBoxModel.one_box(mass=0.0)
    with pytest.raises(ValueError, match="sink_rate"):
        CarbonBoxModel.one_box(mass=500.0, sink_rate=0.0, chart="open")
    with pytest.raises(ValueError, match="sink_rate"):
        CarbonBoxModel.one_box(mass=500.0, sink_rate=-0.1, chart="fixed")
    with pytest.raises(ValueError, match="chart"):
        CarbonBoxModel.one_box(chart="balanced")  # type: ignore[arg-type]

    # CarbonBoxModel.from_flux_matrix parity with FixedCBM.from_flux_matrix
    f_mat = np.array([[0.0, 45.0, 0.0], [45.0, 0.0, 60.0], [0.0, 60.0, 0.0]])
    cbm_fm = CarbonBoxModel.from_flux_matrix(
        ["Stratosphere", "Troposphere", "Ocean"], [90.0, 510.0, 3200.0], f_mat
    )
    fcbm_fm = FixedCBM.from_flux_matrix(
        ["Stratosphere", "Troposphere", "Ocean"], [90.0, 510.0, 3200.0], f_mat
    )
    assert type(cbm_fm) is CarbonBoxModel and isinstance(cbm_fm.chart, FixedChart)
    np.testing.assert_allclose(cbm_fm.matrix_A(), fcbm_fm.matrix_A(), rtol=0.0, atol=0.0)

    # EffectiveChart rejected on non-mammillary topology
    with pytest.raises(ValueError, match="mammillary"):
        CarbonBoxModel(_asym_3box_topo(), EffectiveChart(K=3))

    # EffectiveChart at generic asymmetric non-nominal inputs (K=2, 3, 4)
    for K, kup, tau_p in [
        (2, None, None),
        (3, [-1.42], [2.17]),
        (4, [-1.31, -2.08], [1.93, 0.87]),
    ]:
        cbm_e = CarbonBoxModel.effective(
            K=K,
            eta_strat=0.63,
            trop_mass=518.4,
            target_r_ref=1.287,
            q_std=1.81,
            log_k_strat_to_trop=-0.61,
            log_k_trop_to_strat=-2.39,
            log_k_trop_to_sinks=kup,
            sink_tau_params=tau_p,
        )
        assert type(cbm_e) is CarbonBoxModel and isinstance(cbm_e.chart, EffectiveChart)
        assert cbm_e.is_detailed_balance is True and cbm_e.is_subspace is False
        assert cbm_e.n_parameters == 2 * K - 2
        assert float(jnp.max(jnp.abs(cbm_e.kirchhoff_residual()))) < 1e-13

        # Detailed balance M_i k_{i->j} == M_j k_{j->i}: M^{-1/2} K M^{1/2} is symmetric
        m_vec = np.asarray(cbm_e.reservoir_masses())
        sym_k = np.diag(m_vec**-0.5) @ np.asarray(cbm_e.rate_matrix_K()) @ np.diag(m_vec**0.5)
        np.testing.assert_allclose(sym_k, sym_k.T, rtol=1e-13, atol=1e-14)
        eigvals = np.linalg.eigvals(np.asarray(cbm_e.matrix_A()))
        np.testing.assert_allclose(eigvals.imag, 0.0, atol=1e-13)
        assert np.all(eigvals.real < 0.0)

        # R_ref calibration & steady_state_d14c[1] == 0
        assert float(cbm_e.reference_specific_activity(q_std=1.81)) == pytest.approx(1.287, rel=1e-12)
        assert float(cbm_e.steady_state_d14c(q_std=1.81)[1]) == pytest.approx(0.0, abs=1e-12)
        if K > 3:
            assert np.all(np.diff(np.asarray(cbm_e.sink_timescales())) > 0.0)

        # Prior centring: center="nominal" retains pre-fit constructor values after .set(), while center="current" tracks current leaves
        shifted = cbm_e.set("log_k_strat_to_trop", jnp.asarray(-0.22, dtype=jnp.float64))
        sp_nom = shifted.param_specs(prior_sd=0.35, tau_sd=0.55, center="nominal")
        sp_cur = shifted.param_specs(prior_sd=0.35, tau_sd=0.55, center="current")
        assert float(sp_nom[0].prior_mean) == pytest.approx(-0.61, rel=1e-14)
        assert float(sp_cur[0].prior_mean) == pytest.approx(-0.22, rel=1e-14)
        def_shifted = CarbonBoxModel.effective(K=K).set(
            "log_k_strat_to_trop", jnp.asarray(-0.22, dtype=jnp.float64)
        )
        assert float(def_shifted.param_specs(prior_sd=0.35)[0].prior_mean) == pytest.approx(
            math.log(45.0 / 88.5), rel=1e-14
        )
        with pytest.raises(ValueError, match="center"):
            cbm_e.param_specs(prior_sd=0.35, center="bogus")

        # Concrete (q_std, alpha_unit) mismatch emits UserWarning; matching q_std does not
        with pytest.warns(UserWarning, match="calibrated"):
            _ = cbm_e.steady_state_c14(q_std=2.35)
        with pytest.warns(UserWarning, match="calibrated"):
            _ = cbm_e.to_subspace(n_modes=1).reference_specific_activity(q_std=2.35)
        with warnings.catch_warnings(record=True) as clean_w:
            warnings.simplefilter("always")
            _ = cbm_e.steady_state_c14(q_std=1.81)
        assert not [w for w in clean_w if issubclass(w.category, UserWarning)]

        # eqx.filter_grad vs central finite differences across interior and softplus barrier regimes
        w_vec = jnp.linspace(1.15, -0.75, K, dtype=jnp.float64)

        def _obj_eff(m: CarbonBoxModel) -> jax.Array:
            return jnp.sum(w_vec * m.steady_state_d14c(q_std=1.81)) + 0.03 * jnp.sum(m.reservoir_masses())

        barrier_m = (
            cbm_e.set("log_k_trop_to_sinks", jnp.full((K - 2,), -9.5, dtype=jnp.float64))
            if K > 2
            else cbm_e.set("log_k_trop_to_strat", jnp.asarray(4.0, dtype=jnp.float64))
        )
        with pytest.warns(UserWarning, match="feasibility barrier"):
            _ = barrier_m.reference_specific_activity(q_std=1.81)
        for test_m in (cbm_e, barrier_m):
            g_ad = eqx.filter_grad(_obj_eff)(test_m)
            dyn, stat = eqx.partition(test_m, eqx.is_inexact_array)
            lvs, tdef = jax.tree_util.tree_flatten(dyn)
            glvs = jax.tree_util.tree_leaves(eqx.filter(g_ad, eqx.is_inexact_array))
            eps = 1e-6
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for idx, (lv, ga) in enumerate(zip(lvs, glvs)):
                    fl = np.asarray(lv, dtype=np.float64).reshape(-1)
                    fd = np.empty_like(fl)
                    for j in range(fl.size):
                        vp, vm = fl.copy(), fl.copy()
                        vp[j] += eps
                        vm[j] -= eps
                        lp, lm = list(lvs), list(lvs)
                        lp[idx] = jnp.asarray(vp.reshape(lv.shape), dtype=jnp.float64)
                        lm[idx] = jnp.asarray(vm.reshape(lv.shape), dtype=jnp.float64)
                        fp = float(_obj_eff(eqx.combine(tdef.unflatten(lp), stat)))
                        fm = float(_obj_eff(eqx.combine(tdef.unflatten(lm), stat)))
                        fd[j] = (fp - fm) / (2.0 * eps)
                    np.testing.assert_allclose(np.asarray(ga).reshape(-1), fd, rtol=1e-5, atol=1e-6)


def test_universal_subspace_chart_partition_projection_and_linearized_dct() -> None:
    """Decision 5.4 Part 2: universal SubspaceChart, zero Equinox warnings, m=0 freeze, and LinearizedDCTOperator."""
    import warnings
    from ticktack.data import TreeRingSeries
    from ticktack.fields import build_linearized_dct_operator

    topo_sym = _sym_3box_topo()
    solver = ExactLinearSolver()
    t_s = jnp.arange(772.0, 779.0, dtype=jnp.float64) + 0.25
    t_e = t_s + 0.45
    sigma = jnp.full(t_s.shape, 1.3, dtype=jnp.float64)
    prod = SteadyProduction(1.78) + MiyakeSpike(774.6, 0.25, 6.5, profile="boxcar")

    base_models = [
        load_preset("Guttler15", chart="balanced"),
        load_preset("Brehm21", chart="balanced", tie_symmetric_edges=True),
        load_preset("Miyake17", chart="open"),
        CarbonBoxModel(
            topo_sym, ReversibleChart(topo_sym, np.log([91.0, 520.0, 3100.0]), np.log([46.0, 64.0]))
        ),
        CarbonBoxModel.effective(K=3, eta_strat=0.67, trop_mass=512.0, q_std=1.78),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for bm in base_models:
            trop_box = bm.topology.trop_box_indices[0]
            # Identity active-basis subspace (spectrum_or_basis=None)
            sub_id = bm.to_subspace()
            assert sub_id.is_subspace is True
            assert sub_id.is_detailed_balance is bm.is_detailed_balance
            assert len(jax.tree_util.tree_leaves(eqx.filter(sub_id, eqx.is_inexact_array))) == 1
            d14c_jit = eqx.filter_jit(lambda m: m.steady_state_d14c(q_std=1.78))(sub_id)
            np.testing.assert_allclose(d14c_jit, bm.steady_state_d14c(q_std=1.78), rtol=1e-12, atol=1e-11)

            # n_modes=0 freezes base chart and returns empty () param_specs
            sub_zero = bm.to_subspace(n_modes=0)
            assert sub_zero.n_modes == 0 and sub_zero.param_specs(prior_sd=1.0) == ()
            rm_z = RadiocarbonModel(sub_zero, prod, q_std=1.78)
            ps_z = ParameterSpace(
                rm_z, [*sub_zero.param_specs(prior_sd=1.0), ParamSpec("production.spike.fluence", "exp", math.log(6.5), 0.4)]
            )
            assert ps_z.n_params == 1

            # Fisher-projected 2-mode subspace at generic non-zero alpha + unproject() + FD grad
            spec_f = cbm_fisher_spectrum(
                lambda c, box=trop_box: solver.predict_d14c(c, prod, t_s, t_e, box_indices=box, q_std=1.78),
                bm,
                sigma,
                prior_cbm_sd=0.35,
            )
            sub_f = bm.to_subspace(spec_f, n_modes=2, alpha=np.array([0.23, -0.31]))
            unp = sub_f.unproject()
            assert type(unp) is CarbonBoxModel and unp.is_subspace is False
            np.testing.assert_allclose(sub_f.matrix_A(), unp.matrix_A(), rtol=1e-14, atol=1e-15)

            # Re-projecting an already subspace-backed CBM composes B_1 @ B_2 cleanly
            a0 = np.asarray(sub_f.alpha)
            sub_re = sub_f.to_subspace(n_modes=1)
            np.testing.assert_allclose(sub_re.matrix_A(), unp.matrix_A(), rtol=1e-14, atol=1e-15)
            np.testing.assert_allclose(
                sub_re.with_alpha([0.37]).matrix_A(),
                sub_f.with_alpha(a0 + np.array([0.37, 0.0])).matrix_A(),
                rtol=1e-13,
                atol=1e-15,
            )
            spec_re = cbm_fisher_spectrum(
                lambda c, box=trop_box: solver.predict_d14c(c, prod, t_s, t_e, box_indices=box, q_std=1.78),
                sub_f,
                sigma,
                prior_cbm_sd=1.0,
            )
            sub_re_fish = sub_f.to_subspace(spec_re, n_modes=1)
            v0 = np.asarray(spec_re.parameter_loadings, dtype=np.float64)[:, 0]
            np.testing.assert_allclose(
                sub_re_fish.with_alpha([0.29]).matrix_A(),
                sub_f.with_alpha(a0 + 0.29 * v0).matrix_A(),
                rtol=1e-13,
                atol=1e-15,
            )

            def _loss_sub(m: CarbonBoxModel, box: int = trop_box) -> jax.Array:
                return jnp.sum(solver.predict_d14c(m, prod, t_s, t_e, box_indices=box, q_std=1.78) ** 2)

            g_alpha = np.asarray(eqx.filter_grad(_loss_sub)(sub_f).alpha)
            eps = 1e-4
            fd_a = np.array(
                [
                    (
                        8.0
                        * (
                            float(_loss_sub(sub_f.with_alpha(a0 + eps * np.eye(2)[k])))
                            - float(_loss_sub(sub_f.with_alpha(a0 - eps * np.eye(2)[k])))
                        )
                        - (
                            float(_loss_sub(sub_f.with_alpha(a0 + 2.0 * eps * np.eye(2)[k])))
                            - float(_loss_sub(sub_f.with_alpha(a0 - 2.0 * eps * np.eye(2)[k])))
                        )
                    )
                    / (12.0 * eps)
                    for k in range(2)
                ]
            )
            np.testing.assert_allclose(g_alpha, fd_a, rtol=1e-7, atol=1e-8)
            assert np.linalg.norm(g_alpha) > 0.0

    with pytest.raises(TypeError, match="SubspaceChart"):
        base_models[0].with_alpha([0.1])
    with pytest.raises(TypeError, match="SubspaceChart"):
        base_models[0].unproject()

    # SubspaceCBM compatibility with fields.build_linearized_dct_operator
    b_g15 = load_preset("Guttler15", chart="balanced")
    sp_g15 = cbm_fisher_spectrum(
        lambda c: solver.predict_d14c(c, prod, t_s, t_e, box_indices=1, q_std=1.78),
        b_g15,
        sigma,
        prior_cbm_sd=0.35,
    )
    scbm = SubspaceCBM.from_fisher(b_g15, sp_g15, n_modes=2)
    series_sub = TreeRingSeries(
        years=np.arange(772, 779, dtype=np.float64),
        d14c=np.zeros(7),
        sigma_d14c=np.full(7, 1.3),
        hemisphere="north",
    )
    op = build_linearized_dct_operator(scbm, series_sub, pad_years=2.0, dt_target=1.0, q_std=1.78)
    assert op.n_modes == 2 and op.dw_dalpha.shape[0] == 2 and len(op.subspace_basis_digest) == 64


def test_effective_chart_scipy_expm_oracle_subseasonal_spike_recovery() -> None:
    """Independent SciPy expm LTI oracle + fit_map recovery of CarbonBoxModel.effective(K=3) & sub-seasonal MiyakeSpike."""
    import scipy.linalg as spl
    from ticktack.constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DEFAULT_Q_STD
    from ticktack.data import Dataset, TreeRingSeries
    from ticktack.fitting import fit_map
    from ticktack.likelihood import LinearMarginalConfig

    def _scipy_boxcar_window_d14c(
        A: np.ndarray,
        b: np.ndarray,
        masses: np.ndarray,
        trop_idx: int,
        q_std: float,
        t_start: float,
        duration: float,
        fluence: float,
        t_a: np.ndarray,
        t_b: np.ndarray,
    ) -> np.ndarray:
        n = A.shape[0]
        y_ss = np.linalg.solve(-A, ALPHA_ATOMS_CM2_S_TO_KG_YR * q_std * b)
        r_ref = y_ss[trop_idx] / masses[trop_idx]
        q_pulse = ALPHA_ATOMS_CM2_S_TO_KG_YR * (fluence / duration)
        t_0, t_1 = t_start, t_start + duration

        def _int_expm(h: float) -> np.ndarray:
            if h <= 0.0:
                return np.zeros((n, n), dtype=np.float64)
            blk = np.zeros((2 * n, 2 * n), dtype=np.float64)
            blk[:n, :n] = A * h
            blk[:n, n:] = np.eye(n) * h
            return spl.expm(blk)[:n, n:]

        def _phi2_vec(h: float) -> np.ndarray:
            if h <= 0.0:
                return np.zeros((n,), dtype=np.float64)
            blk = np.zeros((n + 2, n + 2), dtype=np.float64)
            blk[:n, :n] = A * h
            blk[:n, n] = b * h
            blk[n, n + 1] = h
            return spl.expm(blk)[:n, n + 1]

        y_at_t1 = q_pulse * (_int_expm(duration) @ b)
        cum_to_t1 = q_pulse * _phi2_vec(duration)

        def _antideriv(t_up: float) -> np.ndarray:
            if t_up <= t_0:
                return np.zeros((n,), dtype=np.float64)
            if t_up <= t_1:
                return q_pulse * _phi2_vec(t_up - t_0)
            return cum_to_t1 + _int_expm(t_up - t_1) @ y_at_t1

        out = np.empty(len(t_a), dtype=np.float64)
        for k, (a_k, b_k) in enumerate(zip(t_a, t_b)):
            dy_avg = (_antideriv(float(b_k)) - _antideriv(float(a_k))) / float(b_k - a_k)
            out[k] = 1000.0 * (((y_ss[trop_idx] + dy_avg[trop_idx]) / masses[trop_idx]) / r_ref - 1.0)
        return out

    cbm_true = CarbonBoxModel.effective(
        K=3,
        log_k_strat_to_trop=math.log(0.62),
        log_k_trop_to_strat=math.log(0.105),
        log_k_trop_to_sinks=[math.log(0.31)],
        sink_tau_params=[math.log(14.5)],
    )
    spike_true = MiyakeSpike(t_start=774.42, duration=0.03, fluence=6.8, profile="boxcar")
    prod_true = SteadyProduction(DEFAULT_Q_STD) + spike_true

    # Earlywood [y+0.25, y+0.50] and latewood [y+0.50, y+0.75] sub-annual windows across 771..792 CE
    years = np.repeat(np.arange(771, 793, dtype=np.float64), 2)
    t_a = years + np.tile([0.25, 0.50], 22)
    t_b = years + np.tile([0.50, 0.75], 22)

    d14c_oracle = _scipy_boxcar_window_d14c(
        np.asarray(cbm_true.matrix_A()),
        np.asarray(cbm_true.production_vector()),
        np.asarray(cbm_true.reservoir_masses()),
        1,
        DEFAULT_Q_STD,
        774.42,
        0.03,
        6.8,
        t_a,
        t_b,
    )
    solver = ExactLinearSolver()
    d14c_tt = np.asarray(
        solver.predict_d14c(cbm_true, prod_true, jnp.asarray(t_a), jnp.asarray(t_b), box_indices=1)
    )
    np.testing.assert_allclose(d14c_tt, d14c_oracle, rtol=1e-13, atol=1e-10)

    # Synthetic observations + Fisher spectrum + joint MAP recovery from nominal EffectiveChart(K=3)
    rng = np.random.default_rng(5402)
    sigma_val = 0.25
    sigma_arr = np.full_like(d14c_oracle, sigma_val)
    y_obs = d14c_oracle + rng.normal(0.0, sigma_val, size=d14c_oracle.shape)
    ds = Dataset(
        [
            TreeRingSeries(
                years=years,
                d14c=y_obs,
                sigma_d14c=sigma_arr,
                hemisphere="north",
                calendar="astronomical_ce",
                year_convention="explicit_bounds",
                t_starts=t_a,
                t_ends=t_b,
                name="oracle_774_subannual",
            )
        ]
    )

    cbm_init = CarbonBoxModel.effective(K=3)
    spike_init = MiyakeSpike(t_start=774.55, duration=0.03, fluence=5.5, profile="boxcar")
    model_init = RadiocarbonModel(cbm_init, SteadyProduction(DEFAULT_Q_STD) + spike_init)

    spec_eff = cbm_fisher_spectrum(
        lambda c: solver.predict_d14c(c, model_init.production, jnp.asarray(t_a), jnp.asarray(t_b), box_indices=1),
        cbm_init,
        jnp.asarray(sigma_arr),
        prior_cbm_sd=0.5,
    )
    assert spec_eff.eigenvalues.shape == (4,) and float(spec_eff.d_eff) > 2.5

    ps = ParameterSpace(
        model_init,
        [
            *cbm_init.param_specs(prior_sd=0.6, tau_sd=0.8),
            ParamSpec("production.spike.t_start", "identity", 774.55, 0.5),
            ParamSpec("production.spike.fluence", "exp", math.log(5.5), 0.5),
        ],
    )
    fit_res = fit_map(model_init, ds, ps, cfg=LinearMarginalConfig(offset_mode="none"))
    assert fit_res.converged

    pred_map = np.asarray(fit_res.model.predict_d14c(ds))
    raw_chi2_over_n = float(np.mean(((y_obs - pred_map) / sigma_arr) ** 2))
    assert 0.4 < raw_chi2_over_n < 1.6

    rec_spike = fit_res.model.get("production.spike")
    assert float(rec_spike.t_start) == pytest.approx(774.42, abs=0.05)
    assert float(rec_spike.fluence) == pytest.approx(6.8, rel=0.06)
    assert float(np.max(np.abs(pred_map - d14c_oracle))) < 0.6

    # Calling param_specs() on the fitted MAP CBM keeps nominal prior means (never double-uses data)
    for sb, sa in zip(cbm_init.param_specs(prior_sd=0.6, tau_sd=0.8), fit_res.model.cbm.param_specs(prior_sd=0.6, tau_sd=0.8)):
        np.testing.assert_allclose(sb.prior_mean, sa.prior_mean, rtol=0.0, atol=0.0)


def test_carbon_round4_review_regressions() -> None:
    """Regression coverage for all Round-4 Carbon review findings on Decision 5.4."""
    import inspect
    from types import SimpleNamespace
    from ticktack.data import TreeRingSeries
    from ticktack.fields import build_linearized_dct_operator
    from ticktack.presets import get_preset_spec

    # 1. Topology exact box-name matching & Topology.from_spec forwarding trop_box_indices
    topo_ocean = Topology(
        ("Stratosphere", "Troposphere", "Tropical Surface Ocean", "Stratified Ocean"),
        edges_src=(0, 1, 1, 2, 2, 3),
        edges_dst=(1, 0, 2, 1, 3, 2),
    )
    assert topo_ocean.trop_box_indices == (1,)
    assert topo_ocean.prod_box_indices == (0, 1)

    custom_spec = SimpleNamespace(
        box_names=("Upper Air", "Surface Air"),
        hemispheres=("none", "none"),
        edges=((0, 1, 40.0), (1, 0, 40.0)),
        prod_coefficients=(0.7, 0.3),
        trop_box_indices=(1,),
    )
    assert Topology.from_spec(custom_spec).trop_box_indices == (1,)

    # 2. Abstract CBMChart docstring omits Parameters section (no __init__) and keeps Attributes
    assert "Parameters" not in (CBMChart.__doc__ or "")
    assert "Attributes" in (CBMChart.__doc__ or "")
    assert "Parameters" in (get_preset_spec.__doc__ or "")
    assert "Parameters" in (load_preset.__doc__ or "")

    # 3. param_specs(prefix="") and param_specs(prefix="cbm.") across all 5 active charts
    topo_sym = _sym_3box_topo()
    active_cbms = [
        load_preset("Guttler15", chart="balanced"),
        CarbonBoxModel(
            topo_sym, ReversibleChart(topo_sym, np.log([90.0, 510.0, 3200.0]), np.log([45.0, 60.0]))
        ),
        load_preset("Miyake17", chart="open"),
        CarbonBoxModel.effective(K=3, deep_sink_rate=0.015),
        load_preset("Guttler15", chart="balanced").to_subspace(n_modes=2),
    ]
    for acbm in active_cbms:
        sp_empty = acbm.param_specs(prefix="", prior_sd=0.35)
        sp_dot = acbm.param_specs(prefix="cbm.", prior_sd=0.35)
        assert len(sp_empty) >= 1
        assert all(not s.path.startswith(".") and ".." not in s.path for s in sp_empty)
        assert all(s.path.startswith("cbm.") and ".." not in s.path for s in sp_dot)
        ps_standalone = ParameterSpace(acbm, list(sp_empty))
        u0 = ps_standalone.unconstrain(acbm)
        np.testing.assert_allclose(ps_standalone.unconstrain(ps_standalone.constrain(u0)), u0, atol=1e-13)

    # 4 & 5. EffectiveChart <= 8 params, .with_calibration(), and scalar/bool/positivity validation
    eff_sig_params = [p for p in inspect.signature(EffectiveChart.__init__).parameters if p != "self"]
    assert len(eff_sig_params) <= 8
    eff_cal = CarbonBoxModel.effective(K=3).with_calibration(target_r_ref=1.24, q_std=1.82)
    assert float(eqx.filter_jit(lambda m: m.reference_specific_activity(q_std=1.82))(eff_cal)) == pytest.approx(
        1.24, rel=1e-12
    )
    with pytest.raises(TypeError, match="EffectiveChart"):
        active_cbms[0].with_calibration(target_r_ref=1.24)
    for bad_call in [
        lambda: EffectiveChart(K=True),  # type: ignore[arg-type]
        lambda: EffectiveChart(K=3, eta_strat=True),  # type: ignore[arg-type]
        lambda: EffectiveChart(K=3, deep_sink_rate=True),  # type: ignore[arg-type]
        lambda: EffectiveChart(K=3, deep_sink_rate=-0.05),
        lambda: EffectiveChart(K=3, deep_sink_rate=float("nan")),
        lambda: EffectiveChart(K=3).with_calibration(target_r_ref=0.0),
        lambda: EffectiveChart(K=3).with_calibration(q_std=0.0),
        lambda: EffectiveChart(K=3).with_calibration(alpha_unit=-1.0),
        lambda: EffectiveChart(K=3).with_calibration(target_r_ref=float("nan")),
        lambda: EffectiveChart(K=3).with_calibration(q_std=True),  # type: ignore[arg-type]
        lambda: CarbonBoxModel.effective(K=3, target_r_ref=0.0),
        lambda: EffectiveCBM(K=3, q_std=0.0),
        lambda: CarbonBoxModel(topo_sym, BalancedChart(topo_sym, [0.0] * 4, 6.0), decay_rate=True),  # type: ignore[arg-type]
        lambda: EffectiveCBM(K=3).param_specs(prior_sd=True),  # type: ignore[arg-type]
        lambda: CarbonBoxModel.one_box(mass=True),  # type: ignore[arg-type]
        lambda: CarbonBoxModel.one_box(sink_rate=True),  # type: ignore[arg-type]
    ]:
        with pytest.raises((TypeError, ValueError)):
            bad_call()

    # 6. Zodiax .set() with Python float / list preserves float64 JAX arrays, masks, and gradients
    eff_set = CarbonBoxModel.effective(K=3).set("log_k_strat_to_trop", -0.55)
    assert isinstance(eff_set.log_k_strat_to_trop, jax.Array)
    assert eff_set.log_k_strat_to_trop.dtype == jnp.float64
    assert eff_set.active_parameter_mask().shape == (4,)
    g_eff = eqx.filter_grad(lambda m: jnp.sum(m.steady_state_d14c() ** 2))(eff_set)
    assert isinstance(g_eff.log_k_strat_to_trop, jax.Array) and float(jnp.abs(g_eff.log_k_strat_to_trop)) > 0.0

    sub_set = active_cbms[-1].set("alpha", [0.15, -0.10])
    assert isinstance(sub_set.alpha, jax.Array) and sub_set.alpha.dtype == jnp.float64
    g_sub = eqx.filter_grad(lambda m: jnp.sum(m.steady_state_d14c() ** 2))(sub_set)
    assert g_sub.alpha.shape == (2,) and float(jnp.linalg.norm(g_sub.alpha)) > 0.0
    with pytest.raises(ValueError, match="alpha shape"):
        active_cbms[-1].set("alpha", [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="Boolean"):
        CarbonBoxModel.effective(K=3).set("log_k_strat_to_trop", True)

    # 7. BalancedChart.to_subspace() returns SubspaceCBM compatible with build_linearized_dct_operator
    b_g15 = load_preset("Guttler15", chart="balanced")
    assert isinstance(b_g15.to_subspace(n_modes=2), SubspaceCBM)
    series_sub = TreeRingSeries(
        years=np.arange(772, 779, dtype=np.float64),
        d14c=np.zeros(7),
        sigma_d14c=np.full(7, 1.3),
        hemisphere="north",
    )
    op = build_linearized_dct_operator(
        b_g15.to_subspace(n_modes=2), series_sub, pad_years=2.0, dt_target=1.0
    )
    assert op.n_modes == 2

    # 8. CarbonBoxModel.from_flux_matrix & FixedCBM.from_flux_matrix validate 2D (n, n), finite, >= 0
    names_3 = ["Stratosphere", "Troposphere", "Ocean"]
    masses_3 = [90.0, 510.0, 3200.0]
    for bad_f in [
        np.ones(9),
        np.zeros((2, 2)),
        np.array([[0.0, float("nan"), 0.0], [45.0, 0.0, 60.0], [0.0, 60.0, 0.0]]),
        np.array([[0.0, float("inf"), 0.0], [45.0, 0.0, 60.0], [0.0, 60.0, 0.0]]),
        np.array([[0.0, -45.0, 0.0], [45.0, 0.0, 60.0], [0.0, 60.0, 0.0]]),
    ]:
        with pytest.raises(ValueError, match="flux_matrix"):
            CarbonBoxModel.from_flux_matrix(names_3, masses_3, bad_f)
        with pytest.raises(ValueError, match="flux_matrix"):
            FixedCBM.from_flux_matrix(names_3, masses_3, bad_f)

    # 10 & 11. Explicit *CBM signatures and rejection of simultaneous prod_weights + prod_fractions
    for cbm_cls in (FixedCBM, BalancedCBM, ReversibleCBM, OpenCBM, EffectiveCBM, SubspaceCBM):
        kinds = {p.kind for p in inspect.signature(cbm_cls.__init__).parameters.values()}
        assert inspect.Parameter.VAR_KEYWORD not in kinds
    with pytest.raises(ValueError, match="prod_weights or prod_fractions"):
        BalancedCBM(topo_sym, [0.0] * 4, 6.0, prod_weights=[0.7, 0.3], prod_fractions=[0.7, 0.3])


def test_carbon_round5_review_regressions() -> None:
    """Regression coverage for all Round-5 Carbon review findings on Decision 5.4."""
    from ticktack.constants import GUTTLER15_R_REF_KG_PER_GTC

    topo_sym = _sym_3box_topo()
    solver = ExactLinearSolver()

    # 1. FixedChart has all-False active_parameter_mask() and is rejected by SubspaceChart / to_subspace()
    f_cbm = load_preset("Guttler15", chart="fixed")
    assert f_cbm.active_parameter_mask().dtype == bool
    assert not np.any(f_cbm.active_parameter_mask())
    with pytest.raises(ValueError, match="to_balanced"):
        f_cbm.to_subspace(n_modes=2)
    with pytest.raises(ValueError, match="to_balanced"):
        SubspaceChart(f_cbm.chart, np.zeros((0, 1)))  # type: ignore[arg-type]

    # 2. EffectiveChart positive deep_sink_rate is stored in unconstrained log space (log_deep_sink_rate)
    #    and round-trips to_subspace() -> with_alpha() -> unproject() across large negative/positive steps.
    eff_pos = CarbonBoxModel.effective(
        K=3, sink_tau_params=[math.log(25.0)], deep_sink_rate=0.02
    )
    sp_pos = eff_pos.param_specs(prior_sd=0.5)
    assert sp_pos[-1].path == "cbm.log_deep_sink_rate" and sp_pos[-1].bijector == "identity"
    assert float(sp_pos[-1].prior_mean) == pytest.approx(math.log(0.02), rel=1e-14)
    assert float(np.asarray(sp_pos[3].prior_mean)[0]) == pytest.approx(math.log(25.0), rel=1e-14)
    # Pre-fit constructor values are preserved under center="nominal" after .set()
    eff_pos_moved = eff_pos.set("sink_tau_params", [math.log(9.0)]).set(
        "log_deep_sink_rate", math.log(0.05)
    )
    sp_after = eff_pos_moved.param_specs(prior_sd=0.5, center="nominal")
    assert float(np.asarray(sp_after[3].prior_mean)[0]) == pytest.approx(math.log(25.0), rel=1e-14)
    assert float(sp_after[-1].prior_mean) == pytest.approx(math.log(0.02), rel=1e-14)

    sub_pos = eff_pos.to_subspace(n_modes=5).with_alpha([0.1, -0.2, 0.15, -0.1, -4.5])
    unp_pos = sub_pos.unproject()
    assert float(unp_pos.deep_sink_rate) == pytest.approx(0.02 * math.exp(-4.5), rel=1e-13)
    np.testing.assert_allclose(sub_pos.matrix_A(), unp_pos.matrix_A(), rtol=1e-14, atol=1e-15)

    # Frozen deep_sink_rate == 0.0 masks out the zero sink and round-trips to_subspace() / unproject()
    eff_zero = CarbonBoxModel.effective(K=3, deep_sink_rate=0.0)
    assert eff_zero.n_parameters == 4 and eff_zero.active_parameter_mask().shape == (4,)
    sub_zero_ds = eff_zero.to_subspace(n_modes=2).with_alpha([-0.3, 0.4])
    assert float(sub_zero_ds.unproject().deep_sink_rate) == 0.0

    # 3. Direct chart.set() validates leaf shapes and FixedChart positivity across all charts
    fc = FixedChart(topo_sym, [90.0, 510.0, 3200.0], [45.0, 45.0, 60.0, 60.0])
    bc = BalancedChart(topo_sym, [0.0] * 4, 6.0)
    rc = ReversibleChart(topo_sym, np.log([90.0, 510.0, 3200.0]), np.log([45.0, 60.0]))
    oc = OpenChart(topo_sym, [0.0] * 4, 6.0, [-4.5], open_box_indices=(2,))
    for bad_chart_set in [
        lambda: fc.set("masses", [90.0, 510.0]),
        lambda: fc.set("masses", [-5.0, 510.0, 3200.0]),
        lambda: fc.set("edge_fluxes", [-1.0, 45.0, 60.0, 60.0]),
        lambda: bc.set("log_rates_free", [1.0, 2.0]),
        lambda: rc.set("log_masses", [1.0]),
        lambda: oc.set("log_sink_rates", [-4.0, -5.0]),
    ]:
        with pytest.raises(ValueError):
            bad_chart_set()

    # 4. CarbonBoxModel.set("chart", ...) and *CBM chart-type guards
    cbm_b = CarbonBoxModel(topo_sym, bc)
    for bad_cbm_set in [
        lambda: cbm_b.set("chart", None),
        lambda: cbm_b.set("chart", "balanced"),
        lambda: BalancedCBM(topo_sym, [0.0] * 4, 6.0).set("chart", rc),
        lambda: SubspaceCBM(topo_sym, [0.0] * 4, np.eye(4, 2), 6.0).set(
            "chart", SubspaceChart(rc, np.eye(5, 2))
        ),
    ]:
        with pytest.raises(TypeError):
            bad_cbm_set()

    # 5. CarbonBoxModel.one_box() calibrates R_ref to GUTTLER15_R_REF_KG_PER_GTC by default
    c1_def = CarbonBoxModel.one_box()
    assert float(c1_def.reference_specific_activity()) == pytest.approx(
        GUTTLER15_R_REF_KG_PER_GTC, rel=1e-13
    )
    t_s = jnp.arange(773.0, 778.0, dtype=jnp.float64) + 0.25
    d14c_1box = np.asarray(
        solver.predict_d14c(
            c1_def,
            SteadyProduction(1.76) + MiyakeSpike(774.5, 0.1, 6.5, profile="boxcar"),
            t_s,
            t_s + 0.5,
            box_indices=0,
        )
    )
    assert 20.0 < float(np.max(d14c_1box)) < 50.0  # Physically scaled (~36 permil, never +325 permil)
    c1_custom_r = CarbonBoxModel.one_box(mass=520.0, target_r_ref=1.26, q_std=1.82)
    assert float(c1_custom_r.reference_specific_activity(q_std=1.82)) == pytest.approx(1.26, rel=1e-13)
    with pytest.raises(ValueError, match="sink_rate or target_r_ref"):
        CarbonBoxModel.one_box(sink_rate=0.01, target_r_ref=1.30)

    # 6. NumPy Parameters & Returns docstrings on all new public methods
    for fn in (
        Topology.mammillary,
        Topology.one_box,
        Topology.box_index,
        CarbonBoxModel.with_calibration,
        CarbonBoxModel.to_subspace,
        CarbonBoxModel.to_balanced,
        CarbonBoxModel.param_specs,
        CarbonBoxModel.effective,
        CarbonBoxModel.one_box,
        SubspaceCBM.from_fisher,
        tarjan_scc,
        calibrate_miyake17_ms_sink_rate,
        load_preset_hdf5,
    ):
        doc = fn.__doc__ or ""
        assert "Parameters" in doc and "Returns" in doc
    for cls_obj in (FixedCBM, BalancedCBM, ReversibleCBM, OpenCBM, EffectiveCBM, SubspaceCBM):
        doc = cls_obj.__doc__ or ""
        assert "Parameters" in doc and "yr^-1" in doc and "GtC" in doc

    # 7. Round-6 regressions: duplicate topo indices, 0-edge tie_matrix, NaN/Inf leaf guards,
    #    with_calibration on EffectiveCBM & SubspaceChart(EffectiveChart), and B_1 @ B_2 composition
    with pytest.raises(ValueError, match="unique"):
        Topology(("Stratosphere", "Troposphere"), (0, 1), (1, 0), prod_box_indices=(0, 0))
    with pytest.raises(ValueError, match="unique"):
        Topology(("Stratosphere", "Troposphere"), (0, 1), (1, 0), trop_box_indices=(1, 1))

    t1 = Topology.one_box()
    b0_tied = BalancedChart(t1, [], 6.0, tie_matrix=np.zeros((0, 0)))
    assert b0_tied.tie_matrix_rows == () and b0_tied.edge_rates(t1).shape == (0,)
    b0_p2 = BalancedChart(t1, [0.1, -0.2], 6.0, tie_matrix=np.zeros((0, 2)))
    assert b0_p2.edge_rates(t1).shape == (0,) and b0_p2.reservoir_masses(t1).shape == (1,)
    b0_inv = BalancedChart.from_masses_and_fluxes(t1, [510.0], [], tie_matrix=np.zeros((0, 0)))
    assert b0_inv.edge_rates(t1).shape == (0,)

    for bad_nonfinite in [
        lambda: BalancedChart(topo_sym, [float("nan"), 0.0, 0.0, 0.0], 6.0),
        lambda: BalancedChart(topo_sym, [0.0] * 4, float("inf")),
        lambda: BalancedChart(topo_sym, [0.0] * 4, 6.0, tie_matrix=np.full((4, 4), float("nan"))),
        lambda: ReversibleChart(topo_sym, [float("nan"), 6.0, 8.0], [3.8, 4.1]),
        lambda: OpenChart(topo_sym, [0.0] * 4, 6.0, [float("-inf")], open_box_indices=(2,)),
        lambda: EffectiveChart(K=3, log_k_strat_to_trop=float("nan")),
        lambda: EffectiveChart(K=3, sink_tau_params=[float("inf")]),
        lambda: SubspaceChart(bc, np.full((4, 2), float("nan"))),
        lambda: SubspaceChart(bc, np.eye(4, 2), alpha=[float("nan"), 0.0]),
        lambda: SubspaceChart(bc, np.eye(4, 2)).with_alpha([0.0, float("inf")]),
        lambda: bc.set("log_rates_free", [float("nan"), 0.0, 0.0, 0.0]),
    ]:
        with pytest.raises(ValueError):
            bad_nonfinite()

    ecbm_cal = EffectiveCBM(K=3).with_calibration(q_std=2.35)
    assert type(ecbm_cal) is EffectiveCBM
    sub_eff_cal = (
        CarbonBoxModel.effective(K=3)
        .to_subspace(n_modes=2, alpha=[0.18, -0.12])
        .with_calibration(q_std=2.35)
    )
    assert float(sub_eff_cal.reference_specific_activity(q_std=2.35)) == pytest.approx(
        GUTTLER15_R_REF_KG_PER_GTC, rel=1e-12
    )
    sub_eff_0 = CarbonBoxModel.effective(K=3).to_subspace(n_modes=0).with_calibration(q_std=2.1)
    assert float(sub_eff_0.reference_specific_activity(q_std=2.1)) == pytest.approx(
        GUTTLER15_R_REF_KG_PER_GTC, rel=1e-12
    )
    with pytest.raises(TypeError, match="EffectiveChart"):
        CarbonBoxModel(topo_sym, SubspaceChart(bc, np.eye(4, 2))).with_calibration(q_std=2.0)

    b1_mat = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5], [-0.25, 0.75]])
    b2_mat = np.array([[0.6], [-0.8]])
    sc1 = SubspaceChart(bc, b1_mat, alpha=[0.2, -0.3])
    sc2 = SubspaceChart(sc1, b2_mat, alpha=[0.5])
    np.testing.assert_allclose(
        sc2.materialize_chart().edge_rates(topo_sym),
        SubspaceChart(bc, b1_mat, alpha=np.array([0.2, -0.3]) + (b2_mat @ [0.5])).materialize_chart().edge_rates(topo_sym),
        rtol=1e-14,
    )
    with pytest.raises(ValueError, match="basis shape"):
        SubspaceChart(sc1, np.eye(4, 1))

    # 8. Round-7 regressions: cbm.set leaf shape/None guards, EffectiveChart calibrate/zero-sink
    #    leaf consistency, stable-tracer decay_rate == 0.0 smoothness, and traced deep_sink_rate guard
    for bad_eff_set in [
        lambda: CarbonBoxModel.effective(K=3).set("log_deep_sink_rate", -3.0),
        lambda: CarbonBoxModel.effective(K=3, deep_sink_rate=0.0).set("log_deep_sink_rate", -3.0),
        lambda: CarbonBoxModel.effective(K=3, deep_sink_rate=0.02).set("log_deep_sink_rate", None),
        lambda: CarbonBoxModel.effective(K=3).set("chart.log_deep_sink_rate", -3.0),
        lambda: eqx.tree_at(
            lambda c: c.log_deep_sink_rate,
            EffectiveChart(K=3),
            jnp.asarray(-3.0, dtype=jnp.float64),
            is_leaf=lambda x: x is None,
        )._validate_leaves(),
    ]:
        with pytest.raises(ValueError):
            bad_eff_set()

    class _CustomVecChart(CBMChart):
        theta: jax.Array

        def __init__(self, theta: ArrayLike):
            self.theta = jnp.asarray(theta, dtype=jnp.float64)

        def edge_rates(self, topology: Topology) -> jax.Array:
            return jnp.exp(self.theta)

        def reservoir_masses(self, topology: Topology) -> jax.Array:
            return jnp.ones((topology.n_boxes,), dtype=jnp.float64)

    custom_cbm = CarbonBoxModel(topo_sym, _CustomVecChart([0.1, 0.2, 0.3, 0.4]))
    with pytest.raises(ValueError, match="theta shape"):
        custom_cbm.set("theta", [0.1, 0.2])
    # Whole-chart replacement via cbm.set("chart", ...) / cbm.set(chart=...) remains allowed
    swapped = cbm_b.set("chart", rc)
    assert isinstance(swapped.chart, ReversibleChart)
    assert isinstance(cbm_b.set(chart=rc).chart, ReversibleChart)

    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda d: EffectiveChart(K=3, deep_sink_rate=d))(0.02)

    for k_zero_lam in (2, 3, 4):
        eff_lam0 = CarbonBoxModel.effective(K=k_zero_lam, decay_rate=0.0)
        s_lam0 = np.asarray(eff_lam0.sink_rates(), dtype=np.float64)
        assert np.all(np.isfinite(s_lam0)) and s_lam0[-1] > 0.0
        assert float(eff_lam0.reference_specific_activity()) == pytest.approx(
            GUTTLER15_R_REF_KG_PER_GTC, rel=1e-12
        )

    def _sink_sum_lam0(c: CarbonBoxModel) -> jax.Array:
        return jnp.sum(c.sink_rates())

    eff3_lam0 = CarbonBoxModel.effective(K=3, decay_rate=0.0)
    g_rref = float(
        eqx.filter_grad(lambda c: c.reference_specific_activity())(eff3_lam0).chart.log_k_trop_to_sinks[0]  # type: ignore[union-attr]
    )
    assert abs(g_rref) < 1e-14
    g_lam0 = float(eqx.filter_grad(_sink_sum_lam0)(eff3_lam0).chart.log_k_trop_to_sinks[0])  # type: ignore[union-attr]
    h_fd = 1e-4
    kup0 = float(eff3_lam0.log_k_trop_to_sinks[0])
    fd_lam0 = (
        -float(_sink_sum_lam0(eff3_lam0.set("log_k_trop_to_sinks", [kup0 + 2 * h_fd])))
        + 8.0 * float(_sink_sum_lam0(eff3_lam0.set("log_k_trop_to_sinks", [kup0 + h_fd])))
        - 8.0 * float(_sink_sum_lam0(eff3_lam0.set("log_k_trop_to_sinks", [kup0 - h_fd])))
        + float(_sink_sum_lam0(eff3_lam0.set("log_k_trop_to_sinks", [kup0 - 2 * h_fd])))
    ) / (12.0 * h_fd)
    assert g_lam0 == pytest.approx(fd_lam0, rel=1e-10, abs=1e-14)

    # 9. Round-8 regressions: boolean arrays/sequences, actionable None-leaf errors, validated
    #    zdx.Base arithmetic/min/max ops, center='nominal' across Balanced/Reversible/Open,
    #    0-active-param SubspaceChart materialize, from_flux_matrix prod_coefficients length,
    #    SubspaceCBM.from_fisher / integer guards, and presets decay_rate validation.
    for bad_bool_update in [
        lambda: bc.set("log_rates_free", np.array([True, False, True, False])),
        lambda: bc.set("log_rates_free", [True, False, True, False]),
        lambda: bc.set("log_total_mass", np.array(True)),
        lambda: bc.set("log_total_mass", jnp.asarray(True)),
        lambda: bc.add("log_rates_free", True),
        lambda: FixedChart(topo_sym, [True, True, True], [45.0, 45.0, 60.0, 60.0]),  # type: ignore[list-item]
    ]:
        with pytest.raises(ValueError, match="(?i)boolean"):
            bad_bool_update()

    with pytest.raises(ValueError, match="inactive"):
        CarbonBoxModel.effective(K=3).set("log_deep_sink_rate", -3.0)
    with pytest.raises(ValueError, match="cleared to None"):
        CarbonBoxModel.effective(K=3, deep_sink_rate=0.02).set("log_deep_sink_rate", None)

    for bad_zdx_op in [
        lambda: fc.add("masses", -200.0),
        lambda: fc.multiply("masses", -1.0),
        lambda: fc.divide("masses", 0.0),
        lambda: fc.min("masses", -5.0),
        lambda: bc.add("log_rates_free", np.ones((2, 4))),
        lambda: cbm_b.add("log_rates_free", np.ones((2, 4))),
        lambda: cbm_b.max("log_rates_free", float("nan")),
        lambda: CarbonBoxModel.effective(K=3).add("log_deep_sink_rate", 1.0),
    ]:
        with pytest.raises(ValueError):
            bad_zdx_op()
    np.testing.assert_allclose(
        cbm_b.add("log_rates_free", 0.25).power("log_total_mass", 1.0).log_rates_free,
        np.full((4,), 0.25),
    )

    for base_m, leaf_name, delta in [
        (CarbonBoxModel(topo_sym, bc), "log_rates_free", [0.4, -0.3, 0.2, -0.1]),
        (CarbonBoxModel(topo_sym, rc), "log_masses", [5.0, 6.5, 8.2]),
        (CarbonBoxModel(topo_sym, oc), "log_sink_rates", [-3.2]),
    ]:
        orig_val = np.asarray(getattr(base_m, leaf_name), dtype=np.float64)
        moved_m = base_m.set(leaf_name, delta)
        sp_n = {s.path: np.asarray(s.prior_mean) for s in moved_m.param_specs(prior_sd=0.4)}
        sp_c = {
            s.path: np.asarray(s.prior_mean)
            for s in moved_m.param_specs(prior_sd=0.4, center="current")
        }
        np.testing.assert_allclose(sp_n[f"cbm.{leaf_name}"], orig_val, rtol=1e-14)
        np.testing.assert_allclose(sp_c[f"cbm.{leaf_name}"], np.asarray(delta), rtol=1e-14)

    sub_d0 = SubspaceChart(BalancedChart(t1, [], 6.0), np.zeros((0, 2)), alpha=[0.4, -0.7])
    assert sub_d0.materialize_chart().edge_rates(t1).shape == (0,)

    f_mat3 = np.array([[0.0, 10.0, 0.0], [10.0, 0.0, 20.0], [0.0, 20.0, 0.0]])
    with pytest.raises(ValueError, match="prod_coefficients"):
        CarbonBoxModel.from_flux_matrix(
            ["Ocean", "Stratosphere", "Troposphere"],
            [3000.0, 90.0, 510.0],
            f_mat3,
            prod_coefficients=[0.7, 0.3],
        )
    with pytest.raises(ValueError, match="positive sum"):
        CarbonBoxModel.from_flux_matrix(
            ["Ocean", "Stratosphere", "Troposphere"],
            [3000.0, 90.0, 510.0],
            f_mat3,
            prod_coefficients=[0.0, 0.0, 0.0],
        )

    assert "1D shape" in (FixedCBM.__doc__ or "") and "from_flux_matrix" in (FixedCBM.__doc__ or "")

    with pytest.raises(TypeError, match="FixedChart"):
        SubspaceCBM.from_fisher(load_preset("Guttler15", chart="fixed"), object(), 2)
    with pytest.raises(TypeError, match="FisherSpectrumResult"):
        SubspaceCBM.from_fisher(cbm_b, None, 2)
    for bad_int_call in [
        lambda: Topology.mammillary(True),  # type: ignore[arg-type]
        lambda: Topology.mammillary(3.5),  # type: ignore[arg-type]
        lambda: EffectiveChart(K=3.5),  # type: ignore[arg-type]
        lambda: cbm_b.to_subspace(n_modes=True),  # type: ignore[arg-type]
        lambda: cbm_b.to_subspace(n_modes=1.5),  # type: ignore[arg-type]
    ]:
        with pytest.raises(ValueError, match="integer"):
            bad_int_call()

    for bad_preset_decay in [
        lambda: load_preset("Guttler15", chart="fixed", decay_rate=True),  # type: ignore[arg-type]
        lambda: load_preset("Miyake17", chart="open", decay_rate=float("nan")),
        lambda: calibrate_miyake17_ms_sink_rate(decay_rate=True),  # type: ignore[arg-type]
        lambda: calibrate_miyake17_ms_sink_rate(
            decay_rate=float("nan"), target_r_ref_per_q_tilde=0.2
        ),
        lambda: load_preset_hdf5("Guttler15", decay_rate=True),  # type: ignore[arg-type]
    ]:
        with pytest.raises(ValueError):
            bad_preset_decay()

    # 10. Gate-5 Claude review regressions: feasibility warning on unreachable target_r_ref,
    #     rejecting target_r_ref with explicit deep_sink_rate, single prior_sd rate keyword,
    #     named deep_sink_mode, and field-name lookup on SubspaceChart Perron properties.
    eff_infeas = CarbonBoxModel.effective(K=3, log_k_trop_to_sinks=[-9.5])
    with pytest.warns(UserWarning, match="feasibility barrier"):
        r_sat = float(eff_infeas.reference_specific_activity())
    assert r_sat != pytest.approx(GUTTLER15_R_REF_KG_PER_GTC, rel=1e-2)
    eff_lo = CarbonBoxModel.effective(K=3, log_k_trop_to_strat=4.0)
    with pytest.warns(UserWarning, match="feasibility barrier"):
        r_lo = float(eff_lo.reference_specific_activity())
    assert r_lo != pytest.approx(GUTTLER15_R_REF_KG_PER_GTC, rel=1e-2)
    for bad_exp_cal in [
        lambda: CarbonBoxModel.effective(K=3, deep_sink_rate=0.0, target_r_ref=1.2),
        lambda: EffectiveCBM(K=3, deep_sink_rate=0.0, target_r_ref=1.2),
        lambda: EffectiveChart(K=3, deep_sink_rate=0.0).with_calibration(target_r_ref=1.2),
        lambda: EffectiveChart(K=3, deep_sink_rate=0.02).with_calibration(q_std=2.1),
    ]:
        with pytest.raises(ValueError, match="deep_sink_mode"):
            bad_exp_cal()

    assert EffectiveChart(K=3).deep_sink_mode == "calibrated"
    assert EffectiveChart(K=3, deep_sink_rate=0.0).deep_sink_mode == "frozen_zero"
    assert EffectiveChart(K=3, deep_sink_rate=0.02).deep_sink_mode == "explicit"
    with pytest.raises(TypeError):
        EffectiveCBM(K=3).param_specs(rate_sd=0.35)  # type: ignore[call-arg]

    from ticktack.cbm import _PerronChart

    class _ReversedPerronChart(_PerronChart):
        log_total_mass: jax.Array
        log_rates_free: jax.Array

        def __init__(self, topo: Topology, m_tot: float, rates: ArrayLike):
            self._init_perron(topo)
            self.log_total_mass = jnp.asarray(m_tot, dtype=jnp.float64).reshape(())
            self.log_rates_free = jnp.asarray(rates, dtype=jnp.float64)
            self._validate_topology(topo)

    rev_p = _ReversedPerronChart(topo_sym, 7.25, [-0.4, -1.1, 0.3, -0.8])
    sub_rev_p = SubspaceChart(rev_p, np.eye(4, 2))
    assert sub_rev_p.base_log_total_mass == pytest.approx(7.25, rel=1e-14)
    np.testing.assert_allclose(sub_rev_p.base_log_rates_free, [-0.4, -1.1, 0.3, -0.8], rtol=1e-14)

    # 11. Round-9 Carbon review regressions: JIT-constructed EffectiveChart nominal fallback,
    #     non-Troposphere PresetSpec exact 0-ULP flux_matrix & matrix_A, SubspaceChart boolean
    #     basis/alpha guards, and from_boxes boolean masses/fluxes rejection.
    import warnings
    from ticktack.presets import PresetSpec

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_jit_eff = eqx.filter_jit(
            lambda x0, x1: CarbonBoxModel.effective(
                K=3, log_k_strat_to_trop=x0, log_k_trop_to_sinks=x1
            )
        )(jnp.asarray(-0.33, dtype=jnp.float64), jnp.array([-1.25], dtype=jnp.float64))
    assert hash(jax.tree_util.tree_structure(m_jit_eff)) is not None
    sp_jit = m_jit_eff.param_specs(prior_sd=0.35, center="nominal")
    assert float(np.asarray(sp_jit[0].prior_mean)) == pytest.approx(-0.33, rel=1e-14)
    np.testing.assert_allclose(np.asarray(sp_jit[2].prior_mean), [-1.25], rtol=1e-14)

    spec_notrop = PresetSpec(
        "TwoBoxOcean",
        ("Atmosphere", "Ocean"),
        ("None", "None"),
        (49.0, 98.0),
        ((0, 1, 1.0), (1, 0, 1.0)),
        (1.0, 0.0),
        (0.0, 0.0),
    )
    assert float(spec_notrop.flux_matrix()[0, 1]) == 1.0  # exact 0-ULP despite (1.0/49.0)*49.0 != 1.0
    np.testing.assert_array_equal(spec_notrop.kirchhoff_imbalance(), [0.0, 0.0])
    assert spec_notrop.matrix_A().shape == (2, 2)
    assert spec_notrop.steady_state_c14().shape == (2,)
    with pytest.raises(ValueError, match="no Troposphere"):
        _ = spec_notrop.trop_box_indices
    with pytest.raises(ValueError, match="no Troposphere"):
        _ = spec_notrop.reference_specific_activity()
    spec_short_trop = PresetSpec(
        "ShortTrop", ("Strat", "Trop"), ("None", "None"), (90.0, 510.0),
        ((0, 1, 45.0), (1, 0, 45.0)), (0.7, 0.3), (0.0, 0.0),
    )
    assert spec_short_trop.trop_box_indices == (1,)

    for bad_bool_sub_or_boxes in [
        lambda: SubspaceChart(bc, np.ones((4, 2), dtype=bool)),
        lambda: SubspaceChart(bc, np.eye(4, 2), alpha=[True, False]),  # type: ignore[arg-type]
        lambda: SubspaceChart(bc, np.eye(4, 2)).with_alpha([True, False]),  # type: ignore[arg-type]
        lambda: CarbonBoxModel.from_boxes(
            masses={"Stratosphere": True, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Troposphere", 45.0), ("Troposphere", "Stratosphere", 45.0)],
        ),
        lambda: CarbonBoxModel.from_boxes(
            masses={"Stratosphere": 90.0, "Troposphere": 510.0},
            fluxes=[("Stratosphere", "Troposphere", True), ("Troposphere", "Stratosphere", 45.0)],
        ),
    ]:
        with pytest.raises(ValueError, match="(?i)boolean"):
            bad_bool_sub_or_boxes()

    # 12. Round-10 Carbon review regressions: production_for_target_c14 bounds/bool/empty-str/hemisphere
    #     guards, PresetSpec zero/unnormalized/invalid prod_coefficients, and SubspaceCBM 2D/bool guards.
    g15_f = load_preset("Guttler15", chart="fixed")
    with pytest.raises(KeyError):
        g15_f.production_for_target_c14(500.0, box="")
    for bad_prod_box in [
        lambda: g15_f.production_for_target_c14(500.0, box=11),
        lambda: g15_f.production_for_target_c14(500.0, box=-1),
        lambda: g15_f.production_for_target_c14(500.0, box=True),  # type: ignore[arg-type]
        lambda: g15_f.production_for_target_c14(500.0, box=1, hemisphere="north"),
    ]:
        with pytest.raises(ValueError):
            bad_prod_box()

    spec_zero_p = PresetSpec(
        "ZeroProd", ("Stratosphere", "Troposphere"), ("None", "None"), (90.0, 510.0),
        ((0, 1, 45.0), (1, 0, 45.0)), (0.0, 0.0), (0.0, 0.0),
    )
    assert spec_zero_p.rate_matrix_K().shape == (2, 2)
    assert spec_zero_p.matrix_A().shape == (2, 2)
    np.testing.assert_array_equal(spec_zero_p.steady_state_c14(), [0.0, 0.0])
    spec_half_p = PresetSpec(
        "HalfProd", ("Stratosphere", "Troposphere"), ("None", "None"), (90.0, 510.0),
        ((0, 1, 45.0), (1, 0, 45.0)), (0.35, 0.15), (0.0, 0.0),
    )
    spec_full_p = PresetSpec(
        "FullProd", ("Stratosphere", "Troposphere"), ("None", "None"), (90.0, 510.0),
        ((0, 1, 45.0), (1, 0, 45.0)), (0.70, 0.30), (0.0, 0.0),
    )
    np.testing.assert_allclose(
        spec_half_p.steady_state_c14(), 0.5 * spec_full_p.steady_state_c14(), rtol=1e-14
    )
    for bad_spec_p in [(-0.1, 1.1), (float("nan"), 1.0)]:
        with pytest.raises(ValueError, match="prod_coefficients"):
            PresetSpec(
                "BadP", ("Stratosphere", "Troposphere"), ("None", "None"),
                (90.0, 510.0), ((0, 1, 45.0), (1, 0, 45.0)), bad_spec_p, (0.0, 0.0),
            )

    with pytest.raises(ValueError, match="log_rates_free"):
        SubspaceCBM(topo_sym, np.zeros((2, 2)), np.eye(4, 2), 6.0)
    for bad_scbm_bool in [
        lambda: SubspaceCBM(topo_sym, [True, False, True, False], np.eye(4, 2), 6.0),  # type: ignore[list-item]
        lambda: SubspaceCBM(topo_sym, [0.0] * 4, np.eye(4, 2), True),  # type: ignore[arg-type]
        lambda: BalancedChart(topo_sym, [0.0] * 4, 6.0, prod_weights=[True, False]),  # type: ignore[list-item]
        lambda: CarbonBoxModel.from_flux_matrix(
            ["Stratosphere", "Troposphere"], [90.0, 510.0], [[False, True], [True, False]]
        ),
    ]:
        with pytest.raises(ValueError):
            bad_scbm_bool()

    # 13. Round-11 Carbon review regressions: calibrated EffectiveChart no-arg steady_state_c14 /
    #     reference_specific_activity / summary(), load_preset_hdf5 miyake17_closure validation,
    #     off-support prod_weights rejection, hemispheric 2-tuple troposphere=("A", "B") resolution,
    #     and jit-safe SubspaceChart.with_calibration.
    eff_q22 = CarbonBoxModel.effective(K=3, target_r_ref=1.234, q_std=2.20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert float(eff_q22.reference_specific_activity()) == pytest.approx(1.234, rel=1e-12)
        assert float(eff_q22.steady_state_d14c()[1]) == pytest.approx(0.0, abs=1e-12)
        assert "R_ref=1.2340 kg/GtC" in eff_q22.summary()
        sub_q22 = eff_q22.to_subspace(n_modes=2)
        r_jit_cal = float(
            jax.jit(lambda m: m.with_calibration(target_r_ref=1.19, q_std=1.95).reference_specific_activity())(
                sub_q22
            )
        )
        assert r_jit_cal == pytest.approx(1.19, rel=1e-12)
        sub_fjit = eqx.filter_jit(lambda m: m.with_calibration(target_r_ref=1.19, q_std=1.95))(sub_q22)
        assert float(sub_fjit.unproject().reference_specific_activity()) == pytest.approx(1.19, rel=1e-12)
    with pytest.warns(UserWarning, match="calibrated"):
        _ = eff_q22.steady_state_c14(q_std=1.76)

    with pytest.raises(ValueError, match="miyake17_closure"):
        load_preset_hdf5("Miyake17", miyake17_closure="open")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="outside prod_box_indices"):
        BalancedChart(topo_sym, [0.0] * 4, 6.0, prod_weights=[0.5, 0.3, 0.2])

    cbm_2trop_hemi = CarbonBoxModel.from_boxes(
        masses={
            ("LowerAir", "south"): 125.0,
            ("SurfaceAir", "south"): 125.0,
            ("LowerAir", "north"): 125.0,
            ("SurfaceAir", "north"): 125.0,
        },
        fluxes=[
            (("LowerAir", "south"), ("SurfaceAir", "south"), 30.0),
            (("SurfaceAir", "south"), ("LowerAir", "south"), 30.0),
            (("SurfaceAir", "south"), ("SurfaceAir", "north"), 60.0),
            (("SurfaceAir", "north"), ("SurfaceAir", "south"), 60.0),
            (("LowerAir", "north"), ("SurfaceAir", "north"), 30.0),
            (("SurfaceAir", "north"), ("LowerAir", "north"), 30.0),
        ],
        troposphere=("LowerAir", "SurfaceAir"),
        chart="balanced",
    )
    assert cbm_2trop_hemi.topology.trop_box_indices == (0, 2, 1, 3)




