"""Seasonal exchange, checked against an independent NumPy/SciPy model of the same equations.

The SciPy side builds its matrix from the preset's published carbon fluxes and does not call
`ticktack.seasonal`.
"""

from __future__ import annotations

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
import tinygp

import ticktack as tt
from ticktack.cbm import FixedCBM
from ticktack.constants import ALPHA_ATOMS_CM2_S_TO_KG_YR, DECAY_CAMBRIDGE, DEFAULT_Q_STD

SPEC = tt.presets.get_preset_spec("Brehm21")
CBM = tt.load_preset("Brehm21")
Y_SS = np.asarray(CBM.steady_state_c14())
TROP_N = CBM.topology.box_index("Troposphere", "north")
ATMOSPHERE = [i for i, name in enumerate(CBM.topology.box_names) if "sphere" in name]

# kind -> (box, hemisphere) pair, written out again here on purpose.
PAIRS = {
    "north_stratosphere": (("Stratosphere", "north"), ("Troposphere", "north")),
    "south_stratosphere": (("Stratosphere", "south"), ("Troposphere", "south")),
    "interhemispheric": (("Troposphere", "north"), ("Troposphere", "south")),
    "south_air_sea": (("Troposphere", "south"), ("Surface Water", "south")),
}
ALL_TERMS = {
    "north_stratosphere": (0.5, 0.37),
    "south_stratosphere": (0.2, 0.55),
    "interhemispheric": (-0.3, 0.1),
    "south_air_sea": (0.25, 0.8),
}


def _exchange(terms: dict[str, tuple[float, float]]) -> tt.SeasonalExchange:
    return tt.SeasonalExchange(
        tuple(tt.SeasonalTerm(k, a, p) for k, (a, p) in terms.items()), experimental=True)


def _solver(terms: dict[str, tuple[float, float]], **kwargs) -> tt.DiffraxSolver:
    kwargs.setdefault("rtol", 1e-11)
    kwargs.setdefault("atol", 1e-11)
    return tt.DiffraxSolver(matrix_A_fn=_exchange(terms).matrix_A_fn(CBM), **kwargs)


def _oracle_matrix(terms: dict[str, tuple[float, float]], t: float) -> np.ndarray:
    """dy/dt = A y + b: fluxes F[i, j] (GtC/yr, i to j) over the mass of the source box."""
    F = np.array(SPEC.flux_matrix())
    M = np.array(SPEC.masses)
    for kind, (amplitude, phase) in terms.items():
        i, j = (SPEC.box_index(name, hemi) for name, hemi in PAIRS[kind])
        factor = 1.0 + amplitude * np.cos(2.0 * np.pi * (t - phase))
        F[i, j] *= factor
        F[j, i] *= factor
    rates = (F / M[:, None]).T
    leaving = F.sum(axis=1) / M + np.array(SPEC.sink_rates) + DECAY_CAMBRIDGE
    return rates - np.diag(leaving)


B = ALPHA_ATOMS_CM2_S_TO_KG_YR * np.array(SPEC.prod_coefficients) * DEFAULT_Q_STD


def _oracle(terms, y0: np.ndarray, t0: float, times: np.ndarray) -> np.ndarray:
    sol = solve_ivp(
        lambda t, y: _oracle_matrix(terms, t) @ y + B, (t0, times[-1]), y0,
        method="DOP853", t_eval=times, rtol=1e-13, atol=1e-15)
    return sol.y.T


def _limit_cycle(terms) -> np.ndarray:
    """State on 1 January of the repeating year: (I - Phi) y = d over one year."""
    def rhs(t, flat):
        Z = flat.reshape(22, 23)
        dZ = _oracle_matrix(terms, t) @ Z
        dZ[:, 22] += B
        return dZ.ravel()

    start = np.hstack([np.eye(22), np.zeros((22, 1))]).ravel()
    end = solve_ivp(rhs, (0.0, 1.0), start, method="DOP853", rtol=1e-13, atol=1e-16)
    Z = end.y[:, -1].reshape(22, 23)
    return np.linalg.solve(np.eye(22) - Z[:, :22], Z[:, 22])


def _permil(y: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return (np.asarray(y) - reference) / Y_SS * 1000.0


@pytest.mark.parametrize("terms", [{}, {k: (0.0, v[1]) for k, v in ALL_TERMS.items()}])
def test_zero_amplitude_reproduces_the_static_model(terms):
    spike = tt.MiyakeSpike(t_start=774.3, duration=0.5, fluence=60.0)
    starts, ends = jnp.arange(772.0, 780.0) + 0.33, jnp.arange(772.0, 780.0) + 0.75
    static = tt.ExactLinearSolver().predict_d14c(CBM, spike, starts, ends, box_indices=TROP_N)
    seasonal = _solver(terms).predict_d14c(CBM, spike, starts, ends, box_indices=TROP_N)
    np.testing.assert_allclose(seasonal, static, rtol=0, atol=1e-5)  # permil


def test_carbon_mass_and_radiocarbon_are_conserved_at_all_times():
    A_fn = _exchange(ALL_TERMS).matrix_A_fn(CBM)
    A0, M = np.asarray(CBM.matrix_A()), np.asarray(CBM.reservoir_masses())
    for t in np.linspace(773.0, 774.0, 13):
        A = np.asarray(A_fn(t))
        np.testing.assert_allclose(A, _oracle_matrix(ALL_TERMS, t), rtol=1e-12, atol=1e-14)
        # Net carbon into every box is unchanged, so masses stay fixed ...
        np.testing.assert_allclose((A - A0) @ M, 0.0, atol=1e-9)
        # ... and exchange only moves radiocarbon about: it is lost as in the static model.
        np.testing.assert_allclose(A.sum(axis=0), A0.sum(axis=0), rtol=0, atol=1e-13)
        for kind, (i_box, j_box) in PAIRS.items():
            i, j = CBM.topology.box_index(*i_box), CBM.topology.box_index(*j_box)
            np.testing.assert_allclose(A[j, i] * M[i], A[i, j] * M[j], rtol=1e-9, err_msg=kind)


def test_response_to_injected_radiocarbon_agrees_with_scipy():
    y0 = Y_SS.copy()
    y0[CBM.topology.box_index("Stratosphere", "north")] *= 1.3
    times = np.array([773.25, 773.5, 774.0, 774.6, 776.0, 783.0])
    steady = tt.SteadyProduction(rate=DEFAULT_Q_STD)
    got = _solver(ALL_TERMS).solve_trajectory(CBM, steady, times, t0=773.1, y0=y0)
    want = _oracle(ALL_TERMS, y0, 773.1, times)
    np.testing.assert_allclose(_permil(got, want), 0.0, atol=1e-5)
    # The season matters: the static model is permil away.
    assert np.abs(_permil(_oracle({}, y0, 773.1, times), want)).max() > 1.0


def test_spin_up_reaches_the_repeating_yearly_cycle():
    terms = {"north_stratosphere": (0.5, 0.37)}
    cycle = _limit_cycle(terms)
    times = np.array([1000.0, 1000.3, 1000.7])
    want = _oracle(terms, cycle, 1000.0, times)
    steady = tt.SteadyProduction(rate=DEFAULT_Q_STD)

    def error(**kwargs):
        got = _solver(terms, **kwargs).solve_trajectory(CBM, steady, times)
        # The two stratospheres and tropospheres. Slow stores such as sediments take
        # millennia to settle, but barely touch the air.
        return np.abs(_permil(got, want))[:, ATMOSPHERE].max()

    assert error() > 0.5  # the static equilibrium is not on the cycle
    assert error(t_equilibrium=950.0) < 2e-3
    assert error(t_equilibrium=900.0) < 5e-4


def _pulse_loss(
    parameters: jax.Array, built_on: tt.CarbonBoxModel = CBM, solved: tt.CarbonBoxModel = CBM
) -> jax.Array:
    """Weighted D14C after a spike; `built_on` makes the callable, `solved` is integrated."""
    amplitude, phase = parameters
    exchange = tt.SeasonalExchange((tt.SeasonalTerm("north_stratosphere", amplitude, phase),))
    solver = tt.DiffraxSolver(
        matrix_A_fn=exchange.matrix_A_fn(built_on), t_equilibrium=770.0, rtol=1e-11, atol=1e-11)
    spike = tt.MiyakeSpike(t_start=774.3, duration=0.5, fluence=60.0)
    starts = jnp.array([774.33, 775.33])
    d14c = solver.predict_d14c(solved, spike, starts, starts + 0.42, box_indices=TROP_N)
    return jnp.sum(d14c * jnp.array([1.0, 0.5]))


def test_gradients_match_finite_differences_under_jit():
    at = jnp.array([0.5, 0.37])
    value, grad = jax.jit(jax.value_and_grad(_pulse_loss))(at)
    loss = jax.jit(_pulse_loss)
    np.testing.assert_allclose(value, loss(at), rtol=1e-9)
    step = 1e-4
    numeric = [(loss(at + step * e) - loss(at - step * e)) / (2 * step) for e in jnp.eye(2)]
    assert np.all(np.abs(grad) > 0.1)
    np.testing.assert_allclose(grad, numeric, rtol=1e-5)


def _scaled_exchange(factor: jax.Array) -> tt.CarbonBoxModel:
    """Brehm21 with the northern stratosphere-troposphere carbon flux scaled, both ways."""
    north = {CBM.topology.box_index(name, "north") for name in ("Stratosphere", "Troposphere")}
    ends = zip(CBM.topology.edges_src, CBM.topology.edges_dst)
    edges = np.array([k for k, pair in enumerate(ends) if set(pair) == north])
    assert edges.size == 2
    fluxes = CBM.chart.edge_fluxes.at[edges].multiply(factor, unique_indices=True)
    return eqx.tree_at(lambda c: c.chart.edge_fluxes, CBM, fluxes)


def test_gradient_with_respect_to_a_box_model_rate():
    at = jnp.array([0.5, 0.37])
    # The callable is built once, on the unchanged model; the solver must still follow
    # the rates of the model it is given.
    grad = jax.jit(jax.grad(lambda k: _pulse_loss(at, CBM, _scaled_exchange(k))))(1.0)
    step = 1e-4
    high, low = (_scaled_exchange(1.0 + sign * step) for sign in (1.0, -1.0))
    numeric = (_pulse_loss(at, high, high) - _pulse_loss(at, low, low)) / (2 * step)
    assert abs(grad) > 0.1
    np.testing.assert_allclose(grad, numeric, rtol=1e-5)


def test_every_term_states_its_tier_and_citation():
    for kind, tier in [("north_stratosphere", "B"), ("south_stratosphere", "C"),
                       ("interhemispheric", "C"), ("north_air_sea", "C"), ("south_air_sea", "C")]:
        term = tt.SeasonalTerm(kind, 0.1, 0.5)
        assert term.tier == tier
        assert "doi:10." in term.citation
    assert tt.SeasonalExchange().terms == ()


@pytest.mark.parametrize(("make", "message"), [
    (lambda: tt.SeasonalTerm("biosphere", 0.1, 0.5), "carbon-12 cycle"),
    (lambda: tt.SeasonalTerm("polar_production", 0.1, 0.5), "production term"),
    (lambda: tt.SeasonalTerm("north", 0.1, 0.5), "Unknown seasonal term"),
    (lambda: tt.SeasonalTerm("north_stratosphere", 1.0, 0.5), "between -1 and 1"),
    (lambda: tt.SeasonalTerm("north_stratosphere", 0.1, np.nan), "finite"),
    (lambda: tt.SeasonalExchange((tt.SeasonalTerm("interhemispheric", 0.1, 0.5),)), "tier C"),
    (lambda: tt.SeasonalExchange((tt.SeasonalTerm("north_stratosphere", 0.1, 0.5),) * 2),
     "once"),
    (lambda: _exchange({"north_air_sea": (0.1, 0.5)}).matrix_A_fn(CBM), "box masses"),
    (lambda: _exchange(ALL_TERMS).matrix_A_fn(tt.load_preset("Guttler15")),
     "northern and southern"),
])
def test_refusals_say_why(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_time_varying_masses_are_refused():
    A_fn = _exchange(ALL_TERMS).matrix_A_fn(CBM)
    solver = tt.DiffraxSolver(matrix_A_fn=A_fn, masses_fn=lambda t: CBM.reservoir_masses())
    with pytest.raises(ValueError, match="fixed carbon masses"):
        solver.solve_delta_trajectory(CBM, tt.SteadyProduction(rate=DEFAULT_Q_STD), [1000.0])


def _reordered_brehm21() -> tuple[tt.CarbonBoxModel, np.ndarray]:
    """Brehm21 with the northern boxes listed first, and the old index of each new box."""
    order = sorted(range(22), key=lambda i: SPEC.hemispheres[i] != "north")
    new = {old: k for k, old in enumerate(order)}
    fields = ("box_names", "hemispheres", "masses", "prod_coefficients", "sink_rates")
    spec = dataclasses.replace(
        SPEC, **{f: tuple(getattr(SPEC, f)[i] for i in order) for f in fields},
        edges=tuple((new[a], new[b], flux) for a, b, flux in SPEC.edges),
        symmetric_edge_groups=None)
    return FixedCBM.from_spec(spec), np.array(order)


def test_terms_follow_the_boxes_of_the_model_being_solved():
    reordered, order = _reordered_brehm21()
    solver = _solver({"north_stratosphere": (0.5, 0.37)}, t_equilibrium=760.0)
    spike = tt.MiyakeSpike(t_start=774.3, duration=0.5, fluence=60.0)
    times = jnp.array([774.5, 775.5])
    original = solver.solve_delta_trajectory(CBM, spike, times)
    # The callable was built on the original order.
    moved = solver.solve_delta_trajectory(reordered, spike, times)
    np.testing.assert_allclose(moved, original[:, order], rtol=1e-8, atol=1e-8 * original.max())


@pytest.mark.parametrize("jit", [False, True])
def test_a_model_without_the_boxes_is_refused_at_solve_time(jit):
    solver = _solver({"north_stratosphere": (0.5, 0.37)})

    def solve(cbm):
        steady = tt.SteadyProduction(rate=DEFAULT_Q_STD)
        return solver.solve_delta_trajectory(cbm, steady, jnp.array([1000.0]))

    with pytest.raises(ValueError, match="northern and southern"):
        (eqx.filter_jit(solve) if jit else solve)(tt.load_preset("Guttler15"))


def test_an_unbalanced_exchange_is_refused_under_jit():
    north = CBM.topology.box_index("Stratosphere", "north")
    edge = [k for k, (a, b) in enumerate(zip(CBM.topology.edges_src, CBM.topology.edges_dst))
            if (a, b) == (north, TROP_N)]
    A_fn = _exchange({"north_stratosphere": (0.5, 0.37)}).matrix_A_fn(CBM)

    @jax.jit
    def matrix(factor):
        fluxes = CBM.chart.edge_fluxes.at[np.array(edge)].multiply(factor, unique_indices=True)
        return A_fn.matrix(eqx.tree_at(lambda c: c.chart.edge_fluxes, CBM, fluxes), 0.3)

    np.testing.assert_allclose(matrix(1.0), A_fn(0.3), rtol=1e-12)
    with pytest.raises(Exception, match="change the box masses"):
        matrix(1.1).block_until_ready()


def _window_dataset(starts: np.ndarray, ends: np.ndarray) -> tt.Dataset:
    zeros = np.zeros_like(starts)
    return tt.Dataset([tt.TreeRingSeries(
        np.floor(starts), zeros, zeros + 1.0, hemisphere="north", t_starts=starts, t_ends=ends,
        year_convention="explicit_bounds")])


def test_predictions_with_a_season_agree_with_scipy():
    terms = {"north_stratosphere": (0.5, 0.37)}
    production = tt.SteadyProduction(rate=DEFAULT_Q_STD) + tt.MiyakeSpike(
        t_start=774.3, duration=0.5, fluence=60.0)
    rate = eqx.filter_jit(production)
    cycle = _limit_cycle(terms)
    m_rel = np.asarray(CBM.relative_reservoir_masses())
    y_trop = Y_SS[list(CBM.topology.trop_box_indices)].sum()

    def rhs(t, y):
        return _oracle_matrix(terms, t) @ y + B / DEFAULT_Q_STD * float(rate(t))

    sol = solve_ivp(rhs, (772.0, 780.0), cycle, method="DOP853", rtol=1e-12, atol=1e-15,
                    max_step=0.05, dense_output=True)

    def d14c(times):
        return 1000.0 * (sol.sol(times)[TROP_N] / (y_trop * m_rel[TROP_N]) - 1.0)

    starts = np.arange(773.0, 779.0) + 0.33
    ends = starts + 0.42
    nodes, weights = np.polynomial.legendre.leggauss(60)
    binned = [0.5 * weights @ d14c(a + 0.21 * (nodes + 1.0)) for a in starts]
    model = tt.RadiocarbonModel(CBM, production, solver=_solver(terms, t_equilibrium=650.0))
    got = model.predict_d14c(_window_dataset(starts, ends), concat=True)
    np.testing.assert_allclose(got, binned, rtol=0, atol=1e-3)
    fine = model.predict_fine(starts, hemisphere="north")
    np.testing.assert_allclose(fine, d14c(starts), rtol=0, atol=1e-3)


_STEADY = tt.SteadyProduction(rate=DEFAULT_Q_STD)
_FIELD = tt.GaussianField.zeros(760.0, 790.0, n_grid=16, sigma=0.3, length_yr=5.0)
_STARTS = np.arange(772.0, 778.0) + 0.33
_DATA = _window_dataset(_STARTS, _STARTS + 0.42)


def _seasonal_model(production, **kwargs) -> tt.RadiocarbonModel:
    solver = _solver({"north_stratosphere": (0.5, 0.37)}, t_equilibrium=750.0, **kwargs)
    return tt.RadiocarbonModel(CBM, production, solver=solver)


@pytest.mark.parametrize(("production", "call"), [
    (_FIELD, lambda m: tt.fields.fit_ift_field(m, _DATA)),
    (_FIELD, lambda m: tt.fields.log_evidence(m, _DATA)),
    (_FIELD, lambda m: tt.fields.predict_field_d14c(m, _DATA)),
    (_STEADY + tt.HarmonicSolar(11.0), lambda m: tt.marginal_log_likelihood(m, _DATA)),
    (_STEADY + tt.GPProduction(tinygp.kernels.Matern32(scale=3.0), n_modes=8),
     lambda m: tt.marginal_log_likelihood(m, _DATA)),
    (_FIELD, lambda m: tt.marginal_log_likelihood(m, _DATA)),
    (tt.LogGaussianField.zeros(760.0, 790.0, n_grid=16),
     lambda m: tt.marginal_log_likelihood(m, _DATA)),
    (_STEADY, lambda m: m.impulse_response(jnp.arange(3.0), hemisphere="north")),
    (_STEADY, lambda m: m.transfer_function(jnp.arange(3.0), hemisphere="north")),
], ids=["field_fit", "evidence", "field_predict", "solar", "gp", "field", "log_field",
        "impulse", "transfer"])
def test_routines_that_would_ignore_the_season_refuse(production, call):
    with pytest.raises(ValueError, match="matrix_A_fn"):
        call(_seasonal_model(production))


def test_a_backend_that_would_ignore_the_season_is_refused():
    solver = tt.ModaxSolver(
        matrix_A_fn=_exchange(ALL_TERMS).matrix_A_fn(CBM),
        backend_fn=tt.DiffraxSolver().solve_delta_trajectory)
    with pytest.raises(ValueError, match="backend_fn"):
        solver.solve_delta_trajectory(CBM, _STEADY, [1000.0])


def test_marginalized_offsets_follow_the_season():
    model = _seasonal_model(_STEADY)
    cfg = tt.LinearMarginalConfig(offset_mode="shared", global_prior_sd=5.0)
    m_rel = np.asarray(CBM.relative_reservoir_masses())
    ratio = Y_SS[TROP_N] / Y_SS[list(CBM.topology.trop_box_indices)].sum() / m_rel[TROP_N]
    column = np.full(_STARTS.size, ratio)
    residual = -np.asarray(model.predict_d14c(_DATA, concat=True))  # the data are zero
    cov = np.eye(_STARTS.size) + 25.0 * np.outer(column, column)
    _, logdet = np.linalg.slogdet(2.0 * np.pi * cov)
    want = -0.5 * (residual @ np.linalg.solve(cov, residual) + logdet)
    got = tt.marginal_log_likelihood(model, _DATA, cfg)
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_a_model_lacking_a_box_gives_a_value_error():
    names = list(SPEC.box_names)
    names[SPEC.box_index("Stratosphere", "south")] = "Upper air"
    cbm = FixedCBM.from_spec(dataclasses.replace(SPEC, box_names=tuple(names)))
    with pytest.raises(ValueError, match="box this model lacks"):
        _exchange({"south_stratosphere": (0.1, 0.5)}).matrix_A_fn(cbm)
