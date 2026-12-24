"""F6: knot fields warn on sub-year structure; Suess masses/matrix pairs are checked."""

import warnings

import jax
import jax.numpy as jnp
import pytest

import ticktack.fields as F
from ticktack import DiffraxSolver, ModaxSolver, TreeRingSeries
from ticktack.production import SteadyProduction
from test_core_solvers import make_guttler15_fixed

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- knot fields

@pytest.mark.parametrize("cls", [F.GaussianField, F.LogGaussianField])
def test_annual_knots_with_long_correlation_are_silent(cls):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cls.zeros(1000.0, 1100.0, n_grid=101, length_yr=5.0)  # dt = 1 yr


@pytest.mark.parametrize("cls", [F.GaussianField, F.LogGaussianField])
def test_correlation_shorter_than_a_year_warns(cls):
    with pytest.warns(UserWarning, match="shorter than one year") as rec:
        cls.zeros(1000.0, 1100.0, n_grid=101, length_yr=0.4)
    msg = str(rec[0].message)
    assert "0.69" in msg and "annual" in msg  # default order 2: textbook length = sqrt(3) * 0.4


def test_correlation_shorter_than_knot_spacing_warns():
    # 100 knots over 400 yr is dt ~ 4.04 yr; a 2 yr correlation falls between knots.
    with pytest.warns(UserWarning, match="knot spacing") as rec:
        F.GaussianField.zeros(1000.0, 1400.0, n_grid=100, length_yr=2.0)
    assert "n_grid" in str(rec[0].message)


def test_kernel_length_is_checked_too():
    with pytest.warns(UserWarning, match="shorter than one year"):
        F.GaussianField.zeros(
            1000.0, 1100.0, n_grid=101, kernel=F.MaternSpectrum(length_yr=0.3)
        )


def test_traced_length_does_not_warn_or_fail():
    def f(length):
        fld = F.GaussianField.zeros(1000.0, 1100.0, n_grid=101, length_yr=length)
        return jnp.sum(fld.power_spectrum())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jax.grad(f)(jnp.asarray(0.4))


# --------------------------------------------------------------------- Suess

def _suess_pair():
    g15 = make_guttler15_fixed()
    m0, K0 = g15.reservoir_masses(), g15.rate_matrix_K()

    def masses_at(t):
        return m0.at[1].add(120.0 * (jnp.maximum(t - 1850.0, 0.0) / 100.0) ** 2)

    def matrix_A_at(t):
        return K0 * (m0 / masses_at(t))[None, :] - g15.decay_rate * jnp.eye(g15.n_boxes)

    return g15, masses_at, matrix_A_at


def _solve(solver, cbm):
    return solver.solve_delta_trajectory(
        cbm, SteadyProduction(), jnp.array([1900.0, 1950.0])
    )


def test_consistent_pair_passes():
    g15, masses_at, matrix_A_at = _suess_pair()
    out = _solve(DiffraxSolver(
        "Tsit5", masses_fn=masses_at, matrix_A_fn=matrix_A_at, t_equilibrium=1850.0
    ), g15)
    assert jnp.all(jnp.isfinite(out))


def test_modax_checks_the_pair_before_solving():
    g15, masses_at, _ = _suess_pair()
    with pytest.raises(ValueError, match="matrix_A_fn"):
        _solve(ModaxSolver("Tsit5", masses_fn=masses_at), g15)


def test_masses_fn_without_matrix_A_fn_raises():
    g15, masses_at, _ = _suess_pair()
    with pytest.raises(ValueError, match="matrix_A_fn"):
        _solve(DiffraxSolver("Tsit5", masses_fn=masses_at), g15)


def test_matrix_A_fn_inconsistent_with_masses_raises():
    g15, masses_at, _ = _suess_pair()
    A0 = g15.matrix_A()
    with pytest.raises(ValueError, match="consistent"):
        _solve(DiffraxSolver("Tsit5", masses_fn=masses_at, matrix_A_fn=lambda t: A0), g15)


def test_constant_masses_fn_equal_to_default_passes():
    g15 = make_guttler15_fixed()
    m0 = g15.reservoir_masses()
    out = _solve(DiffraxSolver("Tsit5", masses_fn=lambda t: m0), g15)
    assert jnp.all(jnp.isfinite(out))


def test_wrong_shape_raises():
    g15, masses_at, matrix_A_at = _suess_pair()
    with pytest.raises(ValueError, match="shape"):
        _solve(
            DiffraxSolver("Tsit5", masses_fn=lambda t: masses_at(t)[:-1], matrix_A_fn=matrix_A_at),
            g15,
        )


# ------------------------------------------------- review follow-ups (Carbon)

def test_matern_uses_textbook_length_scale():
    # order=2: length_scale = sqrt(3) * length_yr = 1.37 yr > 1, so no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F.GaussianField.zeros(1000.0, 1100.0, n_grid=101, kernel=F.MaternSpectrum(length_yr=0.79))
    # order=3, length_scale=1.8: length_yr = 0.805, textbook length 1.8 > 1, so no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F.GaussianField.zeros(
            1000.0, 1100.0, n_grid=101, kernel=F.MaternSpectrum(length_scale=1.8, order=3.0)
        )


def test_sum_kernel_checks_its_smooth_part_and_ignores_unused_default():
    kernel = F.MaternSpectrum(length_yr=0.2) + F.QuasiPeriodicSpectrum(period_yr=11.0)
    with pytest.warns(UserWarning, match="shorter than one year"):
        F.GaussianField.zeros(1000.0, 1100.0, n_grid=101, kernel=kernel)
    with warnings.catch_warnings():  # no smooth part: the unused length_yr=5 default is ignored
        warnings.simplefilter("error")
        F.GaussianField.zeros(
            1000.0, 1400.0, n_grid=50, kernel=F.QuasiPeriodicSpectrum(period_yr=22.0)
        )


def test_warning_points_at_the_caller():
    with pytest.warns(UserWarning) as rec:
        F.GaussianField.zeros(1000.0, 1100.0, n_grid=101, length_yr=0.4)
    assert rec[0].filename == __file__


def test_strong_inconsistency_is_caught_even_with_big_sink_mass():
    # +2% tropospheric dilution with the default matrix: the old norm scaling let this pass.
    g15 = make_guttler15_fixed()
    m0 = g15.reservoir_masses()
    with pytest.raises(ValueError, match="not consistent"):
        _solve(DiffraxSolver("Tsit5", masses_fn=lambda t: m0.at[1].mul(1.02)), g15)


def test_zero_transport_matrix_is_caught():
    g15, masses_at, _ = _suess_pair()
    zero_A = -g15.decay_rate * jnp.eye(g15.n_boxes)
    with pytest.raises(ValueError, match="not consistent"):
        _solve(DiffraxSolver("Tsit5", masses_fn=masses_at, matrix_A_fn=lambda t: zero_A), g15)


def test_sink_aware_pair_formula_passes():
    g15, masses_at, _ = _suess_pair()
    A0, m0, lam = g15.matrix_A(), g15.reservoir_masses(), g15.decay_rate
    eye = jnp.eye(g15.n_boxes)

    def A_fn(t):
        return (A0 + lam * eye) * (m0 / masses_at(t))[None, :] - lam * eye

    solver = DiffraxSolver(
        "Tsit5", masses_fn=masses_at, matrix_A_fn=A_fn, t_equilibrium=1850.0
    )
    out = _solve(solver, g15)
    assert jnp.all(jnp.isfinite(out))


def test_modax_checks_even_with_backend_fn():
    g15, masses_at, _ = _suess_pair()
    solver = ModaxSolver("Tsit5", masses_fn=masses_at, backend_fn=lambda *a, **k: 0.0)
    with pytest.raises(ValueError, match="not consistent"):
        _solve(solver, g15)


def test_warning_from_inside_the_fields_package_points_at_the_caller():
    # evidence_grid builds the field from another module of ticktack.fields than the one
    # that warns; the warning must still name the user's line.
    g15 = make_guttler15_fixed()
    years = jnp.arange(1900.0, 1910.0)
    series = TreeRingSeries(years, jnp.zeros(10), jnp.ones(10), hemisphere="north")
    with pytest.warns(UserWarning, match="shorter than one year") as rec:
        F.evidence_grid(
            g15, series, sigmas=[0.2], lengths_yr=[0.4], field_kind="log_gaussian", n_grid=16
        )
    assert {r.filename for r in rec if "shorter than one year" in str(r.message)} == {__file__}
