"""Independent unit and oracle tests for Package 7 (`fields.py` setup deduplication & Rule 10)."""

from __future__ import annotations

import math
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ticktack import fields as tt_fields
from ticktack.cbm import CarbonBoxModel, SubspaceCBM
from ticktack.constants import ALPHA_ATOMS_CM2_S_TO_KG_YR
from ticktack.data import Dataset, TreeRingSeries
from ticktack.fields import (
    GaussianField,
    LogGaussianField,
    MaternSpectrum,
    SquaredExpSpectrum,
    _FieldBase,
    _FieldNuisanceConfig,
    _GPSetupConfig,
    _prepare_fitted_field,
    _prepare_gp_kernel_setup,
    _prepare_whitened_field,
    _whiten_vec_and_mat_qr,
    build_dct_response_operator,
    dct_knot_variance,
    error_scale,
    evidence_grid,
    fit_ift_field,
    idct2,
    laplace_samples,
    log_evidence,
    optimize_gp_kernel,
    select_gp_kernel,
    stationary_cbm_spectral_cov,
)
from ticktack.linear import hierarchical_offset_design
from ticktack.model import RadiocarbonModel
from ticktack.presets import load_preset
from ticktack.production import MiyakeSpike, SteadyProduction
from ticktack.solvers import ExactLinearSolver


def _make_asymmetric_dataset() -> tuple[CarbonBoxModel, Dataset]:
    """Build an asymmetric two-series radiocarbon dataset with unequal noise and lengths."""
    cbm = load_preset("Brehm21")
    rng = np.random.default_rng(7742026)

    years_a = np.arange(768.0, 783.0, 1.0, dtype=np.float64)
    sigma_a = np.linspace(1.1, 1.9, years_a.size, dtype=np.float64)
    d14c_a = (
        4.2
        + 3.1 * np.sin(0.45 * (years_a - 768.0))
        + 2.4 * np.exp(-0.5 * ((years_a - 775.2) / 1.4) ** 2)
        + rng.normal(0.0, 0.7, size=years_a.size)
    )
    series_a = TreeRingSeries(years_a, d14c_a, sigma_a, hemisphere="north", name="lab_alpha")

    years_b = np.arange(770.0, 781.0, 1.0, dtype=np.float64)
    sigma_b = np.linspace(1.6, 2.5, years_b.size, dtype=np.float64)
    d14c_b = (
        2.9
        + 2.8 * np.sin(0.45 * (years_b - 768.0) + 0.1)
        + 2.1 * np.exp(-0.5 * ((years_b - 775.2) / 1.4) ** 2)
        + rng.normal(0.0, 0.9, size=years_b.size)
    )
    series_b = TreeRingSeries(years_b, d14c_b, sigma_b, hemisphere="north", name="lab_beta")

    return cbm, Dataset((series_a, series_b), name="pkg7_asym")


def _dense_mvn_log_evidence(
    cbm: CarbonBoxModel,
    ds: Dataset,
    field: GaussianField,
    *,
    offset_mode: str = "hierarchical",
    global_sd: float = 180.0,
    lab_sd: float = 2.3,
    extra_prod: SteadyProduction | MiyakeSpike | None = None,
    prehistory_kernel: MaternSpectrum | SquaredExpSpectrum | None = None,
    include_field_initial_cov: bool = True,
    q_std: float = 1.85,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Independent dense NumPy MVN log-evidence and marginal covariance oracle."""
    op = build_dct_response_operator(
        cbm, ds, t_start=field.t_start, t_end=field.t_end, n_grid=field.n_grid, q_std=q_std
    )
    spec = np.asarray(field.power_spectrum(), dtype=np.float64)
    h_field = np.asarray(op.w_dct, dtype=np.float64) * np.sqrt(np.maximum(spec, 0.0))[None, :]
    cov = np.diag(np.asarray(ds.sigma_flat, dtype=np.float64) ** 2) + h_field @ h_field.T

    if offset_mode == "hierarchical":
        x_off, _, sd_off = hierarchical_offset_design(
            ds.series_indices,
            ds.n_series,
            box_activity_ratios=op.box_activity_ratios,
            global_prior_sd=global_sd,
            lab_prior_sd=lab_sd,
        )
        x_np = np.asarray(x_off, dtype=np.float64)
        s_np = np.asarray(sd_off, dtype=np.float64)
        cov = cov + (x_np * (s_np**2)[None, :]) @ x_np.T

    active_kern = prehistory_kernel if prehistory_kernel is not None else (
        field.effective_kernel if include_field_initial_cov else None
    )
    if active_kern is not None:
        omega_bounds = tt_fields._field_omega_bounds(field.n_grid, field.dt)
        cov_y0, _ = stationary_cbm_spectral_cov(
            cbm.matrix_A(),
            cbm.production_vector(),
            active_kern,
            alpha_unit=ALPHA_ATOMS_CM2_S_TO_KG_YR,
            omega_bounds=omega_bounds,
        )
        b_init = np.asarray(op.init_state_basis, dtype=np.float64)
        cov = cov + b_init @ np.asarray(cov_y0, dtype=np.float64) @ b_init.T

    extra_exc = np.zeros((ds.n_obs,), dtype=np.float64)
    if extra_prod is not None:
        extras = (("production.extra", extra_prod),)
        extra_exc = np.asarray(
            tt_fields._eval_extra_terms_d14c(
                cbm,
                ExactLinearSolver(),
                ds,
                extras,
                q_std,
                ALPHA_ATOMS_CM2_S_TO_KG_YR,
                op.steady_unit_response,
            ),
            dtype=np.float64,
        )

    resid = np.asarray(ds.d14c_flat, dtype=np.float64) - np.asarray(op.ss_d14c, dtype=np.float64) - extra_exc
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0.0
    quad = float(resid @ np.linalg.solve(cov, resid))
    ln_z = -0.5 * (quad + float(logdet) + ds.n_obs * math.log(2.0 * math.pi))
    return ln_z, resid, cov


def _make_subspace_cbm(cbm: CarbonBoxModel) -> SubspaceCBM:
    """Construct a deterministic 1-mode SubspaceCBM from a balanced preset."""
    bal = load_preset("Brehm21", kind="balanced")
    base_lr = np.asarray(bal.log_rates_free, dtype=np.float64)
    basis = np.zeros((base_lr.shape[0], 1), dtype=np.float64)
    basis[0, 0] = 0.04
    return SubspaceCBM(
        topology=bal.topology,
        base_log_rates_free=base_lr,
        basis=basis,
        base_log_total_mass=float(bal.log_total_mass),
        alpha=jnp.asarray([0.1], dtype=jnp.float64),
        prod_weights=bal.prod_weights,
        tie_matrix=bal.tie_matrix_rows,
        decay_rate=bal.decay_rate,
    )


# =============================================================================
# 1. _FieldBase Constructor Deduplication
# =============================================================================


def test_field_base_init_deduplication_and_validation() -> None:
    assert not hasattr(tt_fields, "_validate_field_init")
    assert hasattr(_FieldBase, "_init_base_fields")

    z = np.linspace(-0.4, 0.7, 16, dtype=np.float64)
    tmpl = np.linspace(0.5, 1.5, 16, dtype=np.float64)
    kern = SquaredExpSpectrum(sigma=0.35, length_yr=6.5)

    for cls in (GaussianField, LogGaussianField):
        f = cls(z, 760.0, 785.0, sigma=0.0, length_yr=4.5, order=2.5, kernel=kern, template=tmpl)
        np.testing.assert_allclose(np.asarray(f.latent), z)
        assert f.t_start == 760.0 and f.t_end == 785.0
        assert float(f.sigma) == 0.0
        assert float(f.length_yr) == 4.5
        assert float(f.order) == 2.5
        assert f.kernel is kern
        np.testing.assert_allclose(np.asarray(f.template), tmpl)

        with pytest.raises(ValueError, match="1D with length >= 2"):
            cls(np.zeros((2, 4)), 760.0, 785.0)
        with pytest.raises(ValueError, match="1D with length >= 2"):
            cls(np.zeros((1,)), 760.0, 785.0)
        with pytest.raises(ValueError, match="t_end > t_start"):
            cls(z, 785.0, 785.0)
        with pytest.raises(ValueError, match="t_end > t_start"):
            cls(z, 760.0, math.inf)
        with pytest.raises(ValueError, match="sigma"):
            cls(z, 760.0, 785.0, sigma=-0.1)
        with pytest.raises(ValueError, match="length_yr"):
            cls(z, 760.0, 785.0, length_yr=0.0)
        with pytest.raises(TypeError, match="SpectralKernel"):
            cls(z, 760.0, 785.0, kernel="matern32")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="template shape"):
            cls(z, 760.0, 785.0, template=np.ones(8))

    with pytest.raises(ValueError, match="q_mean"):
        LogGaussianField(z, 760.0, 785.0, q_mean=0.0)
    with pytest.raises(ValueError, match="mean_floor"):
        LogGaussianField(z, 760.0, 785.0, mean_floor=-1e-3)
    with pytest.raises(ValueError, match="strictly positive peak"):
        LogGaussianField(z, 760.0, 785.0, template=np.zeros_like(z))


# =============================================================================
# 2. _prepare_field_fit Parity, Precedence, & Dense MVN Oracle
# =============================================================================


def test_prepared_field_fit_matches_dense_mvn_and_prehistory_precedence() -> None:
    cbm, ds = _make_asymmetric_dataset()
    q_std = 1.85
    g_sd, l_sd = 180.0, 2.3
    field = GaussianField(
        np.linspace(-0.2, 0.3, 24, dtype=np.float64),
        756.0,
        785.0,
        sigma=0.38,
        length_yr=4.2,
        order=2.0,
    )
    extra = SteadyProduction(1.92)
    model = RadiocarbonModel(cbm=cbm, production=extra + field, q_std=q_std)
    alt_kern = SquaredExpSpectrum(sigma=0.6, length_yr=7.0)

    # Case A: default field-derived stationary pre-history + hierarchical offsets
    fit_res = fit_ift_field(
        model, ds, offset_mode="hierarchical", global_offset_prior_sd=g_sd, lab_offset_prior_sd=l_sd
    )
    oracle_dyn, _, _ = _dense_mvn_log_evidence(
        cbm, ds, field, offset_mode="hierarchical", global_sd=g_sd, lab_sd=l_sd,
        extra_prod=extra, include_field_initial_cov=True, q_std=q_std,
    )
    assert math.isclose(float(fit_res.log_evidence), oracle_dyn, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(float(log_evidence(fit_res)), oracle_dyn, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        float(log_evidence(fit_res, ds)), oracle_dyn, rel_tol=1e-11, abs_tol=1e-11
    )
    assert math.isclose(
        float(
            log_evidence(
                model, ds, offset_mode="hierarchical", global_offset_prior_sd=g_sd, lab_offset_prior_sd=l_sd
            )
        ),
        oracle_dyn,
        rel_tol=1e-11,
        abs_tol=1e-11,
    )

    # Case B: include_field_initial_cov=False clears inherited fit_res.prehistory_root_y0
    oracle_no_init, _, _ = _dense_mvn_log_evidence(
        cbm, ds, field, offset_mode="hierarchical", global_sd=g_sd, lab_sd=l_sd,
        extra_prod=extra, include_field_initial_cov=False, q_std=q_std,
    )
    assert abs(oracle_dyn - oracle_no_init) > 1e-3  # non-degenerate check
    lnz_no_init_res = float(log_evidence(fit_res, ds, include_field_initial_cov=False))
    lnz_no_init_mdl = float(
        log_evidence(
            model, ds, offset_mode="hierarchical", global_offset_prior_sd=g_sd,
            lab_offset_prior_sd=l_sd, include_field_initial_cov=False,
        )
    )
    assert math.isclose(lnz_no_init_res, oracle_no_init, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(lnz_no_init_mdl, oracle_no_init, rel_tol=1e-11, abs_tol=1e-11)

    # Case B2: np.bool_(False) also clears inherited fit_res.prehistory_root_y0
    lnz_np_false = float(log_evidence(fit_res, ds, include_field_initial_cov=np.bool_(False)))
    assert math.isclose(lnz_np_false, oracle_no_init, rel_tol=1e-11, abs_tol=1e-11)

    # Case C: explicit prehistory_kernel overrides both inherited root_y0 and include_field_initial_cov=False
    oracle_alt, _, _ = _dense_mvn_log_evidence(
        cbm, ds, field, offset_mode="hierarchical", global_sd=g_sd, lab_sd=l_sd,
        extra_prod=extra, prehistory_kernel=alt_kern, include_field_initial_cov=False, q_std=q_std,
    )
    assert abs(oracle_alt - oracle_dyn) > 1e-3
    lnz_alt = float(
        log_evidence(fit_res, ds, prehistory_kernel=alt_kern, include_field_initial_cov=False)
    )
    assert math.isclose(lnz_alt, oracle_alt, rel_tol=1e-11, abs_tol=1e-11)

    # Case D: laplace_samples parity across all returned arrays (latents, q, d14c_pred, initial_state*)
    key = jax.random.PRNGKey(17)
    s_from_res = laplace_samples(fit_res, ds, n_samples=12, rng_key=key)
    s_from_mdl = laplace_samples(
        model, ds, n_samples=12, rng_key=key, global_offset_prior_sd=g_sd, lab_offset_prior_sd=l_sd
    )
    for k in ("latents", "delta_q", "q", "d14c_pred", "initial_state", "initial_state_d14c"):
        assert k in s_from_res and k in s_from_mdl
        np.testing.assert_allclose(
            np.asarray(s_from_res[k]), np.asarray(s_from_mdl[k]), rtol=1e-11, atol=1e-11
        )
    s_no_init = laplace_samples(fit_res, ds, n_samples=8, rng_key=key, include_field_initial_cov=False)
    assert "initial_state" not in s_no_init and "initial_state_d14c" not in s_no_init


def _dense_flat_per_series_log_evidence(
    cbm: CarbonBoxModel,
    ds: Dataset,
    field: GaussianField,
    *,
    scale: float,
    q_std: float = 1.8,
) -> float:
    """Independent dense NumPy orthogonal-projection marginal log-evidence for flat_per_series."""
    op = build_dct_response_operator(
        cbm, ds, t_start=field.t_start, t_end=field.t_end, n_grid=field.n_grid, q_std=q_std
    )
    inv_sig = 1.0 / np.asarray(ds.sigma_flat, dtype=np.float64)
    spec = np.asarray(field.power_spectrum(), dtype=np.float64)
    j_field = inv_sig[:, None] * (
        np.asarray(op.w_dct, dtype=np.float64) * np.sqrt(np.maximum(spec, 0.0))[None, :]
    )
    omega_bounds = tt_fields._field_omega_bounds(field.n_grid, field.dt)
    _, root_y0 = stationary_cbm_spectral_cov(
        cbm.matrix_A(),
        cbm.production_vector(),
        field.effective_kernel,
        alpha_unit=ALPHA_ATOMS_CM2_S_TO_KG_YR,
        omega_bounds=omega_bounds,
    )
    j_init = inv_sig[:, None] * (
        np.asarray(op.init_state_basis, dtype=np.float64) @ np.asarray(root_y0, dtype=np.float64)
    )
    j_full = np.hstack([j_field, j_init])
    x_raw = inv_sig * (
        np.asarray(ds.d14c_flat, dtype=np.float64) - np.asarray(op.ss_d14c, dtype=np.float64)
    )

    # Orthonormal basis for the orthogonal complement of per-series constant columns.
    q_cols: list[np.ndarray] = []
    cursor = 0
    for s in ds.series:
        sl = slice(cursor, cursor + s.n_obs)
        col = np.zeros((ds.n_obs,), dtype=np.float64)
        w_s = inv_sig[sl] * np.asarray(op.box_activity_ratios[sl], dtype=np.float64)
        col[sl] = w_s / np.linalg.norm(w_s)
        q_cols.append(col)
        cursor += s.n_obs
    q_mat = np.column_stack(q_cols)
    u_all, _, _ = np.linalg.svd(q_mat, full_matrices=True)
    q_perp = u_all[:, len(q_cols) :]  # (n_obs, n_obs - n_series), orthonormal complement

    y_p = q_perp.T @ x_raw
    j_p = q_perp.T @ j_full
    n_eff = y_p.size
    cov_p = (scale**2) * np.eye(n_eff, dtype=np.float64) + j_p @ j_p.T
    sign, logdet = np.linalg.slogdet(cov_p)
    assert sign > 0.0
    quad = float(y_p @ np.linalg.solve(cov_p, y_p))
    return -0.5 * (quad + float(logdet) + n_eff * math.log(2.0 * math.pi))


def test_error_scale_parity_and_mackay_stationary_equation() -> None:
    cbm, ds = _make_asymmetric_dataset()
    field = GaussianField.zeros(756.0, 785.0, n_grid=20, sigma=0.35, length_yr=4.0)
    model = RadiocarbonModel(cbm=cbm, production=field, q_std=1.8)
    fit_res = fit_ift_field(model, ds, offset_mode="hierarchical", global_offset_prior_sd=160.0, lab_offset_prior_sd=2.0)

    for mode in ("hierarchical", "none", "flat_per_series"):
        s_res = float(error_scale(fit_res, ds, offset_mode=mode))
        s_mdl = float(
            error_scale(
                model, ds, offset_mode=mode, global_offset_prior_sd=160.0, lab_offset_prior_sd=2.0
            )
        )
        assert math.isclose(s_res, s_mdl, rel_tol=1e-10, abs_tol=1e-10)

        by_res = error_scale(fit_res, ds, by_series=True, offset_mode=mode, rtol=1e-6)
        by_mdl = error_scale(
            model,
            ds,
            by_series=True,
            offset_mode=mode,
            global_offset_prior_sd=160.0,
            lab_offset_prior_sd=2.0,
            rtol=1e-6,
        )
        assert isinstance(by_res, dict) and isinstance(by_mdl, dict)
        for name in ds.series_names:
            assert math.isclose(by_res[name], by_mdl[name], rel_tol=1e-9, abs_tol=1e-9)

        # Independent oracle: s_hat must be a strict local maximum of the exact dense
        # marginal log-evidence with respect to global error scale s (d ln Z / ds = 0, d^2 < 0).
        eps = 1e-4 * s_res
        if mode == "flat_per_series":
            f0 = _dense_flat_per_series_log_evidence(cbm, ds, field, scale=s_res, q_std=1.8)
            fp = _dense_flat_per_series_log_evidence(cbm, ds, field, scale=s_res + eps, q_std=1.8)
            fm = _dense_flat_per_series_log_evidence(cbm, ds, field, scale=s_res - eps, q_std=1.8)
        else:
            f0 = _dense_mvn_log_evidence(
                cbm, ds.with_error_scale(s_res), field, offset_mode=mode,
                global_sd=160.0, lab_sd=2.0, include_field_initial_cov=True, q_std=1.8,
            )[0]
            fp = _dense_mvn_log_evidence(
                cbm, ds.with_error_scale(s_res + eps), field, offset_mode=mode,
                global_sd=160.0, lab_sd=2.0, include_field_initial_cov=True, q_std=1.8,
            )[0]
            fm = _dense_mvn_log_evidence(
                cbm, ds.with_error_scale(s_res - eps), field, offset_mode=mode,
                global_sd=160.0, lab_sd=2.0, include_field_initial_cov=True, q_std=1.8,
            )[0]
        d1 = (fp - fm) / (2.0 * eps)
        d2 = (fp - 2.0 * f0 + fm) / (eps**2)
        assert abs(d1) < 1e-6
        assert d2 < 0.0


def test_prepare_field_fit_error_guards() -> None:
    cbm, ds = _make_asymmetric_dataset()
    field = GaussianField.zeros(756.0, 785.0, n_grid=16, sigma=0.3, length_yr=4.0)
    model = RadiocarbonModel(cbm=cbm, production=field)
    fit_res = fit_ift_field(model, ds, lab_offset_prior_sd=0.0)

    with pytest.raises(TypeError, match="RadiocarbonModel"):
        fit_ift_field(fit_res, ds)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offset_mode"):
        fit_ift_field(model, ds, offset_mode=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RadiocarbonModel or IFTFieldFitResult"):
        _prepare_whitened_field("not_a_model", ds, _FieldNuisanceConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RadiocarbonModel or IFTFieldFitResult"):
        _prepare_fitted_field("not_a_model", ds, _FieldNuisanceConfig())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dataset must be provided"):
        log_evidence(model, None)
    with pytest.raises(ValueError, match="dataset must be provided"):
        laplace_samples(model, None)
    with pytest.raises(ValueError, match="dataset must be provided"):
        error_scale(model, None)
    with pytest.raises(ValueError, match="offset_mode"):
        log_evidence(model, ds, offset_mode="flat_per_series")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offset_mode"):
        log_evidence(model, ds, offset_mode="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offset_mode"):
        error_scale(model, ds, offset_mode="bogus")  # type: ignore[arg-type]


# =============================================================================
# 3. _prepare_gp_kernel_setup Parity Across evidence_grid, optimize_gp_kernel, select_gp_kernel
# =============================================================================


def test_evidence_grid_matches_dense_mvn_with_dynamic_prehistory_and_spike() -> None:
    cbm, ds = _make_asymmetric_dataset()
    sigmas = [0.22, 0.55]
    lengths = [2.5, 6.5]
    spike = MiyakeSpike(t_start=774.6, duration=0.35, fluence=1.7)

    for inc_init in (True, False):
        grid = evidence_grid(
            cbm,
            ds,
            sigmas,
            lengths,
            order=2.0,
            field_kind="gaussian",
            extra_production=spike,
            n_grid=24,
            pad_years=8.0,
            offset_mode="hierarchical",
            q_std=1.85,
            include_field_initial_cov=inc_init,
        )
        op = grid.best_fit.operator
        for i, s_val in enumerate(sigmas):
            for j, l_val in enumerate(lengths):
                gf = GaussianField.from_operator(op, sigma=s_val, length_yr=l_val, order=2.0)
                oracle_lnz, _, _ = _dense_mvn_log_evidence(
                    cbm, ds, gf, offset_mode="hierarchical", global_sd=200.0, lab_sd=1.5,
                    extra_prod=spike, include_field_initial_cov=inc_init, q_std=1.85,
                )
                assert math.isclose(
                    float(grid.log_evidence[i, j]), oracle_lnz, rel_tol=1e-11, abs_tol=1e-11
                )


def test_optimize_and_select_gp_kernel_share_identical_setup_and_cbm_guards() -> None:
    cbm, ds = _make_asymmetric_dataset()
    spike = MiyakeSpike(t_start=774.5, duration=0.4, fluence=1.4)
    spike_priors = {"t_start": (774.5, 1.0), "log_fluence": (0.2, 0.8)}

    # Verify _prepare_gp_kernel_setup builds dynamic-prehistory QR columns cleanly
    cfg = _GPSetupConfig(
        extra_production=spike, optimize_spike=False, spike_priors=spike_priors,
        include_field_initial_cov=True, n_grid=20, pad_years=6.0, q_std=1.8,
    )
    setup = _prepare_gp_kernel_setup(cbm, ds, cfg)
    assert setup.dynamic_prehistory is True
    assert setup.whitened.init_eff is not None
    assert setup.whitened.init_eff.shape == (ds.n_obs, cbm.n_boxes)
    assert setup.whitened.unit_spike_eff is not None
    assert setup.whitened.unit_spike_eff.shape == (ds.n_obs,)
    assert setup.whitened.pre_resolvents is not None
    assert setup.spike_log_fluence_prior == (0.2, 0.8)

    # Shared field_kind validation across evidence_grid, optimize_gp_kernel, select_gp_kernel
    with pytest.raises(ValueError, match="field_kind"):
        evidence_grid(cbm, ds, [0.3], [4.0], field_kind="Gaussian", n_grid=16)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="field_kind"):
        optimize_gp_kernel(cbm, ds, "matern32", field_kind="Gaussian", n_grid=16)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="field_kind"):
        select_gp_kernel(cbm, ds, ["matern32"], field_kind="log-gaussian", n_grid=16)  # type: ignore[arg-type]

    # Exact parity between optimize_gp_kernel and 1-candidate select_gp_kernel
    key = jax.random.PRNGKey(29)
    subkeys = jax.random.split(key, 2)
    opt_res = optimize_gp_kernel(
        cbm, ds, "matern32", extra_production=spike, spike_priors=spike_priors,
        multi_start=1, n_grid=20, pad_years=6.0, q_std=1.8, rng_key=subkeys[0],
    )
    sel_res = select_gp_kernel(
        cbm, ds, ["matern32"], extra_production=spike, spike_priors=spike_priors,
        multi_start=1, n_grid=20, pad_years=6.0, n_posterior_samples=8, q_std=1.8, rng_key=key,
    )
    assert math.isclose(
        float(opt_res.log_evidence), float(sel_res.best_result.log_evidence), rel_tol=1e-10, abs_tol=1e-10
    )
    assert math.isclose(
        float(opt_res.log_hyper_evidence),
        float(sel_res.best_result.log_hyper_evidence),
        rel_tol=1e-10,
        abs_tol=1e-10,
    )

    # Shared optimize_cbm validation across optimize_gp_kernel and select_gp_kernel
    with pytest.warns(UserWarning, match="requires a SubspaceCBM"):
        optimize_gp_kernel(
            cbm, ds, "matern32", optimize_cbm=True, multi_start=1, n_grid=16, pad_years=6.0
        )
    with pytest.warns(UserWarning, match="requires a SubspaceCBM"):
        select_gp_kernel(
            cbm, ds, ["matern32"], optimize_cbm=True, multi_start=1, n_grid=16, pad_years=6.0,
            n_posterior_samples=6,
        )
    with pytest.raises(ValueError, match="cbm_prior_sd"):
        optimize_gp_kernel(cbm, ds, "matern32", optimize_cbm=True, cbm_prior_sd=-1.0, n_grid=16)
    with pytest.raises(ValueError, match="cbm_prior_sd"):
        select_gp_kernel(cbm, ds, ["matern32"], optimize_cbm=True, cbm_prior_sd=0.0, n_grid=16)

    sub_cbm = _make_subspace_cbm(cbm)
    with pytest.raises(NotImplementedError, match="field_kind='gaussian'"):
        optimize_gp_kernel(sub_cbm, ds, "matern32", field_kind="log_gaussian", optimize_cbm=True, n_grid=16)
    with pytest.raises(NotImplementedError, match="field_kind='gaussian'"):
        select_gp_kernel(sub_cbm, ds, ["matern32"], field_kind="log_gaussian", optimize_cbm=True, n_grid=16)

    # SubspaceCBM happy path exercises _build_cbm_opt_spec in both entry points
    opt_sub = optimize_gp_kernel(
        sub_cbm, ds, "matern32", optimize_cbm=True, multi_start=1, n_grid=16, pad_years=6.0
    )
    sel_sub = select_gp_kernel(
        sub_cbm, ds, ["matern32"], optimize_cbm=True, multi_start=1, n_grid=16, pad_years=6.0,
        n_posterior_samples=6,
    )
    assert opt_sub.alpha_opt is not None and sel_sub.best_result.alpha_opt is not None
    assert math.isfinite(float(opt_sub.log_hyper_evidence))
    assert math.isfinite(float(sel_sub.best_result.log_hyper_evidence))


def test_log_gaussian_w_grid_whitening_matches_dense_oracle() -> None:
    """Independent dense NumPy oracle for the log_gaussian w_grid whitening path."""
    cbm, ds = _make_asymmetric_dataset()
    q_std = 1.85
    n_grid = 14
    pad_years = 6.0
    kern = MaternSpectrum(sigma=0.28, length_yr=4.5, order=2.0, zero_mode=True)
    # Generic off-optimum asymmetric latent vector (non-zero gradient and curvature)
    z_test = np.linspace(-0.35, 0.45, n_grid, dtype=np.float64) + 0.12 * np.sin(
        np.arange(n_grid, dtype=np.float64)
    )
    z_jax = jnp.asarray(z_test, dtype=jnp.float64)

    # Confirm Gaussian path skips w_grid whitening while log_gaussian populates it
    setup_g = _prepare_gp_kernel_setup(
        cbm,
        ds,
        _GPSetupConfig(
            field_kind="gaussian",
            include_field_initial_cov=True,
            n_grid=n_grid,
            pad_years=pad_years,
            q_std=q_std,
        ),
    )
    assert setup_g.whitened.w_grid_eff.shape == (ds.n_obs, 0)

    for inc_init in (False, True):
        cfg = _GPSetupConfig(
            field_kind="log_gaussian",
            include_field_initial_cov=inc_init,
            n_grid=n_grid,
            pad_years=pad_years,
            offset_mode="hierarchical",
            q_std=q_std,
        )
        setup = _prepare_gp_kernel_setup(cbm, ds, cfg)
        w = setup.whitened
        assert w.w_grid_eff.shape == (ds.n_obs, n_grid)
        op = setup.op
        spec = kern.spectrum(n_grid, op.dt)
        amp = tt_fields._safe_sqrt(spec)
        ito_shift = -0.5 * dct_knot_variance(spec)

        # Whitened path (exact path exercised inside _optimize_single_kernel_precomputed)
        if inc_init:
            assert w.init_eff is not None and w.pre_resolvents is not None
            om_q, dw_q, u_r, v_r = w.pre_resolvents
            v_scale = tt_fields._log_gaussian_variance_scale(kern, q_std)
            qw = tt_fields._spectral_kernel_quad_weights(
                kern,
                om_q,
                dw_q,
                variance_scale=v_scale,
                omega_bounds=tt_fields._field_omega_bounds(n_grid, op.dt),
            )
            sig_y0 = (u_r * qw[None, :]) @ u_r.T + (v_r * qw[None, :]) @ v_r.T
            r_y0 = tt_fields._safe_psd_root(0.5 * (sig_y0 + sig_y0.T), jitter=1e-13)
            x_t, wg_eff, half_ld_init = _whiten_vec_and_mat_qr(
                w.x_eff_base, w.w_grid_eff, w.init_eff @ r_y0
            )
            half_ld_tot = float(w.half_logdet_nuis + half_ld_init)
        else:
            x_t = w.x_eff_base
            wg_eff = w.w_grid_eff
            half_ld_tot = float(w.half_logdet_nuis)

        def _ham_whitened(z_in: jax.Array) -> jax.Array:
            q_vec = q_std * jnp.exp(idct2(amp * z_in) + ito_shift)
            r_e = wg_eff @ (q_vec - q_std) - x_t
            return 0.5 * (r_e @ r_e) + 0.5 * (z_in @ z_in)

        h_wh = float(_ham_whitened(z_jax))
        g_wh = np.asarray(jax.grad(_ham_whitened)(z_jax), dtype=np.float64)
        hess_wh = np.asarray(jax.hessian(_ham_whitened)(z_jax), dtype=np.float64)

        # Independent dense NumPy oracle from un-whitened op.w_grid and Sigma_nuis
        sigma_np = np.asarray(ds.sigma_flat, dtype=np.float64)
        cov_nuis = np.diag(sigma_np**2)
        x_off, _, sd_off = hierarchical_offset_design(
            ds.series_indices,
            ds.n_series,
            box_activity_ratios=op.box_activity_ratios,
            global_prior_sd=200.0,
            lab_prior_sd=1.5,
        )
        x_off_np = np.asarray(x_off, dtype=np.float64)
        sd_off_np = np.asarray(sd_off, dtype=np.float64)
        cov_nuis = cov_nuis + (x_off_np * (sd_off_np**2)[None, :]) @ x_off_np.T
        if inc_init:
            v_scale_np = float(tt_fields._log_gaussian_variance_scale(kern, q_std))
            cov_y0, _ = stationary_cbm_spectral_cov(
                cbm.matrix_A(),
                cbm.production_vector(),
                kern,
                alpha_unit=ALPHA_ATOMS_CM2_S_TO_KG_YR,
                variance_scale=v_scale_np,
                omega_bounds=tt_fields._field_omega_bounds(n_grid, op.dt),
            )
            b_init = np.asarray(op.init_state_basis, dtype=np.float64)
            cov_nuis = cov_nuis + b_init @ np.asarray(cov_y0, dtype=np.float64) @ b_init.T

        sign_c, logdet_c = np.linalg.slogdet(cov_nuis)
        assert sign_c > 0.0
        half_ld_oracle = 0.5 * float(logdet_c) - float(np.sum(np.log(sigma_np)))
        assert math.isclose(half_ld_tot, half_ld_oracle, rel_tol=1e-11, abs_tol=1e-11)

        w_grid_np = np.asarray(op.w_grid, dtype=np.float64)
        d_resid_base = np.asarray(ds.d14c_flat, dtype=np.float64) - np.asarray(
            op.ss_d14c, dtype=np.float64
        )
        amp_np = np.asarray(amp, dtype=np.float64)
        ito_np = np.asarray(ito_shift, dtype=np.float64)
        c_ortho = np.asarray(tt_fields._dct2_ortho_matrix(n_grid), dtype=np.float64)

        def _ham_oracle(z_vec: np.ndarray) -> float:
            eta = c_ortho.T @ (amp_np * z_vec) + ito_np
            q_vec = q_std * np.exp(eta)
            r_vec = d_resid_base - w_grid_np @ (q_vec - q_std)
            return 0.5 * float(r_vec @ np.linalg.solve(cov_nuis, r_vec)) + 0.5 * float(
                z_vec @ z_vec
            )

        h_or = _ham_oracle(z_test)
        assert math.isclose(h_wh, h_or, rel_tol=1e-11, abs_tol=1e-11)

        # Independent exact analytical gradient and Hessian of dense NumPy oracle
        b_mat = c_ortho.T * amp_np[None, :]
        eta_0 = b_mat @ z_test + ito_np
        q_0 = q_std * np.exp(eta_0)
        r_0 = d_resid_base - w_grid_np @ (q_0 - q_std)
        p_0 = np.linalg.solve(cov_nuis, r_0)
        j_r = -(w_grid_np * q_0[None, :]) @ b_mat
        g_oracle = j_r.T @ p_0 + z_test
        u_vec = -(w_grid_np.T @ p_0)
        hess_oracle = (
            j_r.T @ np.linalg.solve(cov_nuis, j_r)
            + (b_mat.T * (u_vec * q_0)[None, :]) @ b_mat
            + np.eye(n_grid, dtype=np.float64)
        )
        np.testing.assert_allclose(g_wh, g_oracle, rtol=1e-11, atol=1e-11)
        # Solve error scales with the matrix (entries of order 40), not with each element.
        np.testing.assert_allclose(hess_wh, hess_oracle, rtol=1e-11, atol=5e-11)
        _, ld_wh = np.linalg.slogdet(hess_wh)
        _, ld_or = np.linalg.slogdet(hess_oracle)
        assert math.isclose(float(ld_wh), float(ld_or), rel_tol=1e-11, abs_tol=1e-11)

        # Cross-check analytical gradient against central finite differences on _ham_oracle
        eps_g = 1e-6
        g_fd = np.zeros(n_grid, dtype=np.float64)
        for i in range(n_grid):
            e_i = np.zeros(n_grid, dtype=np.float64)
            e_i[i] = eps_g
            g_fd[i] = (_ham_oracle(z_test + e_i) - _ham_oracle(z_test - e_i)) / (2.0 * eps_g)
        np.testing.assert_allclose(g_wh, g_fd, rtol=1e-6, atol=1e-7)

    # End-to-end log_gaussian optimize_gp_kernel uses the same w_grid_eff whitening cleanly
    res_lg = optimize_gp_kernel(
        cbm,
        ds,
        "matern32",
        field_kind="log_gaussian",
        multi_start=1,
        n_grid=n_grid,
        pad_years=pad_years,
        q_std=q_std,
    )
    assert math.isfinite(float(res_lg.log_evidence))
    assert math.isclose(
        float(res_lg.log_evidence),
        float(log_evidence(res_lg.fit.model, ds)),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )


# =============================================================================
# 4. Rule-10 Docstring Hygiene
# =============================================================================


def test_fields_rule10_docstring_hygiene() -> None:
    fields_dir = Path(__file__).resolve().parent.parent / "src" / "ticktack" / "fields"
    text = "".join(p.read_text(encoding="utf-8") for p in sorted(fields_dir.glob("*.py")))
    assert re.search(r"virgil", text, re.IGNORECASE) is None
    assert "in milliseconds" not in text
    assert "well under ``1 s``" not in text
