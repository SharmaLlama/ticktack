"""Golden entries: exact linear-Gaussian algebra, causal GP projection, Kalman GP marginal."""

from __future__ import annotations

import numpy as np
import tinygp.kernels.quasisep as tgq

import fixtures as F
import ticktack as tt
from generate import entry

LAMBDA_14 = 1.2096809433855938e-4
A_MAT = np.array(
    [
        [-(1.48 + 0.67 + LAMBDA_14), 0.61, 0.042],
        [1.48, -(0.61 + 0.59 + LAMBDA_14), 0.035],
        [0.67, 0.59, -(0.042 + 0.035 + 0.009 + LAMBDA_14)],
    ]
)
B_VEC = np.array([0.54, 0.46, 0.0])
T_START = np.arange(770.0, 778.0)
T_END = T_START + 1.0
RESID = np.array([1.2, -0.7, 0.5, 0.9, -1.1, 0.3, 0.0, -0.4])
SIGMA = np.array([0.8, 1.1, 0.9, 1.0, 0.7, 1.2, 0.9, 1.0])


def kernel():
    return tgq.Matern32(scale=3.2, sigma=1.4)


def design_matrix():
    """Fixed (6 x 3) design ``cos(0.7 i + 1.3 j)`` for the dense algebra entries."""
    i, j = np.meshgrid(np.arange(6), np.arange(3), indexing="ij")
    return np.cos(0.7 * i + 1.3 * j)


X_VEC = np.array([1.0, -0.5, 0.8, 0.2, -1.3, 0.6])


@entry("linear.whiten_and_posterior")
def _whiten():
    """``whiten_{cholesky,qr,rank_one}`` and ``posterior`` on ``x`` (6,), ``U = 0.5 * design_matrix()``.

    Inputs: ``X_VEC``; ``design_matrix()`` (``cos(0.7 i + 1.3 j)``) times 0.5.
    """
    u = 0.5 * design_matrix()
    out = {}
    for name, fn in (
        ("cholesky", tt.whiten_cholesky),
        ("qr", tt.whiten_qr),
        ("rank_one", tt.whiten_rank_one),
    ):
        value, extra = fn(X_VEC, u)
        out[f"{name}.0"], out[f"{name}.1"] = value, extra
    out["posterior.mean"], out["posterior.cov"] = tt.posterior(X_VEC, u)
    return out


@entry("linear.whiten_blocks_and_arrow")
def _arrow():
    """``whiten_blocks``, ``arrow_problem`` and ``arrow_at`` on a 7-observation, 2-block problem.

    Inputs: ``x`` = ``X_VEC`` plus 1.7; blocks of rows ``[0,1,2]`` and ``[3,4,7]`` (7 is the
    padding sentinel, so rows 5 and 6 lie outside every block); ``local`` is
    ``cos(i + 2j + 3k)`` over (block, row, mode) of shape (2, 3, 2); ``spanning`` is
    ``sin(0.4 i + j)`` of shape (7, 1); ``scale2`` in (0.3, 2.0).
    """
    x = np.concatenate([X_VEC, [1.7]]) + 0.0
    rows = np.array([[0, 1, 2], [3, 4, 7]], dtype=np.int32)
    b, r, k = np.meshgrid(np.arange(2), np.arange(3), np.arange(2), indexing="ij")
    local = np.cos(b + 2.0 * r + 3.0 * k)
    i, j = np.meshgrid(np.arange(7), np.arange(1), indexing="ij")
    spanning = np.sin(0.4 * i + j)
    out = {}
    whitened, extra = tt.whiten_blocks(x, rows, local, spanning)
    out["blocks.0"], out["blocks.1"] = whitened, extra
    problem = tt.arrow_problem(x, rows, local, spanning)
    for scale2 in (0.3, 2.0):
        for pos, value in enumerate(tt.arrow_at(problem, scale2, trace=True)):
            out[f"arrow_s{scale2}.{pos}"] = value
    return out


@entry("linear.linear_marginal")
def _linear_marginal():
    """``LinearMarginal`` loglike/posterior for the three ``method`` choices.

    Inputs: design ``design_matrix()`` (6 x 3), ``prior_mean=0.2``, ``prior_sd=(1.0, 0.5, 2.0)``,
    residuals ``X_VEC``, per-point sigma 0.9.
    """
    out = {}
    sigma = np.full(6, 0.9)
    for method in ("cholesky", "qr", "rank_one"):
        marginal = tt.LinearMarginal(
            design_matrix(), prior_mean=0.2, prior_sd=np.array([1.0, 0.5, 2.0]), method=method
        )
        out[f"{method}.loglike"] = marginal.loglike(X_VEC, sigma)
        mean, cov = marginal.posterior(X_VEC, sigma)
        out[f"{method}.mean"], out[f"{method}.cov"] = mean, cov
    return out


@entry("linear.designs")
def _designs():
    """``hierarchical_offset_design`` and ``harmonic_solar_design`` on the 3-box system.

    Inputs: series indices ``[0,0,0,0,1,1,1,1]``; ``A_MAT``, ``B_VEC``, annual windows 770-778,
    harmonic angular frequencies (0.57, 0.285) rad/yr, ``t_ref=775``, ``box_indices=0``.
    """
    out = {}
    series = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    for pos, value in enumerate(tt.hierarchical_offset_design(series, n_series=2)):
        out[f"offsets.{pos}"] = value
    out["solar"] = tt.harmonic_solar_design(
        A_MAT, B_VEC, [0.57, 0.285], T_START, T_END, t_ref=775.0, box_indices=0
    )
    return out


@entry("linear.gp_basis")
def _gp_basis():
    """``spectral_density`` and ``solin_sarkka_basis`` for the Matern-3/2 kernel.

    Inputs: kernel ``Matern32(scale=3.2, sigma=1.4)``; omega in (0.1, 0.5, 1.5); basis
    on ``t = 770..778`` (step 1) with ``a=-10``, ``b=10``, 10 modes.
    """
    basis = tt.solin_sarkka_basis(np.arange(770.0, 779.0) - 774.0, -10.0, 10.0, 10, kernel())
    return dict(
        density=tt.spectral_density(kernel(), np.array([0.1, 0.5, 1.5])),
        omegas=basis.omegas,
        psi=basis.psi,
        spectral_weights=basis.spectral_weights,
    )


@entry("linear.stationary_cov")
def _stationary():
    """``stationary_cbm_gp_cov(A_MAT, B_VEC, Matern32(3.2, 1.4))`` (Smith doubling, defaults)."""
    cov, root = tt.stationary_cbm_gp_cov(A_MAT, B_VEC, kernel())[:2]
    # The root is an eigenvector basis whose signs are arbitrary; its product with itself is not.
    return dict(cov=cov, root_gram=np.asarray(root) @ np.asarray(root).T)


@entry("linear.causal_gp_projection")
def _projection():
    """``project_causal_gp`` -> ``to_linear_marginal`` and ``canonical_pod_modes``.

    Inputs: ``A_MAT``, ``B_VEC``, annual windows 770-778, ``RESID``, ``SIGMA``, 12 modes,
    ``pad=15``, Matern-3/2 kernel, nuisance = one global offset with sd 25.
    """
    proj = tt.project_causal_gp(
        A_MAT, B_VEC, T_START, T_END, pad=15.0, n_modes=12, kernel=kernel(), box_indices=0
    )
    marginal = proj.to_linear_marginal(nuisance_design=np.ones((8, 1)), nuisance_prior_sd=25.0)
    pod = tt.canonical_pod_modes(proj, np.linspace(768.0, 780.0, 13), RESID, SIGMA)
    mean, cov = marginal.posterior(RESID, SIGMA)
    return dict(
        causal_basis_design=proj.causal_basis_design,
        omegas=proj.omegas,
        loglike=marginal.loglike(RESID, SIGMA),
        post_mean=mean,
        post_cov=cov,
        singular_values=pod.singular_values,
        wiener_weights=pod.wiener_weights,
        production_modes_abs=np.abs(np.asarray(pod.production_modes)),  # mode signs are arbitrary
        coeff_mean_abs=np.abs(np.asarray(pod.coeff_mean)),
    )


@entry("kalman.gp_marginal")
def _kalman():
    """``kalman_gp_marginal`` on the 3-box system with Matern-3/2 GP production.

    Inputs: ``A_MAT``, ``B_VEC``, kernel Matern32(3.2, 1.4), ``RESID``, ``SIGMA``, annual
    windows 770-778, ``dt=0.25``, nuisance = one offset with sd 25, ``box_indices=0``.
    """
    result = tt.kalman_gp_marginal(
        A_MAT,
        B_VEC,
        kernel(),
        RESID,
        SIGMA,
        T_START,
        T_END,
        dt=0.25,
        nuisance_design=np.ones((8, 1)),
        nuisance_prior_sd=25.0,
        box_indices=0,
    )
    return {
        name: getattr(result, name) for name in result._fields if getattr(result, name) is not None
    }


def kalman_inputs_mixed():
    """Observation windows of every kind ``kalman_gp_marginal`` accepts, eight in all.

    Six half-year seasonal windows ``[y + 0.25, y + 0.75]`` for ``y = 770..775``, one five-year
    (IntCal-style) block ``[776, 781]`` and one point observation at 781.5.
    """
    starts = np.array([770.25, 771.25, 772.25, 773.25, 774.25, 775.25, 776.0, 781.5])
    ends = np.array([770.75, 771.75, 772.75, 773.75, 774.75, 775.75, 781.0, 781.5])
    return starts, ends


@entry("kalman.gp_marginal_windows")
def _kalman_windows():
    """``kalman_gp_marginal`` on the 3-box system with half-year, five-year and point observations.

    Inputs: as ``kalman.gp_marginal`` but with the windows of ``kalman_inputs_mixed`` (the
    five-year block needs ``dt = 0.25``, as before).
    """
    starts, ends = kalman_inputs_mixed()
    result = tt.kalman_gp_marginal(
        A_MAT,
        B_VEC,
        kernel(),
        RESID,
        SIGMA,
        starts,
        ends,
        dt=0.25,
        nuisance_design=np.ones((8, 1)),
        nuisance_prior_sd=25.0,
        box_indices=0,
    )
    return {
        name: getattr(result, name) for name in result._fields if getattr(result, name) is not None
    }


@entry("kalman.gp_marginal_guttler15")
def _kalman_guttler15():
    """``kalman_gp_marginal`` on the Guttler15 11-box matrix and production vector.

    Inputs: ``load_preset("Guttler15")`` ``matrix_A()`` and ``production_vector()``; kernel
    Matern32(3.2, 1.4); ``RESID``, ``SIGMA``, annual windows 770-778,
    ``dt = 0.5``, no nuisance, ``box_indices = 1``.  This is the entry in which a change to the
    decay constant or to how presets build ``A`` reaches the Kalman code.
    """
    cbm = tt.load_preset("Guttler15", **F.decay_kwargs())
    result = tt.kalman_gp_marginal(
        cbm.matrix_A(),
        cbm.production_vector(),
        kernel(),
        RESID,
        SIGMA,
        T_START,
        T_END,
        dt=0.5,
        box_indices=1,
    )
    return {
        name: getattr(result, name) for name in result._fields if getattr(result, name) is not None
    }
