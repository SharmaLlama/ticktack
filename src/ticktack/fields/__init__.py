"""Information Field Theory (IFT) production fields, MacKay evidence, and GP kernel selection.

Implements a reflecting-boundary cosine (DCT-II) signal-field architecture and
empirical-Bayes diagnostics (Enßlin et al. 2009; Arras et al. 2022; Edenhofer et al. 2024;
MacKay 1992) for 1D cosmic-ray ``14C`` production histories in ``ticktack 2.0``:

* **1D DCT-II spectra & composable spectral kernels**:
  :func:`dct_laplacian_eigenvalues`, :func:`field_spectrum`, :class:`SpectralKernel`,
  :class:`MaternSpectrum`, :class:`SquaredExpSpectrum`, :class:`QuasiPeriodicSpectrum`,
  :class:`CorrelatedFieldSpectrum`, and :class:`SumSpectrum`.
* **Whitened signal-field production terms**:
  :class:`GaussianField` (linear standardized DCT-II excitations ``z ~ N(0, I)``) and
  :class:`LogGaussianField` (strictly positive log-normal field ``Q(t) > 0``), backed
  by the precomputed first-order-hold operator :func:`build_dct_response_matrix`.
* **Wiener / MAP fitting, Laplace evidence, posterior draws, & noise diagnostics**:
  :func:`fit_ift_field`, :func:`log_evidence`, :func:`laplace_samples`, and MacKay's
  fixed-point :func:`error_scale` (global ``float`` and per-series ``dict[str, float]``).
* **Automatic empirical-Bayes GP kernel optimization & model selection**:
  :func:`evidence_grid`, :func:`optimize_gp_kernel`, and :func:`select_gp_kernel`
  across eight candidate spectral families with Laplace hyper-Occam penalties.
"""

# The code lives in six modules, lowest first; each imports only from those above it.
from .._utils import _concrete, _safe_psd_root  # noqa: F401
from .kernels import (  # noqa: F401
    DEFAULT_LOG_LENGTH_PRIOR,
    DEFAULT_LOG_NU_PRIOR,
    DEFAULT_LOG_PERIOD_PRIOR,
    DEFAULT_LOG_QUALITY_PRIOR,
    DEFAULT_LOG_SIGMA_PRIOR,
    DEFAULT_SLOPE_PRIOR,
    DEFAULT_SPIKE_LOG_DURATION_PRIOR,
    DEFAULT_SPIKE_LOG_FLUENCE_PRIOR,
    CorrelatedFieldSpectrum,
    MaternSpectrum,
    QuasiPeriodicSpectrum,
    SpectralKernel,
    SquaredExpSpectrum,
    SumSpectrum,
    _KernelParamSpec,
    _dct2_ortho_matrix,
    _field_omega_bounds,
    _log_gaussian_variance_scale,
    _normal_logpdf,
    _safe_sqrt,
    _spectral_kernel_quad_weights,
    _spectral_part_log_raw,
    _spectral_quad_grid,
    dct2,
    dct_knot_variance,
    dct_laplacian_eigenvalues,
    field_spectrum,
    idct2,
    stationary_cbm_spectral_cov,
)
from .operators import (  # noqa: F401
    _DCT_OPERATOR_CACHE,
    DCTResponseOperator,
    LinearizedDCTOperator,
    _cbm_with_alpha,
    _compute_cbm_digest,
    _compute_dataset_digest,
    _compute_subspace_basis_digest,
    _compute_template_digest,
    _is_subspace_cbm,
    build_dct_response_matrix,
    build_dct_response_operator,
    build_linearized_dct_operator,
)
from .field_classes import (  # noqa: F401
    GaussianField,
    LogGaussianField,
    _FieldBase,
)
from .fitting import (  # noqa: F401
    IFTFieldFitResult,
    _FieldNuisanceConfig,
    _build_field_cov_columns,
    _build_field_fit_workspace,
    _build_varpro_qr_projector,
    _eval_extra_terms_d14c,
    _field_prehistory_root_y0,
    _fit_gaussian_wiener_field,
    _fit_log_gaussian_lm_field,
    _fit_varproj_spike_field,
    _log_gaussian_spike_schur_occam,
    _make_spike_d14c_evaluator,
    _parse_spike_priors,
    _prepare_fitted_field,
    _prepare_whitened_field,
    _spike_from_unconstrained,
    _spike_laplace_occam,
    _spike_to_unconstrained,
    _whiten_vec_and_mat_qr,
    fit_field,
    fit_ift_field,
    predict_field_d14c,
)
from .evidence import (  # noqa: F401
    EvidenceGridResult,
    _GPSetupConfig,
    apply_error_scale,
    error_scale,
    evidence_grid,
    laplace_samples,
    log_evidence,
)
from .selection import (  # noqa: F401
    DEFAULT_CANDIDATE_KERNELS,
    _KERNEL_NAME_ALIASES,
    _SPEC_JIT_CACHE,
    KernelSelectionResult,
    OptimizedKernelResult,
    _KernelCandidate,
    _KernelOptSolve,
    _build_gaussian_gram_stats,
    _build_log_gaussian_hyper_fns,
    _build_optimized_kernel_result,
    _eval_lg_hyper_state,
    _gram_neg_log_evidence,
    _gram_neg_log_evidence_with_init,
    _kernel_builders_from_spec,
    _optimize_single_kernel_precomputed,
    _prepare_gp_kernel_setup,
    _run_multistart_scipy_bfgs,
    optimize_gp_kernel,
    select_gp_kernel,
)

__all__ = [
    "dct2",
    "idct2",
    "dct_laplacian_eigenvalues",
    "dct_knot_variance",
    "field_spectrum",
    "stationary_cbm_spectral_cov",
    "SpectralKernel",
    "MaternSpectrum",
    "SquaredExpSpectrum",
    "QuasiPeriodicSpectrum",
    "SumSpectrum",
    "CorrelatedFieldSpectrum",
    "GaussianField",
    "LogGaussianField",
    "DCTResponseOperator",
    "LinearizedDCTOperator",
    "build_dct_response_operator",
    "build_linearized_dct_operator",
    "build_dct_response_matrix",
    "predict_field_d14c",
    "IFTFieldFitResult",
    "fit_ift_field",
    "fit_field",
    "log_evidence",
    "laplace_samples",
    "error_scale",
    "apply_error_scale",
    "EvidenceGridResult",
    "evidence_grid",
    "OptimizedKernelResult",
    "optimize_gp_kernel",
    "KernelSelectionResult",
    "select_gp_kernel",
]
