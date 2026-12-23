"""Dense reference implementations of a shared radiocarbon error model.

Model, for observation i of series s(i), measured in laboratory l(s):

    y_i = m_i + rc_i G + u_l(s) + v_s + e_i + h_i

    G   ~ N(0, baseline_sd^2)      common baseline, permil
    u_l ~ N(0, sigma_lab^2)        laboratory offset, permil
    v_s ~ N(0, sigma_ser^2)        series offset, permil
    e_i ~ N(0, sigma_i^2)          quoted measurement error, permil
    h_i ~ N(0, tau^2 g_i^2)        over-dispersion, permil; tau dimensionless

y, m, sigma, g and all offsets are in permil of Delta14C.  Calendar years are
astronomical years CE (1 BCE is year 0).  Every function takes plain arrays
and builds dense matrices; speed is not a goal.

Only NumPy, SciPy and mpmath are used.
"""

import itertools

import mpmath as mp
import numpy as np
from scipy import linalg, special, stats

# Libby half-life 5568 a gives 8033 a; the Delta14C age correction uses the
# Cambridge half-life 5730 a, mean life 8267 a (Stuiver & Polach 1977).
MEAN_LIFE = 8267.0


# --------------------------------------------------------------------------
# Noise scales
# --------------------------------------------------------------------------
def age_factor(year):
    """a = exp((1950 - year) / 8267), dimensionless (Stuiver & Polach 1977)."""
    return np.exp((1950.0 - np.asarray(year, float)) / MEAN_LIFE)


def overdispersion_scale(delta, year=None, age=None):
    """g = 1000 sqrt(a (1 + delta/1000)), permil.

    A variance tau^2 F in F14C (Heaton et al. 2020, Radiocarbon 62, 821),
    with F = (1 + delta/1000) / a, maps to the variance tau^2 g^2 in Delta14C.

    delta is the observed Delta14C (permil).  Give either `year` (astronomical
    CE) or the age factors `age`.
    """
    if (year is None) == (age is None):
        raise ValueError("give exactly one of year or age")
    a = age_factor(year) if age is None else np.asarray(age, float)
    return 1000.0 * np.sqrt(a * (1.0 + np.asarray(delta, float) / 1000.0))


def noise_scale(sigma, g, tau):
    """s_i = sqrt(sigma_i^2 + tau^2 g_i^2), permil.  tau: scalar or per obs."""
    sigma = np.asarray(sigma, float)
    return np.sqrt(sigma**2 + (np.asarray(tau, float) * np.asarray(g, float)) ** 2)


def lab_tau(tau, z, omega, series, lab_of_series):
    """Per-observation tau_l = tau exp(omega z_l), l the observation's lab.

    z has one standard-normal variate per laboratory.
    """
    lab = np.asarray(lab_of_series)[np.asarray(series)]
    return tau * np.exp(omega * np.asarray(z, float)[lab])


# --------------------------------------------------------------------------
# Linear Gaussian machinery
# --------------------------------------------------------------------------
def design_matrix(rc, series, lab_of_series, include_lab=True):
    """Columns [rc] + [laboratory indicators] + [series indicators].

    rc is the response of each observation to unit G (dimensionless), or None
    to omit the baseline column.  series[i] is in 0..n_series-1 and
    lab_of_series[s] in 0..n_labs-1.
    """
    series = np.asarray(series)
    lab_of_series = np.asarray(lab_of_series)
    columns = []
    if rc is not None:
        columns.append(np.asarray(rc, float)[:, None])
    if include_lab:
        n_labs = lab_of_series.max() + 1
        columns.append(np.eye(n_labs)[lab_of_series[series]])
    columns.append(np.eye(len(lab_of_series))[series])
    return np.hstack(columns)


def prior_sd(lab_of_series, sigma_lab, sigma_ser, baseline, baseline_sd=200.0,
             include_lab=True):
    """Prior standard deviations of the columns of `design_matrix`, permil."""
    lab_of_series = np.asarray(lab_of_series)
    sd = [baseline_sd] if baseline else []
    if include_lab:
        sd += [sigma_lab] * (lab_of_series.max() + 1)
    sd += [sigma_ser] * len(lab_of_series)
    return np.array(sd, float)


def response_column(model_shifted, model, step=1.0):
    """rc from two model predictions whose baselines differ by `step` permil."""
    return (np.asarray(model_shifted, float) - np.asarray(model, float)) / step


def covariance(noise_var, X, sd):
    """C = diag(noise_var) + X diag(sd^2) X^T."""
    C = np.diag(np.asarray(noise_var, float))
    if X is not None:
        C = C + (X * np.asarray(sd, float) ** 2) @ X.T
    return C


def dense_logpdf(resid, C):
    """ln N(resid; 0, C), by Cholesky (Rasmussen & Williams 2006, eq. 2.30)."""
    resid = np.asarray(resid, float)
    chol = linalg.cholesky(C, lower=True)
    w = linalg.solve_triangular(chol, resid, lower=True)
    return float(-0.5 * w @ w - np.log(np.diag(chol)).sum()
                 - 0.5 * len(resid) * np.log(2.0 * np.pi))


def offset_posterior(resid, noise_var, X, sd):
    """Posterior mean and covariance of beta given resid = y - m.

    beta ~ N(0, diag(sd^2)), resid | beta ~ N(X beta, diag(noise_var)).
    Standard linear-Gaussian conditioning (Bishop 2006, eqs. 2.113-2.117),
    written in whitened form beta = sd * z so that sd = 0 is allowed.
    """
    sd = np.asarray(sd, float)
    A = X * sd / np.sqrt(noise_var)[:, None]
    precision = np.eye(len(sd)) + A.T @ A
    cov_z = linalg.inv(precision)
    mean_z = linalg.solve(precision, A.T @ (resid / np.sqrt(noise_var)),
                          assume_a="pos")
    cov = cov_z * np.outer(sd, sd)
    return sd * mean_z, 0.5 * (cov + cov.T)


def _linear(y, m, noise_var, X, sd):
    """Log marginal density and offset posterior for a given design."""
    y = np.asarray(y, float)
    m = np.asarray(m, float)
    resid = y - m
    out = {"logp": dense_logpdf(resid, covariance(noise_var, X, sd))}
    if X is not None:
        mean, cov = offset_posterior(resid, noise_var, X, sd)
        out["mean"] = mean  # order: [G], laboratories, series
        out["cov"] = cov
        out["fitted_mean"] = m + X @ mean  # posterior mean of m + offsets
        out["fitted_var"] = np.einsum("ij,jk,ik->i", X, cov, X)  # no noise
    return out


# --------------------------------------------------------------------------
# Gaussian variants (O1-O4) and Student-t given kappa (O6, linear form)
# --------------------------------------------------------------------------
def o1_tau_only(y, m, sigma, g, tau, rc=None, baseline_sd=200.0):
    """Over-dispersion only; no laboratory or series offsets.

    With rc=None the covariance is diagonal.  With rc given, the baseline G is
    also marginalised.
    """
    X = None if rc is None else np.asarray(rc, float)[:, None]
    sd = None if rc is None else [baseline_sd]
    return _linear(y, m, noise_scale(sigma, g, tau) ** 2, X, sd)


def o2_series(y, m, sigma, g, tau, rc, series, n_series, sigma_ser,
              baseline_sd=200.0):
    """G and series offsets marginalised (columns [G], series)."""
    labs = np.zeros(n_series, int)
    X = design_matrix(rc, series, labs, include_lab=False)
    sd = prior_sd(labs, 0.0, sigma_ser, rc is not None, baseline_sd,
                  include_lab=False)
    return _linear(y, m, noise_scale(sigma, g, tau) ** 2, X, sd)


def o3_lab_series(y, m, sigma, g, tau, rc, series, lab_of_series, sigma_lab,
                  sigma_ser, baseline_sd=200.0):
    """G, laboratory offsets and nested series offsets marginalised."""
    X = design_matrix(rc, series, lab_of_series)
    sd = prior_sd(lab_of_series, sigma_lab, sigma_ser, rc is not None,
                  baseline_sd)
    return _linear(y, m, noise_scale(sigma, g, tau) ** 2, X, sd)


def o4_tau_per_lab(y, m, sigma, g, tau, z, rc, series, lab_of_series,
                   sigma_lab, sigma_ser, omega=0.5, baseline_sd=200.0):
    """As o3 with tau_l = tau exp(omega z_l).  Conditional on z: the N(0, 1)
    prior on z is not included."""
    tau_i = lab_tau(tau, z, omega, series, lab_of_series)
    return o3_lab_series(y, m, sigma, g, tau_i, rc, series, lab_of_series,
                         sigma_lab, sigma_ser, baseline_sd)


def o6_given_kappa(y, m, sigma, g, tau, kappa, rc, series, lab_of_series,
                   sigma_lab, sigma_ser, baseline_sd=200.0):
    """Student-t errors written as e_i + h_i | kappa_i ~ N(0, s_i^2/kappa_i).

    Returns ln p(y | kappa) with offsets marginalised.  The prior density of
    kappa is not included.  tau may be scalar or per observation.
    """
    X = design_matrix(rc, series, lab_of_series)
    sd = prior_sd(lab_of_series, sigma_lab, sigma_ser, rc is not None,
                  baseline_sd)
    var = noise_scale(sigma, g, tau) ** 2 / np.asarray(kappa, float)
    return _linear(y, m, var, X, sd)


def log_kappa_prior(kappa, nu):
    """Sum of ln Gamma(kappa_i; shape nu/2, rate nu/2) (Geweke 1993)."""
    return float(stats.gamma.logpdf(kappa, a=nu / 2.0, scale=2.0 / nu).sum())


def kappa_conditional(resid, s, nu):
    """(shape, rate) of p(kappa_i | resid_i), for each observation.

    resid is y - m minus all offsets; s is the Student-t scale (permil).
    Conjugate gamma update (Geweke 1993; Gelman et al. 2013, ch. 17).
    """
    resid = np.asarray(resid, float)
    s = np.asarray(s, float)
    shape = np.full(resid.shape, (nu + 1.0) / 2.0)
    return shape, (nu + (resid / s) ** 2) / 2.0


# --------------------------------------------------------------------------
# Student-t, explicit offsets (O5)
# --------------------------------------------------------------------------
def _normal_logprior(x, sd):
    """Sum of N(x; 0, sd^2) log densities.  sd = 0 is a point mass at zero:
    x must be zero and contributes nothing."""
    x = np.atleast_1d(np.asarray(x, float))
    if sd == 0:
        if np.any(x != 0):
            raise ValueError("offset must be zero when its width is zero")
        return 0.0
    return float(stats.norm.logpdf(x, 0.0, sd).sum())


def o5_student_t_explicit(y, m, sigma, g, tau, nu, G, u, v, rc, series,
                          lab_of_series, sigma_lab, sigma_ser,
                          baseline_sd=200.0):
    """Student-t likelihood with sampled offsets.

    y_i ~ t_nu(m_i + rc_i G + u_l + v_s, scale s_i), s_i = noise_scale.
    s_i is a scale, not a standard deviation.  G, u (per laboratory) and
    v (per series) are the offsets themselves, in permil (not standardised).
    With rc=None there is no baseline and G is ignored.

    Returns loglike, logprior (normal densities of G, u, v) and their sum.
    """
    series = np.asarray(series)
    lab = np.asarray(lab_of_series)[series]
    loc = np.asarray(m, float) + np.asarray(u, float)[lab] \
        + np.asarray(v, float)[series]
    logprior = _normal_logprior(u, sigma_lab) + _normal_logprior(v, sigma_ser)
    if rc is not None:
        loc = loc + np.asarray(rc, float) * G
        logprior += _normal_logprior(G, baseline_sd)
    loglike = float(stats.t.logpdf(np.asarray(y, float), df=nu, loc=loc,
                                   scale=noise_scale(sigma, g, tau)).sum())
    return {"loglike": loglike, "logprior": logprior,
            "logjoint": loglike + logprior}


# --------------------------------------------------------------------------
# O7: the explicit and the scale-mixture forms are one model
# --------------------------------------------------------------------------
def o7_both_marginals(resid, x, offset_sd, s, nu, dps=20):
    """ln p(y) for two observations and one offset b ~ N(0, offset_sd^2),
    y_i - m_i = x_i b + t_nu error of scale s_i, computed two ways:

    (t)     integrate the product of t densities and the prior over b;
    (kappa) integrate N(resid; 0, diag(s^2/kappa) + offset_sd^2 x x^T) times
            the gamma priors over kappa_1, kappa_2 (in ln kappa).

    Returns (via_t, via_kappa) as floats.  Intended for offset_sd and |resid|
    of order a few s; the integration ranges assume nu >= 3.
    """
    with mp.workdps(dps):
        r = [mp.mpf(float(t)) for t in resid]
        x = [mp.mpf(float(t)) for t in x]
        s = [mp.mpf(float(t)) for t in s]
        nu = mp.mpf(float(nu))
        tau_b = mp.mpf(float(offset_sd))
        lognorm = (mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2)
                   - mp.log(nu * mp.pi) / 2)

        def t_integrand(b):
            out = mp.npdf(b, 0, tau_b)
            for ri, xi, si in zip(r, x, s):
                z = (ri - xi * b) / si
                out *= mp.exp(lognorm - (nu + 1) / 2 * mp.log1p(z * z / nu)) / si
            return out

        knots = {-mp.inf, mp.inf, mp.mpf(0)}
        knots.update(ri / xi for ri, xi in zip(r, x) if xi != 0)
        via_t = mp.quad(t_integrand, sorted(knots))

        half = nu / 2
        gamma_norm = half**half / mp.gamma(half)

        def k_integrand(w1, w2):
            k1, k2 = mp.exp(w1), mp.exp(w2)
            a = s[0] ** 2 / k1 + (tau_b * x[0]) ** 2
            d = s[1] ** 2 / k2 + (tau_b * x[1]) ** 2
            c = tau_b**2 * x[0] * x[1]
            det = a * d - c * c
            quad = (d * r[0] ** 2 - 2 * c * r[0] * r[1] + a * r[1] ** 2) / det
            like = mp.exp(-quad / 2) / (2 * mp.pi * mp.sqrt(det))
            # Gamma density times the Jacobian d kappa = kappa dw.
            p1 = gamma_norm * mp.exp(half * w1 - half * k1)
            p2 = gamma_norm * mp.exp(half * w2 - half * k2)
            return like * p1 * p2

        panels = [-30, -12, -6, -3, -1, 0, 1, 2, 4]
        nodes, weights = np.polynomial.legendre.leggauss(16)
        points = []
        for lo, hi in zip(panels[:-1], panels[1:]):
            for node, weight in zip(nodes, weights):
                points.append((mp.mpf(0.5 * (lo + hi) + 0.5 * (hi - lo) * node),
                               mp.mpf(0.5 * (hi - lo) * weight)))
        via_kappa = mp.fsum(wa * wb * k_integrand(a, b)
                            for a, wa in points for b, wb in points)
        return float(mp.log(via_t)), float(mp.log(via_kappa))


# --------------------------------------------------------------------------
# Timing shifts (O8)
# --------------------------------------------------------------------------
def shift_windows(start, end, series, group_of_series, delta):
    """Add delta[k] years to both edges of every window of each series in
    timing group k.  Weights within a window are unchanged."""
    d = np.asarray(delta, float)[np.asarray(group_of_series)[np.asarray(series)]]
    return np.asarray(start, float) + d, np.asarray(end, float) + d


def joint_states(values, probs):
    """All joint states of independent discrete group offsets.

    values[k], probs[k]: allowed offsets (years) and probabilities of group k.
    Returns (states, log_prob), states of shape (n_states, n_groups).
    """
    states = np.array(list(itertools.product(*values)), float)
    with np.errstate(divide="ignore"):
        logs = [np.log(np.asarray(p, float)) for p in probs]
    log_prob = np.array([sum(c) for c in itertools.product(*logs)])
    return states, log_prob


def o8_mixture(y, model_of_state, log_prob, sigma, g, tau, rc, series,
               lab_of_series, sigma_lab, sigma_ser, baseline_sd=200.0):
    """ln sum_j P_j p(y | state j), each term being o3.

    model_of_state has shape (n_states, N): the model predictions with the
    windows of state j.  g is held fixed (it is not recomputed for shifted
    years).  rc is shared by all states, or has shape (n_states, N).
    Returns logp, the per-state log likelihoods and state probabilities.
    """
    rcs = None if rc is None else np.broadcast_to(rc, np.shape(model_of_state))
    per_state = np.array([
        o3_lab_series(y, mj, sigma, g, tau, None if rcs is None else rcs[j],
                      series, lab_of_series, sigma_lab, sigma_ser,
                      baseline_sd)["logp"]
        for j, mj in enumerate(model_of_state)])
    total = special.logsumexp(per_state + log_prob)
    return {"logp": float(total), "per_state": per_state,
            "posterior": np.exp(per_state + log_prob - total)}
