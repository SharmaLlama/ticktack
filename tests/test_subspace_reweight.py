"""F2: ``fit_subspace_cbm_gp`` returns the importance-reweighted posterior and guards Pareto-k.

Three cases: the reweighting is applied to the returned draws, a Pareto-k above 0.7 raises, and
``allow_high_pareto_k=True`` lets it through with a warning.
"""

from __future__ import annotations

import arviz as az
import jax
import numpy as np
import pytest

import ticktack as tt
import ticktack.sampling as samp
from test_subspace_gp import _make_compact_subspace_fixture


def _laplace_fit(**kwargs):
    _, cbm_sub, ds, _, gf, spike = _make_compact_subspace_fixture()
    mod = tt.RadiocarbonModel(cbm_sub, tt.SteadyProduction() + gf + spike)
    ps = tt.ParameterSpace(
        mod,
        [
            tt.ParamSpec("production.spike.fluence", bijector="exp", prior_mean=1.7, prior_sd=0.5),
        ],
    )
    return tt.fit_subspace_cbm_gp(
        mod,
        ds,
        ps,
        sampler="laplace",
        num_samples=40,
        rng_key=jax.random.PRNGKey(5),
        **kwargs,
    )


def test_resample_helper_follows_weights() -> None:
    """All weight on one draw -> every returned draw is that draw; indices are recorded."""
    rng = np.random.default_rng(0)
    vals = rng.normal(size=(2, 10, 3))
    idata = az.from_dict({"posterior": {"x": vals}})
    w = np.zeros(20)
    w[7] = 1.0
    out = samp._resample_idata_by_weights(idata, w, jax.random.PRNGKey(1))
    got = np.asarray(out.posterior["x"])
    assert got.shape == vals.shape
    np.testing.assert_array_equal(got.reshape(20, 3), np.tile(vals.reshape(20, 3)[7], (20, 1)))
    assert np.all(np.asarray(out.sample_stats["resample_index"]) == 7)

    # Zero-weight draws never appear; mixed weights follow their proportions.
    w2 = np.zeros(20)
    w2[[3, 12]] = [0.75, 0.25]
    out2 = samp._resample_idata_by_weights(idata, w2, jax.random.PRNGKey(2))
    idx = np.asarray(out2.sample_stats["resample_index"]).reshape(-1).tolist()
    assert set(idx) <= {3, 12}
    assert idx.count(3) > idx.count(12)

    # Per-draw sampler diagnostics and named dims follow the same resampling.
    div = (np.arange(20) % 3 == 0).reshape(2, 10)
    idata_ss = az.from_dict(
        {"posterior": {"x": vals}, "sample_stats": {"diverging": div}},
        dims={"x": ["k"]},
    )
    out_ss = samp._resample_idata_by_weights(idata_ss, w2, jax.random.PRNGKey(5))
    idx_ss = np.asarray(out_ss.sample_stats["resample_index"]).reshape(-1)
    np.testing.assert_array_equal(
        np.asarray(out_ss.sample_stats["diverging"]).reshape(-1), div.reshape(-1)[idx_ss]
    )
    assert out_ss.posterior["x"].dims == ("chain", "draw", "k")

    # The resampled mean matches the weighted mean of the proposal (direction check).
    rng2 = np.random.default_rng(1)
    big = az.from_dict({"posterior": {"x": rng2.normal(size=(1, 4000))}})
    wb = np.exp(2.0 * np.asarray(big.posterior["x"]).reshape(-1))
    wb /= wb.sum()
    out3 = samp._resample_idata_by_weights(big, wb, jax.random.PRNGKey(3))
    target = float(np.sum(wb * np.asarray(big.posterior["x"]).reshape(-1)))
    assert abs(float(np.mean(np.asarray(out3.posterior["x"]))) - target) < 0.15

    with pytest.raises(ValueError, match="not finite and positive"):
        samp._resample_idata_by_weights(idata, np.full(20, np.nan), jax.random.PRNGKey(4))


def test_fit_returns_reweighted_posterior() -> None:
    """The returned idata is the weight-resampled proposal; the proposal is kept in diagnostics."""
    res = _laplace_fit()
    diag = res.diagnostics
    w = np.asarray(diag["weights_is"])
    name = "production__spike__fluence"
    p_prop = np.asarray(diag["idata_proposal"].posterior[name])
    p_out = np.asarray(res.idata.posterior[name])
    idx = np.asarray(res.idata.sample_stats["resample_index"]).reshape(-1)
    assert p_prop.shape == p_out.shape
    # Each returned draw is a copy of the proposal draw it names, and only positive-weight
    # draws can be selected.
    np.testing.assert_array_equal(p_out.reshape(-1), p_prop.reshape(-1)[idx])
    assert np.all(w[idx] > 0.0)
    # The weights are not uniform, so the reweighted draws differ from the proposal.
    assert float(np.max(w) / np.min(w[w > 0])) > 1.0 + 1e-9
    assert not np.array_equal(p_out, p_prop)
    # With reweight_exact=False the proposal is returned unchanged.
    plain = _laplace_fit(reweight_exact=False)
    assert "resample_index" not in getattr(plain.idata, "sample_stats", {})
    assert "idata_proposal" not in plain.diagnostics


def _patch_high_k(monkeypatch: pytest.MonkeyPatch) -> None:
    real = samp._reweight_laplace_draws

    def fake(*args, **kwargs):
        idata, diag = real(*args, **kwargs)
        return idata, {**diag, "pareto_k": 0.95}

    monkeypatch.setattr(samp, "_reweight_laplace_draws", fake)


def test_high_pareto_k_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_high_k(monkeypatch)
    with pytest.raises(ValueError, match="allow_high_pareto_k=True"):
        _laplace_fit()


def test_allow_high_pareto_k_warns_and_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_high_k(monkeypatch)
    with pytest.warns(UserWarning, match="allow_high_pareto_k=True"):
        res = _laplace_fit(allow_high_pareto_k=True)
    assert res.pareto_k == 0.95
    assert "resample_index" in res.idata.sample_stats
