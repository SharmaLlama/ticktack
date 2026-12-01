"""F7: ``hemisphere`` is never assumed.  A southern series must not be routed to the northern box.

v1.1.0 inferred or defaulted the hemisphere silently, which sent the southern-hemisphere kauri
series to the northern box (audit 2026-11-30, section 2).  Every entry point that selects a box by
hemisphere now requires the caller to state it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "golden"))

import fixtures as F  # noqa: E402
import ticktack as tt  # noqa: E402

T = np.linspace(772.0, 780.0, 9)


@pytest.fixture(scope="module")
def model():
    return F.model()


@pytest.fixture(scope="module")
def ds():
    return F.dataset()


@pytest.mark.parametrize("method", ["predict_fine", "impulse_response", "transfer_function"])
def test_model_methods_require_hemisphere(model, method):
    with pytest.raises(TypeError, match="hemisphere"):
        getattr(model, method)(T)


def test_model_methods_reject_invalid_hemisphere(model):
    with pytest.raises(ValueError, match="'north'.*'south'"):
        model.predict_fine(T, hemisphere="southern")


def test_southern_series_is_not_routed_north(model):
    north = np.asarray(model.predict_fine(T, hemisphere="north"))
    south = np.asarray(model.predict_fine(T, hemisphere="south"))
    assert not np.allclose(north, south)


def test_linear_posterior_t_fine_requires_hemisphere(model, ds):
    with pytest.raises(ValueError, match="hemisphere.*'north'.*'south'"):
        tt.linear_posterior(model, ds, tt.LinearMarginalConfig(), t_fine=T)


def test_linear_posterior_without_t_fine_needs_no_hemisphere(model, ds):
    tt.linear_posterior(model, ds, tt.LinearMarginalConfig())


def test_linear_posterior_hemisphere_selects_box(model, ds):
    cfg = tt.LinearMarginalConfig()
    north = tt.linear_posterior(model, ds, cfg, t_fine=T, hemisphere="north")
    south = tt.linear_posterior(model, ds, cfg, t_fine=T, hemisphere="south")
    assert not np.allclose(north.d14c_fine_mean, south.d14c_fine_mean)


def test_predict_field_d14c_t_fine_requires_hemisphere():
    from ticktack.fields import predict_field_d14c

    with pytest.raises(ValueError, match="hemisphere.*'north'.*'south'"):
        predict_field_d14c(F.model(), t_fine=T)


def test_fit_map_t_fine_requires_hemisphere(model, ds):
    space = tt.ParameterSpace(model, [])
    with pytest.raises(ValueError, match="hemisphere.*'north'.*'south'"):
        tt.fit_map(model, ds, space, t_fine=T)


def test_sample_nuts_t_fine_requires_hemisphere(model, ds):
    space = tt.ParameterSpace(model, [])
    with pytest.raises(ValueError, match="hemisphere.*'north'.*'south'"):
        tt.sample_nuts(model, ds, space, t_fine=T)


def test_t_fine_with_explicit_box_needs_no_hemisphere(model, ds):
    tt.linear_posterior(model, ds, tt.LinearMarginalConfig(), t_fine=T, box=1)
