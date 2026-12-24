"""What a first-time user meets: the quickstart recipe, warnings and error messages."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import ticktack as tt

ROOT = Path(__file__).resolve().parents[1]


def _recipe(path: str) -> str:
    """The first Python block of a Markdown file."""
    text = (ROOT / path).read_text(encoding="utf-8")
    return re.search(r"```python\n(.*?)```", text, re.DOTALL).group(1)


def test_quickstart_recipe_runs_and_plots_the_fitted_baseline(tmp_path, monkeypatch):
    code = _recipe("docs/quickstart.md")
    assert _recipe("README.md") == code
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    names: dict = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="fit_map did not converge")
        exec(code, names)
    try:
        result = names["result"]
        assert result.converged
        curve = plt.gcf().axes[0].lines[-1].get_ydata()
        np.testing.assert_allclose(curve, result.linear_post.d14c_fine_mean)
        # The bare model has no baseline, so it would sit far from the data.
        data = np.asarray(names["series"].d14c)
        assert abs(np.mean(curve) - np.mean(data)) < 5.0
    finally:
        plt.close("all")


@pytest.fixture(scope="module")
def small_fit():
    series = tt.load_bundled_series("775AD-early-N/Büntgen18_AUT02.csv")
    spike = tt.MiyakeSpike(t_start=774.5, duration=0.25, fluence=6.5)
    model = tt.RadiocarbonModel(tt.load_preset("Guttler15"), tt.SteadyProduction() + spike)
    specs = model.production.spike.param_specs(t_start_sd=0.5)
    return model, tt.Dataset([series]), tt.ParameterSpace(model, specs)


def test_fit_map_warns_when_it_does_not_converge(small_fit):
    with pytest.warns(RuntimeWarning, match="did not converge.*max_steps.*sample_nuts"):
        result = tt.fit_map(*small_fit, max_steps=1, compute_laplace=False)
    assert not result.converged


def test_linear_posterior_refusal_names_sample_nuts(small_fit):
    model, dataset, _ = small_fit
    heavy = tt.RadiocarbonModel(
        model.cbm,
        model.production,
        error_model=tt.ErrorModel(["ETH"], student_t_dof=4.0).with_sampled_offsets(),
    )
    with pytest.raises(ValueError, match="sample_nuts"):
        tt.linear_posterior(heavy, dataset)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "file is empty.*year,d14c,sig_d14c"),
        ("year;d14c;sig_d14c\n774;-14;1\n", "line 1: the column names must include"),
        ("year,d14c,sig_d14c\n774,-14,1\n\n775,abc,1\n", "line 4, column 'd14c': 'abc'"),
        ("year,d14c,sig_d14c\n774,,1\n", "line 2, column 'd14c': the value is missing"),
        ("year,d14c,sig_d14c\n774,-14,2,1\n", "line 2: there are more values"),
        ("year,d14c,sig_d14c\n774,-14,0\n", "line 2, column 'sig_d14c'.*greater than zero"),
        ("year d14c sig_d14c\n# note\n774 -14 1\n775 nan 1\n", "line 4, column 'd14c'"),
        ("year d14c sig_d14c\n774 -14 1 oak\n", "line 2: there are more values.*name it"),
        (
            "year,d14c,sig_d14c,t_start,t_end\n774,-14,1,774.3,774.7\n775,-3,1,775.3,\n",
            "line 3, column 't_end': the value is missing",
        ),
    ],
)
def test_from_csv_errors_name_the_place(tmp_path, text, message):
    path = tmp_path / "rings.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="(?s)rings.csv.*" + message):
        tt.TreeRingSeries.from_csv(path, hemisphere="north")


def test_from_csv_accepts_trailing_commas(tmp_path):
    path = tmp_path / "rings.csv"
    path.write_text("year,d14c,sig_d14c\n774,-14,1,,\n,,,,\n", encoding="utf-8")
    assert tt.TreeRingSeries.from_csv(path, hemisphere="north").n_obs == 1


def test_from_csv_names_the_file_for_errors_found_later(tmp_path):
    path = tmp_path / "rings.csv"
    path.write_text("year,d14c,sig_d14c\n0,-14,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rings.csv: Year 0"):
        tt.TreeRingSeries.from_csv(path, hemisphere="north", calendar="historical_bce")


def test_southern_errors_ask_how_the_rings_are_labelled(tmp_path):
    path = tmp_path / "kauri.csv"
    path.write_text("year,d14c,sig_d14c\n774,-14,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="(?s)growing season.*which year.*year_convention"):
        tt.TreeRingSeries.from_csv(path, hemisphere="south")
    with pytest.raises(ValueError, match="(?s)growth season.*which year.*year_convention"):
        tt.data.parse_growth_season_bounds("october-march")


def test_bad_hemisphere_for_an_event_names_the_choices():
    with pytest.raises(ValueError, match="'north' or 'south'"):
        tt.load_bundled_event("775CE", hemisphere="Northern")


def test_unknown_event_lists_the_catalogue():
    with pytest.raises(ValueError, match="Available events.*775CE") as err:
        tt.load_bundled_event("774CE")
    packaged = {
        e.event for e in tt.BUNDLED_DATASET_CATALOGUE.values() if e.location == "package_data"
    }
    assert all(event in str(err.value) for event in packaged)
