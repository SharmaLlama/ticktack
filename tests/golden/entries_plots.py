"""Golden entries: the data arrays behind every plotting function.

Plots are drawn on the Agg backend and the artists are read back: line
coordinates, image arrays, bar and patch geometry, collection offsets and
filled-polygon vertices.  Styling is deliberately not frozen, only the numbers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fixtures as F  # noqa: E402
import ticktack as tt  # noqa: E402
from ticktack.plotting import _to_chain_df_and_weights  # noqa: E402
from entries_fields import N_GRID, field_dataset, gaussian_model, guttler  # noqa: E402
from entries_inference import fisher_spectrum  # noqa: E402
from generate import entry  # noqa: E402

T_PLOT = np.linspace(768.0, 782.0, 15)


def figure_arrays(result) -> dict:
    """Numbers drawn by a ``(fig, axes)`` plot result; closes the figure."""
    fig, axes = result
    out = {}
    for pos, ax in enumerate(np.atleast_1d(axes).ravel()):
        for k, line in enumerate(ax.lines):
            out[f"ax{pos}.line{k}"] = line.get_xydata()
        for k, image in enumerate(ax.images):
            out[f"ax{pos}.image{k}"] = np.asarray(image.get_array(), dtype=float)
        for k, patch in enumerate(ax.patches):
            bbox = patch.get_extents().get_points()
            out[f"ax{pos}.patch{k}"] = (
                np.asarray(bbox) if np.all(np.isfinite(bbox)) else np.zeros(1)
            )
        for k, coll in enumerate(ax.collections):
            offsets = np.asarray(coll.get_offsets(), dtype=float)
            if offsets.size:
                out[f"ax{pos}.offsets{k}"] = offsets
            vertices = [path.vertices for path in coll.get_paths() if len(path.vertices)]
            if vertices:
                out[f"ax{pos}.paths{k}"] = np.concatenate(vertices)
    plt.close(fig)
    if not out:
        raise AssertionError("plot produced no numeric artists")
    return out


@entry("plots.fisher_and_modes")
def _fisher_plots():
    """``plot_fisher_spectrum``, ``plot_cbm_eigenmodes``, ``plot_cbm_mode_impulse_responses``,
    ``plot_cbm_tikz_modes`` of the ``fisher_spectrum()`` result (Guttler15 balanced).

    Impulse responses: modes (0, 1) (the Fisher matrix has rank 2), lags 0..6 in 13 points, one-column grid, defaults otherwise.
    """
    cbm, spectrum = fisher_spectrum()
    plots = dict(
        spectrum=tt.plot_fisher_spectrum(spectrum),
        eigenmodes=tt.plot_cbm_eigenmodes(spectrum, n_modes=2),
        impulse=tt.plot_cbm_mode_impulse_responses(
            cbm, spectrum, t_lag=np.linspace(0.0, 6.0, 13), modes=(0, 1), ncols=2
        ),
        tikz=tt.plot_cbm_tikz_modes(cbm, spectrum, modes=(0, 1)),
    )
    out = {}
    for name, result in plots.items():
        out.update({f"{name}.{key}": value for key, value in figure_arrays(result).items()})
    return out


@entry("plots.data_and_fit")
def _data_plots():
    """``plot_d14c_fit``, ``plot_residual_map``, ``plot_data_model_correlation``.

    Inputs: ``F.dataset()``; predictions of the spike model ``F.model("Brehm21")`` with true offsets
    (binned per ring for the residual and correlation plots; ``T_PLOT`` fine grid for the fit curve).
    """
    ds, model = F.dataset(), F.model("Brehm21")
    ring_pred = model.predict_d14c(ds, offsets=jnp.asarray(F.TRUE_OFFSETS))
    plots = dict(
        fit=tt.plot_d14c_fit(
            ds, t_fine=T_PLOT, d14c_pred=model.predict_fine(T_PLOT, hemisphere="north"), ring_pred=ring_pred
        ),
        residual=tt.plot_residual_map(ds, ring_pred),
        correlation=tt.plot_data_model_correlation(ds, ring_pred),
    )
    out = {}
    for name, result in plots.items():
        out.update({f"{name}.{key}": value for key, value in figure_arrays(result).items()})
    return out


@entry("plots.fields")
def _field_plots():
    """``plot_field_draws``, ``plot_evidence_grid``, ``plot_production_posterior``.

    Inputs: zero-latent Gaussian field of ``gaussian_model()`` with ``PRNGKey(7)`` and 5 faint draws;
    ``evidence_grid`` of 3 sigmas x 3 lengths on the NH series; a production posterior with
    mean ``1.76 + 0.1 sin(t)``, std 0.05 and ``n_spaghetti=0``.
    """
    model, _ = gaussian_model()
    grid = tt.evidence_grid(
        guttler(),
        field_dataset(),
        [0.1, 0.3, 0.8],
        [2.0, 5.0, 12.0],
        extra_production=tt.MiyakeSpike(**F.SPIKE),
        n_grid=N_GRID,
    )
    plots = dict(
        draws=tt.plot_field_draws(model.production, jax.random.PRNGKey(7), n_faint=5),
        evidence=(tt.plot_evidence_grid(grid)),
        production=tt.plot_production_posterior(
            T_PLOT, 1.76 + 0.1 * np.sin(T_PLOT), std=np.full(T_PLOT.shape, 0.05)
        ),
    )
    out = {}
    for name, result in plots.items():
        out.update({f"{name}.{key}": value for key, value in figure_arrays(result).items()})
    return out


@entry("plots.corner")
def _corner():
    """``plot_corner`` of 200 fixed samples, 2 parameters.

    Samples: ``x = 2 sin(1.3 i)``, ``y = 1 + 0.6 x + 0.8 cos(0.7 i)`` for ``i = 0..199`` (a fixed,
    correlated cloud with no random numbers).  Frozen: the samples handed to ChainConsumer
    (``_to_chain_df_and_weights``), the 1-D lines and the scatter offsets.
    """
    i = np.arange(200.0)
    x = 2.0 * np.sin(1.3 * i)
    samples = np.stack([x, 1.0 + 0.6 * x + 0.8 * np.cos(0.7 * i)], axis=1)
    figure = figure_arrays(tt.plot_corner(samples, param_names=["a", "b"]))
    frame, _ = _to_chain_df_and_weights(samples, param_names=["a", "b"], weights=None)
    # ChainConsumer computes the contour vertices (``paths``); they move with its releases, so only
    # the samples ticktack hands over, the 1-D lines and the scatter offsets are frozen.
    out = {key: value for key, value in figure.items() if "paths" not in key}
    out["chain_samples"] = frame.to_numpy()
    return out
