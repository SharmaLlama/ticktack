"""Regenerate the ticktack v1.1.0 reference arrays in ``tests/v1_reference/*.npz``.

Run from the repository root (only needs ``git`` access to the v1.1.0 tag)::

    ~/.claude/bin/pyquick python tests/v1_reference/generate.py            # rewrite the files
    ~/.claude/bin/pyquick python tests/v1_reference/generate.py --check    # compare, write nothing

The v1.1.0 source and its four bundled ``.hd5`` presets are read straight from the git tag
(``V1_TAG``), so the references depend on nothing but the tag, the pinned ``jax``/``diffrax``
versions and this script. ``--check`` requires exact equality; a different platform or library
version may differ in the last bits, which is what the tolerances in ``test_v1_reference.py`` cover.

Stored per preset (``<preset>.npz``), all produced by v1's own code:

* ``fluxes`` (n, n) in GtC/yr, ``reservoir`` (n,), ``production_coefficients`` (n,) sum to one;
* ``matrix`` (n, n) in 1/yr, v1's ODE matrix ``A`` with its decay constant ``decay_constant``;
* ``steady_state`` (n,) in kg 14C at 1.76 atoms/cm^2/s;
* ``troposphere_index`` (reported box) and ``troposphere_mask`` (every troposphere box, both
  hemispheres where there are two);
* ``window_start``/``window_end`` (annual windows) and, for ``impulse`` and ``step``, the window-mean
  change in Delta14C (per mille) of the tropospheric box from v1's Dopri5 integrator.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

V1_TAG = "b03477d9c785447d7683e67c033ef08b8db30262"  # ticktack v1.1.0
PRESETS = ("Guttler15", "Miyake17", "Brehm21", "Buntgen18")
Q_STEADY = 1.76  # atoms/cm^2/s, the steady production rate every response is measured from
N_YEARS = 30  # length of the response, in annual windows
SAMPLES_PER_YEAR = 240  # v1 output grid; window means are taken from it by the trapezoid rule
OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]


def git_show(path: str) -> bytes:
    """Return the bytes of ``path`` at ``V1_TAG`` (an exact, reproducible source)."""
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{V1_TAG}:{path}"],
        check=True, capture_output=True).stdout


# The v1.1.0 source cannot be imported unchanged with current dependencies. These four textual
# replacements are the whole shim; none touches the numerics.
V1_SHIM = (
    # jax.config is no longer importable as a name.
    ("from jax.config import config\n", ""),
    ('config.update("jax_enable_x64", True)', 'jax.config.update("jax_enable_x64", True)'),
    # hdfdict is unmaintained; the presets are plain datasets, so h5py reads them directly.
    ("import hdfdict\n", ""),
    ("dict(hdfdict.load(file))", "{key: file[key][()] for key in file.keys()}"),
    # pkg_resources is only used by load_presaved_model, which the generator does not call.
    ("import pkg_resources\n", ""),
)


def load_v1_module(workdir: Path):
    """Import the shimmed v1.1.0 ``ticktack.py`` from ``workdir``."""
    source = git_show("src/ticktack/ticktack.py").decode()
    for old, new in V1_SHIM:
        if old not in source:
            raise RuntimeError(f"v1.1.0 source no longer contains {old!r}; the shim is out of date.")
        source = source.replace(old, new)
    path = workdir / "v1_ticktack.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("v1_ticktack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def troposphere_index(model) -> int:
    """Return the box whose Delta14C is reported: the (northern) troposphere."""
    for index, box in model._nodes.items():
        if box.get_name() == "Troposphere" and box.get_hemisphere() in ("None", "north"):
            return index
    raise ValueError("v1 preset has no Troposphere box to report.")


def window_means(times: np.ndarray, values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Mean of ``values`` over each window, by the trapezoid rule on the sample grid."""
    means = []
    for start, end in zip(starts, ends):
        inside = (times >= start - 1e-12) & (times <= end + 1e-12)
        t, v = times[inside], values[inside]
        means.append(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)) / (t[-1] - t[0]))
    return np.array(means)


def v1_responses(model, box: int, starts: np.ndarray, ends: np.ndarray) -> dict[str, np.ndarray]:
    """Impulse and step responses (per mille, annual window means) from v1's own integrator.

    Impulse: production raised by 1 atom/cm^2/s for ``t`` in [0, 1). Step: raised by 1 from t = 0.
    """
    import jax.numpy as jnp

    times = jnp.linspace(0.0, N_YEARS + 1.0, (N_YEARS + 1) * SAMPLES_PER_YEAR + 1)
    cases = {
        "impulse": (lambda t, *args: Q_STEADY + 1.0 * ((t >= 0.0) & (t < 1.0)), jnp.array([0.0, 1.0])),
        "step": (lambda t, *args: Q_STEADY + 1.0 + 0.0 * t, None),
    }
    out = {}
    for name, (production, break_times) in cases.items():
        states, steady = model.run(
            times, production, steady_state_production=Q_STEADY, adaptive=True,
            step_ts=None if break_times is None else tuple(float(b) for b in break_times))
        delta_permille = (np.asarray(states[:, box]) - np.asarray(steady[box])) / np.asarray(steady[box]) * 1000.0
        out[f"{name}_d14c_permille"] = window_means(np.asarray(times), delta_permille, starts, ends)
    return out


def build_reference(v1, preset: str, workdir: Path) -> dict[str, np.ndarray]:
    """Run v1.1.0 on one bundled preset and return every array to be stored."""
    hd5 = workdir / f"{preset}.hd5"
    hd5.write_bytes(git_show(f"src/ticktack/data/{preset}.hd5"))
    model = v1.load_model(str(hd5), production_rate_units="atoms/cm^2/s")
    model.compile()
    starts = np.arange(N_YEARS, dtype=float)
    ends = starts + 1.0
    arrays = {
        "fluxes": np.asarray(model._fluxes),
        "reservoir": np.asarray(model._reservoir_content).reshape(-1),
        "production_coefficients": np.asarray(model._production_coefficients),
        "matrix": np.asarray(model._matrix),
        "decay_constant": np.asarray(model._decay_constant),
        "steady_state": np.asarray(model.equilibrate(production_rate=Q_STEADY)),
        "troposphere_index": np.asarray(troposphere_index(model)),
        "troposphere_mask": np.array([box.get_name() == "Troposphere" for box in model._nodes.values()]),
        "window_start": starts,
        "window_end": ends,
    }
    arrays.update(v1_responses(model, troposphere_index(model), starts, ends))
    return arrays


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed files; write nothing")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        v1 = load_v1_module(workdir)
        failed = False
        for preset in PRESETS:
            arrays = build_reference(v1, preset, workdir)
            target = OUT_DIR / f"{preset}.npz"
            if args.check:
                with np.load(target) as stored:
                    same = set(stored.files) == set(arrays) and all(
                        np.array_equal(stored[k], arrays[k]) for k in arrays)
                print(f"{preset}: {'identical' if same else 'DIFFERS'}")
                failed |= not same
            else:
                np.savez(target, **arrays)  # uncompressed, fixed zip timestamps: byte-stable
                print(f"wrote {target.relative_to(REPO_ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
