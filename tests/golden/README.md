# Golden suite

Fixed-input outputs of ticktack's public entry points, frozen so that refactors can be shown to leave
numbers unchanged.  Each *entry* is a small function in `entries_*.py` whose docstring states its
inputs; `generate.py` runs them all; `test_golden.py` compares them with `reference.json`.

## Rules

1. **A refactor PR never changes an entry or `reference.json`.**  If the golden test fails on a
   refactor, the refactor is wrong.  (The one exception is the `characterisation.*` set below.)
2. **A behaviour-changing fix updates only the entries it changes**, in the same PR, and the PR
   description carries a before/after table: entry, key, old value, new value, and why.
3. **`reference.json` is regenerated only through the workflow**, never by hand and never from a
   laptop.  Run *golden-generate* (Actions, `workflow_dispatch`), download the `golden-reference`
   artifact, and build the committed file with the calibration step below.
4. New entries are additions: add the function, regenerate, and say so in the PR.
5. Entries must stay fast.  The whole test targets about two minutes on the CI runner.

## Characterisation entries (`characterisation.*`)

Some outputs are not continuous in the last bit of the arithmetic: NUTS decides U-turns on it, SMC
resamples on it, and the kernel-selection `best_index` is an `argmax` over optimiser results.  A pure
refactor that reorders floating-point operations can legitimately change these by O(1).  They are kept as
tiny end-to-end smoke records under `characterisation.*`, and **may be regenerated in a refactor PR if the
PR says why and shows the new posterior summaries are statistically equivalent**.  The deterministic
kernels these samplers call are frozen as ordinary entries (`sampling.log_density_kernels`,
`sampling.reweight_exact_marginal`) and follow rule 1.

## Files

| File | Role |
|---|---|
| `fixtures.py` | Shared deterministic inputs: presets, spike, two-series dataset with unequal errors and literal noise. |
| `entries_forward.py` | Presets and charts, production terms, solvers (including a non-steady, all-terms production), bundled data. |
| `entries_linear.py` | Whitening, arrow solves, designs, causal GP projection, Kalman marginal (annual, mixed windows, Guttler15). |
| `entries_inference.py` | Likelihoods, `linear_posterior`, MAP, samplers, Fisher tools. |
| `entries_fields.py` | Spectral kernels, DCT operators, IFT fits, evidence, kernel selection, subspace GP fit. |
| `entries_plots.py` | Numbers drawn by each plotting function (artists read back from Agg figures). |
| `generate.py` | Registry, `run`, `calibrate` and `coverage` commands, comparison logic. |
| `reference.json` | Linux reference values plus the per-key tolerance table and the library versions. |
| `COVERAGE.md` | Which `ticktack` functions each entry executes, and public names no entry runs. |

## Tolerances

Tolerances are **per key**.  A key passes when, for every element, `|actual - reference| /
(|reference| + 1e-4 max|reference|)` is at most the key's `rtol`; scaling each element by its own size
keeps a small box visible beside a large one.  Each key's `rtol` is ten times the difference measured
between the Linux reference and a macOS run of the same code, floored at 1e-12; the measured value is
stored beside it in `reference.json` under `tolerances`.  Both runs use one XLA/BLAS thread
(`generate.py` sets it before JAX starts), so the measured difference is platform and library only.

Outputs that depend on an arbitrary eigenvector sign are not stored as such: Fisher modes are
sign-fixed and only the two nonzero ones are stored (the matrix has rank 2); the initial-state block of
the `linear_posterior` coefficients and every posterior draw are left out (they depend on the sign of
the eigenvector basis in `_safe_psd_root`; the physical content is `initial_state_mean`/`initial_state_sd`).
A deterministic sign convention in `src/ticktack/_utils.py` is a separate fix.

`reference.json` records the versions of JAX, jaxlib, NumPy and every installed package for the Linux
reference and for the comparison run.  The test warns when the running JAX or NumPy differs.  The
dependencies are not pinned in this repository, so a JAX or XLA upgrade can move the 1e-12 entries;
that needs a pinned test job, which is outside this suite.

When the running JAX is not the reference's (the nightly full tier), a few keys use the wider
values in `JAX_DRIFT_RTOL` in `test_golden.py`.  Remove them when the reference is regenerated.

## Regenerating

**Regenerate the reference on CI** (Actions, run *golden-generate* with `workflow_dispatch`), then on a
Mac measure the platform difference:

```bash
PYTHONPATH=src python tests/golden/generate.py run --out mac.json
```

**Merge the two into the committed file:**

```bash
python tests/golden/generate.py calibrate --reference reference-linux.json --other mac.json \
    --out tests/golden/reference.json
cp COVERAGE.md tests/golden/COVERAGE.md
```

On this project Python on Ben's Mac goes through `~/.claude/bin/pyquick` / `pyslot`.

## What is not covered

`ModaxSolver` needs the optional CUDA package `modax-solvers` and is skipped.  Plotting styling, text,
layout and ChainConsumer's contour vertices are not frozen, only the numbers ticktack draws or hands
over.  The end-to-end `marginal_log_likelihood` and the IFT fits have no independent oracle.

## Perturbation check

`test_perturbed_decay_constant_fails` scales the decay constant by 0.3 % (the size of the v1 to v2
change) for the fast decay-sensitive entries (every `forward.*`, `solvers.exact_linear`,
`kalman.gp_marginal_guttler15`) and asserts that each fails, and that every `forward.*` entry fails on
`d14c_binned` and `d14c_nh`.  The pull request that added the suite records a one-off run of the whole
suite under the same perturbation.
