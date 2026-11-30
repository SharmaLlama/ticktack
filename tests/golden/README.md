# Golden suite

Fixed-input outputs of ticktack's public entry points, frozen so that refactors can be shown to leave
numbers unchanged.  Each *entry* is a small function in `entries_*.py` whose docstring states its
inputs; `generate.py` runs them all; `test_golden.py` compares them with `reference.json`.

## Rules

1. **A refactor PR never changes an entry or `reference.json`.**  If the golden test fails on a
   refactor, the refactor is wrong.
2. **A behaviour-changing fix updates only the entries it changes**, in the same PR, and the PR
   description carries a before/after table: entry, key, old value, new value, and why.
3. **`reference.json` is regenerated only through the workflow**, never by hand and never from a
   laptop.  Run *golden-generate* (Actions, `workflow_dispatch`), download the `golden-reference`
   artifact, and build the committed file with the calibration step below.
4. New entries are additions: add the function, regenerate, and say so in the PR.
5. Entries must stay fast.  The whole test targets about two minutes on the CI runner.

## Files

| File | Role |
|---|---|
| `fixtures.py` | Shared deterministic inputs (presets, spike, synthetic two-series dataset). |
| `entries_forward.py` | Presets and charts, production terms, solvers. |
| `entries_linear.py` | Whitening, arrow solves, designs, causal GP projection, Kalman marginal. |
| `entries_inference.py` | Likelihoods, `linear_posterior`, MAP, NUTS/SVI/SMC, Fisher tools. |
| `entries_fields.py` | Spectral kernels, DCT operators, IFT fits, evidence, kernel selection, subspace GP fit. |
| `entries_plots.py` | Numbers drawn by each plotting function (artists read back from Agg figures). |
| `generate.py` | Registry, `run`, `calibrate` and `coverage` commands, comparison logic. |
| `reference.json` | Linux reference values plus the per-entry tolerance table. |
| `COVERAGE.md` | Which `ticktack` functions each entry executes. |

## Tolerances

Each entry's tolerance is the relative difference between the Linux reference and a macOS run, times
ten, floored at 1e-12.  Differences are measured per array against that array's largest magnitude,
so the tolerance is stated in `reference.json` under `tolerances` with the measured value beside it.
Eigenvector-like outputs are sign-fixed.  Only the two nonzero Fisher modes are stored: the matrix has
rank 2, so the remaining eigenvectors are arbitrary rotations of the null space.  The
`likelihood.linear_posterior_coefficients` entry is deliberately loose: its coefficient posterior is
ill-conditioned, and its tolerance reflects that.

## Regenerating

```bash
# 1. CI: run the golden-generate workflow and download the artifact (Linux reference + coverage).
# 2. Locally, on a Mac, measure the platform difference:
python tests/golden/generate.py run --out mac.json
# 3. Merge the two into the committed file:
python tests/golden/generate.py calibrate --reference reference-linux.json --other mac.json \
    --out tests/golden/reference.json
cp COVERAGE.md tests/golden/COVERAGE.md
```

On this project Python on Ben's Mac goes through `~/.claude/bin/pyquick` / `pyslot`.

## What is not covered

`ModaxSolver` needs the optional CUDA package `modax-solvers` and is skipped.  Plotting styling,
text and layout are not frozen, only the numbers drawn.  Stochastic samplers are frozen at tiny
fixed-seed sizes; their tolerances reflect the measured platform spread and are therefore loose.

## Perturbation check

`test_perturbed_decay_constant_fails` scales the decay constant by 0.3 % (the size of the
v1 to v2 change) and asserts the `forward.Brehm21` entry fails.  The PR that added the suite records a one-off run of the
whole suite under that perturbation.
