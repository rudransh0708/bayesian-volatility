# Friction log

Problems we actually hit while building this project, and whether each one is
a PyMC problem, expected behaviour, or our own mistake. Versions: PyMC 6.5.1,
PyTensor 3.4.1, ArviZ 1.4.0, nutpie 0.16.11, Python 3.14.

## 1. `pm.GaussianRandomWalk` sampled badly

- **What happened:** fitting 500 simulated days with the centred
  `pm.GaussianRandomWalk` gave 0 divergences but r-hat 1.118 and bulk ESS 27
  for `step_size` (4 chains x 1000 draws, nutpie).
- **Verdict: expected behaviour.** When `h` is sampled directly, every `h`
  value depends strongly on `step_size`, so the sampler moves very slowly.
  This is the standard reason for using a non-centred parametrisation.
- **Possible PyMC gap:** `GaussianRandomWalk` has no option for a non-centred
  form (no mention of it in `pymc/distributions/timeseries.py` in 6.5.1), so we
  wrote it by hand with `pt.cumsum`. We have not checked whether the PyMC
  docs or examples cover this.

## 2. Zero divergences did not mean the sampling was good

- **What happened:** the centred model in item 1 had no divergences, yet
  r-hat and ESS showed it had not mixed.
- **Verdict: expected behaviour.** Divergences catch one kind of failure only.
  r-hat and ESS must be checked as well.

## 3. The non-centred version had divergences at large `step_size`

- **What happened:** 152-203 divergences at the default `target_accept`, with
  22 at 0.9 and 6 at 0.95. The divergent draws had median `step_size` 0.099
  compared with 0.052 overall. At 0.99 there were 0 divergences on 6 sampler
  seeds and on 5 new simulated datasets.
- **Verdict: expected behaviour.** Non-centred works well when the data say
  little about each `h`. Where `step_size` is large, the data pin `h` down,
  and that is the non-centred form's weak spot. Raising `target_accept` makes
  the steps smaller; it does not change the geometry.

## 4. nutpie's low-rank mass matrix did not help

- **What happened:** the centred model with
  `nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True}` took 197 s
  (compared with about 13 s) and gave r-hat 1.265 and bulk ESS 12.
- **Verdict: expected behaviour.** The link between `step_size` and `h` is
  not a straight-line correlation, so a linear change of coordinates cannot
  remove it.

## 5. `Model.eval_rv_shapes()` does not include Deterministics

- **What happened:** after `h` became a `pm.Deterministic`, our test called
  `model.eval_rv_shapes()["h"]` and got `KeyError: 'h'`. We switched to
  `pm.draw(model["h"]).shape`.
- **Verdict: our mistake; the behaviour matches the method's name** (shapes
  of random variables). It is still easy to trip over.

## 6. The priors allow absurd returns

- **What happened:** in the prior predictive check, 14.6% of 1000 fake
  datasets had a day with |return| > 100%, while the median |return| was a
  believable 0.66%.
- **Verdict: expected behaviour of the priors we chose**, not a PyMC problem.
  The random walk compounds over 500 days. We kept the priors because the
  data dominate the posterior.

## 7. Truth recovery varies between datasets

- **What happened:** on 5 new simulated datasets (true `step_size` 0.05,
  `nu` 8), all sampling checks passed, but 2 of the 10 parameter intervals
  missed the truth (`nu` for data seed 102, `step_size` for data seed 103), and
  `h` coverage ranged from 67.4% to 95.0%.
- **Verdict: expected statistical variation**, not a PyMC problem. With 10
  intervals at 90%, two or more misses happen about 26% of the time. Testing
  calibration properly needs simulation-based calibration over many datasets.

## 8. Scripts fail with `python3 scripts/<name>.py`

- **What happened:** scripts import `src`, which is only importable when the
  project root is on Python's path.
- **Verdict: our project layout.** Run scripts as
  `python3 -m scripts.<name>` from the project root.

## 9. Branching before the pull request was merged

- **What happened:** `fit-model` was created from `main` while PR #1 was still
  open, so it was missing all of Phase 1. Fixed by merging the PR, then
  `git pull` on `main` and `git merge --ff-only main` on `fit-model`.
- **Verdict: our Git workflow.**
