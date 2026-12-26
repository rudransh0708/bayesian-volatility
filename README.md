# bayesian-volatility

A Bayesian stochastic volatility model in PyMC that estimates how the daily
volatility of the S&P 500 changed from 2019 to 2021, with uncertainty for every day.

![S&P 500 daily returns and estimated volatility, 2019-2021](figures/sp500_volatility.png)

## The question

Stock market volatility is not constant: calm months are followed by wild ones,
such as March 2020. Volatility cannot be observed directly, only the returns it
produces. Can a simple Bayesian model recover a hidden, changing volatility from
daily returns alone, and say how sure it is on each day?

## The model

**In plain words.** Each day has a hidden "typical move size", the scale. Its
logarithm, `h`, takes a small random step each day, so volatility drifts up and
down smoothly. Each day's return is a draw from a Student-t distribution with
that day's scale. The Student-t allows more extreme days than a normal
distribution; its degrees of freedom `nu` control how fat the tails are.

**In maths.**

```
step_size     ~ Exponential(mean = 0.1)
nu            = 2 + Exponential(mean = 10)      (keeps the variance finite)
h[0]          ~ Normal(log(0.01), 1)
h[t]          ~ Normal(h[t-1], step_size)       for t = 1, ..., n - 1
r[t]          ~ StudentT(nu, mu = 0, sigma = exp(h[t]))
```

The random walk is written in non-centred form (`h = h[0] + step_size * cumsum(z)`
with `z ~ Normal(0, 1)`), which samples much better than `pm.GaussianRandomWalk`.
Daily standard deviation is `exp(h) * sqrt(nu / (nu - 2))`, because `exp(h)` is a
Student-t scale, not a standard deviation.

All fits use nutpie with 4 chains, 400 tuning steps and 1000 kept draws per chain,
`target_accept=0.99` and random seed 2027. The checks are: 0 divergences, r-hat
below 1.01, and bulk and tail ESS above 400 for `step_size`, `nu` and every `h`.

## Results

### Simulated data

500 days simulated with true `step_size` 0.05 and `nu` 8 (data seed 42).

- Sampling checks pass: 0 divergences, max r-hat 1.0027, min bulk ESS 801,
  min tail ESS 1569.
- `step_size` 90% interval [0.029, 0.085] and `nu` [4.39, 15.01] contain the truth.
- 95.8% of the 500 true `h` values fall inside their 90% intervals.

![Simulated data: estimated scale against the truth](figures/fit_simulated_scale.png)

### Recovery checks on 40 new simulated datasets

Two checks, each with 20 new datasets and the same model and sampler settings.
The second uses true values close to the S&P 500 estimates below. Per-dataset
results are in [`results/recovery.csv`](results/recovery.csv) and
[`results/recovery_sp500_like.csv`](results/recovery_sp500_like.csv).

| | Check 1 | Check 2 (S&P 500-like) |
|---|---|---|
| True values | `step_size` 0.05, `nu` 8 | `step_size` 0.14, `nu` 20 |
| Days per dataset, data seeds | 500, seeds 201-220 | 757, seeds 301-320 |
| Passed every sampling check | 15 / 20 | 20 / 20 |
| `step_size` interval contains the truth | 18 / 20 | 19 / 20 |
| `step_size` median below the truth | 11 / 20 | 14 / 20 |
| `step_size` median of medians (mean error) | 0.0496 (+5.6%) | 0.1335 (-2.5%) |
| `nu` interval contains the truth | 19 / 20 | 19 / 20 |
| `nu` median below the truth | 10 / 20 | 13 / 20 |
| `nu` median of medians (mean error) | 7.98 (+21.5%) | 16.17 (-16.2%) |
| `h` coverage: mean (range) | 89.9% (73.6%-98.4%) | 89.5% (83.6%-95.5%) |

"Mean error" is the average of (median - truth) / truth over the 20 datasets.

- **`step_size` is recovered well at both values.** Its medians fall below the
  truth in 11 and 14 of 20 datasets; 14 of 20 is not clear evidence of bias
  (sign test p = 0.12). In check 1 both missed intervals were too high.
- **`nu` is hard to pin down.** Intervals are wide and the medians lean
  towards the prior (prior median 8.9): too high on average when the truth
  is 8, too low when it is 20. So the S&P 500 estimate of `nu` (21.8) may be
  somewhat too low, meaning the real tails may be even closer to normal.
- In check 1, datasets with a lower `step_size` estimate tended to have lower
  `h` coverage (Spearman correlation 0.60).
- **Sampling.** In check 1, 5 fits failed narrowly (one with 1 divergence,
  three with r-hat 1.010-1.012, one with bulk ESS 378); in a separate check,
  refitting those 5 with 2000 tuning and 2000 kept draws per chain made all 5
  pass and left every interval conclusion unchanged. In check 2 all 20 passed
  (0 divergences, max r-hat 1.008, min bulk ESS 628, min tail ESS 1154), but
  each fit took about 37 seconds compared with about 7 in check 1. We have not
  looked into why.

### S&P 500, 2019-2021

757 daily log returns of `^GSPC` from 2019-01-02 to 2021-12-31. The biggest
down day was 2020-03-16 (-12.77%) and the biggest up day 2020-03-24 (+8.97%).

- Sampling checks pass: 0 divergences, max r-hat 1.0039, min bulk ESS 1009,
  min tail ESS 1444.
- `step_size` median 0.138 (90% interval [0.111, 0.171]): real volatility moved
  almost three times faster than in our first simulations (0.05).
- `nu` median 21.8 ([10.9, 47.3]): once changing volatility is accounted for,
  the remaining tails are only mildly fat.
- The most volatile day was 2020-03-16, with a daily standard deviation of
  6.37% (90% interval [4.65%, 9.06%]).

**Posterior predictive check** (4000 datasets simulated from the fitted model).
The real value sits inside the simulated 90% range for all three statistics:

| Statistic | Real | Simulated median | Simulated 90% range |
|---|---|---|---|
| Largest \|return\| | 12.77% | 12.13% | [7.71%, 20.56%] |
| Share of days with \|return\| > 3% | 3.96% | 3.43% | [2.51%, 4.62%] |
| Excess kurtosis | 18.70 | 17.90 | [7.22, 51.01] |

This check reuses the data the model was fitted to, so it shows the model can
reproduce these features. It is not a forecasting test.

**Comparison with a 30-day rolling standard deviation** (current and past days only):

| | Model (median) | 30-day rolling |
|---|---|---|
| Peak | 6.37% on 2020-03-16 | 5.41% on 2020-04-08 |
| First day back below 2% | 2020-04-24 | 2020-05-19 |
| 2020-02-21 (before the crash) | 1.82% | 0.75% |
| 2020-04-15 | 2.55% | 5.32% |

The model reacts at the shock and settles sooner; the rolling method lags by
about three weeks on the way up and stays high for weeks after the worst days
leave its window. But this is not a fair race: the model uses the whole period,
including later days, which is why it is already elevated on 2020-02-21, before
the sell-off began. The rolling method sees only the past. So this comparison
does not show that the model forecasts better.

### Prior sensitivity

Refitting with `step_size ~ Exponential(mean 0.05)` gives `step_size` median
0.134 ([0.107, 0.167]), `nu` median 21.6 ([10.3, 47.4]) and the same most
volatile day (2020-03-16, 6.26% [4.68%, 8.89%]). The S&P 500 conclusions do not
depend on this prior.

## Limitations

- **Recovery checks at two sets of true values only.** 20 datasets per check
  cannot show the model is calibrated in general: 18 of 20 is consistent with
  true coverage anywhere from about 68% to 99%, and 19 of 20 with about 75% to
  100% (95% intervals). The checks also assume the data really come from this
  model, which real markets need not. Full simulation-based calibration would
  draw the true values from the priors.
- **`nu` is weakly identified.** Its medians lean towards the prior, so the
  S&P 500 value of 21.8 should not be read precisely.
- **Sampling is not robust at the default length.** 5 of 20 fits in the first
  recovery check failed a check narrowly with 400 tuning steps and 1000 draws
  per chain.
- **Wide priors.** In the prior predictive check, 14.6% of simulated datasets
  contain a day with |return| > 100%. The data dominate the posterior here, but
  the priors are not realistic on their own.
- **Simple model.** Mean return is fixed at 0; there is no leverage effect
  (falls raising volatility more than rises); the random walk has no pull back
  to a long-run level.
- **Data source.** Prices come from Yahoo Finance through the unofficial
  `yfinance` package, which can change or break. The index excludes dividends.
  Raw prices are not stored in this repository.
- **No forecasting test.** Every estimate uses the whole period, including
  later days.

## How to run it

Tested with Python 3.14 on macOS.

```
git clone https://github.com/rudransh0708/bayesian-volatility.git
cd bayesian-volatility
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest
python3 -m scripts.plot_simulation
python3 -m scripts.fit_simulated
python3 -m scripts.check_recovery
python3 -m scripts.check_recovery --step-size 0.14 --nu 20 --n-days 757 --first-seed 301 --output results/recovery_sp500_like.csv
python3 -m scripts.fit_sp500
```

Rough run times measured on the author's Mac:

| Command | Time |
|---|---|
| `pip install -r requirements.txt` (new environment) | about 30 seconds with packages already in pip's cache; longer on a first download |
| `python3 -m pytest` | 4-10 seconds |
| `python3 -m scripts.plot_simulation` | about 1 second |
| `python3 -m scripts.fit_simulated` | about 12 seconds |
| `python3 -m scripts.check_recovery` | 2-3 minutes |
| `python3 -m scripts.check_recovery --step-size 0.14 ...` | about 12 minutes |
| `python3 -m scripts.fit_sp500` | about 1 minute, including the download |

`fit_sp500` downloads prices on its first run and saves them in `data/`, which
Git ignores. Later runs reuse the saved file. Scripts must be run with
`python3 -m` from the project root so that `src` can be imported.

## Project structure

```
src/
  simulate.py      simulate returns from the model with known true values
  model.py         build_model(): the PyMC model
  fitting.py       sampling settings, diagnostics, intervals, h coverage
  data.py          download, check and transform prices
  volatility.py    scale to SD, rolling SD, tail statistics
  plotting.py      shared colours and axis styling
scripts/
  plot_simulation.py   plot simulated returns and true scale
  fit_simulated.py     prior predictive check, fit and compare with the truth
  check_recovery.py    fit simulated datasets at chosen true values, save a CSV
  fit_sp500.py         fit the S&P 500, posterior predictive check, comparison plot
tests/                 fast tests: no downloads, no long sampling
figures/               saved plots
results/               recovery check results (one CSV per check)
FRICTION.md            problems hit while building this, and their causes
```


## What I learned

- **Test on known answers first.** I simulated data with known volatility before
  using real prices. One good result wasn't enough: the first dataset looked
  great, but later ones had bands that covered as little as 67% of the true
  values. That led to two checks of 20 datasets each.
- **Zero divergences doesn't mean the sampler worked.** The centred random walk
  had no divergences, but r-hat was 1.12 and ESS was 27. Rewriting it in
  non-centred form and raising `target_accept` fixed this. I now check
  divergences, r-hat and ESS together.
- **Some parameters are much harder to learn than others.** `step_size` was
  recovered well, but `nu` leaned towards its prior because extreme days are
  rare. I report `nu` as "probably large", not as a precise number.
- **A better-looking plot isn't a better forecast.** The model peaks three weeks
  before the 30-day rolling estimate, but it also sees future days. Comparing
  them fairly would need a test that uses only past data.
- **Check what the software actually does.** The `pm.sample` docs give 1000
  tuning steps as the default, but my nutpie runs used 400. We only caught this
  while checking the README's numbers against the code.
