"""Fit the stochastic volatility model to daily S&P 500 returns, 2019-2021.

Run from the project root:  python3 -m scripts.fit_sp500
The price download is saved in data/ and reused on later runs.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr

from src.data import check_closes, load_closes, log_returns
from src.fitting import (PROB, SAMPLE_SEED, fit, parameter_summary, print_checks,
                         sampling_diagnostics)
from src.model import build_model
from src.plotting import BASELINE_COLOR, BLUE, ORANGE, SECONDARY_INK, save_figure, style_axis
from src.volatility import rolling_sd, scale_to_sd, tail_stats

TICKER = "^GSPC"
START = "2018-12-31"
END_EXCLUSIVE = "2022-01-01"
DATA_PATH = Path("data/gspc_2018-12-31_2021-12-31.csv")
FIGURE_PATH = Path("figures/sp500_volatility.png")
ROLLING_WINDOW = 30
SENSITIVITY_STEP_SIZE_MEAN = 0.05
COMPARE_DATES = ["2020-02-21", "2020-03-16", "2020-04-15", "2020-04-30",
                 "2020-05-29", "2020-06-30"]


def load_returns() -> pd.Series:
    """Load and check closing prices, then print a short description of the returns."""
    closes = load_closes(DATA_PATH, TICKER, START, END_EXCLUSIVE)
    check_closes(closes)
    returns = log_returns(closes)
    print(f"Prices: {len(closes)} closes, no missing values, no duplicate or unsorted dates")
    print(f"Returns: {len(returns)} days, {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}")
    print(f"  biggest up day:   {returns.idxmax():%Y-%m-%d}  {returns.max():+.2%}")
    print(f"  biggest down day: {returns.idxmin():%Y-%m-%d}  {returns.min():+.2%}")
    return returns


def daily_sd(idata: xr.DataTree) -> xr.DataArray:
    """Model daily standard deviation for every posterior draw and day."""
    post = idata.posterior
    return scale_to_sd(np.exp(post["h"]), post["nu"])


def sd_bands(idata: xr.DataTree, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Median and 90% band of the model's daily standard deviation, in percent."""
    sd = daily_sd(idata)
    qs = sd.quantile([(1 - PROB) / 2, 0.5, (1 + PROB) / 2], dim=("chain", "draw")).values * 100
    return pd.DataFrame({"low": qs[0], "median": qs[1], "high": qs[2]}, index=dates)


def summarize_fit(idata: xr.DataTree, bands: pd.DataFrame) -> None:
    """Print step_size, nu and the most volatile date with its 90% interval."""
    for name in ["step_size", "nu"]:
        median, low, high = parameter_summary(idata, name)
        print(f"  {name}: median {median:.4f}, {PROB:.0%} interval [{low:.4f}, {high:.4f}]")
    peak = bands["median"].idxmax()
    row = bands.loc[peak]
    print(f"  most volatile date: {peak:%Y-%m-%d}, daily SD median {row['median']:.2f}%, "
          f"{PROB:.0%} interval [{row['low']:.2f}%, {row['high']:.2f}%]")


def posterior_predictive_check(model: pm.Model, idata: xr.DataTree, returns: pd.Series) -> None:
    """Compare tail statistics of the real returns with datasets simulated from the posterior."""
    ppc = pm.sample_posterior_predictive(idata, model=model, random_seed=SAMPLE_SEED,
                                         progressbar=False)
    sims = ppc.posterior_predictive["returns"].stack(sample=("chain", "draw")).transpose("sample", "day").values
    sim_stats = pd.DataFrame([tail_stats(s) for s in sims])
    real = tail_stats(returns.values)
    print(f"\nPosterior predictive check ({len(sim_stats)} simulated datasets)")
    for key, label in [("max_abs", "largest |return|"), ("share_above", "share of days |return| > 3%"),
                       ("kurtosis", "excess kurtosis")]:
        low, mid, high = sim_stats[key].quantile([0.05, 0.5, 0.95])
        share_ge = (sim_stats[key] >= real[key]).mean()
        print(f"  {label}: real {real[key]:.4f}; simulated median {mid:.4f}, 90% [{low:.4f}, {high:.4f}]; "
              f"share of simulations >= real {share_ge:.2f}")


def compare_methods(bands: pd.DataFrame, rolling: pd.Series) -> None:
    """Print the model and rolling standard deviations around the March 2020 shock."""
    print(f"\nModel daily SD vs {ROLLING_WINDOW}-day rolling SD (both in %)")
    for name, series in [("model median", bands["median"]), ("rolling", rolling)]:
        peak = series.idxmax()
        back = series[peak:][series[peak:] < 2].index[0]
        print(f"  {name}: peak {series.max():.2f}% on {peak:%Y-%m-%d}; first below 2% on {back:%Y-%m-%d}")
    print("  date        model median [90% band]     rolling")
    for date in COMPARE_DATES:
        b = bands.loc[date]
        print(f"  {date}  {b['median']:5.2f}% [{b['low']:5.2f}, {b['high']:5.2f}]   {rolling.loc[date]:5.2f}%")


def plot_volatility(returns: pd.Series, bands: pd.DataFrame, rolling: pd.Series, path: Path) -> None:
    """Save returns above, and model volatility with its band and the rolling SD below."""
    fig, (ax_r, ax_v) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1.3]})
    ax_r.plot(returns.index, returns * 100, color=BLUE, linewidth=0.8)
    ax_r.axhline(0, color=BASELINE_COLOR, linewidth=0.8)
    style_axis(ax_r, "Daily log return (%)")
    ax_r.set_title("S&P 500, 2019-2021: daily returns and estimated volatility", loc="left")

    ax_v.fill_between(bands.index, bands["low"], bands["high"], color=BLUE, alpha=0.2,
                      linewidth=0, label=f"Model {PROB:.0%} interval")
    ax_v.plot(bands.index, bands["median"], color=BLUE, linewidth=2, label="Model daily SD (median)")
    ax_v.plot(rolling.index, rolling, color=ORANGE, linewidth=1.5,
              label=f"{ROLLING_WINDOW}-day rolling SD (past days only)")
    style_axis(ax_v, "Daily standard deviation (%)")
    ax_v.legend(frameon=False, loc="upper right")

    for ax in (ax_r, ax_v):
        ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-03-31"),
                   color="#000000", alpha=0.06, linewidth=0)
    ax_r.annotate("March 2020", xy=(pd.Timestamp("2020-03-31"), ax_r.get_ylim()[1]),
                  xytext=(4, -4), textcoords="offset points", va="top",
                  color=SECONDARY_INK, fontsize=9)
    ax_v.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax_v.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    save_figure(fig, path)


def fit_and_check(returns: pd.Series, step_size_mean: float) -> tuple[pm.Model, xr.DataTree]:
    """Build and fit the model, then print the sampling checks."""
    model = build_model(returns.values, step_size_mean=step_size_mean)
    idata = fit(model)
    print_checks(sampling_diagnostics(idata))
    return model, idata


def main() -> None:
    returns = load_returns()

    print("\n=== Main fit: step_size ~ Exponential(mean 0.1) ===")
    model, idata = fit_and_check(returns, step_size_mean=0.1)
    bands = sd_bands(idata, returns.index)
    summarize_fit(idata, bands)
    posterior_predictive_check(model, idata, returns)
    rolling = rolling_sd(returns, ROLLING_WINDOW) * 100
    compare_methods(bands, rolling)
    plot_volatility(returns, bands, rolling, FIGURE_PATH)
    print(f"\nSaved {FIGURE_PATH}")

    print(f"\n=== Sensitivity: step_size ~ Exponential(mean {SENSITIVITY_STEP_SIZE_MEAN}) ===")
    _, idata_alt = fit_and_check(returns, step_size_mean=SENSITIVITY_STEP_SIZE_MEAN)
    summarize_fit(idata_alt, sd_bands(idata_alt, returns.index))


if __name__ == "__main__":
    main()
