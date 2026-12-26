"""Fit the stochastic volatility model to simulated data and compare with the truth.

Run from the project root:  python3 -m scripts.fit_simulated
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import xarray as xr

from src.fitting import (PROB, SAMPLE_SEED, fit, h_coverage, parameter_summary,
                         print_checks, sampling_diagnostics)
from src.model import build_model
from src.plotting import BLUE, INK, SECONDARY_INK, save_figure, style_axis
from src.simulate import simulate_returns

TRUE_STEP_SIZE = 0.05
TRUE_NU = 8
OUTPUT_PATH = Path("figures/fit_simulated_scale.png")


def summarize_prior_predictive(model: pm.Model) -> None:
    """Print how big the daily returns simulated from the priors are."""
    prior = pm.sample_prior_predictive(draws=1000, model=model, random_seed=SAMPLE_SEED)
    abs_r = np.abs(prior.prior_predictive["returns"]).stack(sample=("chain", "draw"))
    median_abs = abs_r.median("day").values
    max_abs = abs_r.max("day").values
    print("\nPrior predictive check (1000 fake datasets from the priors)")
    print(f"  median |return| per dataset, 5/50/95%: {np.quantile(median_abs, [0.05, 0.5, 0.95]).round(4)}")
    print(f"  largest |return| per dataset, 5/50/95%: {np.quantile(max_abs, [0.05, 0.5, 0.95]).round(4)}")
    print(f"  share of datasets with a day where |return| > 1 (100%): {np.mean(max_abs > 1):.3f}")


def compare_with_truth(idata: xr.DataTree, true_h: np.ndarray) -> None:
    """Print whether the true values fall inside their 90% intervals."""
    print(f"\nTruth vs {PROB:.0%} intervals")
    for name, truth in [("step_size", TRUE_STEP_SIZE), ("nu", TRUE_NU)]:
        _, low, high = parameter_summary(idata, name)
        inside = "inside" if low <= truth <= high else "OUTSIDE"
        print(f"  {name}: true {truth}, interval [{low:.4f}, {high:.4f}] -> {inside}")
    coverage = h_coverage(idata, true_h)
    print(f"  h: {coverage:.1%} of the {len(true_h)} true values are inside their interval")


def plot_scale(idata: xr.DataTree, true_h: np.ndarray, path: Path) -> None:
    """Save a plot of the true scale against the estimated scale and its 90% band."""
    scale = np.exp(idata.posterior["h"])
    lower, median, upper = (scale.quantile(q, dim=("chain", "draw")).values * 100
                            for q in [(1 - PROB) / 2, 0.5, (1 + PROB) / 2])
    days = np.arange(len(true_h))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(days, lower, upper, color=BLUE, alpha=0.2, linewidth=0,
                    label=f"{PROB:.0%} interval")
    ax.plot(days, median, color=BLUE, linewidth=2, label="Estimated scale (median)")
    ax.plot(days, np.exp(true_h) * 100, color=INK, linewidth=1.5, label="True scale")
    ax.set_title("Simulated data: the model's estimate of the scale against the truth",
                 loc="left")
    style_axis(ax, "Scale exp(h) (%)")
    ax.set_xlabel("Day", color=SECONDARY_INK)
    ax.legend(frameon=False, loc="upper right")
    save_figure(fig, path)


def main() -> None:
    returns, true_h = simulate_returns(step_size=TRUE_STEP_SIZE, nu=TRUE_NU)
    model = build_model(returns)
    summarize_prior_predictive(model)
    idata = fit(model)
    print_checks(sampling_diagnostics(idata))
    compare_with_truth(idata, true_h)
    plot_scale(idata, true_h, OUTPUT_PATH)
    print(f"\nSaved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
