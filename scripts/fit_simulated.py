"""Fit the stochastic volatility model to simulated data and compare with the truth.

Run from the project root:  python3 -m scripts.fit_simulated
"""

from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import xarray as xr

from src.model import build_model
from src.simulate import simulate_returns

TRUE_STEP_SIZE = 0.05
TRUE_NU = 8
SAMPLE_SEED = 2027
TARGET_ACCEPT = 0.99
PROB = 0.9
OUTPUT_PATH = Path("figures/fit_simulated_scale.png")
EST_COLOR = "#257de0"
TRUE_COLOR = "#191919"
SECONDARY_INK = "#666666"
GRID_COLOR = "#e7e7e7"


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


def fit(model: pm.Model) -> xr.DataTree:
    """Sample the posterior with nutpie: 4 chains, fixed seed."""
    return pm.sample(chains=4, random_seed=SAMPLE_SEED, nuts_sampler="nutpie",
                     target_accept=TARGET_ACCEPT, model=model, progressbar=False)


def check_sampling(idata: xr.DataTree) -> bool:
    """Print divergences, worst r-hat and worst ESS. Return True if all pass."""
    n_div = int(idata.sample_stats["diverging"].sum())
    diag = az.summary(idata, var_names=["step_size", "nu", "h"],
                      kind="diagnostics", round_to="none")
    checks = {
        f"divergences = {n_div} (want 0)": n_div == 0,
        f"max r-hat = {diag['r_hat'].max():.4f} (want < 1.01)": diag["r_hat"].max() < 1.01,
        f"min bulk ESS = {diag['ess_bulk'].min():.0f} (want > 400)": diag["ess_bulk"].min() > 400,
        f"min tail ESS = {diag['ess_tail'].min():.0f} (want > 400)": diag["ess_tail"].min() > 400,
    }
    print("\nSampling checks (over step_size, nu and all h)")
    for label, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {label}")
    return all(checks.values())


def compare_with_truth(idata: xr.DataTree, true_h: np.ndarray) -> None:
    """Print whether the true values fall inside their 90% intervals."""
    interval = az.eti(idata, prob=PROB, var_names=["step_size", "nu", "h"])
    print(f"\nTruth vs {PROB:.0%} intervals")
    for name, truth in [("step_size", TRUE_STEP_SIZE), ("nu", TRUE_NU)]:
        low = float(interval[name].sel(ci_bound="lower"))
        high = float(interval[name].sel(ci_bound="upper"))
        inside = "inside" if low <= truth <= high else "OUTSIDE"
        print(f"  {name}: true {truth}, interval [{low:.4f}, {high:.4f}] -> {inside}")
    h_low = interval["h"].sel(ci_bound="lower").values
    h_high = interval["h"].sel(ci_bound="upper").values
    coverage = np.mean((h_low <= true_h) & (true_h <= h_high))
    print(f"  h: {coverage:.1%} of the {len(true_h)} true values are inside their interval")


def plot_scale(idata: xr.DataTree, true_h: np.ndarray, path: Path) -> None:
    """Save a plot of the true scale against the estimated scale and its 90% band."""
    scale = np.exp(idata.posterior["h"])
    lower, median, upper = (scale.quantile(q, dim=("chain", "draw")).values * 100
                            for q in [(1 - PROB) / 2, 0.5, (1 + PROB) / 2])
    days = np.arange(len(true_h))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(days, lower, upper, color=EST_COLOR, alpha=0.2, linewidth=0,
                    label=f"{PROB:.0%} interval")
    ax.plot(days, median, color=EST_COLOR, linewidth=2, label="Estimated scale (median)")
    ax.plot(days, np.exp(true_h) * 100, color=TRUE_COLOR, linewidth=1.5, label="True scale")
    ax.set_title("Simulated data: the model's estimate of the scale against the truth",
                 loc="left")
    ax.set_xlabel("Day", color=SECONDARY_INK)
    ax.set_ylabel("Scale exp(h) (%)", color=SECONDARY_INK)
    ax.tick_params(colors=SECONDARY_INK)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    returns, true_h = simulate_returns(step_size=TRUE_STEP_SIZE, nu=TRUE_NU)
    model = build_model(returns)
    summarize_prior_predictive(model)
    idata = fit(model)
    check_sampling(idata)
    compare_with_truth(idata, true_h)
    plot_scale(idata, true_h, OUTPUT_PATH)
    print(f"\nSaved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
