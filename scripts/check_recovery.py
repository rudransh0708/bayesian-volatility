"""Fit the model to new simulated datasets and check how well it recovers the truth.

Run from the project root:
    python3 -m scripts.check_recovery
    python3 -m scripts.check_recovery --step-size 0.14 --nu 20 --n-days 757 \\
        --first-seed 301 --output results/recovery_sp500_like.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from src.fitting import (fit, h_coverage, parameter_summary, passes_checks,
                         sampling_diagnostics)
from src.model import build_model
from src.simulate import simulate_returns


def parse_args() -> argparse.Namespace:
    """Read the true values, data size, seeds and output path from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step-size", type=float, default=0.05, help="true step_size")
    parser.add_argument("--nu", type=float, default=8, help="true nu")
    parser.add_argument("--n-days", type=int, default=500, help="days per dataset")
    parser.add_argument("--first-seed", type=int, default=201, help="first data seed")
    parser.add_argument("--n-datasets", type=int, default=20, help="number of datasets")
    parser.add_argument("--output", type=Path, default=Path("results/recovery.csv"))
    return parser.parse_args()


def recover_one(data_seed: int, truth: dict[str, float], n_days: int) -> dict[str, float]:
    """Simulate one dataset, fit it, and return checks and interval results."""
    returns, true_h = simulate_returns(n_days=n_days, step_size=truth["step_size"],
                                       nu=truth["nu"], seed=data_seed)
    idata = fit(build_model(returns))
    diag = sampling_diagnostics(idata)
    row = {"data_seed": data_seed, **diag, "passes_checks": passes_checks(diag)}
    for name, value in truth.items():
        median, low, high = parameter_summary(idata, name)
        row |= {f"{name}_median": median, f"{name}_low": low, f"{name}_high": high,
                f"{name}_covered": low <= value <= high}
    row["h_coverage"] = h_coverage(idata, true_h)
    return row


def summarize(results: pd.DataFrame, truth: dict[str, float], n_days: int) -> None:
    """Print interval coverage, bias of the medians, h coverage and sampling failures."""
    n = len(results)
    print(f"\nRecovery check: {n} datasets of {n_days} days, "
          f"true step_size {truth['step_size']}, nu {truth['nu']}")
    print(f"  passed all sampling checks: {results['passes_checks'].sum()} / {n}")
    for name, value in truth.items():
        medians = results[f"{name}_median"]
        print(f"  {name}: 90% interval contains truth in {results[f'{name}_covered'].sum()} / {n}; "
              f"median below truth in {(medians < value).sum()} / {n}; "
              f"median of medians {medians.median():.4f}; "
              f"mean error of medians {(medians - value).mean():+.4f} "
              f"({(medians / value - 1).mean():+.1%})")
    cov = results["h_coverage"]
    print(f"  h coverage: mean {cov.mean():.1%}, min {cov.min():.1%}, max {cov.max():.1%}")


def main() -> None:
    args = parse_args()
    truth = {"step_size": args.step_size, "nu": args.nu}
    seeds = range(args.first_seed, args.first_seed + args.n_datasets)
    results = pd.DataFrame([recover_one(seed, truth, args.n_days) for seed in seeds])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, float_format="%.5g")
    summarize(results, truth, args.n_days)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
