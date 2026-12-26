"""Sampling settings and helpers shared by the fitting scripts."""

import arviz as az
import numpy as np
import pymc as pm
import xarray as xr

SAMPLE_SEED = 2027
TARGET_ACCEPT = 0.99
CHAINS = 4
TUNE = 400  # nutpie's own default; pm.sample's docstring says 1000
DRAWS = 1000
PROB = 0.9
CHECKED_VARS = ["step_size", "nu", "h"]


def fit(model: pm.Model, random_seed: int = SAMPLE_SEED) -> xr.DataTree:
    """Sample the posterior with nutpie, using the project's fixed settings."""
    return pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, random_seed=random_seed,
                     nuts_sampler="nutpie",
                     target_accept=TARGET_ACCEPT, model=model, progressbar=False)


def sampling_diagnostics(idata: xr.DataTree) -> dict[str, float]:
    """Return divergences, worst r-hat and worst bulk and tail ESS."""
    diag = az.summary(idata, var_names=CHECKED_VARS, kind="diagnostics",
                      round_to="none")
    return {
        "divergences": int(idata.sample_stats["diverging"].sum()),
        "max_rhat": float(diag["r_hat"].max()),
        "min_ess_bulk": float(diag["ess_bulk"].min()),
        "min_ess_tail": float(diag["ess_tail"].min()),
    }


def passes_checks(diag: dict[str, float]) -> bool:
    """True if 0 divergences, r-hat < 1.01 and both ESS > 400."""
    return (diag["divergences"] == 0 and diag["max_rhat"] < 1.01
            and diag["min_ess_bulk"] > 400 and diag["min_ess_tail"] > 400)


def print_checks(diag: dict[str, float]) -> bool:
    """Print each sampling check as PASS or FAIL. Return True if all pass."""
    lines = [
        (diag["divergences"] == 0, f"divergences = {diag['divergences']} (want 0)"),
        (diag["max_rhat"] < 1.01, f"max r-hat = {diag['max_rhat']:.4f} (want < 1.01)"),
        (diag["min_ess_bulk"] > 400, f"min bulk ESS = {diag['min_ess_bulk']:.0f} (want > 400)"),
        (diag["min_ess_tail"] > 400, f"min tail ESS = {diag['min_ess_tail']:.0f} (want > 400)"),
    ]
    print("\nSampling checks (over step_size, nu and all h)")
    for passed, label in lines:
        print(f"  {'PASS' if passed else 'FAIL'}  {label}")
    return passes_checks(diag)


def parameter_summary(idata: xr.DataTree, name: str) -> tuple[float, float, float]:
    """Return the posterior median and the 90% equal-tailed interval of a scalar."""
    interval = az.eti(idata, prob=PROB, var_names=[name])[name]
    median = float(idata.posterior[name].median())
    return (median, float(interval.sel(ci_bound="lower")),
            float(interval.sel(ci_bound="upper")))


def h_coverage(idata: xr.DataTree, true_h: np.ndarray) -> float:
    """Share of true h values inside their 90% equal-tailed intervals."""
    interval = az.eti(idata, prob=PROB, var_names=["h"])["h"]
    low = interval.sel(ci_bound="lower").values
    high = interval.sel(ci_bound="upper").values
    return float(np.mean((low <= true_h) & (true_h <= high)))
