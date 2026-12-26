"""Volatility measures and summary statistics of returns."""

import numpy as np
import pandas as pd


def scale_to_sd(scale: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Turn a Student-t scale into a standard deviation: scale * sqrt(nu / (nu - 2))."""
    return scale * np.sqrt(nu / (nu - 2))


def rolling_sd(returns: pd.Series, window: int = 30) -> pd.Series:
    """Standard deviation over the current day and the ``window - 1`` days before it.

    Uses only past and current days. The first ``window - 1`` values are NaN.
    """
    return returns.rolling(window).std()


def excess_kurtosis(x: np.ndarray) -> float:
    """Sample excess kurtosis: about 0 for a normal distribution, higher for fat tails."""
    centred = x - x.mean()
    return float(np.mean(centred**4) / np.mean(centred**2) ** 2 - 3)


def tail_stats(returns: np.ndarray, threshold: float = 0.03) -> dict[str, float]:
    """Largest |return|, share of days with |return| > threshold, and excess kurtosis."""
    abs_r = np.abs(returns)
    return {
        "max_abs": float(abs_r.max()),
        "share_above": float(np.mean(abs_r > threshold)),
        "kurtosis": excess_kurtosis(returns),
    }
