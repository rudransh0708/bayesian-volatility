import numpy as np
import pandas as pd

from src.volatility import excess_kurtosis, rolling_sd, scale_to_sd, tail_stats


def test_scale_to_sd() -> None:
    np.testing.assert_allclose(scale_to_sd(np.array([0.01]), np.array([8.0])),
                               [0.01 * np.sqrt(8 / 6)])


def test_rolling_sd_uses_only_current_and_past_days() -> None:
    returns = pd.Series(np.arange(10, dtype=float))
    result = rolling_sd(returns, window=3)
    assert result.iloc[:2].isna().all()
    assert result.iloc[2] == np.std([0.0, 1.0, 2.0], ddof=1)
    returns_changed_later = returns.copy()
    returns_changed_later.iloc[5:] = 100.0
    assert rolling_sd(returns_changed_later, window=3).iloc[4] == result.iloc[4]


def test_excess_kurtosis_of_two_point_distribution() -> None:
    assert excess_kurtosis(np.array([-1.0, 1.0, -1.0, 1.0])) == -2.0


def test_tail_stats() -> None:
    stats = tail_stats(np.array([0.01, -0.05, 0.02, 0.04]), threshold=0.03)
    assert stats["max_abs"] == 0.05
    assert stats["share_above"] == 0.5
