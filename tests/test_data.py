import numpy as np
import pandas as pd
import pytest

from src.data import check_closes, load_closes, log_returns


def make_closes(values: list[float], dates: list[str]) -> pd.Series:
    return pd.Series(values, index=pd.to_datetime(dates), name="close")


def test_log_returns_values_and_length() -> None:
    closes = make_closes([100.0, 110.0, 99.0], ["2020-01-01", "2020-01-02", "2020-01-03"])
    returns = log_returns(closes)
    assert len(returns) == 2
    np.testing.assert_allclose(returns.values, [np.log(1.1), np.log(0.9)])


@pytest.mark.parametrize("values, dates", [
    ([100.0, np.nan], ["2020-01-01", "2020-01-02"]),
    ([100.0, 101.0], ["2020-01-01", "2020-01-01"]),
    ([100.0, 101.0], ["2020-01-02", "2020-01-01"]),
])
def test_check_closes_rejects_bad_data(values: list[float], dates: list[str]) -> None:
    with pytest.raises(ValueError):
        check_closes(make_closes(values, dates))


def test_check_closes_accepts_clean_data() -> None:
    check_closes(make_closes([100.0, 101.0], ["2020-01-01", "2020-01-02"]))


def test_load_closes_reads_saved_file_without_downloading(tmp_path) -> None:
    path = tmp_path / "prices.csv"
    make_closes([100.0, 101.0], ["2020-01-01", "2020-01-02"]).to_csv(path)
    closes = load_closes(path, "UNUSED", "2020-01-01", "2020-01-03")
    assert list(closes.values) == [100.0, 101.0]
