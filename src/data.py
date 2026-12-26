"""Download, check and transform daily price data."""

from pathlib import Path

import numpy as np
import pandas as pd


def download_closes(ticker: str, start: str, end_exclusive: str) -> pd.Series:
    """Download daily closing prices with yfinance. ``end_exclusive`` is not included."""
    import yfinance as yf

    frame = yf.download(ticker, start=start, end=end_exclusive, progress=False,
                        auto_adjust=True, multi_level_index=False)
    if frame.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    return frame["Close"].rename("close")


def load_closes(path: Path, ticker: str, start: str, end_exclusive: str) -> pd.Series:
    """Read closing prices from ``path``, downloading and saving them first if needed."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_closes(ticker, start, end_exclusive).to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)["close"]


def check_closes(closes: pd.Series) -> None:
    """Raise ValueError if prices have missing values, duplicate or unsorted dates."""
    if closes.isna().any():
        raise ValueError(f"{closes.isna().sum()} missing prices")
    if closes.index.duplicated().any():
        raise ValueError(f"{closes.index.duplicated().sum()} duplicate dates")
    if not closes.index.is_monotonic_increasing:
        raise ValueError("dates are not sorted")


def log_returns(closes: pd.Series) -> pd.Series:
    """Daily log returns, log(price today / price yesterday). The first day is dropped."""
    return np.log(closes).diff().dropna().rename("log_return")
