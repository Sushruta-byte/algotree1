"""Market-data sources: offline synthetic generator, CSV files, Yahoo Finance.

Every loader returns a DataFrame indexed by a sorted DatetimeIndex with
lower-case columns ``open, high, low, close, volume``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]

# (annual drift, annual volatility) per market regime. Chosen so the average
# log-drift across regimes is roughly zero: the generator is a neutral test
# bed with trends and crashes, not a market that flatters long-only rules.
REGIMES = {
    "bull": (0.20, 0.14),
    "bear": (-0.20, 0.28),
    "sideways": (0.01, 0.12),
}


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Check and tidy an OHLCV frame. Raises ValueError on unusable data."""
    if "close" not in df.columns:
        raise ValueError("data must contain a 'close' column")
    df = df.copy()
    for col in ("open", "high", "low"):
        if col not in df.columns:          # close-only data: degrade gracefully
            df[col] = df["close"]
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[OHLCV].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"])
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    if len(df) < 2:
        raise ValueError("need at least 2 rows of price data")
    if (df["close"] <= 0).any():
        raise ValueError("close prices must be positive")
    # repair inconsistent bars rather than silently trusting them
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df.index.name = "date"
    return df


def load_synthetic(n_days: int = 1000, seed: int = 42, start: str = "2020-01-01",
                   s0: float = 100.0) -> pd.DataFrame:
    """Geometric Brownian motion with Markov regime shifts (bull/bear/sideways).

    Fully offline and deterministic for a given ``seed``.
    """
    if n_days < 2:
        raise ValueError("n_days must be >= 2")
    rng = np.random.default_rng(seed)
    names = list(REGIMES)
    mu = np.empty(n_days)
    sigma = np.empty(n_days)
    i = 0
    state = rng.integers(len(names))
    while i < n_days:
        length = int(rng.integers(60, 250))
        m, s = REGIMES[names[state]]
        mu[i:i + length], sigma[i:i + length] = m, s
        i += length
        state = rng.choice([k for k in range(len(names)) if k != state])
    dt = 1 / 252
    z = rng.standard_normal(n_days)
    logret = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    close = s0 * np.exp(np.cumsum(logret))
    prev = np.concatenate([[s0], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.15 * sigma * np.sqrt(dt)))
    span = sigma * np.sqrt(dt) * 0.6
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, span)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, span)))
    volume = rng.lognormal(mean=13, sigma=0.4, size=n_days).round()
    idx = pd.bdate_range(start, periods=n_days, name="date")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": volume}, index=idx)


def load_csv(path: str, date_col: str | None = None) -> pd.DataFrame:
    """Load OHLCV from CSV. Column names are case-insensitive; the date is
    taken from ``date_col``, a column called date/datetime/timestamp, or the
    first column."""
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    candidates = [date_col.lower()] if date_col else ["date", "datetime", "timestamp", "time"]
    found = next((c for c in candidates if c in raw.columns), raw.columns[0])
    raw[found] = pd.to_datetime(raw[found])
    raw = raw.set_index(found)
    if "adj close" in raw.columns and "close" not in raw.columns:
        raw = raw.rename(columns={"adj close": "close"})
    return validate_ohlcv(raw)


def load_yfinance(ticker: str, start: str = "2018-01-01", end: str = "2024-01-01") -> pd.DataFrame:
    """Download daily bars from Yahoo Finance (optional dependency)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("yfinance is not installed: pip install yfinance") from exc
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"no data returned for {ticker!r}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).lower() for c in raw.columns]
    return validate_ohlcv(raw)
