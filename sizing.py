"""Volatility measurement and position-sizing rules.

Sizing rules convert account equity + risk parameters into a number of
units to hold. All rules are long/short symmetric (sign-aware).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-smoothed Average True Range."""
    high, low, close = data["high"], data["low"], data["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def kelly_fraction(trade_returns: list[float]) -> float:
    """Classic Kelly f* = W - (1 - W) / R from per-trade returns.

    Returns 0.0 when there is no edge or insufficient history.
    """
    if len(trade_returns) < 2:
        return 0.0
    arr = np.asarray(trade_returns, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    if len(wins) == 0 or len(losses) == 0:
        return 0.0
    w = len(wins) / len(arr)
    r = wins.mean() / abs(losses.mean())
    if r <= 0:
        return 0.0
    return float(max(0.0, w - (1 - w) / r))


def kelly_size(equity: float, price: float, trade_returns: list[float],
               fraction: float = 0.5, cap: float = 0.25) -> float:
    """Fraction-Kelly position in units (fraction=0.5 -> half-Kelly).

    The raw Kelly bet is capped at `cap` of equity notional.
    """
    f = min(kelly_fraction(trade_returns) * fraction, cap)
    return f * equity / price


def risk_based_size(equity: float, price: float, stop_distance: float,
                    risk_per_trade: float) -> float:
    """Size so that hitting the stop loses `risk_per_trade` of equity."""
    if stop_distance <= 0:
        return 0.0
    return equity * risk_per_trade / stop_distance


def fixed_fraction_size(equity: float, price: float, fraction: float = 1.0) -> float:
    """Simple notional fraction (fraction=1.0 means fully invested)."""
    return fraction * equity / price
