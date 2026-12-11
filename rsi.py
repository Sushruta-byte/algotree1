from __future__ import annotations

import pandas as pd

from .base import Strategy, hold_until


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, float("nan"))
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


class RSIStrategy(Strategy):
    """Mean reversion: buy when oversold, exit when RSI recovers to 50."""

    name = "rsi_mean_reversion"

    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70,
                 allow_short: bool = False):
        period = int(period)
        if period < 2 or not 0 < oversold < 50 < overbought < 100:
            raise ValueError("need period>=2 and 0 < oversold < 50 < overbought < 100")
        super().__init__(period=period, oversold=oversold, overbought=overbought)
        self.period, self.oversold, self.overbought = period, oversold, overbought
        self.allow_short = allow_short

    @property
    def warmup(self) -> int:
        return self.period + 1

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        r = rsi(data["close"], self.period)
        v = r.to_numpy()
        ok = ~pd.isna(v)
        enter_l = ok & (v < self.oversold)
        exit_l = ok & (v >= 50)
        enter_s = (ok & (v > self.overbought)) if self.allow_short else None
        exit_s = (ok & (v <= 50)) if self.allow_short else None
        pos = hold_until(enter_l, exit_l, enter_s, exit_s)
        return pd.Series(pos, index=data.index)
