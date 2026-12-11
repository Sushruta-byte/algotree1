from __future__ import annotations

import pandas as pd

from .base import Strategy


class SMACrossover(Strategy):
    """Trend following: long while the fast SMA is above the slow SMA."""

    name = "sma_crossover"

    def __init__(self, fast: int = 20, slow: int = 50, allow_short: bool = False):
        fast, slow = int(fast), int(slow)
        if fast < 1 or slow <= fast:
            raise ValueError("need 1 <= fast < slow")
        super().__init__(fast=fast, slow=slow)
        self.fast, self.slow, self.allow_short = fast, slow, allow_short

    @property
    def warmup(self) -> int:
        return self.slow

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        f = close.rolling(self.fast).mean()
        s = close.rolling(self.slow).mean()
        valid = s.notna()
        sig = (f > s).astype(int)
        if self.allow_short:
            sig = sig.where(f > s, -1)
        return sig.where(valid, 0).astype(int)
