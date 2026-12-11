from __future__ import annotations

import pandas as pd

from .base import Strategy, hold_until


class BollingerReversion(Strategy):
    """Mean reversion: buy below the lower band, exit at the middle band."""

    name = "bollinger_reversion"

    def __init__(self, window: int = 20, num_std: float = 2.0, allow_short: bool = False):
        window = int(window)
        if window < 2 or num_std <= 0:
            raise ValueError("need window>=2 and num_std>0")
        super().__init__(window=window, num_std=num_std)
        self.window, self.num_std, self.allow_short = window, num_std, allow_short

    @property
    def warmup(self) -> int:
        return self.window

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        c = data["close"]
        mid = c.rolling(self.window).mean()
        sd = c.rolling(self.window).std(ddof=0)
        lower, upper = mid - self.num_std * sd, mid + self.num_std * sd
        ok = mid.notna().to_numpy()
        cv, mv = c.to_numpy(), mid.to_numpy()
        enter_l = ok & (cv < lower.to_numpy())
        exit_l = ok & (cv >= mv)
        enter_s = (ok & (cv > upper.to_numpy())) if self.allow_short else None
        exit_s = (ok & (cv <= mv)) if self.allow_short else None
        return pd.Series(hold_until(enter_l, exit_l, enter_s, exit_s), index=data.index)
