import numpy as np
import pandas as pd

from algotree.strategies import Strategy


class Const(Strategy):
    """Always returns the same target position (for engine tests)."""
    name = "const"

    def __init__(self, value: int = 1):
        super().__init__(value=value)
        self.value = value

    def generate_signals(self, data):
        return pd.Series(self.value, index=data.index)


def make_bars(closes, spread=0.0):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range("2021-01-01", periods=len(closes), name="date")
    open_ = np.concatenate([[closes[0]], closes[:-1]])
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, closes) * (1 + spread),
        "low": np.minimum(open_, closes) * (1 - spread),
        "close": closes, "volume": 1000.0}, index=idx)
