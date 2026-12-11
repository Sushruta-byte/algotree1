"""Strategy interface: turn price data into target positions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Strategy(ABC):
    """Subclass and implement :meth:`generate_signals`.

    ``generate_signals(data)`` must return a Series aligned to ``data.index``
    of target positions: ``1`` long, ``-1`` short, ``0`` flat. The value at
    bar *t* may only use information available at the close of bar *t*; the
    backtester handles execution delay.
    """

    name = "strategy"

    def __init__(self, **params):
        self.params = params

    @property
    def warmup(self) -> int:
        """Bars needed before signals are meaningful (informational)."""
        return 0

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series: ...

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"


def hold_until(enter_long: np.ndarray, exit_long: np.ndarray,
               enter_short: np.ndarray | None = None,
               exit_short: np.ndarray | None = None) -> np.ndarray:
    """Turn entry/exit events into a stateful position array (-1/0/1)."""
    n = len(enter_long)
    out = np.zeros(n, dtype=int)
    pos = 0
    for i in range(n):
        if pos == 1 and exit_long[i]:
            pos = 0
        elif pos == -1 and exit_short is not None and exit_short[i]:
            pos = 0
        if pos == 0:
            if enter_long[i]:
                pos = 1
            elif enter_short is not None and enter_short[i]:
                pos = -1
        out[i] = pos
    return out
