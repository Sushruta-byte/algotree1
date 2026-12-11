"""Live paper-trading runner.

Feeds bars to a strategy one at a time and rebalances the paper broker to
the strategy's target position, honoring a RiskManager for sizing and the
broker's persisted cursor so only *new* bars are processed on each run.
"""

from __future__ import annotations

import pandas as pd

from ..risk.manager import RiskManager
from ..risk.sizing import atr, kelly_size, risk_based_size
from ..strategies.base import Strategy
from .broker import PaperBroker, Fill


class PaperTrader:
    def __init__(
        self,
        strategy: Strategy,
        broker: PaperBroker,
        symbol: str = "ASSET",
        risk: RiskManager | None = None,
    ):
        self.strategy = strategy
        self.broker = broker
        self.symbol = symbol
        self.risk = risk
        self._trade_returns: list[float] = []
        self._entry_price: float | None = None

    # ------------------------------------------------------------------ #
    def process_bars(self, data: pd.DataFrame) -> list[Fill]:
        """Process all bars newer than the broker's cursor. Idempotent."""
        new_bars = data.loc[data.index > self.broker.last_bar] if self.broker.last_bar else data
        fills: list[Fill] = []
        for ts, bar in new_bars.iterrows():
            window = data.loc[:ts]
            target = self._target_position(window, float(bar["close"]))
            fill = self.broker.target_order(self.symbol, target, float(bar["close"]), str(ts))
            if fill is not None:
                fills.append(fill)
                self._track_trade(fill)
            self.broker.last_bar = str(ts)
        return fills

    # ------------------------------------------------------------------ #
    def _target_position(self, window: pd.DataFrame, price: float) -> float:
        sig = int(self.strategy.generate_signals(window).iloc[-1])
        if sig == 0:
            return 0.0
        rm = self.risk
        if rm is None:
            return sig * 1.0                       # unit position
        a = float(atr(window).iloc[-1])
        eq = self.broker.equity({self.symbol: price})
        if rm.sizing == "kelly":
            if len(self._trade_returns) >= rm.min_trades_for_kelly:
                units = kelly_size(eq, price, self._trade_returns,
                                   fraction=rm.kelly_fraction, cap=rm.max_position_pct)
            else:
                units = rm.exploratory_fraction() * eq / price
        elif rm.sizing == "risk_per_trade":
            dist = rm.stop_atr * a if rm.stop_atr else 0.0
            units = risk_based_size(eq, price, dist, rm.risk_per_trade)
        else:
            units = rm.max_position_pct * eq / price
        return sig * abs(units)

    # ------------------------------------------------------------------ #
    def _track_trade(self, fill: Fill) -> None:
        pos = self.broker.positions.get(self.symbol, 0.0)
        if pos != 0 and self._entry_price is None:
            self._entry_price = fill.price
        elif pos == 0 and self._entry_price is not None:
            self._trade_returns.append((fill.price - self._entry_price) / self._entry_price)
            self._entry_price = None

    # ------------------------------------------------------------------ #
    def report(self, price: float) -> dict:
        eq = self.broker.equity({self.symbol: price})
        return {
            "symbol": self.symbol,
            "cash": round(self.broker.cash, 2),
            "position": round(self.broker.positions.get(self.symbol, 0.0), 4),
            "equity": round(eq, 2),
            "last_bar": self.broker.last_bar,
            "n_fills": len(self.broker.fills),
            "strategy": self.strategy.name,
        }
