"""Event-driven backtest engine with realistic execution.

Execution model
---------------
* A strategy signal computed from data up to the close of bar *t-1* is
  executed at the **close of bar t** (``execution_delay=1``, the default),
  so there is no look-ahead bias.
* Each fill pays ``commission`` on traded notional and, optionally,
  ``slippage`` (an adverse move of the fill price).
* Stops and profit targets (see :class:`~algotree.risk.RiskManager`) are
  checked against each bar's open/high/low. If the bar gaps through the
  level the fill is at the open, otherwise at the level itself. If a stop
  and a target are both touched in one bar, the stop wins (conservative).
* After a stop-out the engine stays flat until the strategy's signal
  changes, instead of re-entering the same losing trade the next day.
* Long and short positions are supported; equity is marked to market at
  every close.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..risk.manager import RiskManager
from ..risk.sizing import atr, kelly_size, risk_based_size
from ..strategies.base import Strategy

TRADE_COLUMNS = ["side", "units", "price", "commission", "position_after",
                 "reason", "pnl", "return_pct"]


@dataclass
class BacktestResult:
    data: pd.DataFrame
    signal: pd.Series
    position: pd.Series            # signed units held at the close of each bar
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame           # one row per fill
    initial_capital: float
    strategy_name: str = ""
    params: dict = field(default_factory=dict)

    @property
    def exposure(self) -> pd.Series:
        """Position value as a fraction of equity (negative = short)."""
        return self.position * self.data["close"] / self.equity

    def summary(self, rf: float = 0.0) -> pd.Series:
        from .metrics import performance_summary
        return performance_summary(self, rf=rf)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "close": self.data["close"], "signal": self.signal,
            "position": self.position, "exposure": self.exposure,
            "returns": self.returns, "equity": self.equity,
        })

    def to_csv(self, path: str) -> None:
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.to_frame().to_csv(path)


class Backtester:
    def __init__(self, strategy: Strategy, initial_capital: float = 100_000.0,
                 commission: float = 0.001, slippage: float = 0.0,
                 risk: RiskManager | None = None, execution_delay: int = 1):
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if commission < 0 or slippage < 0:
            raise ValueError("commission and slippage must be >= 0")
        if execution_delay < 0:
            raise ValueError("execution_delay must be >= 0")
        if risk is not None and risk.sizing == "risk_per_trade" and not risk.stop_atr:
            raise ValueError("risk_per_trade sizing requires stop_atr")
        self.strategy = strategy
        self.initial_capital = float(initial_capital)
        self.commission = float(commission)
        self.slippage = float(slippage)
        self.risk = risk
        self.delay = int(execution_delay)

    # ------------------------------------------------------------------ #
    def run(self, data: pd.DataFrame, start: int = 0) -> BacktestResult:
        """Backtest ``data``. Signals are computed on all of ``data`` but
        trading only begins at row ``start`` (used by walk-forward testing so
        indicators are already warmed up at the start of a test window)."""
        for col in ("open", "high", "low", "close"):
            if col not in data.columns:
                raise ValueError(f"data is missing column {col!r}")
        if len(data) < 2:
            raise ValueError("need at least 2 bars")
        if not 0 <= start < len(data):
            raise ValueError("start out of range")

        raw = self.strategy.generate_signals(data)
        sig_full = pd.Series(raw, index=data.index).fillna(0).clip(-1, 1).round().astype(int)
        target_full = sig_full.shift(self.delay, fill_value=0).to_numpy()

        rm = self.risk
        needs_atr = rm is not None and any(
            [rm.stop_atr, rm.trail_atr, rm.take_profit_atr, rm.sizing == "risk_per_trade"])
        atr_arr = atr(data).to_numpy() if needs_atr else np.full(len(data), np.nan)

        o, h, l, c = (data[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx = data.index
        cost = self.commission + self.slippage

        cash = self.initial_capital
        units = 0.0
        entry_px = entry_comm = 0.0
        entry_atr = stop = trail = tp = np.nan
        blocked = 0
        closed_returns: list[float] = []
        rows: list[dict] = []
        n = len(data)
        eq = np.empty(n - start)
        pos = np.empty(n - start)

        def fill(t: int, qty: float, ref: float, reason: str) -> None:
            nonlocal cash, units, entry_px, entry_comm
            px = ref * (1 + self.slippage) if qty > 0 else ref * (1 - self.slippage)
            comm = abs(qty) * px * self.commission
            cash -= qty * px + comm
            before = units
            units += qty
            if abs(units) < 1e-12:
                units = 0.0
            pnl = ret = np.nan
            if before != 0 and abs(units) < abs(before):          # closing
                pnl = -qty * (px - entry_px) - comm - entry_comm * (abs(qty) / abs(before))
                ret = pnl / (abs(qty) * entry_px)
                closed_returns.append(float(ret))
            else:                                                   # opening
                entry_px, entry_comm = px, comm
            rows.append({"timestamp": idx[t], "side": "BUY" if qty > 0 else "SELL",
                         "units": abs(qty), "price": px, "commission": comm,
                         "position_after": units, "reason": reason,
                         "pnl": pnl, "return_pct": ret})

        for t in range(start, n):
            # ---- 1. protective exits inside the bar -------------------- #
            if units != 0 and rm is not None:
                lvl_stop = np.nan
                if units > 0:
                    lvl_stop = np.nanmax([stop, trail]) if not (np.isnan(stop) and np.isnan(trail)) else np.nan
                else:
                    lvl_stop = np.nanmin([stop, trail]) if not (np.isnan(stop) and np.isnan(trail)) else np.nan
                exit_px, why = np.nan, ""
                if units > 0:
                    if not np.isnan(lvl_stop) and l[t] <= lvl_stop:
                        exit_px, why = min(o[t], lvl_stop), "stop"
                    elif not np.isnan(tp) and h[t] >= tp:
                        exit_px, why = max(o[t], tp), "target"
                else:
                    if not np.isnan(lvl_stop) and h[t] >= lvl_stop:
                        exit_px, why = max(o[t], lvl_stop), "stop"
                    elif not np.isnan(tp) and l[t] <= tp:
                        exit_px, why = min(o[t], tp), "target"
                if why:
                    blocked = int(np.sign(units))
                    fill(t, -units, exit_px, why)
                    stop = trail = tp = np.nan
                elif rm.trail_atr and not np.isnan(atr_arr[t]):
                    if units > 0:
                        cand = h[t] - rm.trail_atr * atr_arr[t]
                        trail = cand if np.isnan(trail) else max(trail, cand)
                    else:
                        cand = l[t] + rm.trail_atr * atr_arr[t]
                        trail = cand if np.isnan(trail) else min(trail, cand)

            # ---- 2. signal-driven rebalance at the close --------------- #
            target = int(target_full[t])
            if target == blocked and blocked != 0:
                target = 0
            elif target != blocked:
                blocked = 0
            cur = int(np.sign(units))
            if target != cur:
                if cur != 0:
                    fill(t, -units, c[t], "signal")
                    stop = trail = tp = np.nan
                if target != 0:
                    equity = cash
                    qty = self._size(target, c[t], equity, atr_arr[t], closed_returns, cost)
                    if qty > 0:
                        fill(t, target * qty, c[t], "signal")
                        entry_atr = atr_arr[t]
                        if rm is not None and not np.isnan(entry_atr):
                            if rm.stop_atr:
                                stop = c[t] - target * rm.stop_atr * entry_atr
                            if rm.take_profit_atr:
                                tp = c[t] + target * rm.take_profit_atr * entry_atr
                            trail = np.nan

            eq[t - start] = cash + units * c[t]
            pos[t - start] = units

        window = data.iloc[start:]
        equity = pd.Series(eq, index=window.index, name="equity")
        prev = equity.shift(1)
        prev.iloc[0] = self.initial_capital
        returns = (equity / prev - 1.0).rename("returns")
        trades = pd.DataFrame(rows, columns=["timestamp"] + TRADE_COLUMNS).set_index("timestamp")
        return BacktestResult(
            data=window, signal=sig_full.iloc[start:], position=pd.Series(pos, index=window.index),
            equity=equity, returns=returns, trades=trades,
            initial_capital=self.initial_capital,
            strategy_name=self.strategy.name, params=dict(self.strategy.params))

    # ------------------------------------------------------------------ #
    def _size(self, direction: int, price: float, equity: float, atr_t: float,
              trade_returns: list[float], cost: float) -> float:
        """Units to open (always >= 0; 0 means skip the entry)."""
        if equity <= 0 or price <= 0:
            return 0.0
        rm = self.risk
        cap_pct = rm.max_position_pct if rm is not None else 1.0
        cap_units = cap_pct * equity / (price * (1 + cost))
        if rm is None:
            return cap_units
        if rm.sizing == "notional":
            units = cap_units
        elif rm.sizing == "kelly":
            if len(trade_returns) >= rm.min_trades_for_kelly:
                units = kelly_size(equity, price, trade_returns,
                                   fraction=rm.kelly_fraction, cap=cap_pct)
            else:
                units = rm.exploratory_fraction() * equity / price
        else:  # risk_per_trade
            if np.isnan(atr_t):
                return 0.0
            units = risk_based_size(equity, price, rm.stop_atr * atr_t, rm.risk_per_trade)
        if (rm.stop_atr or rm.trail_atr or rm.take_profit_atr) and np.isnan(atr_t):
            return 0.0                      # cannot place stops yet: skip entry
        return float(max(0.0, min(units, cap_units)))
