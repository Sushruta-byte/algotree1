"""Paper broker: simulated order execution with persistent state.

State survives restarts via a JSON file, so a `PaperBroker` can be fed one
bar at a time (e.g. by a cron job or streaming loop) and picks up exactly
where it left off.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class Fill:
    timestamp: str
    symbol: str
    side: str        # "BUY" or "SELL"
    qty: float
    price: float
    commission: float


@dataclass
class PaperBroker:
    cash: float
    commission: float = 0.001
    positions: dict[str, float] = field(default_factory=dict)
    last_bar: str | None = None          # ISO timestamp of last processed bar
    fills: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def market_order(self, symbol: str, qty: float, price: float,
                     timestamp: str) -> Fill | None:
        """Execute a market order at `price`. `qty` is signed (neg = sell)."""
        if qty == 0 or price <= 0:
            return None
        side = "BUY" if qty > 0 else "SELL"
        gross = abs(qty) * price
        comm = gross * self.commission
        if side == "BUY":
            if gross + comm > self.cash + 1e-9:
                # partial-fill down to available cash
                qty = max(0.0, (self.cash - comm) / price)
                if qty == 0:
                    return None
                gross = abs(qty) * price
                comm = gross * self.commission
            self.cash -= gross + comm
        else:
            self.cash += gross - comm
        self.positions[symbol] = self.positions.get(symbol, 0.0) + qty
        if abs(self.positions[symbol]) < 1e-12:
            del self.positions[symbol]
        fill = Fill(timestamp, symbol, side, qty, price, comm)
        self.fills.append(asdict(fill))
        return fill

    # ------------------------------------------------------------------ #
    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(q * prices.get(s, 0.0) for s, q in self.positions.items())

    def target_order(self, symbol: str, target_qty: float, price: float,
                     timestamp: str) -> Fill | None:
        """Order that moves the position to `target_qty` (rebalance helper)."""
        current = self.positions.get(symbol, 0.0)
        return self.market_order(symbol, target_qty - current, price, timestamp)

    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str, default_cash: float = 100_000.0,
             commission: float = 0.001) -> "PaperBroker":
        if not os.path.exists(path):
            return cls(cash=default_cash, commission=commission)
        with open(path) as f:
            state = json.load(f)
        return cls(**state)

    # ------------------------------------------------------------------ #
    def fills_dataframe(self):
        import pandas as pd
        if not self.fills:
            return pd.DataFrame(columns=["timestamp", "symbol", "side", "qty", "price", "commission"])
        return pd.DataFrame(self.fills)
