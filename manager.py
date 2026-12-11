"""Risk manager: bundles stops, targets and a sizing rule for the engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SizingRule = Literal["notional", "kelly", "risk_per_trade"]


@dataclass
class RiskManager:
    """Stop-loss / trailing-stop / take-profit in ATR multiples, plus sizing.

    stop_atr        initial stop distance in ATRs (None disables)
    trail_atr       trailing stop in ATRs, ratchets with favourable closes
    take_profit_atr profit target in ATRs from entry (None disables)
    sizing          "notional" | "kelly" | "risk_per_trade"
    kelly_fraction  Kelly scaling, 0.5 = half-Kelly
    risk_per_trade  fraction of equity risked per trade (needs stop_atr)
    max_position_pct hard cap on position notional as a fraction of equity
    min_trades_for_kelly closed trades required before Kelly is trusted;
                         before that a small exploratory fraction is used
    """
    stop_atr: float | None = None
    trail_atr: float | None = None
    take_profit_atr: float | None = None
    sizing: SizingRule = "notional"
    kelly_fraction: float = 0.5
    risk_per_trade: float = 0.01
    max_position_pct: float = 1.0
    min_trades_for_kelly: int = 5

    def exploratory_fraction(self) -> float:
        """Notional fraction used before Kelly has enough trade history."""
        return 0.10
