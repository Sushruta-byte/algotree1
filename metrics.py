"""Performance metrics computed from an equity curve or return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp | None]:
    """Return (max drawdown as negative fraction, date of the trough)."""
    peak = equity.cummax()
    dd = equity / peak - 1.0
    trough = dd.idxmin()
    return float(dd.min()), trough


def sharpe(returns: pd.Series, periods: int = TRADING_DAYS, rf: float = 0.0) -> float:
    excess = returns - rf / periods
    std = excess.std()
    return float(excess.mean() / std * np.sqrt(periods)) if std > 0 else 0.0


def sortino(returns: pd.Series, periods: int = TRADING_DAYS, rf: float = 0.0) -> float:
    excess = returns - rf / periods
    downside = excess[excess < 0]
    dd_std = downside.std()
    return float(excess.mean() / dd_std * np.sqrt(periods)) if dd_std and dd_std > 0 else 0.0


def performance_summary(result, rf: float = 0.0) -> pd.Series:
    """Full metric summary for a BacktestResult (or any object with
    .equity, .returns, .initial_capital, .trades)."""
    eq, ret = result.equity, result.returns
    years = len(eq) / TRADING_DAYS
    total_return = eq.iloc[-1] / result.initial_capital - 1
    if years <= 0:
        ann_return = 0.0
    elif total_return <= -1:
        ann_return = -1.0
    else:
        ann_return = (1 + total_return) ** (1 / years) - 1
    ann_vol = float(ret.std() * np.sqrt(TRADING_DAYS))
    mdd, mdd_date = max_drawdown(eq)

    buy_hold = result.data["close"].iloc[-1] / result.data["close"].iloc[0] - 1

    wins = losses = 0
    trades = result.trades
    if "pnl" in trades.columns:
        # exact round-trip P&L recorded by the engine (handles shorts and flips)
        closed = trades["pnl"].dropna()
        wins, losses = int((closed > 0).sum()), int((closed <= 0).sum())
    elif len(trades) >= 2:
        prices = trades["price"].values
        pos = trades["position_after"].values
        entry_price = None
        for p, px in zip(pos, prices):
            if entry_price is None and p != 0:
                entry_price = px
            elif entry_price is not None and p == 0:
                if px > entry_price:
                    wins += 1
                else:
                    losses += 1
                entry_price = None

    summary = {
        "initial_capital": result.initial_capital,
        "final_equity": float(eq.iloc[-1]),
        "total_return_pct": 100 * float(total_return),
        "annualized_return_pct": 100 * float(ann_return),
        "annualized_volatility_pct": 100 * ann_vol,
        "sharpe_ratio": sharpe(ret, rf=rf),
        "sortino_ratio": sortino(ret, rf=rf),
        "max_drawdown_pct": 100 * mdd,
        "max_drawdown_date": str(mdd_date.date()) if mdd_date is not None else None,
        "calmar_ratio": float(ann_return / abs(mdd)) if mdd < 0 else np.nan,
        "n_trades": int(len(trades)),
        "win_rate_pct": 100 * wins / (wins + losses) if (wins + losses) else np.nan,
        "buy_hold_return_pct": 100 * float(buy_hold),
    }
    return pd.Series(summary)