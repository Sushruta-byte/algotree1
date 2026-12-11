import numpy as np
import pandas as pd

from algotree.backtest import Backtester, max_drawdown, performance_summary, sharpe, sortino
from algotree.data import load_synthetic
from algotree.strategies import SMACrossover


def test_max_drawdown():
    eq = pd.Series([100, 120, 90, 110, 80, 130.0], index=pd.bdate_range("2020-01-01", periods=6))
    dd, when = max_drawdown(eq)
    assert abs(dd - (80 / 120 - 1)) < 1e-12 and when == eq.index[4]


def test_sharpe_sortino_edge_cases():
    zero = pd.Series([0.0] * 10)
    assert sharpe(zero) == 0.0 and sortino(zero) == 0.0
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 500))
    assert sharpe(r) > 0 and sortino(r) > 0


def test_summary_fields_and_consistency():
    d = load_synthetic(600, seed=21)
    res = Backtester(SMACrossover(10, 40)).run(d)
    s = performance_summary(res)
    for k in ("total_return_pct", "sharpe_ratio", "max_drawdown_pct", "win_rate_pct",
              "buy_hold_return_pct", "calmar_ratio", "n_trades"):
        assert k in s.index
    assert abs(s["final_equity"] / s["initial_capital"] - 1 - s["total_return_pct"] / 100) < 1e-9
    assert s["max_drawdown_pct"] <= 0
    wins = (res.trades["pnl"].dropna() > 0).sum()
    total = res.trades["pnl"].notna().sum()
    assert abs(s["win_rate_pct"] - 100 * wins / total) < 1e-9
