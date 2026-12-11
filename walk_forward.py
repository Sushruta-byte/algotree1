"""Walk-forward parameter optimization with out-of-sample validation.

For each fold: grid-search parameters on the training window, then apply
the winner to the *next* (unseen) test window. The out-of-sample equity
curve is stitched from all test folds, giving an honest estimate of how
the optimized strategy would have performed live.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest.engine import Backtester
from ..backtest.metrics import sharpe, performance_summary
from ..strategies.base import Strategy


def param_grid(**grid: list) -> list[dict]:
    """Cartesian product of parameter lists: fast=[10,20], slow=[40,50]
    -> [{'fast':10,'slow':40}, {'fast':10,'slow':50}, ...]."""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _sharpe(result) -> float:
    return sharpe(result.returns)


METRICS = {"sharpe": _sharpe, "calmar": None}  # calmar filled below


def _calmar(result) -> float:
    s = performance_summary(result)
    return float(s["calmar_ratio"]) if pd.notna(s["calmar_ratio"]) else -np.inf


METRICS["calmar"] = _calmar


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame                 # one row per fold with IS/OOS stats
    oos_equity: pd.Series               # stitched out-of-sample equity curve
    oos_returns: pd.Series              # stitched out-of-sample daily returns
    best_params: list[dict] = field(default_factory=list)

    def summary(self) -> pd.Series:
        is_m = self.folds["is_metric"].mean()
        oos_m = self.folds["oos_metric"].mean()
        oos_ret = self.oos_equity.iloc[-1] / self.oos_equity.iloc[0] - 1
        return pd.Series(
            {
                "n_folds": len(self.folds),
                "avg_in_sample_metric": is_m,
                "avg_out_of_sample_metric": oos_m,
                "oos_degradation": is_m - oos_m,
                "oos_total_return_pct": 100 * float(oos_ret),
                "param_stability": _param_stability(self.folds["best_params"]),
            }
        )


def _param_stability(best_params) -> float:
    """Share of the modal value across folds, averaged over parameters."""
    if len(best_params) == 0:
        return np.nan
    best_params = [p for p in best_params if isinstance(p, dict)]
    if not best_params:
        return np.nan
    keys = best_params[0].keys()
    shares = []
    for k in keys:
        vals = [p[k] for p in best_params]
        shares.append(max(pd.Series(vals).value_counts(normalize=True)))
    return float(np.mean(shares))


def walk_forward(
    data: pd.DataFrame,
    strategy_cls: type[Strategy],
    grid: list[dict],
    train_bars: int = 500,
    test_bars: int = 250,
    metric: str = "sharpe",
    min_trades: int = 3,
    backtester_kwargs: dict | None = None,
) -> WalkForwardResult:
    """Run walk-forward optimization over `data`.

    Fold layout (expanding train, rolling test):

        |--- train 1 ---|-- test 1 --|
        |----- train 2 -------|-- test 2 --|
    """
    if not grid:
        raise ValueError("grid must contain at least one parameter dict")
    metric_fn = METRICS.get(metric, sharpe)
    btk = dict(backtester_kwargs or {})

    n = len(data)
    folds, oos_eq_parts, oos_ret_parts = [], [], []
    best_params_history: list[dict] = []

    train_end = train_bars
    fold_no = 0
    while train_end + test_bars <= n:
        test_end = train_end + test_bars
        train, test = data.iloc[:train_end], data.iloc[train_end:test_end]

        best_p, best_m = None, -np.inf
        for p in grid:
            try:
                res = Backtester(strategy_cls(**p), **btk).run(train)
            except (ValueError, ZeroDivisionError):
                continue
            if len(res.trades) < min_trades:
                continue
            m = metric_fn(res)
            if np.isfinite(m) and m > best_m:
                best_m, best_p = m, p

        fold_no += 1
        if best_p is None:                       # no valid combo on this fold
            folds.append({"fold": fold_no, "train_start": train.index[0],
                          "train_end": train.index[-1], "test_start": test.index[0],
                          "test_end": test.index[-1], "best_params": None,
                          "is_metric": np.nan, "oos_metric": np.nan, "oos_trades": 0})
            train_end += test_bars
            continue

        # run on all history up to test_end so indicators are warmed up, but only
        # trade (and record equity) inside the unseen test window
        oos = Backtester(strategy_cls(**best_p), **btk).run(data.iloc[:test_end], start=train_end)
        oos_m = metric_fn(oos) if len(oos.trades) > 0 else np.nan

        folds.append({"fold": fold_no, "train_start": train.index[0],
                      "train_end": train.index[-1], "test_start": test.index[0],
                      "test_end": test.index[-1], "best_params": best_p,
                      "is_metric": best_m, "oos_metric": oos_m,
                      "oos_trades": len(oos.trades)})
        best_params_history.append(best_p)
        oos_eq_parts.append(oos.equity)
        oos_ret_parts.append(oos.returns)
        train_end += test_bars

    if not oos_eq_parts:
        raise RuntimeError("No complete folds; increase data length or reduce window sizes.")

    oos_returns = pd.concat(oos_ret_parts)
    oos_equity = pd.concat(oos_eq_parts)
    oos_equity = oos_equity.iloc[0] * (1 + oos_returns).cumprod()  # smooth stitching

    return WalkForwardResult(
        folds=pd.DataFrame(folds).set_index("fold"),
        oos_equity=oos_equity,
        oos_returns=oos_returns,
        best_params=best_params_history,
    )
