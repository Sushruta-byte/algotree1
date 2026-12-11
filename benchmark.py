"""Multi-seed benchmark: how do the strategies behave across many synthetic
markets? Writes results/benchmark.csv and prints a summary table.

    python scripts/benchmark.py            # 30 seeds
    python scripts/benchmark.py --seeds 100
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from algotree.backtest import Backtester, performance_summary  # noqa: E402
from algotree.data import load_synthetic  # noqa: E402
from algotree.risk import RiskManager  # noqa: E402
from algotree.strategies import BollingerReversion, RSIStrategy, SMACrossover  # noqa: E402

STRATS = {"sma_crossover": SMACrossover, "rsi_mean_reversion": RSIStrategy,
          "bollinger_reversion": BollingerReversion}
RISK = {"none": None,
        "atr_stop+1%_risk": RiskManager(stop_atr=2.5, sizing="risk_per_trade", risk_per_trade=0.01)}


def run(seeds: int) -> pd.DataFrame:
    rows = []
    for seed in range(seeds):
        data = load_synthetic(config.SYNTHETIC_DAYS, seed=seed)
        for sname, cls in STRATS.items():
            for rname, rm in RISK.items():
                res = Backtester(cls(**config.STRATEGIES[sname]), config.INITIAL_CAPITAL,
                                 config.COMMISSION, risk=rm).run(data)
                s = performance_summary(res)
                rows.append({"seed": seed, "strategy": sname, "risk": rname,
                             "return_pct": s["total_return_pct"], "sharpe": s["sharpe_ratio"],
                             "max_dd_pct": s["max_drawdown_pct"], "buy_hold_pct": s["buy_hold_return_pct"],
                             "trades": s["n_trades"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    n = ap.parse_args().seeds
    df = run(n)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/benchmark.csv", index=False)
    df["beat_bh"] = df["return_pct"] > df["buy_hold_pct"]
    df["profitable"] = df["return_pct"] > 0
    agg = df.groupby(["strategy", "risk"]).agg(
        median_return=("return_pct", "median"), median_sharpe=("sharpe", "median"),
        median_maxdd=("max_dd_pct", "median"), worst_maxdd=("max_dd_pct", "min"),
        pct_profitable=("profitable", "mean"), pct_beat_buy_hold=("beat_bh", "mean"))
    agg[["pct_profitable", "pct_beat_buy_hold"]] *= 100
    print(f"{n} synthetic markets x 1000 days, {config.COMMISSION:.2%} commission\n")
    print(agg.round(2).to_string())
    print(f"\nbuy & hold median return: {df.drop_duplicates('seed')['buy_hold_pct'].median():.1f}%  "
          f"median max drawdown not shown (see results/benchmark.csv)")
