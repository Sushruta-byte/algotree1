"""AlgoTree CLI — run backtests, walk-forward optimization and paper trading.

Examples
--------
# Plain backtest on synthetic data
python main.py --strategy sma_crossover --synthetic --plot results/bt.png

# Backtest with ATR stop-loss + risk-per-trade sizing
python main.py --strategy rsi_mean_reversion --synthetic \
    --stop-atr 2.5 --sizing risk_per_trade --risk-per-trade 0.01

# Backtest with half-Kelly sizing and a trailing stop
python main.py --strategy sma_crossover --synthetic --sizing kelly --trail-atr 3

# Walk-forward parameter optimization
python main.py --optimize --strategy sma_crossover --synthetic \
    --grid fast=10,20,30 --grid slow=40,50,60

# Paper-trading session (state persists in results/paper_state.json)
python main.py --paper --strategy sma_crossover --synthetic
"""

from __future__ import annotations

import argparse
import inspect
import sys

import config
from algotree.backtest import Backtester, performance_summary
from algotree.data import load_csv, load_synthetic, load_yfinance
from algotree.live import PaperBroker, PaperTrader
from algotree.optimize import param_grid, walk_forward
from algotree.risk import RiskManager
from algotree.strategies import BollingerReversion, RSIStrategy, SMACrossover
from algotree.utils import plot_backtest

STRATEGY_MAP = {
    "sma_crossover": SMACrossover,
    "rsi_mean_reversion": RSIStrategy,
    "bollinger_reversion": BollingerReversion,
}


# ---------------------------------------------------------------------- #
def accepted_params(cls, params: dict) -> dict:
    """Keep only the parameters the strategy's constructor accepts."""
    sig = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.values()):
        return dict(params)
    return {k: v for k, v in params.items() if k in sig and k != "self"}


def build_strategy(name: str, params: dict):
    cls = STRATEGY_MAP[name]
    return cls(**accepted_params(cls, params))


def build_risk(args) -> RiskManager | None:
    if not any([args.stop_atr, args.trail_atr, args.take_profit_atr,
                args.sizing != "notional"]):
        return None
    return RiskManager(
        stop_atr=args.stop_atr,
        trail_atr=args.trail_atr,
        take_profit_atr=args.take_profit_atr,
        sizing=args.sizing,
        kelly_fraction=args.kelly_fraction,
        risk_per_trade=args.risk_per_trade,
        max_position_pct=args.max_position_pct,
    )


def parse_grid(specs: list[str]) -> list[dict]:
    grid = {}
    for spec in specs:
        key, _, raw = spec.partition("=")
        grid[key.strip().lower()] = [_cast(x) for x in raw.split(",")]
    return param_grid(**grid)


def _cast(raw: str):
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def get_data(args):
    if args.ticker:
        return load_yfinance(args.ticker, args.start, args.end)
    if args.csv:
        return load_csv(args.csv)
    return load_synthetic(n_days=config.SYNTHETIC_DAYS, seed=args.seed)


# ---------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="algotree", description="Algorithmic trading backtester")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--ticker", type=str, help="Yahoo Finance ticker (needs yfinance)")
    src.add_argument("--csv", type=str, help="path to OHLCV CSV")
    p.add_argument("--synthetic", action="store_true", help="use synthetic data (default)")
    p.add_argument("--seed", type=int, default=config.SYNTHETIC_SEED)
    p.add_argument("--strategy", choices=list(STRATEGY_MAP), default="sma_crossover")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default="2024-01-01")
    p.add_argument("--capital", type=float, default=config.INITIAL_CAPITAL)
    p.add_argument("--commission", type=float, default=config.COMMISSION)
    p.add_argument("--slippage", type=float, default=config.SLIPPAGE,
                   help="adverse fill slippage as a fraction, e.g. 0.0005")
    p.add_argument("--param", action="append", default=[],
                   help="override strategy params, e.g. --param fast=10")

    risk = p.add_argument_group("risk management")
    risk.add_argument("--stop-atr", type=float, default=None, help="ATR stop distance")
    risk.add_argument("--trail-atr", type=float, default=None, help="ATR trailing stop")
    risk.add_argument("--take-profit-atr", type=float, default=None, help="ATR profit target")
    risk.add_argument("--sizing", choices=["notional", "kelly", "risk_per_trade"],
                      default="notional", help="position sizing rule")
    risk.add_argument("--kelly-fraction", type=float, default=0.5, help="1.0=full Kelly")
    risk.add_argument("--risk-per-trade", type=float, default=0.01, help="fraction of equity risked")
    risk.add_argument("--max-position-pct", type=float, default=1.0)

    opt = p.add_argument_group("walk-forward optimization")
    opt.add_argument("--optimize", action="store_true", help="run walk-forward optimization")
    opt.add_argument("--grid", action="append", default=[],
                     help="param grid, e.g. --grid fast=10,20,30 --grid slow=40,50,60")
    opt.add_argument("--train-bars", type=int, default=500)
    opt.add_argument("--test-bars", type=int, default=250)
    opt.add_argument("--metric", choices=["sharpe", "calmar"], default="sharpe")

    live = p.add_argument_group("paper trading")
    live.add_argument("--paper", action="store_true", help="run a paper-trading session")
    live.add_argument("--state", default="results/paper_state.json")
    live.add_argument("--symbol", default="SYNTH")

    p.add_argument("--plot", type=str, default=None, help="save backtest chart to this path")
    p.add_argument("--out", type=str, default=None, help="save equity curve CSV to this path")
    return p.parse_args(argv)


# ---------------------------------------------------------------------- #
def cmd_optimize(args, data, strategy_params):
    if not args.grid:
        # default grid from config
        defaults = config.STRATEGIES[args.strategy]
        grid = [dict(defaults)] if args.strategy != "sma_crossover" else param_grid(
            fast=[10, 20, 30], slow=[40, 50, 60])
    else:
        grid = parse_grid(args.grid)

    cls = STRATEGY_MAP[args.strategy]
    valid_grid = []
    for p in grid:
        merged = {**strategy_params, **p}
        valid = {k: v for k, v in accepted_params(cls, merged).items()
                 if isinstance(v, (int, float))}
        valid_grid.append(valid)

    wf = walk_forward(
        data, cls, valid_grid,
        train_bars=args.train_bars, test_bars=args.test_bars,
        metric=args.metric,
        backtester_kwargs={"initial_capital": args.capital, "commission": args.commission,
                          "slippage": args.slippage, "risk": build_risk(args)},
    )

    print("=" * 70)
    print(f"Walk-forward optimization: {args.strategy} | metric={args.metric}")
    print("=" * 70)
    show = wf.folds.copy()
    show["best_params"] = show["best_params"].apply(lambda p: p if p else "-")
    print(show.to_string())
    print()
    print(wf.summary().to_string(float_format=lambda x: f"{x:,.3f}"))
    return wf


def cmd_paper(args, data, strategy, risk):
    if risk is None:                    # match backtest: fully-invested notional sizing
        risk = RiskManager(sizing="notional")
    broker = PaperBroker.load(args.state, default_cash=args.capital,
                              commission=args.commission)
    trader = PaperTrader(strategy, broker, symbol=args.symbol, risk=risk)
    fills = trader.process_bars(data)
    broker.save(args.state)

    last_price = float(data["close"].iloc[-1])
    print("=" * 60)
    print("PAPER TRADING SESSION")
    print("=" * 60)
    for k, v in trader.report(last_price).items():
        print(f"{k:>12}: {v}")
    if fills:
        print(f"\n{len(fills)} new fill(s):")
        for f in fills:
            print(f"  {f.timestamp}  {f.side:4} {f.qty:>10.2f} @ {f.price:,.2f}")
    else:
        print("\nNo new bars to process (session already up to date).")

    fills_df = broker.fills_dataframe()
    fills_df.to_csv(args.state.replace(".json", "_fills.csv"), index=False)
    return trader


def cmd_backtest(args, data, strategy, risk):
    bt = Backtester(strategy, initial_capital=args.capital,
                    commission=args.commission, slippage=args.slippage, risk=risk)
    result = bt.run(data)
    summary = performance_summary(result, rf=config.RISK_FREE_RATE)

    print("=" * 60)
    print(f"Strategy : {strategy.name}  {strategy.params}")
    print(f"Risk     : {risk}")
    print(f"Data     : {len(data)} rows | {data.index[0].date()} -> {data.index[-1].date()}")
    print("=" * 60)
    print(summary.to_string(float_format=lambda x: f"{x:,.2f}"))

    if args.out:
        result.to_csv(args.out)
        print(f"\nEquity curve saved to {args.out}")
    if args.plot:
        plot_backtest(result, title=strategy.name, save_path=args.plot)
        print(f"Chart saved to {args.plot}")
    return result


# ---------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = parse_args(argv)
    data = get_data(args)

    strategy_params = dict(config.STRATEGIES[args.strategy])
    for kv in args.param:
        key, _, raw = kv.partition("=")
        strategy_params[key] = _cast(raw)

    if args.optimize:
        cmd_optimize(args, data, strategy_params)
        return 0

    strategy = build_strategy(args.strategy, strategy_params)
    risk = build_risk(args)

    if args.paper:
        cmd_paper(args, data, strategy, risk)
        return 0

    cmd_backtest(args, data, strategy, risk)
    return 0


if __name__ == "__main__":
    sys.exit(main())