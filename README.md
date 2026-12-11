# AlgoTree: Algorithmic Trading Research Framework

![tests](https://github.com/YOUR_USERNAME/algotree/actions/workflows/ci.yml/badge.svg)

A modular Python framework to **backtest, risk-control, validate and paper-trade** trading strategies
before any real capital is at risk. Fully offline by default (synthetic market generator), with CSV and
Yahoo Finance data support.


![risk-managed backtest](results/sma_risk_managed.png)

## Why it is useful

Most strategy ideas fail once costs, drawdowns and overfitting are counted. AlgoTree makes that visible quickly:

- **Realistic execution**: signals fill at the *next* bar's close (no look-ahead), with commission and optional slippage.
- **Risk layer**: ATR stop-loss, trailing stop, take-profit, and position sizing by fixed notional, half-Kelly or risk-per-trade.
- **Honest validation**: walk-forward optimization tunes on past data and scores only on unseen data.
- **Rehearsal**: a persistent paper broker that resumes where it left off, safe to run from cron.

## Quick start

```bash
pip install -r requirements.txt

# Backtest on synthetic data
python main.py --strategy sma_crossover --synthetic --plot results/sma.png

# With risk controls: ATR stop and 1% risk per trade
python main.py --strategy sma_crossover --synthetic --stop-atr 2.5 --sizing risk_per_trade --risk-per-trade 0.01

# Half-Kelly sizing with trailing stop
python main.py --strategy sma_crossover --synthetic --sizing kelly --trail-atr 3

# Walk-forward optimization (out-of-sample scoring)
python main.py --optimize --strategy sma_crossover --synthetic --grid fast=10,20,30 --grid slow=40,50,60

# Paper trading (state persists in results/paper_state.json)
python main.py --paper --strategy sma_crossover --synthetic

# Real data (pip install yfinance) or your own CSV
python main.py --strategy rsi_mean_reversion --ticker AAPL --start 2018-01-01 --end 2024-01-01
python main.py --strategy bollinger_reversion --csv prices.csv

# Tests and benchmark
python -m pytest tests/ -v
python scripts/benchmark.py --seeds 50
```

## What the benchmark shows

50 synthetic markets × 1,000 days, 0.10% commission, default parameters
(`python scripts/benchmark.py --seeds 50`). The generator has roughly zero average drift, so no strategy
is helped by a rising market.

| Strategy | Risk layer | Median return | Median max drawdown | Worst max drawdown |
|---|---|---|---|---|
| SMA crossover | none | -0.4% | -23.4% | -60.5% |
| SMA crossover | ATR stop + 1% risk | +0.1% | **-5.1%** | **-9.8%** |
| RSI mean reversion | none | -4.2% | -18.7% | -43.8% |
| RSI mean reversion | ATR stop + 1% risk | -0.3% | **-2.3%** | **-6.1%** |
| Bollinger reversion | none | -13.7% | -28.2% | -48.6% |
| Bollinger reversion | ATR stop + 1% risk | -1.1% | **-3.3%** | **-8.7%** |

Takeaway: the default strategies have **no edge** on neutral synthetic data (as they should not), and the
risk layer cuts typical drawdowns by roughly 4-8×. The framework's value is showing you that *before* you
trade, and letting you test your own strategy the same way. Synthetic results say nothing about live
performance.

## Project layout

```
algotree/
├── main.py                  # CLI: backtest | --optimize | --paper
├── config.py                # capital, commission, slippage, strategy defaults
├── algotree/
│   ├── data/loader.py       # synthetic (GBM + regimes) / CSV / yfinance
│   ├── strategies/          # base class + SMA, RSI, Bollinger
│   ├── backtest/            # engine.py (execution) + metrics.py
│   ├── risk/                # RiskManager + ATR / Kelly / risk-based sizing
│   ├── optimize/            # walk-forward optimization
│   ├── live/                # PaperBroker + PaperTrader
│   └── utils/plotting.py    # price+trades, equity vs buy & hold, drawdown
├── scripts/benchmark.py     # multi-seed robustness study
├── tests/                   # pytest suite (40 tests)
└── results/                 # example charts, equity curve, benchmark.csv
```

## Execution model

- Signal from data up to bar *t-1* → fill at the close of bar *t*.
- Fills pay `commission` on traded notional plus optional `slippage`.
- Stops and targets use each bar's open/high/low; a gap through the level fills at the open; if stop and
  target both trigger in one bar, the stop wins.
- After a stop-out the engine stays flat until the signal changes (no immediate re-entry).
- Long and short supported (`allow_short=True` on a strategy); never leveraged unless you raise `max_position_pct`.

## Adding a strategy

```python
from algotree.strategies import Strategy

class Breakout(Strategy):
    name = "breakout"

    def __init__(self, lookback: int = 55):
        super().__init__(lookback=lookback)
        self.lookback = lookback

    def generate_signals(self, data):
        # target position at each close: 1 long, -1 short, 0 flat
        return (data["close"] > data["close"].rolling(self.lookback).max().shift(1)).astype(int)
```

Register it in `main.py:STRATEGY_MAP` and add defaults in `config.py:STRATEGIES`.

## Limitations

- Daily bars only; no intraday, order book, borrow costs or partial fills in the backtester.
- Synthetic data is for testing the machinery, not for judging a strategy's edge.
- Backtests are not forecasts. Educational project, **not financial advice**.





# pytest cache directory #

This directory contains data from the pytest's cache plugin,
which provides the `--lf` and `--ff` options, as well as the `cache` fixture.

**Do not** commit this to version control.

See [the docs](https://docs.pytest.org/en/stable/how-to/cache.html) for more information.
