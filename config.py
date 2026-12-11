"""Default settings for AlgoTree. Override on the CLI or in code."""

INITIAL_CAPITAL = 100_000.0
COMMISSION = 0.001          # 10 bps per trade, charged on traded notional
SLIPPAGE = 0.0              # adverse price impact per fill (fraction)
RISK_FREE_RATE = 0.0        # annual, used by Sharpe / Sortino

SYNTHETIC_DAYS = 1000
SYNTHETIC_SEED = 42

STRATEGIES = {
    "sma_crossover": {"fast": 20, "slow": 50},
    "rsi_mean_reversion": {"period": 14, "oversold": 30, "overbought": 70},
    "bollinger_reversion": {"window": 20, "num_std": 2.0},
}
