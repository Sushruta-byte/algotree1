import numpy as np
import pytest

from algotree.backtest import Backtester
from algotree.data import load_synthetic
from algotree.risk import RiskManager
from algotree.strategies import SMACrossover
from helpers import Const, make_bars


def test_flat_strategy_keeps_capital():
    r = Backtester(Const(0), 50_000).run(load_synthetic(200, seed=1))
    assert (r.equity == 50_000).all() and len(r.trades) == 0


def test_buy_and_hold_matches_price_ratio_without_costs():
    d = make_bars(np.linspace(100, 150, 60))
    r = Backtester(Const(1), 100_000, commission=0.0).run(d)
    # signal at bar 0 -> fill at close of bar 1
    expected = 100_000 * d["close"].iloc[-1] / d["close"].iloc[1]
    assert abs(r.equity.iloc[-1] - expected) < 1e-6


def test_commission_reduces_equity():
    d = make_bars(np.linspace(100, 150, 60))
    free = Backtester(Const(1), 100_000, commission=0.0).run(d).equity.iloc[-1]
    paid = Backtester(Const(1), 100_000, commission=0.001).run(d).equity.iloc[-1]
    assert paid < free and (free - paid) / free < 0.003


def test_never_leveraged_without_risk_manager():
    r = Backtester(Const(1), 100_000, commission=0.001).run(load_synthetic(300, seed=9))
    assert (r.exposure.abs() <= 1.0 + 1e-9).all()


def test_no_lookahead_future_changes_do_not_alter_past():
    d = load_synthetic(400, seed=11)
    a = Backtester(SMACrossover(10, 30)).run(d).equity
    d2 = d.copy()
    d2.iloc[300:, d2.columns.get_loc("close")] *= 1.5
    b = Backtester(SMACrossover(10, 30)).run(d2).equity
    assert np.allclose(a.iloc[:300].values, b.iloc[:300].values)


def test_short_position_profits_in_falling_market():
    d = make_bars(np.linspace(150, 100, 60))
    r = Backtester(Const(-1), 100_000, commission=0.0).run(d)
    assert r.equity.iloc[-1] > 100_000
    assert (r.position <= 0).all()


def test_stop_loss_exits_and_stays_out_until_signal_changes():
    closes = [100] * 30 + [100, 99, 90, 80, 70, 70, 70, 70]
    d = make_bars(closes, spread=0.002)
    r = Backtester(Const(1), 100_000, commission=0.0,
                   risk=RiskManager(stop_atr=1.0)).run(d)
    reasons = list(r.trades["reason"])
    assert reasons.count("stop") == 1
    assert (r.position.iloc[-3:] == 0).all()          # no re-entry on same signal


def test_risk_per_trade_caps_loss_on_a_stop():
    rng = np.random.default_rng(0)
    closes = 100 + np.cumsum(rng.normal(0, 0.5, 60))
    closes = np.concatenate([closes, closes[-1] * np.array([1, .99, .98, .95, .9])])
    d = make_bars(closes, spread=0.004)
    rm = RiskManager(stop_atr=2.0, sizing="risk_per_trade", risk_per_trade=0.01)
    r = Backtester(Const(1), 100_000, commission=0.0, risk=rm).run(d)
    stops = r.trades[r.trades["reason"] == "stop"]
    assert len(stops) >= 1
    # gaps can exceed the nominal 1%, but a single trade must stay bounded
    assert (stops["pnl"] > -0.05 * 100_000).all()


def test_take_profit_target_fills():
    closes = [100] * 25 + list(np.linspace(100, 140, 20))
    d = make_bars(closes, spread=0.003)
    r = Backtester(Const(1), 100_000, commission=0.0,
                   risk=RiskManager(take_profit_atr=2.0)).run(d)
    assert "target" in set(r.trades["reason"])


def test_start_offset_trades_only_in_window():
    d = load_synthetic(400, seed=6)
    r = Backtester(SMACrossover(10, 30)).run(d, start=200)
    assert r.equity.index[0] == d.index[200] and len(r.equity) == 200


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        Backtester(Const(1), 100_000, risk=RiskManager(sizing="risk_per_trade"))
    with pytest.raises(ValueError):
        Backtester(Const(1), -5)
    with pytest.raises(ValueError):
        Backtester(Const(1)).run(load_synthetic(50).drop(columns=["high"]))


def test_trade_ledger_and_csv_export(tmp_path):
    r = Backtester(SMACrossover(10, 30)).run(load_synthetic(500, seed=2))
    assert {"side", "units", "price", "pnl", "reason"} <= set(r.trades.columns)
    out = tmp_path / "eq.csv"
    r.to_csv(str(out))
    assert out.read_text().splitlines()[0].startswith("date,close,signal")
