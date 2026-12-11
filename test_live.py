from algotree.data import load_synthetic
from algotree.live import PaperBroker, PaperTrader
from algotree.risk import RiskManager
from algotree.strategies import SMACrossover


def test_broker_buy_sell_cash_and_equity():
    b = PaperBroker(cash=10_000, commission=0.001)
    f = b.market_order("X", 10, 100.0, "t1")
    assert f.side == "BUY" and abs(b.cash - (10_000 - 1000 - 1.0)) < 1e-9
    b.market_order("X", -10, 110.0, "t2")
    assert "X" not in b.positions
    assert b.equity({}) > 10_000 - 10          # profit minus 2 commissions
    assert len(b.fills) == 2


def test_broker_partial_fill_when_cash_short():
    b = PaperBroker(cash=1_000, commission=0.001)
    f = b.market_order("X", 100, 100.0, "t")          # wants 10,000
    assert f is not None and f.qty < 10 and b.cash >= -1e-9


def test_broker_persistence_roundtrip(tmp_path):
    path = str(tmp_path / "state.json")
    b = PaperBroker(cash=5_000)
    b.market_order("X", 5, 100.0, "t")
    b.last_bar = "2020-01-02"
    b.save(path)
    c = PaperBroker.load(path)
    assert c.positions == b.positions and c.cash == b.cash and c.last_bar == "2020-01-02"
    assert PaperBroker.load(str(tmp_path / "missing.json"), default_cash=42).cash == 42


def test_paper_trader_is_idempotent_and_resumable():
    data = load_synthetic(300, seed=5)
    t = PaperTrader(SMACrossover(10, 30), PaperBroker(cash=100_000), "SYN",
                    RiskManager(sizing="notional"))
    first = t.process_bars(data.iloc[:200])
    assert t.process_bars(data.iloc[:200]) == []        # nothing new
    more = t.process_bars(data)                          # picks up only new bars
    assert t.broker.last_bar == str(data.index[-1])
    assert len(t.broker.fills) == len(first) + len(more)
    rep = t.report(float(data["close"].iloc[-1]))
    assert rep["strategy"] == "sma_crossover" and rep["equity"] > 0
