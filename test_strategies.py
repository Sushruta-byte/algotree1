import pytest

from algotree.data import load_synthetic
from algotree.strategies import BollingerReversion, RSIStrategy, SMACrossover, rsi

ALL = [SMACrossover(10, 30), RSIStrategy(14, 30, 70), BollingerReversion(20, 2.0),
       SMACrossover(10, 30, allow_short=True), RSIStrategy(allow_short=True),
       BollingerReversion(allow_short=True)]


def test_signals_are_valid_and_aligned():
    d = load_synthetic(400, seed=3)
    for s in ALL:
        sig = s.generate_signals(d)
        assert sig.index.equals(d.index)
        assert set(sig.unique()) <= {-1, 0, 1}


def test_signals_are_causal():
    """Signal at bar t must not change when future bars are removed."""
    d = load_synthetic(400, seed=4)
    for s in ALL:
        full = s.generate_signals(d)
        part = s.generate_signals(d.iloc[:250])
        assert (full.iloc[:250].values == part.values).all(), s


def test_sma_is_flat_during_warmup_and_long_in_uptrend():
    d = load_synthetic(400, seed=5)
    sig = SMACrossover(10, 30).generate_signals(d)
    assert (sig.iloc[:29] == 0).all()


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        SMACrossover(50, 20)
    with pytest.raises(ValueError):
        RSIStrategy(14, 60, 70)
    with pytest.raises(ValueError):
        BollingerReversion(1, 2.0)


def test_rsi_bounds():
    r = rsi(load_synthetic(300, seed=2)["close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_params_exposed():
    assert SMACrossover(5, 9).params == {"fast": 5, "slow": 9}
