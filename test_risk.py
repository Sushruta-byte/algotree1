from algotree.data import load_synthetic
from algotree.risk import (RiskManager, atr, fixed_fraction_size, kelly_fraction,
                           kelly_size, risk_based_size)


def test_kelly_fraction_known_value_and_no_edge():
    # 60% wins of +1, 40% losses of -1 -> f* = 0.6 - 0.4/1 = 0.2
    assert abs(kelly_fraction([0.1, 0.1, 0.1, -0.1, -0.1] * 2 + [0.1] * 0) - 0.2) < 1e-9
    assert kelly_fraction([0.1, -0.2, -0.2, 0.1]) == 0.0
    assert kelly_fraction([0.1]) == 0.0 and kelly_fraction([0.1, 0.2]) == 0.0


def test_kelly_size_is_capped():
    units = kelly_size(100_000, 100.0, [0.5, 0.5, 0.5, -0.01], fraction=1.0, cap=0.25)
    assert abs(units * 100 / 100_000 - 0.25) < 1e-9


def test_risk_based_and_fixed_size():
    assert abs(risk_based_size(100_000, 50.0, 2.0, 0.01) - 500.0) < 1e-9
    assert risk_based_size(100_000, 50.0, 0.0, 0.01) == 0.0
    assert abs(fixed_fraction_size(100_000, 50.0, 0.5) - 1000.0) < 1e-9


def test_atr_positive_and_defaults():
    a = atr(load_synthetic(200, seed=1)).dropna()
    assert (a > 0).all()
    rm = RiskManager()
    assert rm.sizing == "notional" and rm.stop_atr is None
