import pandas as pd
import pytest

from algotree.data import load_csv, load_synthetic, validate_ohlcv


def test_synthetic_is_deterministic_and_shaped():
    a, b = load_synthetic(300, seed=7), load_synthetic(300, seed=7)
    assert a.equals(b)
    assert len(a) == 300 and list(a.columns) == ["open", "high", "low", "close", "volume"]
    assert not a.equals(load_synthetic(300, seed=8))


def test_synthetic_bars_are_consistent():
    d = load_synthetic(500, seed=1)
    assert (d["high"] >= d[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (d["low"] <= d[["open", "close"]].min(axis=1) + 1e-9).all()
    assert (d["close"] > 0).all() and d.index.is_monotonic_increasing


def test_csv_close_only_and_case_insensitive(tmp_path):
    path = tmp_path / "px.csv"
    pd.DataFrame({"Date": ["2020-01-03", "2020-01-02", "2020-01-06"],
                  "Close": [102.0, 100.0, 101.0]}).to_csv(path, index=False)
    d = load_csv(str(path))
    assert d.index.is_monotonic_increasing and len(d) == 3
    assert (d["open"] == d["close"]).all()


def test_validate_rejects_bad_data():
    idx = pd.bdate_range("2020-01-01", periods=3)
    with pytest.raises(ValueError):
        validate_ohlcv(pd.DataFrame({"open": [1, 2, 3]}, index=idx))
    with pytest.raises(ValueError):
        validate_ohlcv(pd.DataFrame({"close": [1.0, -2.0, 3.0]}, index=idx))
    with pytest.raises(ValueError):
        validate_ohlcv(pd.DataFrame({"close": [1.0]}, index=idx[:1]))
