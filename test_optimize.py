import pytest

from algotree.data import load_synthetic
from algotree.optimize import param_grid, walk_forward
from algotree.strategies import SMACrossover


def test_param_grid_cartesian():
    g = param_grid(fast=[10, 20], slow=[40, 50])
    assert len(g) == 4 and {"fast": 10, "slow": 50} in g


def test_walk_forward_produces_out_of_sample_curve():
    data = load_synthetic(1000, seed=42)
    grid = param_grid(fast=[10, 20], slow=[40, 60])
    wf = walk_forward(data, SMACrossover, grid, train_bars=500, test_bars=250,
                      backtester_kwargs={"initial_capital": 100_000})
    assert len(wf.folds) == 2
    assert wf.oos_equity.index[0] >= data.index[500]       # nothing from the training period
    assert {"avg_out_of_sample_metric", "oos_degradation", "param_stability"} <= set(wf.summary().index)
    assert all(p in grid for p in wf.best_params)


def test_walk_forward_calmar_metric_and_errors():
    data = load_synthetic(1000, seed=1)
    wf = walk_forward(data, SMACrossover, param_grid(fast=[10, 20], slow=[40, 60]), metric="calmar")
    assert len(wf.folds) >= 1
    with pytest.raises(ValueError):
        walk_forward(data, SMACrossover, [])
    with pytest.raises(RuntimeError):
        walk_forward(data.iloc[:300], SMACrossover, param_grid(fast=[10], slow=[40]))
