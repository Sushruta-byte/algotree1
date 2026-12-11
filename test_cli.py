import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main  # noqa: E402


def test_backtest_cli_writes_outputs(tmp_path, capsys):
    out, png = tmp_path / "eq.csv", tmp_path / "c.png"
    rc = main.main(["--synthetic", "--strategy", "bollinger_reversion",
                    "--out", str(out), "--plot", str(png)])
    assert rc == 0 and out.exists() and png.stat().st_size > 1000
    assert "sharpe_ratio" in capsys.readouterr().out


def test_risk_flags_and_param_override(capsys):
    rc = main.main(["--synthetic", "--strategy", "sma_crossover", "--param", "fast=10",
                    "--param", "slow=30", "--stop-atr", "2", "--sizing", "risk_per_trade"])
    assert rc == 0 and "'fast': 10" in capsys.readouterr().out


def test_optimize_cli(capsys):
    rc = main.main(["--optimize", "--synthetic", "--strategy", "sma_crossover",
                    "--grid", "fast=10,20", "--grid", "slow=40,60"])
    assert rc == 0 and "Walk-forward" in capsys.readouterr().out


def test_paper_cli_resumes(tmp_path, capsys):
    state = str(tmp_path / "paper.json")
    assert main.main(["--paper", "--synthetic", "--state", state]) == 0
    capsys.readouterr()
    assert main.main(["--paper", "--synthetic", "--state", state]) == 0
    assert "already up to date" in capsys.readouterr().out
