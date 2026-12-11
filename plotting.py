"""Charts: price with trades, equity vs buy & hold, drawdown."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402


def plot_backtest(result, title: str = "", save_path: str | None = None, show: bool = False):
    data, eq = result.data, result.equity
    bh = result.initial_capital * data["close"] / data["close"].iloc[0]
    dd = eq / eq.cummax() - 1

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(11, 9), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.6]})

    ax1.plot(data.index, data["close"], color="#4b5563", lw=1.1, label="Close")
    held = result.position != 0
    ax1.fill_between(data.index, data["close"].min(), data["close"].max(), where=held,
                     color="#22c55e", alpha=0.10, label="In position")
    t = result.trades
    if len(t):
        buys, sells = t[t["side"] == "BUY"], t[t["side"] == "SELL"]
        ax1.scatter(buys.index, buys["price"], marker="^", color="#16a34a", s=45, zorder=3, label="Buy")
        ax1.scatter(sells.index, sells["price"], marker="v", color="#dc2626", s=45, zorder=3, label="Sell")
    ax1.set_title(f"{title}  |  price and trades" if title else "Price and trades")
    ax1.legend(loc="upper left", ncol=4, fontsize=8)

    ax2.plot(eq.index, eq, color="#2563eb", lw=1.6, label="Strategy")
    ax2.plot(bh.index, bh, color="#9ca3af", lw=1.3, label="Buy & hold")
    ax2.set_ylabel("Equity")
    ax2.legend(loc="upper left", fontsize=8)

    ax3.fill_between(dd.index, dd * 100, 0, color="#dc2626", alpha=0.35)
    ax3.set_ylabel("Drawdown %")

    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.25)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=130)
    if show:  # pragma: no cover
        plt.show()
    plt.close(fig)
    return save_path
