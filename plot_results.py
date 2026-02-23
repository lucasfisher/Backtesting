"""
Plot PnL over time from saved backtest results.
Usage: python plot_results.py [results.json]
"""

import json
import sys
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from pathlib import Path


def plot_pnl(results_path: str):
    with open(results_path) as f:
        results = json.load(f)

    trades = results.get("trades", [])
    if not trades:
        print("No trades found in results.")
        return

    # Build cumulative PnL series indexed by exit_time
    times = pd.to_datetime([t["exit_time"] for t in trades])
    pnls = [t["pnl"] for t in trades]
    cumulative_pnl = pd.Series(pnls, index=times).cumsum()

    # Summary info for title
    strategy = results.get("strategy_name", "Strategy")
    total_pnl = results.get("total_pnl", cumulative_pnl.iloc[-1])
    win_rate = results.get("win_rate_pct", 0)
    n_trades = results.get("total_trades", len(trades))

    fig, ax = plt.subplots(figsize=(14, 6))

    color = "green" if total_pnl >= 0 else "red"
    ax.plot(cumulative_pnl.index, cumulative_pnl.values, color=color, linewidth=1.2)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.fill_between(
        cumulative_pnl.index,
        cumulative_pnl.values,
        0,
        where=(cumulative_pnl.values >= 0),
        alpha=0.15,
        color="green",
    )
    ax.fill_between(
        cumulative_pnl.index,
        cumulative_pnl.values,
        0,
        where=(cumulative_pnl.values < 0),
        alpha=0.15,
        color="red",
    )

    ax.set_title(
        f"{strategy}  |  Total PnL: ${total_pnl:,.2f}  |  "
        f"Trades: {n_trades}  |  Win Rate: {win_rate:.1f}%",
        fontsize=12,
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Cumulative PnL ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.autofmt_xdate()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/my_backtest.json"
    if not Path(path).exists():
        print(f"File not found: {path}")
        sys.exit(1)
    plot_pnl(path)
