"""A result as one figure for a notebook."""

import numpy as np
from matplotlib.figure import Figure

from qx.result import Result

INK, QUIET, LOSS = "#222222", "#8a8f98", "#c0392b"
COLORS = {
    "price": "#2a6fbb", "slippage": "#d1495b", "funding": "#2e9e6b", "fees": "#e08e2b", "transfers": "#7d5ba6",
    "currency": "#5c6b73",
}  # fmt: skip


def figure(result: Result) -> Figure:
    """Equity, drawdown, size of the positions, and what each part of the P&L came to, over one time axis."""
    at = result.equity.index.insert(0, result.start)
    equity = np.concatenate([[result.capital.sum()], result.equity])
    fig = Figure(figsize=(10, 8), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True, height_ratios=[3, 1.2, 1.2, 2.2])
    axes[0].plot(at, equity, color=INK, lw=1.3)
    axes[1].fill_between(at, (equity / np.maximum.accumulate(equity) - 1) * 100, color=LOSS, alpha=0.35, lw=0)
    net = result.cells.notional.sum(axis=1)
    axes[2].plot(result.gross.index, result.gross / result.equity, color=INK, lw=1, label="gross")
    axes[2].plot(net.index, net / result.equity, color=QUIET, lw=1, label="net")
    for name, part in result.pnl().items():
        if (part != 0).any():
            line = np.concatenate([[0.0], part.cumsum()])
            axes[3].plot(at, line, color=COLORS[str(name)], lw=1.2, label=f"{name} {line[-1]:+,.0f}")
    for ax, title in zip(axes, ("equity", "drawdown, %", "positions / equity", "P&L in parts, summed"), strict=True):
        ax.set_title(title, loc="left", fontsize=9, color=QUIET)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK)
        ax.grid(axis="y", color="#e6e8eb", lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[2:]:
        ax.axhline(0, color=QUIET, lw=0.6)
        ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper left")
    fig.suptitle(str(result.metrics), x=0.01, ha="left", fontsize=8, color=INK, family="monospace")
    return fig
