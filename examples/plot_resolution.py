"""Visualize one minute whose high and low conceal the order of two events."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.backtesting_engine import Costs, Order

INK, MUTED, GRID = "#122e45", "#50667b", "#dce5eb"
TEAL, AMBER = "#00796b", "#b7471c"


def plot_resolution(
    fine: pd.DataFrame, coarse: pd.DataFrame, order: Order, costs: Costs,
    minute: pd.Timestamp, destination: Path
) -> None:
    """Compare the exact same time interval at the two resolutions."""
    subset = fine.loc[(fine.index >= minute) & (fine.index < minute + pd.Timedelta("1min"))]
    whole = coarse.loc[[minute]]
    entry = fine.loc[order.start, "open"]
    stop = entry - order.side * order.stop_ticks * costs.tick
    target = entry + order.side * order.target_ticks * costs.tick
    low, high = whole.iloc[0][["low", "high"]]
    margin = (high - low) * 0.13
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2), sharey=True,
                            gridspec_kw={"width_ratios": [3.2, 1]})
    fig.subplots_adjust(left=0.075, right=0.824, top=0.72, bottom=0.22, wspace=0.06)
    fig.text(0.055, 0.91, "Which price was reached first?", fontsize=21,
             weight="bold", color=INK)
    side = "Short" if order.side == -1 else "Long"
    fig.text(0.055, 0.843,
             f"{side} position   /   {minute:%d %b %Y, %H:%M} UTC   /   Synthetic prices",
             fontsize=11, color=MUTED)
    for ax, frame in zip(axes, (subset, whole)):
        for y, color in [(target, TEAL), (stop, AMBER), (entry, MUTED)]:
            ax.axhline(y, color=color, lw=1.3, ls=(0, (4, 3)), zorder=1)
        for i, (op, hi, lo, cl) in enumerate(frame.to_numpy()):
            body = "#1e4d72" if cl >= op else "#d2e1ed"
            ax.vlines(i, lo, hi, color=INK, lw=1.6, zorder=2)
            ax.add_patch(Rectangle((i - 0.19, min(op, cl)), 0.38, abs(op - cl),
                                   facecolor=body, edgecolor=INK, lw=1.4, zorder=3))
        ax.set_xticks(np.arange(len(frame)), frame.index.strftime("%H:%M:%S"))
        ax.set_xlim(-0.57, len(frame) - 0.43)
        ax.set_ylim(low - margin, high + margin)
        ax.tick_params(length=0, labelsize=10, colors=MUTED, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#f6f9fb")
    ax, grouped = axes
    ax.set_title("10-second bars", loc="left", fontsize=12, weight="bold", color=INK)
    grouped.set_title("1-minute bar", loc="left", fontsize=12, weight="bold", color=INK)
    for label, y, color in [("Stop", stop, AMBER), ("Entry", entry, MUTED),
                            ("Target", target, TEAL)]:
        grouped.text(1.07, y, f"{label}  {y:g}", color=color, weight="bold",
                     transform=grouped.get_yaxis_transform(), va="center", fontsize=11)
    hits = subset.low <= target if order.side == -1 else subset.high >= target
    ax.scatter([np.flatnonzero(hits)[0]], [target], color=TEAL, s=90, edgecolor="white", zorder=5)
    grouped.scatter([0], [stop], color=AMBER, s=90, edgecolor="white", zorder=5)
    fig.text(0.075, 0.066, "Target reached first", weight="bold", fontsize=12, color=TEAL)
    fig.text(grouped.get_position().x0, 0.066, "Order unknown, stop assumed",
             weight="bold", fontsize=11, color=AMBER)
    fig.savefig(destination, dpi=160, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
