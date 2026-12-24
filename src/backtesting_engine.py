"""Replay externally scheduled orders on fixed-width OHLC bars."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .data_processing import OHLC, validate


@dataclass(frozen=True)
class Order:
    """Enter one unit at the open of start. The end timestamp is exclusive."""

    start: pd.Timestamp
    end: pd.Timestamp
    side: int  # +1 long, -1 short
    stop_ticks: int
    target_ticks: int


@dataclass(frozen=True)
class Costs:
    """One unit of price movement has a value of one. Fee covers both fills."""

    tick: float = 1.0
    fee: float = 0.0
    slippage_ticks: int = 0

    def __post_init__(self):
        if not np.isfinite(self.tick) or self.tick <= 0:
            raise ValueError("Invalid tick size.")
        if not np.isfinite(self.fee) or self.fee < 0:
            raise ValueError("Invalid round-trip fee.")
        if not isinstance(self.slippage_ticks, int) or self.slippage_ticks < 0:
            raise ValueError("Slippage must be a non-negative number of ticks.")


def _exit(bars: np.ndarray, order: Order, slip: int) -> tuple[int, int, str, bool]:
    """Work in signed integer ticks from entry, so both sides use the same rules."""
    entry = int(bars[0, 0])
    stop, target = -order.stop_ticks, order.target_ticks
    for i, (opening, high, low, close) in enumerate(bars):
        first = order.side * (int(opening) - entry)
        if first <= stop:  # A gap can lose more than the initial risk.
            return i, first - slip, "stop", False
        if first >= target:  # Resting limit order, no assumed price improvement.
            return i, target, "target", False
        high_move = order.side * (int(high) - entry)
        low_move = order.side * (int(low) - entry)
        hits_stop = min(high_move, low_move) <= stop
        hits_target = max(high_move, low_move) >= target
        if hits_stop:
            return i, stop - slip, "stop", hits_target
        if hits_target:
            return i, target, "target", False
    return len(bars) - 1, order.side * (int(bars[-1, 3]) - entry) - slip, "timeout", False


def replay(
    frame: pd.DataFrame, orders: Iterable[Order], *, seconds: int, costs: Costs = Costs()
) -> pd.DataFrame:
    """Replay disjoint windows. Reject incomplete windows instead of filling gaps."""
    validate(frame, seconds, costs.tick)
    ts = frame.index
    values = np.rint(frame[OHLC].to_numpy(float) / costs.tick).astype(np.int64)
    interval = pd.Timedelta(seconds=seconds)
    previous_end = None
    records = []
    for order in orders:
        if order.side not in (-1, 1) or any(
            not isinstance(n, int) or n <= 0 for n in (order.stop_ticks, order.target_ticks)
        ):
            raise ValueError("Use side +1 or -1 and positive integer distances.")
        start, end = order.start, order.end
        if any(pd.isna(t) or t.tzinfo is None for t in (start, end)) or start >= end:
            raise ValueError("Invalid timezone-aware order window.")
        if previous_end is not None and start < previous_end:
            raise ValueError("Order windows must be sorted and disjoint.")
        previous_end = end
        a, b = ts.searchsorted([start, end])
        if a == b or ts[a] != start or (b - a) * interval != end - start:
            raise ValueError(f"Missing bars or misaligned window at {start}.")
        pos, move, reason, ambiguous = _exit(values[a:b], order, costs.slippage_ticks)
        entry = int(values[a, 0])
        risk = (order.stop_ticks + costs.slippage_ticks) * costs.tick + costs.fee
        net = move * costs.tick - costs.fee
        records.append(dict(
            start=start, end=end, side=order.side, entry=entry * costs.tick,
            exit_bar=ts[a + pos], exit_price=(entry + order.side * move) * costs.tick,
            reason=reason, ambiguous=ambiguous, net=net, R=net / risk,
        ))
    return pd.DataFrame(records, columns=[
        "start", "end", "side", "entry", "exit_bar", "exit_price", "reason",
        "ambiguous", "net", "R",
    ])
