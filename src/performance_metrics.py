"""Closed-trade statistics in units of initial risk (R)."""

import numpy as np
import pandas as pd


def equity_and_drawdown(trades: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Include the initial zero so a loss on the first trade counts."""
    r = trades["R"].to_numpy(float)
    if not np.isfinite(r).all():
        raise ValueError("Non-finite trade result.")
    equity = np.r_[0.0, np.cumsum(r)]
    return equity, np.maximum.accumulate(equity) - equity


def metrics(trades: pd.DataFrame) -> dict:
    equity, drawdown = equity_and_drawdown(trades)
    r = trades["R"].to_numpy(float)
    gains, losses = r[r > 0], r[r < 0]
    return {
        "trades": len(r),
        "wins": len(gains),
        "losses": len(losses),
        "flat": int((r == 0).sum()),
        "win_rate": len(gains) / len(r) if len(r) else None,
        "sum_R": float(equity[-1]),
        "expectancy_R": float(r.mean()) if len(r) else None,
        "profit_factor": float(gains.sum() / -losses.sum()) if len(losses) else None,
        "max_drawdown_R": float(drawdown.max()),
        "ambiguous": int(trades["ambiguous"].sum()),
    }


def compare(fine: pd.DataFrame, coarse: pd.DataFrame) -> pd.DataFrame:
    """Pair by identical entry conditions. Reject unmatched or duplicated orders."""
    keys = ["start", "end", "side", "entry"]
    pairs = fine.merge(coarse, on=keys, suffixes=("_fine", "_coarse"),
                       how="outer", validate="one_to_one", indicator=True)
    if not pairs["_merge"].eq("both").all():
        raise ValueError("The replays do not have the same entries.")
    pairs = pairs.drop(columns="_merge").sort_values("start").reset_index(drop=True)
    pairs["delta_R"] = pairs["R_coarse"] - pairs["R_fine"]
    return pairs
