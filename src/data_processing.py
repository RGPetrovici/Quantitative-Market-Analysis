"""Validate UTC bar opens and build complete candles without forward fills."""

from pathlib import Path

import numpy as np
import pandas as pd

OHLC = ["open", "high", "low", "close"]
AGG = dict(open="first", high="max", low="min", close="last")


def validate(frame: pd.DataFrame, seconds: int, tick: float) -> None:
    """Check time, OHLC bounds and price increments. Session breaks are allowed."""
    if not isinstance(seconds, int) or seconds <= 0 or not np.isfinite(tick) or tick <= 0:
        raise ValueError("Provide positive integer seconds and a positive tick size.")
    ts = frame.index
    if not isinstance(ts, pd.DatetimeIndex) or str(ts.tz) != "UTC":
        raise ValueError("Use a UTC DatetimeIndex.")
    if frame.empty or ts.hasnans or ts.has_duplicates or not ts.is_monotonic_increasing:
        raise ValueError("Bar times must be nonempty, unique and increasing.")
    if np.any(ts.as_unit("ns").asi8 % (seconds * 1_000_000_000)):
        raise ValueError("Bar opens must lie on the specified time grid.")
    if not set(OHLC).issubset(frame.columns):
        raise ValueError("Missing OHLC columns.")
    prices = frame[OHLC].to_numpy(dtype=float)
    if not np.isfinite(prices).all():
        raise ValueError("Non-finite price.")
    if (prices[:, 1] < prices.max(axis=1)).any() or (prices[:, 2] > prices.min(axis=1)).any():
        raise ValueError("High or low inconsistent with the candle.")
    if not np.allclose(prices / tick, np.rint(prices / tick), atol=1e-8, rtol=0):
        raise ValueError("Price is off the tick grid.")


def load_bars(path: Path, *, seconds: int, tick: float) -> pd.DataFrame:
    """Read CSV or Parquet. Timestamps without a timezone are interpreted as UTC."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Expected CSV or Parquet.")
    if not {"timestamp", *OHLC}.issubset(frame.columns):
        raise ValueError("Expected timestamp, open, high, low and close.")
    frame.index = pd.to_datetime(frame.pop("timestamp"), utc=True, errors="raise")
    bars = frame[OHLC].astype(float)
    validate(bars, seconds, tick)
    return bars


def resample_complete(
    frame: pd.DataFrame, *, source: int, target: int, tick: float
) -> pd.DataFrame:
    """Aggregate only full, left-labelled, non-overlapping UTC intervals."""
    validate(frame, source, tick)
    if not isinstance(target, int) or target <= source or target % source:
        raise ValueError("Target must be a larger multiple of the source interval.")
    groups = frame[OHLC].resample(f"{target}s", origin="epoch", closed="left", label="left")
    merged = groups.agg(AGG)
    return merged.loc[groups.size().eq(target // source)].copy()
