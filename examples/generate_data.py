"""Create the sample CSV locally. No network calls or external inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def generate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sessions = pd.date_range("2025-02-03 09:00", periods=4, freq="D", tz="UTC")
    frames = []
    for start in sessions:
        index = pd.date_range(start, periods=720, freq="10s", name="timestamp")
        # Each candle is formed from a short discrete random walk.
        moves = rng.integers(-1, 2, size=(len(index), 9))
        path = 1000 + np.r_[0, moves.ravel().cumsum()]
        samples = np.lib.stride_tricks.sliding_window_view(path, 10)[::9]
        frames.append(pd.DataFrame({
            "open": samples[:, 0], "high": samples.max(axis=1),
            "low": samples.min(axis=1), "close": samples[:, -1],
        }, index=index))
    return pd.concat(frames)


if __name__ == "__main__":
    destination = ROOT / "data" / "sample_data.csv"
    destination.parent.mkdir(exist_ok=True)
    generate().to_csv(destination, lineterminator="\n")
    print(f"Wrote {destination.name}")
