"""Compare two bar resolutions with one schedule and one set of prices."""

from pathlib import Path

import pandas as pd

from src.backtesting_engine import Costs, Order, replay
from src.data_processing import load_bars, resample_complete
from src.performance_metrics import compare, metrics

ROOT = Path(__file__).resolve().parents[1]


def schedule(index: pd.DatetimeIndex) -> list[Order]:
    """A synthetic baseline. Entry direction never depends on observed prices."""
    orders = []
    for i, start in enumerate(index[(index.minute % 5 == 0) & (index.second == 0)]):
        orders.append(Order(start, start + pd.Timedelta("5min"),
                            side=1 if i % 2 == 0 else -1, stop_ticks=6, target_ticks=7))
    return orders


def experiment(path: Path, output: Path, *, chart: bool = True) -> pd.DataFrame:
    costs = Costs(tick=1.0, fee=0.20)
    fine = load_bars(path, seconds=10, tick=costs.tick)
    coarse = resample_complete(fine, source=10, target=60, tick=costs.tick)
    orders = schedule(fine.index)
    if not orders:
        raise ValueError("No matching entry times.")
    a = replay(fine, orders, seconds=10, costs=costs)
    b = replay(coarse, orders, seconds=60, costs=costs)
    paired = compare(a, b)
    summary = pd.DataFrame([{"resolution": "10s", **metrics(a)},
                            {"resolution": "1min", **metrics(b)}])
    output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output / "trades.csv", index=False, float_format="%.8f", lineterminator="\n")
    summary.to_csv(output / "summary.csv", index=False, float_format="%.8f", lineterminator="\n")
    if chart:
        from .plot_resolution import plot_resolution

        changed = paired.loc[(paired.reason_fine == "target") & paired.ambiguous_coarse]
        if not changed.empty:
            i = changed.index[0]
            plot_resolution(fine, coarse, orders[i], costs, paired.loc[i, "exit_bar_coarse"],
                            output / "resolution.png")
        else:
            print("No target-first ambiguity to illustrate for these data.")
    return summary


if __name__ == "__main__":
    table = experiment(ROOT / "data" / "sample_data.csv", ROOT / "results")
    print(table[["resolution", "trades", "wins", "losses", "ambiguous", "sum_R"]]
          .round(3).to_string(index=False))
