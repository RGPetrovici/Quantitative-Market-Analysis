"""Small inputs make the execution order and exact costs easy to verify."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from examples.generate_data import generate
from examples.run_backtest import experiment
from src.backtesting_engine import Costs, Order, replay
from src.data_processing import OHLC, load_bars, resample_complete, validate
from src.performance_metrics import compare, equity_and_drawdown, metrics

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2025-01-01", tz="UTC")


def frame(*rows):
    times = pd.date_range(START, periods=len(rows), freq="10s", name="timestamp")
    return pd.DataFrame(rows, index=times, columns=OHLC, dtype=float)


def order(n=1, side=1):
    return Order(START, START + pd.Timedelta(seconds=10 * n), side, 5, 5)


class DataTests(unittest.TestCase):
    def test_bad_prices(self):
        for row in [(1, 0, 0, 1), (1, 1, 2, 1), (1, 2, 0, np.nan), (1, 2, 0, 0.3)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate(frame(row), 10, 0.5)

    def test_duplicates_order_and_alignment(self):
        x = frame((1, 1, 1, 1), (2, 2, 2, 2))
        for bad in [x.iloc[::-1], x.iloc[[0, 0]], x.shift(freq="1s")]:
            with self.assertRaises(ValueError):
                validate(bad, 10, 1)

    def test_incomplete_candles_are_dropped(self):
        x = frame(*[(i, i + 2, i - 1, i + 1) for i in range(12)])
        agg = resample_complete(x.drop(x.index[8]), source=10, target=60, tick=1)
        self.assertEqual(len(agg), 1)
        self.assertEqual(agg.iloc[0].tolist(), [0, 7, -1, 6])

    def test_parquet_matches_csv(self):
        x = generate().iloc[:8]
        with TemporaryDirectory() as tmp:
            files = [Path(tmp) / name for name in ("data.csv", "data.parquet")]
            x.to_csv(files[0])
            x.reset_index().to_parquet(files[1], index=False)
            a, b = [load_bars(path, seconds=10, tick=1) for path in files]
            pd.testing.assert_frame_equal(a, b)


class ReplayTests(unittest.TestCase):
    def test_long_target(self):
        x = frame((100, 105, 99, 101))
        trade = replay(x, [order()], seconds=10).iloc[0]
        self.assertEqual((trade.reason, trade.net, trade.R), ("target", 5, 1))

    def test_short_target(self):
        x = frame((100, 101, 94, 100))
        trade = replay(x, [order(side=-1)], seconds=10).iloc[0]
        self.assertEqual((trade.reason, trade.exit_price, trade.net), ("target", 95, 5))

    def test_both_levels_hit_stop_first(self):
        x = frame((100, 108, 91, 103))
        for side in (1, -1):
            t = replay(x, [order(side=side)], seconds=10).iloc[0]
            self.assertTrue(t.ambiguous)
            self.assertEqual((t.reason, t.R), ("stop", -1))

    def test_subbar_order_resolves_ambiguity(self):
        x = frame((100, 106, 99, 102), (102, 102, 92, 96))
        y = resample_complete(x, source=10, target=20, tick=1)
        a = replay(x, [order(2)], seconds=10)
        b = replay(y, [order(2)], seconds=20)
        self.assertEqual(compare(a, b).iloc[0].delta_R, -2)

    def test_gap_exit_can_lose_more_than_one_r(self):
        x = frame((100, 101, 99, 100), (90, 106, 88, 98))
        costs = Costs(fee=1, slippage_ticks=1)
        t = replay(x, [order(2)], seconds=10, costs=costs).iloc[0]
        self.assertFalse(t.ambiguous)
        self.assertEqual((t.exit_price, t.net, t.R), (89, -12, -12 / 7))

    def test_gap_past_target_preserves_limit_price(self):
        x = frame((100, 101, 99, 100), (90, 106, 88, 98))
        t = replay(x, [order(2, -1)], seconds=10).iloc[0]
        self.assertFalse(t.ambiguous)
        self.assertEqual((t.reason, t.exit_price), ("target", 95))

    def test_timeout_and_fractional_tick(self):
        x = frame((100, 100.75, 99.5, 100.5))
        costs = Costs(tick=0.25, fee=0.1, slippage_ticks=1)
        t = replay(x, [order()], seconds=10, costs=costs).iloc[0]
        self.assertEqual((t.reason, t.exit_price), ("timeout", 100.25))
        self.assertAlmostEqual(t.net, 0.15)

    def test_no_prices_after_end(self):
        x = frame((100, 103, 99, 101), (101, 115, 80, 100))
        self.assertEqual(replay(x, [order()], seconds=10).iloc[0].reason, "timeout")

    def test_missing_bar_and_overlapping_windows(self):
        x = frame(*[(100, 101, 99, 100)] * 3)
        with self.assertRaises(ValueError):
            replay(x.drop(x.index[1]), [order(3)], seconds=10)
        with self.assertRaises(ValueError):
            replay(x, [order(2), order(1)], seconds=10)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Costs(fee=-1)
        with self.assertRaises(ValueError):
            replay(frame((1, 1, 1, 1)), [order(side=0)], seconds=10)


class AnalysisTests(unittest.TestCase):
    def test_initial_loss_counts_in_drawdown(self):
        t = pd.DataFrame({"R": [-1, -1, 3, 0], "ambiguous": [False] * 4})
        self.assertEqual(equity_and_drawdown(t)[1].tolist(), [0, 1, 2, 0, 0])
        self.assertEqual(metrics(t)["profit_factor"], 1.5)
        self.assertEqual(metrics(t)["expectancy_R"], 0.25)

    def test_empty_results(self):
        t = replay(frame((1, 1, 1, 1)), [], seconds=10)
        self.assertIsNone(metrics(t)["win_rate"])
        self.assertEqual(metrics(t)["max_drawdown_R"], 0)

    def test_different_entries_cannot_be_compared(self):
        x = frame((100, 105, 99, 101))
        with self.assertRaises(ValueError):
            compare(replay(x, [order()], seconds=10), replay(x + 1, [order()], seconds=10))

    def test_sample_reproduces_report(self):
        source = ROOT / "data" / "sample_data.csv"
        pd.testing.assert_frame_equal(load_bars(source, seconds=10, tick=1),
                                      generate().astype(float), check_freq=False)
        with TemporaryDirectory() as tmp:
            summary = experiment(source, Path(tmp), chart=False)
            self.assertEqual(summary.trades.tolist(), [96, 96])
            self.assertEqual(summary.ambiguous.tolist(), [0, 1])
            trades = pd.read_csv(Path(tmp) / "trades.csv")
            changed = trades.loc[trades.delta_R.abs() > 1e-8]
            self.assertEqual(changed.index.tolist(), [27])
            self.assertAlmostEqual(changed.delta_R.sum(), summary.sum_R.diff().iloc[1])
            for name in ["summary.csv", "trades.csv"]:
                pd.testing.assert_frame_equal(pd.read_csv(Path(tmp) / name),
                                              pd.read_csv(ROOT / "results" / name))
