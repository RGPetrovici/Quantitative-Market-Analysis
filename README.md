# Quantitative Market Analysis

**How much does the resolution of price data affect a backtest?** This Python experiment replays 96 scheduled trades twice. Both runs use the same entries and prices. The only change is whether the engine sees 10-second bars or one-minute bars.

In the sample, **95 trades agree and one changes from a target exit to a stop exit**. The difference comes from the order of events hidden inside a single candle.

![A short trade reaches its target in the first ten seconds. The one-minute candle crosses both levels and hides which was reached first.](results/resolution.png)

## Inspect the difference

Trade 28 enters short at 981. Its target is 974 and its stop is 987. At 09:17 UTC the first 10-second bar touches 974. The price reaches 987 later in the minute, after the simulated position has closed. The aggregated bar has a low of 971 and a high of 992. With both levels inside that range, the one-minute replay flags the ambiguity and gives the stop priority.

| Resolution | Trades | Wins | Losses | Ambiguous exits | Net result | Max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 seconds | 96 | 44 | 52 | 0 | −3.742 R | 14.097 R |
| 1 minute | 96 | 43 | 53 | 1 | −5.839 R | 16.194 R |

See the [paired trades](results/trades.csv) and [summary statistics](results/summary.csv). Filter the paired table by nonzero `delta_R` to find the difference. One R is the planned loss at the stop, including modeled costs. Drawdown uses cumulative closed trades starting at zero.

## Run locally

Tested with Python 3.12. Run the commands from the directory containing this README. The sample is included, so the experiment runs offline once the dependencies are installed.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.run_backtest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux and macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m examples.run_backtest
.venv/bin/python -m unittest discover -s tests -v
```

The example writes two CSV files and a chart to `results/`. To rebuild the input itself, run `python -m examples.generate_data` using the virtual environment's interpreter. This overwrites only the sample CSV.

## Implementation

| Module | Responsibility |
| --- | --- |
| [Data processing](src/data_processing.py) | Read CSV or Parquet, validate UTC bar opens and tick alignment, and retain only complete resampled candles. |
| [Execution](src/backtesting_engine.py) | Replay long and short orders, handle gaps and timeouts, apply costs and flag ambiguous exits. |
| [Evaluation](src/performance_metrics.py) | Match entries one to one and calculate expectancy, profit factor, cumulative R and peak-to-trough drawdown. |
| [Example](examples/run_backtest.py) | Build one schedule, run both resolutions and export the comparison. |
| [Tests](tests/test_backtesting.py) | Check execution rules against small hand-calculated cases and reproduce the saved tables. |

## Assumptions and limits

- The [sample](data/sample_data.csv) comes from a [seeded random walk](examples/generate_data.py). It contains 2,880 synthetic bars over four sessions. Each bar is labelled by its opening time in UTC.
- The example alternates long and short every five minutes. Orders use one unit, a six-tick stop and a seven-tick target. The tick size is one, the round-trip fee is 0.20 and example slippage is zero.
- Order windows cannot overlap. Entries fill at the first open. A gap through the stop fills at the worse opening price, while a gap beyond the target fills at the target. Otherwise the engine uses the bar range and flags ties. Unresolved positions exit at the final close. The exit timestamp identifies the bar, not an exact fill time.
- The engine rejects incomplete execution windows. A finer bar can still hide events. Neither resolution guarantees the true intrabar path.

This portfolio edition adapts validation, replay and reporting techniques from a larger research project. The entry schedule exists solely to compare data resolutions. All prices and results here are simulated. The example contains no private market data, trading signals, account connections or live orders.
