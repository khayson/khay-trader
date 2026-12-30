# Khay Trader

**A crypto spot trading bot built to be tested before it's trusted. Paper trading only.**

Khay Trader backtests and paper-trades BTC/USDT and ETH/USDT. Plain, deterministic code controls entries, position sizes, risk limits and the kill switch. No AI model sits in the order path.

> **Live trading isn't implemented.** The bot uses public market data, needs no API keys and sends no orders to an exchange. This is a personal engineering project, not financial advice.

## What's in it

- **Data:** 1-hour candles, stored locally, with gap detection
- **Backtester:** event-driven, with fees and slippage, and separate train, validate and test periods
- **Research:** rules written down before the results were seen, then compared with random entries
- **Risk layer:** limits on position size, exposure, daily loss, order rate and stale data
- **Kill switch:** trips on drawdown, repeated API errors, divergence from the backtest or a manual command, and stays tripped after a restart
- **Paper loop:** simulated fills, a trade journal, alerts and a heartbeat

## Strategy v1

Long-only on 4-hour bars. It enters when price is above EMA 20 and EMA 20 is above EMA 100. It exits below EMA 100 or at a trailing ATR stop.

| Period | Net return after costs |
|---|---|
| Train (2018 to 2022) | +43.3% |
| Validate (2023 to Oct 2024) | +13.1% |
| Test (Oct 2024 to Oct 2026) | +8.9%, max drawdown 6.6% |

**Read these with care.** Four candidates were tried, the test period had been seen once before, and the confidence interval for the average test trade includes zero. The result is worth testing further, not a proven edge. See the [full report](reports/research_round1_2026-10-19.md).

## Get started

You need Python 3.12 or later. Commands are for PowerShell.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"

.venv/Scripts/trader-backfill --years 2    # download candles
.venv/Scripts/trader-backtest              # run the backtest
.venv/Scripts/trader-run --once            # one pass of the paper loop
.venv/Scripts/trader-status
```

The kill switch starts tripped, so it blocks new entries until you arm it. Read [docs/paper_trading.md](docs/paper_trading.md) before a real paper run.

## Tests

```powershell
.venv/Scripts/python -m pytest             # fast suite
.venv/Scripts/python -m pytest -m slow     # real-data replay, about 5 minutes
.venv/Scripts/python -m ruff check .
.venv/Scripts/python -m mypy
```

## Status

| Phase | State |
|---|---|
| Data, strategy, backtester, risk layer | Built |
| Paper-trading loop | Built; must run for at least 12 weeks before live trading is considered |
| Nightly review | Not started |
| Live trading | Not implemented |

[SPEC.md](SPEC.md) has the full design and the conditions for going live.
