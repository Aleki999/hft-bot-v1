# hft-bot-v1

A trend-following bot for crypto futures, the research behind it, and a paper trader.
**It trades pretend money only: there is no order code here.** Not financial advice.

## What the research found

| Question | Answer |
|---|---|
| Does trend following work at high frequency (5 minutes to 4 hours)? | No. The average move caught is a few hundredths of a percent or less, below the cost of trading. |
| Does it work over days and weeks? | Yes in 2020 to 2024, weakly in 2025 and 2026. |
| Do delta-hedged options make money, long or short volatility? | Not reliably. Costs were larger than the edge. |
| Is the final strategy proven? | No. It made money on data it had never seen, but the period is short and luck can't be ruled out. |

The final strategy on the locked period, January 2025 to November 2026, which was used once:

| | Strategy | BTC buy and hold |
|---|---|---|
| Total return after costs | +7.5% (3.9% a year) | -41.6% |
| Worst fall from a peak | -10.4% | -54.6% |
| Sharpe ratio | 0.59 (90% range -0.94 to 1.71) | -0.43 |

Full numbers, including every losing variant: [docs/RESULTS.md](docs/RESULTS.md).

## The strategy

1. Every 4 hours, score 30 coins with 5 groups of trend rules (price breakouts over 2 to 90 days, and
   moving-average crossovers over 1 to 64 days). The scores are averaged; no best rule is picked.
2. Size each coin so that calmer coins get more, across the 3, 10 and 30 most traded coins.
3. Hold nothing while Bitcoin is moving sideways (`MEAN_REVERT_CHOP`).
4. Long or flat. Trade at the next hour's open, only when a coin is 2% of equity away from its target.
5. A circuit breaker halves, freezes or flattens the book on losses (`hftbot/risk.py`).

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate      # Python 3.12+
pip install -e ".[dev]"
pytest                                             # about 30 seconds, no data needed

python -m hftbot.data all --root data              # about 1.7 GB of free Binance archive, no key
python research/fast_trend.py data
python research/slow_trend.py data
python research/vol_study.py data
python research/final_test.py data
pip install -e ".[nautilus]" && python research/nautilus_check.py data

python -m hftbot.paper --loop                      # paper trading on live prices
```

The paper trader needs Binance's public futures API, which is blocked in some regions. It has been
tested on simulated prices, not yet on the live feed.

## Layout

```
hftbot/data.py       download and parse the archive
hftbot/engine.py     backtester: next-open fills, fees, slippage, funding
hftbot/signals.py    breakouts, crossovers, sizing, market state
hftbot/strategy.py   the final strategy
hftbot/validate.py   walk-forward, deflated Sharpe, the exam, the locked date
hftbot/greeks.py     Black-Scholes and its partial derivatives
hftbot/volbook.py    delta-hedged straddles
hftbot/risk.py       circuit breaker
hftbot/paper.py      paper trader
research/            the four studies, the NautilusTrader check and their results
```
