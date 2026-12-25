# hft-bot-v1

A trend-following bot for crypto futures, the research behind it, and a paper trader.
**It trades pretend money only.** It can place orders in an Interactive Brokers *paper* account if you ask it to, and
has no live-trading switch. Not financial advice.

## What the research found

| Question | Answer |
|---|---|
| Does trend following work at high frequency (5 minutes to 4 hours)? | No. The average move caught is a few hundredths of a percent or less, below the cost of trading. |
| Does it work over days and weeks? | Yes in 2020 to 2024, weakly in 2025 and 2026. |
| Do delta-hedged options make money, long or short volatility? | Not reliably. Costs were larger than the edge. |
| Does it survive a move to Interactive Brokers? | Mostly. Two coins instead of 30 means a similar return with bigger falls. |
| Do machine learning or more indicators improve it? | No. Five variants were tested and none beat the plain rules. |
| Does trading more coins help? | Probably. 15 coins beat Bitcoin and Ether alone on return and worst fall, but the evidence is thin. |
| Is the final strategy proven? | No. It made money on data it had never seen, but the period is short and luck can't be ruled out. |

The final strategy on the locked period, January 2025 to November 2026, which was used once:

| | Strategy | BTC buy and hold |
|---|---|---|
| Total return after costs | +7.5% (3.9% a year) | -41.6% |
| Worst fall from a peak | -10.4% | -54.6% |
| Sharpe ratio | 0.59 (90% range -0.94 to 1.71) | -0.43 |

That test used 30 coins on Binance. The paper trader runs the same rules on **15 crypto perpetual futures at
Interactive Brokers**, in whole contracts with IBKR's fees: BTC, ETH, SOL, XRP, ZEC, HYPE, ENA, LINK, XLM, SUI, ONDO,
DOGE, PEPE, HBAR and LTC. On a $10,000 account, after costs:

| | 15 coins | BTC and ETH only |
|---|---|---|
| January 2025 to November 2026, a year | +5.3% | +3.4% |
| ... worst fall | -8.3% | -14.6% |
| The contracts' own prices, 21 July 2025 to 24 December 2026, total | +5.4% | -4.4% |
| ... worst fall | -12.0% | -14.4% |

Those dates had already been looked at, and today's coin list leaves out coins that faded, so this is a re-check
that flatters the wider set, not a second test on unseen data.

Full numbers, including every losing variant: [docs/RESULTS.md](docs/RESULTS.md). Safety review of 20 outside
repositories: [docs/REPO_REVIEW.md](docs/REPO_REVIEW.md).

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

python research/venue_check.py data                # the same rules on IBKR contracts
pip install -e ".[ml]" && python research/ml_overlay.py data
python research/contract_check.py data             # the contracts' own prices
python research/more_coins.py data fetch && python research/more_coins.py data
```

### Paper trading

```bash
python -m hftbot.paper --loop                      # pretend $10,000, live prices, no account needed
```

Leave it running on a computer that stays on. It decides once an hour and writes to `state/`. Prices come from
Coinbase's public feed for the same contracts Interactive Brokers trades. This has been run on the live feed.

To place the trades in an Interactive Brokers **paper** account as well:

1. In your IBKR account, turn on futures permission for US crypto and a market data subscription for Coinbase
   Derivatives, and share the data with your paper account.
2. Log in to TWS or IB Gateway **with the paper login**, and enable API connections in its settings.
3. On the same machine, run `pip install -e ".[ibkr]"` and then `python -m hftbot.paper --loop --submit`.

`python -m hftbot.paper --check` lists which of the 15 contracts your login can see. Any that are missing are
skipped and reported.

Use `--port 7497` for TWS; the default 4002 is IB Gateway. Any other port, or a login that includes a real
account, is refused. This part has been tested against a stand-in for IBKR's API, **not yet against a real login**.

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
hftbot/venue.py      IBKR contracts and fees, whole-contract backtester
hftbot/coinbase.py   live public prices for those contracts
hftbot/ibkr.py       IBKR connection, paper accounts only
hftbot/paper.py      paper trader
research/            the eight studies, the NautilusTrader check and their results
```
