# Research results, 24 December 2026

274 variants were tested on data up to the end of 2024. One strategy and three controls were then fixed,
committed (68084c2), and run once on January 2025 to November 2026.

## Data and costs

- 30 USDT perpetuals, hourly, January 2020 to November 2026, from Binance's free archive. The list is every
  coin that was trading in June 2020, including EOS, which was later delisted. Choosing today's coins would
  have flattered the results.
- Trades fill at the next bar's open. Each side pays 5 bps in fees plus slippage of 1 bp (BTC, ETH) or 5 bps
  (others). Slippage is an assumption, not a measurement. Real funding payments are charged.
- 5 bps is Binance's published example rate for regular users; check your own account.

## 1. Fast trend following: 126 tests, no

BTC, ETH and SOL on 1-minute bars, breakout and momentum rules, 5 minutes to 12 hours, at three cost levels.

Average move caught per trade before costs, in basis points (0.01%), breakout rule:

| Lookback | BTC | ETH | SOL | Cost to beat, per side |
|---|---|---|---|---|
| 5 min | -0.1 | -0.1 | 0.1 | 6 |
| 30 min | -0.4 | -0.2 | 0.2 | 6 |
| 60 min | -0.3 | 0.0 | 0.9 | 6 |
| 4 hours | 0.5 | 1.5 | 4.2 | 6 |
| 12 hours | 2.1 | 5.3 | 8.8 | 6 |

With taker costs, 1 of 42 combinations was above zero (SOL, 12 hours). On BTC, trends under an hour lose even
with free trading. Assuming every passive order fills at a 2 bps fee, nothing under 4 hours was positive.

## 2. Slow trend following: 72 variants, yes on development data

- All 60 variants with lookbacks of days or weeks made money (Sharpe 0.56 to 1.40). All 12 with lookbacks of
  6 to 48 hours lost.
- Picking the variant with the best past year, every quarter, scored a Sharpe of -0.06. Averaging all 60 over
  the same dates scored 0.51. That is why the strategy is an average.
- The market-state filter from the X threads left the Sharpe unchanged at 1.2 and cut the worst fall from 13%
  to 8% (long-only average).

## 3. Volatility: 76 variants, no

Delta-hedged at-the-money straddles, long and short, on BTC and ETH.

**Recorded quotes** (16 variants, May to October 2023, the only free ones found). All 16 lost after paying the
bid-ask spread, fees and hedging. Selling volatility earned up to 36 bps of spot per trade before those costs
and lost 26 to 55 bps after them.

**Volatility index** (60 variants, June 2023 to December 2024). 8 of 60 were above zero and 5 at double costs.
The best (sell BTC volatility only when it is expensive, Sharpe 1.39) rests on 31 trades, and the same rule
lost on ETH.

Binance's index sits well above what an at-the-money option cost: 43.9 against 37.2 on BTC and 43.4 against
34.4 on ETH in the overlap. Pricing straddles straight off it gives a Sharpe of 3.35 for selling BTC
volatility. That number is false; with the correction it is 0.37. The correction was measured in 2023 and is
assumed to hold in 2024.

## 4. The final strategy

| | Development, Aug 2020 to Dec 2024 | Locked, Jan 2025 to Nov 2026 |
|---|---|---|
| Return a year, after costs | 9.8% | 3.9% |
| Total return | 51.4% | 7.5% |
| Sharpe ratio | 1.25 | 0.59 |
| 90% range of the Sharpe | 0.40 to 2.03 | -0.94 to 1.71 |
| Sharpe at double costs | 1.15 | 0.46 |
| Worst fall from a peak | -5.8% | -10.4% |
| BTC buy and hold, total | +342% | -41.6% |
| BTC worst fall | -78.9% | -54.6% |

By year: 2020 +8.9% (from August), 2021 +2.9%, 2022 -2.0%, 2023 +14.6%, 2024 +20.4%, 2025 +7.4%, 2026 +0.1%
(to November).

Controls on the locked period: long-only without the filter +5.6% (Sharpe 0.38), long and short with it +15.3%
(0.73), long and short without it +11.6% (0.54). Long and short did better here, but switching to it now would
be choosing with the answer in hand. It needs fresh data.

**It fails two of its five exam checks in both periods:**

- positive in 60% of quarters: 50% in development, 38% locked (quarters spent in cash count as not positive);
- deflated Sharpe above 95%, which corrects for the number of variants tried: 19% and 5%.

It passes the other three: positive at double costs, and better Sharpe and smaller falls than holding BTC.

**What 3.9% a year means.** On average only 5% of the account was invested, so most of the money sat idle.
The return is in the range a savings product might pay, and no interest on the idle cash is counted here.

**Second engine.** The same decisions replayed through NautilusTrader over the locked period returned 8.11%,
against 8.11% in this engine, both without funding, with 599 fills and a daily correlation of 0.97.

## 5. The same rules on Interactive Brokers

The backtest above used 30 coins on Binance. This re-run changes only the coins, the fees and the contract
sizes. Fees are fixed dollars per contract, so they weigh more when a coin is cheap: about 5 bps of a nano Bitcoin
contract and 19 bps of a nano Ether contract at November 2026 prices, before one tick of assumed slippage.

**None of this is unseen data.** January 2025 onwards was used up by section 4. Prices and funding are Binance's,
standing in for contracts that mostly did not exist yet.

| | Aug 2020 to Dec 2024: a year | Sharpe | Worst fall | Jan 2025 to Nov 2026: a year | Sharpe | Worst fall |
|---|---|---|---|---|---|---|
| original: 30 coins, Binance fees | +9.8% | 1.25 | -5.8% | +3.9% | 0.59 | -10.4% |
| BTC and ETH only, Binance fees | +13.7% | 1.18 | -13.9% | +3.5% | 0.46 | -14.1% |
| IBKR nano, $10,000 | +11.5% | 1.02 | -14.9% | +3.4% | 0.44 | -14.6% |
| IBKR nano, $25,000 | +11.8% | 1.04 | -14.6% | +3.0% | 0.41 | -14.3% |
| IBKR nano, $100,000 | +11.7% | 1.03 | -15.2% | +3.2% | 0.42 | -14.4% |
| IBKR nano, $10,000, double costs | +8.3% | 0.76 | -17.9% | +1.5% | 0.22 | -16.4% |
| IBKR nano, $10,000, long and short | +14.0% | 1.03 | -11.2% | +8.5% | 0.64 | -15.0% |
| IBKR CME micro, 6 coins, $25,000 | +17.7% | 1.63 | -6.7% | +5.7% | 0.84 | -6.9% |
| IBKR CME micro, 6 coins, $100,000 | +16.2% | 1.37 | -8.4% | +6.1% | 0.72 | -12.5% |
| BTC buy and hold | +39.9% | 0.85 | -78.9% | -24.5% | -0.44 | -54.6% |

- **The paper trader uses BTC and ETH nano perpetuals.** They never expire, so there is no monthly roll, and one
  contract is small enough for a $10,000 account.
- Dropping from 30 coins to 2 costs diversification: the worst fall goes from 10% to about 15%.
- The six-coin CME version looks best, and that is not a reason to pick it. Those six are the coins CME chose to
  list by 2026, in other words the survivors. The contracts are large, expire monthly, and roll costs are not included.
- Long and short earned more in both periods, with bigger daily swings. It stays a control for the reason given in section 4.
- The fall limit in the circuit breaker is 15%, and the backtested nano accounts came within a point of it or passed it. Expect it to
  trigger at some point.

## 6. Ideas from 20 repositories: 5 variants, none adopted

Which repositories, and whether they are safe: [REPO_REVIEW.md](REPO_REVIEW.md). The variants and the rule for
adopting one were fixed before the first run. The test runs from July 2021 to December 2024, with models refitted
every quarter on earlier data only, on the $10,000 nano account. 2025 and 2026 were not touched.

| | A year | Sharpe | Sharpe, double costs | Worst fall | Sharpe against the current bot, 90% range |
|---|---|---|---|---|---|
| current bot | +10.5% | 1.00 | 0.82 | -11.0% |  |
| CatBoost filter | +6.6% | 0.86 | 0.61 | -7.7% | -0.76 to +0.39 |
| DLinear filter | +8.9% | 0.99 | 0.73 | -6.8% | -0.36 to +0.35 |
| tsfresh filter | +5.7% | 0.76 | 0.54 | -8.8% | -0.80 to +0.28 |
| CatBoost alone | +5.2% | 0.35 | 0.09 | -32.9% | -1.55 to +0.33 |
| More indicators | +8.4% | 0.77 | 0.52 | -15.5% | -0.39 to -0.07 |

- To be adopted, the whole range in the last column had to be above zero. None is, and no variant has a higher
  Sharpe than the current bot.
- The models can't call direction. They were right on 50% (CatBoost), 51% (DLinear) and 52% (tsfresh) of days,
  while always answering "up" would have been right on 53%.
- The filters did have smaller falls, mostly because they hold less.
- That makes 279 variants tested on development data in total, besides the re-runs in section 5.

Two checks came out clean. All 7,926 price files match Binance's published checksums, and the option prices and
five of the Greeks match FinancePy on 1,000 random options.

## 7. The real contracts' own prices

Everything above used Binance's prices. Coinbase publishes hourly prices for the exact contracts the bot trades
(BIP and ETP), from their listing in July 2025. Same bot, same dates, $10,000:

| 21 July 2025 to 30 November 2026 | Total | Sharpe | Worst fall |
|---|---|---|---|
| Binance prices | -3.8% | -0.31 | -14.8% |
| The contracts' own prices | -4.4% | -0.37 | -14.4% |
| ... with funding at 10% a year | -4.8% | -0.41 | -14.7% |
| ... with funding at 20% a year | -5.7% | -0.50 | -15.0% |
| Holding Bitcoin | -49.2% | | |

- **The stand-in was fair.** Hourly prices differ by about 6 bps, and daily results correlate at 0.99.
- **The bot lost money over the life of these contracts.** The gain reported for 2025 and 2026 was made before
  they were listed. The 90% range of the Sharpe is -1.89 to 0.67, so this doesn't settle whether the bot works.
- **December 2026 had never been looked at.** From the 1st to the 24th, the bot held nothing and made 0%, while
  Bitcoin fell 17%. That is what the filter is for, but it is one month.
- **The assumed slippage holds for small orders.** The gap between bid and ask was 1 or 2 ticks on Bitcoin and 1
  on Ether over one minute of checks, so one tick per side is enough.
- **Funding may cost more than assumed.** On 25 December 2026 it ran at about 10% a year on Bitcoin and 18% on Ether.
  Only the current rate is published, so the past can't be checked. It is charged on what is held, which averages
  under a tenth of the account.

## 8. More coins: yes, 15 instead of 2

IBKR's commission page lists 20 crypto perpetuals, all at the same fee per contract. The rules were left alone
and four books were compared. The bar was set before the first run: a wider book had to beat Bitcoin and Ether alone
on both Sharpe and worst fall, at normal and double costs, on 2020-2024 and on the contracts' own prices. No coin
was picked or dropped for its past result.

$10,000 account, normal costs:

| Book | Aug 2020 to Dec 2024, a year | Sharpe | Worst fall | Contracts' own prices, 21 Jul 2025 to 24 Dec 2026, total | Sharpe | Worst fall |
|---|---|---|---|---|---|---|
| Bitcoin and Ether | 11.5% | 1.02 | -14.9% | -4.4% | -0.36 | -14.4% |
| ... plus SOL and XRP | 14.8% | 1.34 | -8.1% | -1.9% | -0.12 | -14.8% |
| **15 affordable contracts** | 15.3% | 1.48 | -6.8% | +5.4% | 0.44 | -12.0% |
| All 20 | 15.6% | 1.52 | -5.3% | +0.1% | 0.05 | -10.5% |

"Affordable" means under 30 bps a side at today's price and over $1 million traded a day. That leaves out ADA,
AVAX, DOT and 1000SHIB (small contracts, so the fixed fee bites) and BCH (thin trading). The 15 are BTC, ETH, SOL,
XRP, ZEC, HYPE, ENA, LINK, XLM, SUI, ONDO, DOGE, 1000PEPE, HBAR and LTC.

- **The 15 and the full 20 passed. Adding only SOL and XRP did not**, because its worst fall was slightly deeper on
  the contracts' own prices. The bot now trades the 15, the cheaper of the two that passed.
- **At double costs** the 15 made 11.6% a year in 2020-2024 and +3.2% in total on the contracts' own prices.
- **No single coin carries it.** Leaving out any one of the 15 keeps the result on the contracts' own prices between
  +3.0% (without SUI) and +8.4% (without BTC). SOL alone added about nothing there and XRP 1.3%.
- **This is weak evidence.** On January 2025 to November 2026 the 15 made 5.3% a year against 3.4%, but the 90% range
  of the Sharpe difference is -0.89 to 1.11. On the contracts' own prices it is 0.06 to 1.53, over 17 months.
- **The wider books are flattered.** Today's list holds coins that did well enough to get a contract, and the filter
  uses today's prices and trading volume, which a trader in 2025 did not have.
- **Slippage is now measured for the added coins**: 2 to 6 bps on a $1,000 order for those traded, from 20 looks at
  the order book on one holiday evening. The first run assumed one tick; the verdicts were the same.
- **Funding was high on some coins** on that date, about 39% a year on ZEC and 24% on HYPE. The paper trader
  charges the live rate.

`research/more_coins.py` reruns this. "Affordable" there follows current prices, while the bot's list is fixed in
`hftbot/venue.py`.

## What came from the X threads

Sources: [MAX's prompt](https://x.com/MAXdeg0/status/2136130104736489814) and
[Khairallah AL-Awady's article](https://x.com/eng_khairallah1/status/2135374551097745913). Neither shows any
trading results.

| Idea | Used? |
|---|---|
| Trade 4-hour to 5-day swings, don't race market makers | Yes. The article itself argues against high frequency, and study 1 agrees. |
| Switch off when the market state doesn't suit | Yes, as fixed rules on BTC prices. A language model can't be backtested on years it has already read about. |
| Walk-forward tests with a gap, doubled costs | Yes, plus a correction for the number of variants, which the article leaves out. |
| Circuit breaker with a lock file, 15% drawdown stop | Yes. A stale feed freezes trading here instead of locking the bot. |
| Quarter Kelly sizing | No. It needs a reliable estimate of the edge, which this data doesn't give. |
| The article's sample code | No. Its Claude call sets a thinking budget, which Opus 5.6 rejects with an error. Its cached prompt lasts 5 minutes by default and an hour at most, so a call every 4 hours never gets the advertised discount. |

## Papers behind the choices

- Barbon et al., *Catching Crypto Trends*, [SSRN 5209907](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5209907):
  averaged breakout rules with volatility sizing. Only the abstract was read, so the rules here are my own version.
- Bailey and Lopez de Prado, *The Deflated Sharpe Ratio*, SSRN 2460551: the correction for many trials (from
  background knowledge, not re-read).
- *Risk Premia in the Bitcoin Market*, [arXiv 2410.15195](https://arxiv.org/html/2410.15195v2): option prices
  imply more variance than followed on average (2017 to 2022), and the gap reversed in March 2020.

## Limits

- Volatility strategies were not run on the locked period, because none earned it.
- No order-book data was used, so market making and other true high-frequency strategies are untested.
- The circuit breaker is in the paper trader but not in the backtest. The backtest's worst day was between -2%
  and -4%, which would have halved positions on four days, and it never reached the weekly or 15% limits.
