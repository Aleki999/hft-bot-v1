"""Crypto futures offered by Interactive Brokers, and a backtester that holds whole contracts.

Fees are US dollars per contract per side: IBKR commission (lowest volume tier) + exchange fee + regulatory
fee, looked up on 24 December 2026 in IBKR's futures commission page, IBKR's CME fee page
(https://www.interactivebrokers.com/en/accounts/fees/CME.php) and the Coinbase Derivatives fee schedule of
26 January 2026. Check them against your own account before relying on them.
The regulatory fee on the Coinbase contracts is assumed to equal the one IBKR lists for CME.
Slippage is an assumption: one tick per side, or more where a wider gap was measured.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from .engine import Result

REGULATORY = 0.011


@dataclass(frozen=True)
class Contract:
    symbol: str      # IBKR symbol
    size: float      # coins per contract
    fee: float       # USD per contract per side, all-in
    tick: float      # USD per coin
    slip_bps: float = 0.0

    def cost(self, price: float) -> float:
        """USD per contract per side: fees plus slippage of one tick or `slip_bps` of the price, whichever is more."""
        return self.fee + max(self.tick, self.slip_bps * 1e-4 * price) * self.size


# Coinbase Derivatives perpetual-style futures: no expiry, so nothing to roll.
NANO = {
    "BTCUSDT": Contract("BIP", 0.01, 0.20 + 0.10 + REGULATORY, 5.0),
    "ETHUSDT": Contract("ETP", 0.10, 0.20 + 0.10 + REGULATORY, 0.50),
}
# Every crypto perpetual on IBKR's futures commission page (20 on 25 December 2026), all at $0.20 a contract plus
# the $0.10 exchange fee. Sizes and ticks are from Coinbase's public product list. Keys are Binance's names, whose
# "1000" coins match these contracts. Last column: what buying $1,000 cost over the mid price, in bps, the median of
# 20 looks at the live order book on 25 December 2026. One minute on a holiday, so treat it as a rough figure.
_PERPS = """SOL SLP 5 0.01 2.8 | XRP XPP 500 0.0001 1.9 | ZEC ZEC 1 0.05 4.7
| HYPE HYP 10 0.01 2.8 | ENA ENA 5000 0.00001 4.1 | LINK LNP 50 0.001 3.9
| XLM XLP 5000 0.00001 3.3 | SUI SUP 500 0.0001 4.3 | ONDO OND 1000 0.0001 6.2
| DOGE DOP 5000 0.00001 4.0 | ADA ADP 1000 0.0001 3.8 | 1000PEPE PEP 100000 0.000001 2.6
| HBAR HEP 5000 0.00001 5.2 | LTC LCP 5 0.01 4.0 | BCH BCP 1 0.05 4.1
| AVAX AVP 10 0.01 8.4 | DOT POP 100 0.001 9.0 | 1000SHIB SHP 10000 0.00001 15.6"""
PERPS = dict(NANO)
for _row in _PERPS.split("|"):
    _coin, _symbol, _size, _tick, _slip = _row.split()
    PERPS[_coin + "USDT"] = Contract(_symbol, float(_size), 0.20 + 0.10 + REGULATORY, float(_tick), float(_slip))
# What the bot trades: the contracts costing under 30 bps a side that trade over $1 million a day (study 8).
# Left out: ADA and 1000SHIB, AVAX and DOT (small contracts, so the fixed fee bites) and BCH (thin trading).
BOOK = {k: v for k, v in PERPS.items() if k not in {"ADAUSDT", "1000SHIBUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"}}

# CME micros, monthly expiry. Ticks other than BTC and ETH are assumed to be about 2 bps of price.
CME_MICRO = {
    "BTCUSDT": Contract("MBT", 0.10, 0.85 + 1.15 + REGULATORY, 5.0),
    "ETHUSDT": Contract("MET", 0.10, 0.20 + 0.10 + REGULATORY, 0.50),
    "XRPUSDT": Contract("MXP", 2_500, 2.25 + 1.15 + REGULATORY, 0.0002),
    "ADAUSDT": Contract("MCA", 10_000, 2.25 + 1.15 + REGULATORY, 0.00005),
    "LINKUSDT": Contract("MLN", 250, 2.25 + 1.15 + REGULATORY, 0.002),
    "XLMUSDT": Contract("MXL", 12_500, 2.25 + 1.15 + REGULATORY, 0.00005),
}


def rebalance(weight: float, held: int, equity: float, price: float, size: float, band: float) -> int:
    """Contracts to hold: untouched inside the no-trade band, otherwise the nearest whole number."""
    unit = price * size
    if weight == 0:
        return 0
    if abs(weight - held * unit / equity) <= band:
        return held
    return round(weight * equity / unit)


_rebalance = njit(cache=True)(rebalance)


@njit(cache=True)
def _run(target, opens, fund, size, fee, tick, slip, mult, equity, band):
    n, m = target.shape
    q = np.zeros(m, np.int64)
    net, turn, gross, tc, fn = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    held = np.zeros((n, m))
    e = equity
    for t in range(1, n):
        start = e
        for j in range(m):
            if q[j] != 0:
                f = -q[j] * size[j] * opens[t, j] * fund[t, j]
                e += f
                fn[t] += f / start
        base = e
        for j in range(m):
            w, p = target[t - 1, j], opens[t, j]
            if np.isnan(p):
                continue                       # nothing trades without a price
            k = _rebalance(0.0 if np.isnan(w) else w, q[j], base, p, size[j], band)
            c = abs(k - q[j]) * (fee[j] + max(tick[j], slip[j] * 1e-4 * p) * size[j]) * mult
            turn[t] += abs(k - q[j]) * size[j] * p / base
            tc[t] += c / start
            e -= c
            q[j] = k
        for j in range(m):
            held[t, j] = q[j]
            if q[j] != 0:
                gross[t] += abs(q[j]) * size[j] * opens[t, j] / base
                if t + 1 < n and not np.isnan(opens[t + 1, j]):
                    e += q[j] * size[j] * (opens[t + 1, j] - opens[t, j])
        net[t] = e / start - 1
    return net, turn, gross, tc, fn, held


def run(target: pd.DataFrame, opens: pd.DataFrame, funding: pd.DataFrame, contracts: dict[str, Contract],
        equity: float, band: float, cost_mult: float = 1.0) -> Result:
    """Like engine.run, but in whole contracts and dollars. `weights` holds contract counts."""
    cols, idx = list(contracts), target.index
    o = opens.reindex(index=idx, columns=cols).ffill().to_numpy(float)
    f = funding.reindex(index=idx, columns=cols).fillna(0).to_numpy(float)
    size, fee, tick, slip = (np.array([getattr(c, a) for c in contracts.values()], float)
                             for a in ("size", "fee", "tick", "slip_bps"))
    net, turn, gross, tc, fn, held = _run(target[cols].to_numpy(float), o, f, size, fee, tick, slip, float(cost_mult),
                                       float(equity), band)
    s = lambda x: pd.Series(x, idx)  # noqa: E731
    return Result(s(net), s(turn), s(gross), s(tc), s(fn), pd.DataFrame(held, idx, cols))
