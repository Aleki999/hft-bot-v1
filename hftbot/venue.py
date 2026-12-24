"""Crypto futures offered by Interactive Brokers, and a backtester that holds whole contracts.

Fees are US dollars per contract per side: IBKR commission (lowest volume tier) + exchange fee + regulatory
fee, looked up on 24 December 2026 in IBKR's futures commission page, IBKR's CME fee page
(https://www.interactivebrokers.com/en/accounts/fees/CME.php) and the Coinbase Derivatives fee schedule of
26 January 2026. Check them against your own account before relying on them.
The regulatory fee on the Coinbase contracts is assumed to equal the one IBKR lists for CME.
Slippage is an assumption: one tick per side.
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

    def cost(self) -> float:
        """USD per contract per side, slippage included."""
        return self.fee + self.tick * self.size


# Coinbase Derivatives perpetual-style futures: no expiry, so nothing to roll.
NANO = {
    "BTCUSDT": Contract("BIP", 0.01, 0.20 + 0.10 + REGULATORY, 5.0),
    "ETHUSDT": Contract("ETP", 0.10, 0.20 + 0.10 + REGULATORY, 0.50),
}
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
def _run(target, opens, fund, size, cost, equity, band):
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
            c = abs(k - q[j]) * cost[j]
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
    size = np.array([c.size for c in contracts.values()], float)
    cost = np.array([c.cost() for c in contracts.values()]) * cost_mult
    net, turn, gross, tc, fn, held = _run(target[cols].to_numpy(float), o, f, size, cost, float(equity), band)
    s = lambda x: pd.Series(x, idx)  # noqa: E731
    return Result(s(net), s(turn), s(gross), s(tc), s(fn), pd.DataFrame(held, idx, cols))
