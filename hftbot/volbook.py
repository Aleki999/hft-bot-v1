"""Delta-hedged straddles, long or short, from (a) recorded option quotes and (b) an IV index.

One unit = one straddle per unit of underlying. P&L is reported as a fraction of spot at entry, so
size is a separate choice. The hedge trades the perpetual and pays the futures taker cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import greeks as g

HEDGE_BPS = 6.0            # futures taker fee + slippage
OPTION_FEE = 0.0003        # of underlying notional per option, capped at 10% of the premium


def option_fee(S, premium):
    return min(OPTION_FEE * S, 0.10 * premium)


@dataclass
class Trade:
    entry: pd.Timestamp
    exit: pd.Timestamp
    side: int              # +1 long vol, -1 short vol
    iv: float
    rv: float              # realised vol while held
    pnl: float             # fraction of entry spot, after everything
    gross: float           # before option spread, fees and hedge costs
    hedge_cost: float


def straddle(spot: np.ndarray, iv: np.ndarray, side: int, tenor_h: int, hold_h: int, hedge_h: int = 4,
             half_spread_vol: float = 0.01, hedge_bps: float = HEDGE_BPS) -> tuple[np.ndarray, float, float]:
    """Hourly P&L path of one ATM straddle marked on `iv`. Returns (hourly pnl / S0, gross, hedge cost)."""
    S0, K = spot[0], spot[0]
    t = np.arange(hold_h + 1)
    T = np.maximum(tenor_h - t, 0) / g.YEAR_H
    val = sum(g.price(spot[: hold_h + 1], K, T, iv[: hold_h + 1], cp) for cp in (1, -1))
    dl = sum(g.delta(spot[: hold_h + 1], K, T, iv[: hold_h + 1], cp) for cp in (1, -1))
    hedge = np.zeros(hold_h + 1)            # perp position held from t to t+1
    cur, cost = 0.0, np.zeros(hold_h + 1)
    for i in range(hold_h + 1):
        want = cur
        if i == hold_h:
            want = 0.0
        elif i % hedge_h == 0:
            want = -side * dl[i]
        cost[i] = abs(want - cur) * spot[i] * hedge_bps / 1e4
        cur = hedge[i] = want
    path = np.zeros(hold_h + 1)
    path[1:] = side * np.diff(val) + hedge[:-1] * np.diff(spot[: hold_h + 1])
    gross = path.sum()
    vg0 = 2 * g.vega(S0, K, T[0], iv[0])
    vg1 = 2 * g.vega(spot[hold_h], K, max(T[-1], 1e-9), iv[hold_h]) if T[-1] > 0 else 0.0
    path[0] -= half_spread_vol * vg0 + 2 * option_fee(S0, val[0] / 2)
    path[-1] -= half_spread_vol * vg1 + (2 * option_fee(spot[hold_h], val[-1] / 2) if T[-1] > 0 else 0.0)
    path -= cost
    return path / S0, gross / S0, cost.sum() / S0


def quoted_straddles(q: pd.DataFrame, spot: pd.Series, tenor_d: float, side: int, hold_h: int,
                     every_h: int = 24, hedge_h: int = 4) -> list[Trade]:
    """The same trade on recorded best bids and asks: sell at the bid, buy at the ask, both ways."""
    q = q[(q.best_bid_price > 0) & (q.best_ask_price > 0)]
    by = {k: v.set_index("symbol") for k, v in q.groupby("ts")}
    out = []
    for t0 in sorted(by)[::every_h]:
        d = by[t0]
        # quotes are hour summaries stamped at the hour's start: the closing quote is known an hour later
        now = t0 + pd.Timedelta(hours=1)
        if now not in spot.index:
            continue
        S0 = spot[now]
        ten = (d.expiry - now).dt.total_seconds() / 86400
        d = d[(ten - tenor_d).abs() < tenor_d * 0.5]
        d = d[(d.k / S0 - 1).abs() < 0.05]
        pairs = d.reset_index().pivot_table(index=["expiry", "k"], columns="type", values="mark_iv").dropna()
        if pairs.empty:
            continue
        ex, k = min(pairs.index, key=lambda i: (abs((i[0] - now).total_seconds() / 86400 - tenor_d), abs(i[1] / S0 - 1)))
        names = [f"{d.index[0].split('-')[0]}-{ex:%y%m%d}-{k:g}-{x}" for x in "CP"]
        if not all(n in d.index for n in names):
            continue
        t1 = t0 + pd.Timedelta(hours=hold_h)
        if t1 not in by or not all(n in by[t1].index for n in names):
            continue
        a, b = d.loc[names], by[t1].loc[names]
        op, cl = ("best_ask_price", "best_bid_price") if side > 0 else ("best_bid_price", "best_ask_price")
        S1 = spot[t1 + pd.Timedelta(hours=1)] if t1 + pd.Timedelta(hours=1) in spot.index else np.nan
        if not np.isfinite(S1):
            continue
        cur = hp = hc = 0.0
        px = spot[now: now + pd.Timedelta(hours=hold_h)].to_numpy()
        iv = float(a.mark_iv.mean())
        for i in range(0, len(px) - 1):
            if i % hedge_h == 0:
                m = by.get(t0 + pd.Timedelta(hours=i))
                if m is not None and names[0] in m.index:
                    iv = float(m.loc[names[0], "mark_iv"])
                T = ((ex - now).total_seconds() / 3600 - i) / g.YEAR_H
                w = -side * float(sum(g.delta(px[i], k, T, iv, cp) for cp in (1, -1)))
                hc += abs(w - cur) * px[i] * HEDGE_BPS / 1e4
                cur = w
            hp += cur * (px[i + 1] - px[i])
        hc += abs(cur) * px[-1] * HEDGE_BPS / 1e4
        opt = side * float(b[cl].sum() - a[op].sum())
        mid = side * float(b.mark_price.sum() - a.mark_price.sum())
        fee = sum(option_fee(S0, x) for x in a[op]) + sum(option_fee(S1, x) for x in b[cl])
        rv = float(np.log(px[1:] / px[:-1]).std() * g.YEAR_H**0.5)
        out.append(Trade(now, now + pd.Timedelta(hours=hold_h), side, float(a.mark_iv.mean()), rv,
                         (opt + hp - hc - fee) / S0, (mid + hp) / S0, hc / S0))
    return out
