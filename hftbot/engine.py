"""Portfolio backtester: decide on a closed bar, trade at the next bar's open, pay for everything.

`target[t]` is the weight (fraction of equity, signed) decided from data up to the close of bar t.
It is filled at open[t+1]. Costs are charged on the traded fraction, funding on whatever is held
when the funding timestamp passes. Weights drift with prices between trades, and a coin is only
retraded when it has drifted more than `band` from its target.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

# Per-side cost in basis points of notional: Binance USD-M taker fee (5) plus slippage.
TAKER_FEE_BPS = 5.0
SLIPPAGE_BPS = {"BTCUSDT": 1.0, "ETHUSDT": 1.0}
SLIPPAGE_ALT_BPS = 5.0


def cost_bps(symbols, mult: float = 1.0) -> np.ndarray:
    return mult * np.array([TAKER_FEE_BPS + SLIPPAGE_BPS.get(s, SLIPPAGE_ALT_BPS) for s in symbols])


@dataclass
class Result:
    returns: pd.Series     # net return per bar, stamped with the bar's open time
    turnover: pd.Series    # sum |traded weight| per bar
    gross: pd.Series       # sum |weight| held
    cost: pd.Series
    funding: pd.Series     # negative = paid
    weights: pd.DataFrame


@njit(cache=True)
def _run(target, opens, fund, cost, band):
    n, m = target.shape
    h = np.zeros(m)
    net, turn, gross, tc, fn = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    held = np.zeros((n, m))
    for t in range(1, n):
        f = 0.0
        for j in range(m):              # funding hits the position carried into this open
            f -= h[j] * fund[t, j]
        c = tr = 0.0
        for j in range(m):
            w = target[t - 1, j]
            if np.isnan(w) or np.isnan(opens[t, j]):
                w = 0.0
            d = w - h[j]
            if abs(d) > band or (w == 0.0 and h[j] != 0.0):
                h[j] = w
                tr += abs(d)
                c += abs(d) * cost[j]
        p = g = 0.0
        if t + 1 < n:
            for j in range(m):
                held[t, j] = h[j]
                g += abs(h[j])
                a, b = opens[t, j], opens[t + 1, j]
                r = b / a - 1.0 if (a > 0 and b > 0) else 0.0
                p += h[j] * r
            tot = p - c + f
            for j in range(m):
                a, b = opens[t, j], opens[t + 1, j]
                r = b / a - 1.0 if (a > 0 and b > 0) else 0.0
                h[j] = h[j] * (1 + r) / max(1 + tot, 1e-6)
        else:
            tot = f - c
        net[t], turn[t], gross[t], tc[t], fn[t] = tot, tr, g, c, f
    return net, turn, gross, tc, fn, held


def run(target: pd.DataFrame, opens: pd.DataFrame, funding: pd.DataFrame | None = None,
        cost_mult: float = 1.0, band: float = 0.0, costs: np.ndarray | None = None) -> Result:
    cols, idx = target.columns, target.index
    o = opens.reindex(index=idx, columns=cols).to_numpy(float)
    f = np.zeros_like(o) if funding is None else funding.reindex(index=idx, columns=cols).fillna(0).to_numpy(float)
    c = (cost_bps(cols) if costs is None else np.asarray(costs, float)) * cost_mult / 1e4
    net, turn, gross, tc, fn, held = _run(target.to_numpy(float), o, f, c, band)
    s = lambda x: pd.Series(x, idx)  # noqa: E731
    return Result(s(net), s(turn), s(gross), s(tc), s(fn), pd.DataFrame(held, idx, cols))


# -- statistics ----------------------------------------------------------------------------------
def daily(r: pd.Series) -> pd.Series:
    return (1 + r).resample("1D").prod() - 1


def stats(r: pd.Series) -> dict:
    """Annualised on daily returns, 365 days."""
    d = daily(r)
    eq = (1 + d).cumprod()
    sd = d.std()
    yrs = len(d) / 365
    return dict(sharpe=float(d.mean() / sd * 365**0.5) if sd > 0 else 0.0,
                cagr=float(eq.iloc[-1] ** (1 / yrs) - 1) if eq.iloc[-1] > 0 else -1.0,
                vol=float(sd * 365**0.5), max_dd=float((eq / eq.cummax().clip(lower=1.0) - 1).min()),
                total=float(eq.iloc[-1] - 1), days=len(d))
