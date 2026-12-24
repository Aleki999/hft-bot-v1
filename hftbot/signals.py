"""Trend signals, position sizing and the regime gate. Every function only looks backwards."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

HOURS_PER_YEAR = 24 * 365


@njit(cache=True)
def _donchian(close, hi, lo, short):
    n, m = close.shape
    out = np.zeros((n, m))
    for j in range(m):
        pos, stop = 0, 0.0
        for t in range(n):
            c, h, l = close[t, j], hi[t, j], lo[t, j]
            if np.isnan(c) or np.isnan(h):
                pos = 0
                continue
            mid = 0.5 * (h + l)
            if pos == 1:
                stop = max(stop, mid)
                if c <= stop:
                    pos = 0
            elif pos == -1:
                stop = min(stop, mid)
                if c >= stop:
                    pos = 0
            if pos == 0:
                if c >= h:
                    pos, stop = 1, mid
                elif short and c <= l:
                    pos, stop = -1, mid
            out[t, j] = pos
    return out


def donchian(close: pd.DataFrame, lookback: int, short: bool = False) -> pd.DataFrame:
    """+1 after a close at the lookback high, until it falls to the trailing channel midpoint."""
    hi = close.rolling(lookback, min_periods=lookback).max()
    lo = close.rolling(lookback, min_periods=lookback).min()
    return pd.DataFrame(_donchian(close.to_numpy(float), hi.to_numpy(float), lo.to_numpy(float), short),
                        close.index, close.columns)


def ensemble(close: pd.DataFrame, lookbacks, short: bool = False) -> pd.DataFrame:
    return sum(donchian(close, n, short) for n in lookbacks) / len(lookbacks)


def ewmac(close: pd.DataFrame, pairs) -> pd.DataFrame:
    """Moving-average crossovers scaled by price volatility and squashed to [-1, 1]."""
    sd = close.diff().ewm(halflife=pairs[-1][1]).std()
    out = 0.0
    for fast, slow in pairs:
        x = (close.ewm(span=fast).mean() - close.ewm(span=slow).mean()) / (sd * slow**0.5)
        out = out + np.tanh(2 * x)
    return (out / len(pairs)).where(close.notna())


def tsmom(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return np.sign(close / close.shift(lookback) - 1)


def realized_vol(close: pd.DataFrame, hours: int, bars_per_year: float = HOURS_PER_YEAR) -> pd.DataFrame:
    return np.log(close).diff().ewm(span=hours, min_periods=hours // 2).std() * bars_per_year**0.5


def liquid(quote_volume: pd.DataFrame, top: int, bars: int = 24 * 30) -> pd.DataFrame:
    """The `top` most traded coins of the trailing month, re-picked on the first of each month."""
    v = quote_volume.rolling(bars, min_periods=bars // 2).mean()
    rank = v.rank(axis=1, ascending=False)
    ok = rank.le(top)
    key = ok.index.tz_localize(None).to_period("M")
    first = ~pd.Series(key, ok.index).duplicated()
    return ok.where(first, axis=0).ffill().fillna(False).astype(bool)


def size(signal: pd.DataFrame, vol: pd.DataFrame, eligible: pd.DataFrame | None = None,
         target_vol: float = 0.25, max_coin: float = 0.35, max_gross: float = 1.5) -> pd.DataFrame:
    """Equal risk per coin, capped per coin and in total."""
    if eligible is not None:
        signal = signal.where(eligible, 0.0)
        n = eligible.sum(axis=1).clip(lower=1)
    else:
        n = signal.notna().sum(axis=1).clip(lower=1)
    # coins are correlated: dividing by n^0.75 sits between independent (n^0.5) and identical (n)
    w = (signal * target_vol / vol.clip(lower=0.10)).div(n**0.75, axis=0)
    w = w.clip(-max_coin, max_coin)
    g = w.abs().sum(axis=1)
    return w.mul((max_gross / g).clip(upper=1.0).fillna(1.0), axis=0)


def vol_scale(ret: pd.Series, target: float, bars: int, bars_per_year: float, cap: float) -> pd.Series:
    v = ret.ewm(span=bars, min_periods=bars // 2).std() * bars_per_year**0.5
    return (target / v).clip(upper=cap).fillna(0.0)


REGIMES = ("QUIET_TREND", "VOL_EXPANSION", "MEAN_REVERT_CHOP")


def regime(btc_close: pd.Series) -> pd.Series:
    """The article's market states as fixed rules on BTC, with two bars in a row needed to switch.

    Efficiency ratio = net move / path length over 10 days of 4h bars. No language model, so the
    same data always gives the same answer and it can be backtested.
    """
    c = btc_close.resample("4h", label="right", closed="right").last().ffill()
    r = np.log(c).diff()
    vol = r.rolling(6 * 5).std()
    pct = vol.rolling(6 * 60, min_periods=6 * 30).rank(pct=True)
    er = r.rolling(60).sum().abs() / r.abs().rolling(60).sum()
    raw = pd.Series(np.where(pct > 0.85, 1, np.where(er > 0.15, 0, 2)), c.index)
    out, cur, prev = [], 2, 2
    for x in raw:
        if x == prev:
            cur = x
        prev = x
        out.append(cur)
    s = pd.Series(out, c.index)
    return s.reindex(btc_close.index, method="ffill").shift(1).fillna(2).astype(int)
