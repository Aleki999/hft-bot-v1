"""Study 3: long and short volatility with delta hedging. Development data only (before 2025).

A: recorded option quotes, May to October 2023 (the only free ones), selling at the bid, buying at the ask.
B: 30-day straddles priced from Binance's volatility index, June 2023 to December 2024. That index sits
   above what an at-the-money option really cost (it includes the wings), so prices are scaled down by the
   ratio measured in A. Skipping that step makes selling volatility look far better than it was.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hftbot import signals, volbook
from hftbot.data import load_hourly
from hftbot.engine import daily, stats
from hftbot.validate import LOCK

ATM_OVER_INDEX = {"BTC": 0.848, "ETH": 0.793}     # median ATM mark IV / index, from A (2023)
HALF_SPREAD_VOL = 0.006
RULES = ("short", "long", "timed", "short_if_rich", "trend_gamma")


def side(rule: str, iv: float, rv: float, trend: float) -> int:
    ratio = iv / rv
    return {"short": -1, "long": 1,
            "timed": -1 if ratio > 1.1 else (1 if ratio < 0.9 else 0),
            "short_if_rich": -1 if ratio > 1.1 else 0,
            # long gamma when a trend is on (it may run), short when there is none
            "trend_gamma": 1 if abs(trend) > 0.5 else -1}[rule]


def index_book(spot, iv, close, rule, hold_h, hedge_h, haircut, start, end, mult=1.0):
    """Overlapping weekly entries, one straddle each, sized to 1x notional / number of open slots."""
    rv = signals.realized_vol(close.to_frame("x"), 24 * 14)["x"]
    tr = signals.ensemble(close.to_frame("x"), [240, 480, 720], short=True)["x"]
    slots = max(1, round(hold_h / 168))
    idx = pd.date_range(start, end, freq="1h", inclusive="left")
    pnl, trades = pd.Series(0.0, idx), []
    for t0 in pd.date_range(start + pd.Timedelta(days=1), end, freq="7D"):
        ix = pd.date_range(t0, periods=hold_h + 1, freq="1h")
        if ix[-1] >= end:
            break
        s, v = spot.reindex(ix).ffill().to_numpy(), (iv.reindex(ix).ffill() * haircut).to_numpy()
        prev = t0 - pd.Timedelta(hours=1)            # last bar that has closed by t0
        k = side(rule, iv.asof(prev) * haircut, rv[prev], tr[prev])
        if k == 0 or np.isnan(s).any() or np.isnan(v).any():
            continue
        path, gross, hc = volbook.straddle(s, v, k, 720, hold_h, hedge_h, HALF_SPREAD_VOL * mult, volbook.HEDGE_BPS * mult)
        pnl[ix] += path / slots
        trades.append((k, path.sum(), gross, hc))
    return pnl, trades


def summarise(pnl, trades):
    n = np.array(trades) if trades else np.zeros((1, 4))
    return {**stats(pnl), "trades": len(trades), "net_bps": 1e4 * n[:, 1].mean(), "gross_bps": 1e4 * n[:, 2].mean(),
            "worst_bps": 1e4 * n[:, 1].min(), "win": float((n[:, 1] > 0).mean())}


def main(root: Path):
    h = load_hourly(root)
    rows, series = {}, {}
    start = pd.Timestamp("2023-06-21", tz="UTC")
    for coin in ("BTC", "ETH"):
        spot, close = h["open"][coin + "USDT"], h["close"][coin + "USDT"]
        spot, close = spot[spot.index < LOCK], close[close.index < LOCK]
        iv = pd.read_parquet(root / f"panel/bvol_{coin}.parquet")["iv"].ffill() / 100
        iv = iv.shift(1)[lambda x: x.index < LOCK]    # hourly last value, known at the next hour
        for rule, hold, hedge in itertools.product(RULES, (168, 720), (1, 4, 24)):
            key = f"{coin}|{rule}|hold{hold}h|hedge{hedge}h"
            p, t = index_book(spot, iv, close, rule, hold, hedge, ATM_OVER_INDEX[coin], start, LOCK)
            p2, _ = index_book(spot, iv, close, rule, hold, hedge, ATM_OVER_INDEX[coin], start, LOCK, 2.0)
            rows[key] = {**summarise(p, t), "sharpe_2x": stats(p2)["sharpe"]}
            series[key] = daily(p)
        p, t = index_book(spot, iv, close, "short", 720, 4, 1.0, start, LOCK)
        rows[f"{coin}|short|hold720h|hedge4h|NO HAIRCUT (wrong)"] = summarise(p, t)
    return rows, series


def quoted(root: Path) -> pd.DataFrame:
    """Study A: one straddle a day, entered and closed on recorded quotes, hedged every 4 hours."""
    h, rows = load_hourly(root), []
    for coin in ("BTC", "ETH"):
        q = pd.read_parquet(root / f"panel/options_{coin}.parquet")
        for (tenor, hold), k in itertools.product(((7, 24), (7, 96), (30, 24), (30, 168)), (-1, 1)):
            t = volbook.quoted_straddles(q, h["open"][coin + "USDT"], tenor, k, hold)
            net, gross = np.array([x.pnl for x in t]) * 1e4, np.array([x.gross for x in t]) * 1e4
            rows.append(dict(coin=coin, side="long" if k > 0 else "short", tenor_days=tenor, hold_hours=hold,
                             trades=len(t), net_bps=net.mean(), gross_bps=gross.mean(), win=(net > 0).mean(),
                             worst_bps=net.min(), iv=np.mean([x.iv for x in t]), rv=np.mean([x.rv for x in t])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a = quoted(Path(sys.argv[1] if len(sys.argv) > 1 else "data")).round(3)
    a.to_csv("research/results/vol_quotes.csv", index=False)
    print(a.to_string())
    rows, _ = main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
    t = pd.DataFrame(rows).T.sort_values("sharpe", ascending=False)
    t.round(4).to_csv("research/results/vol_index.csv")
    print(t[["sharpe", "sharpe_2x", "cagr", "vol", "max_dd", "trades", "net_bps", "gross_bps", "worst_bps", "win"]].round(2).to_string())
