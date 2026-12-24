"""Study 2: trend following from hours to months on 30 futures. Development data only (before 2025).

Every variant is run and recorded, winners and losers, because the count is needed to judge the winner.
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from hftbot import engine, signals, validate
from hftbot.data import load_hourly
from hftbot.strategy import DONCHIAN, EWMA

D = 24
SPEEDS = {"hours": [6, 12, 24, 48], **DONCHIAN}   # Donchian lookbacks in hours
GRID = [("donchian", s, sh, u, g) for s, sh, u, g in itertools.product(SPEEDS, (False, True), (3, 10, 30), (False, True))]
GRID += [("ewma", s, sh, u, g) for s, sh, u, g in itertools.product(EWMA, (False, True), (3, 10, 30), (False, True))]
_H = None


def panel(root, start=None, end=validate.LOCK):
    h = load_hourly(Path(root))
    return {k: v[(v.index < end)] if start is None else v[(v.index >= start) & (v.index < end)] for k, v in h.items()}


def target(h: dict, kind: str, speed: str, short: bool, top: int, gate: bool) -> pd.DataFrame:
    c = h["close"]
    if kind == "donchian":
        sig = signals.ensemble(c, SPEEDS[speed], short)
    else:
        sig = signals.ewmac(c, EWMA[speed])
        if not short:
            sig = sig.clip(lower=0)
    w = signals.size(sig, signals.realized_vol(c, 30 * D), signals.liquid(h["quote_volume"], top))
    if gate:                                       # the article's rule: no breakout trading in chop
        w = w.mul((signals.regime(c["BTCUSDT"]) != 2).astype(float), axis=0)
    # decide every 4 hours, act at the next hour's open
    return w[w.index.hour % 4 == 3].reindex(w.index).ffill()


def _init(root):
    global _H
    _H = panel(root)


def one(v):
    w = target(_H, *v)
    start = pd.Timestamp("2020-08-01", tz="UTC")
    out = {}
    for m in (1.0, 2.0):
        r = engine.run(w, _H["open"], _H["funding"], cost_mult=m, band=0.02)
        out[m] = r.returns[start:]
        if m == 1:
            turn, cost, fund = float(r.turnover[start:].sum()), float(r.cost.sum()), float(r.funding.sum())
    s = engine.stats(out[1.0])
    return "|".join(map(str, v)), {**s, "sharpe_2x": engine.stats(out[2.0])["sharpe"], "turnover_per_day": turn / s["days"],
                                  "cost_sum": cost, "funding_sum": fund}, engine.daily(out[1.0]), engine.daily(out[2.0])


def main(root):
    with ProcessPoolExecutor(4, initializer=_init, initargs=(root,)) as ex:
        res = list(ex.map(one, GRID))
    o = panel(root)["open"][["BTCUSDT"]]
    bh = engine.run(pd.DataFrame(1.0, o.index, o.columns), o).returns[pd.Timestamp("2020-08-01", tz="UTC"):]
    return res, bh


if __name__ == "__main__":
    res, bh = main(sys.argv[1] if len(sys.argv) > 1 else "data")
    out = Path("research/results")
    out.mkdir(exist_ok=True)
    t = pd.DataFrame({k: s for k, s, *_ in res}).T.sort_values("sharpe", ascending=False)
    t.round(4).to_csv(out / "slow_trend.csv")
    pd.DataFrame({k: r for k, _, r, _ in res}).to_parquet(out / "slow_trend_daily.parquet")
    print(t.round(2).to_string())
    print("BTC buy and hold", engine.stats(bh))
    wf, picks = validate.walk_forward({k: r for k, _, r, _ in res})
    print("walk-forward pick-the-best:", engine.stats(wf), picks)
