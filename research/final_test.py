"""Study 4: the exam on development data, then one look at the locked period (2025-01 to 2026-11).

    python research/final_test.py data            # development only
    python research/final_test.py data --locked   # writes research/results/locked.json, once

The primary strategy and its three controls were fixed and committed before the locked run.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from hftbot import engine, validate
from hftbot.data import load_hourly
from hftbot.strategy import Config, target

VARIANTS = {
    "PRIMARY long-only, gated": Config(),
    "control: long-only, no gate": Config(gate=False),
    "control: long and short, gated": Config(short=True),
    "control: long and short, no gate": Config(short=True, gate=False),
}
DEV_START = pd.Timestamp("2020-08-01", tz="UTC")
OUT = Path("research/results")


def evaluate(h, start, end, trials):
    h = {k: v[v.index < end] for k, v in h.items()}
    o = h["open"][["BTCUSDT"]]
    bench = engine.run(pd.DataFrame(1.0, o.index, o.columns), o, h["funding"]).returns[start:]
    res = {"BTC buy and hold (perp, funding paid)": engine.stats(bench)}
    series = {}
    for name, cfg in VARIANTS.items():
        w = target(h, cfg)
        r1 = engine.run(w, h["open"], h["funding"], band=cfg.band)
        r2 = engine.run(w, h["open"], h["funding"], band=cfg.band, cost_mult=2.0)
        r = r1.returns[start:]
        x = validate.exam(r, r2.returns[start:], bench, trials)
        x["sharpe_90pct_range"] = validate.bootstrap_sharpe(r)
        x["turnover_per_day"] = float(r1.turnover[start:].sum() / x["days"])
        x["avg_gross"] = float(r1.gross[start:].mean())
        x["cost_total"], x["funding_total"] = float(r1.cost[start:].sum()), float(r1.funding[start:].sum())
        d = engine.daily(r)
        x["by_year"] = {str(y): round(float((1 + g).prod() - 1), 4) for y, g in d.groupby(d.index.year)}
        x["corr_to_btc"] = float(d.corr(engine.daily(bench)))
        res[name], series[name] = x, d
    series["BTC"] = engine.daily(bench)
    return res, pd.DataFrame(series)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    trials = pd.read_csv(OUT / "slow_trend.csv", index_col=0)["sharpe"].tolist()
    h = load_hourly(root)
    if "--locked" in sys.argv:
        f = OUT / "locked.json"
        if f.exists():
            sys.exit("The locked period has already been used; see " + str(f))
        res, d = evaluate(h, validate.LOCK, h["open"].index[-1] + pd.Timedelta(hours=1), trials)
        d.to_csv(OUT / "locked_daily.csv")
    else:
        f = OUT / "development.json"
        res, d = evaluate(h, DEV_START, validate.LOCK, trials)
        d.to_csv(OUT / "development_daily.csv")
    f.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
