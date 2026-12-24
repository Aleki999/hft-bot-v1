"""Study 5: the same rules on contracts Interactive Brokers offers.

    python research/venue_check.py data        # writes research/results/venue.json

The rules, speeds and sizing are unchanged; only the coins, fees and whole contracts differ. Every run is
listed. Prices and funding are Binance's, standing in for the listed contracts, most of which are newer
than the test. January 2025 onwards was already used by final_test.py, so here it is NOT unseen data.
Each period starts with a fresh account.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from hftbot import engine, validate, venue
from hftbot.data import load_hourly
from hftbot.strategy import Config, target

PERIODS = {"2020-08 to 2024-12": ("2020-08-01", "2025-01-01"), "2025-01 to 2026-11 (reused)": ("2025-01-01", "2026-12-01")}


def summary(r, start):
    x = engine.stats(r.returns[start:])
    x["sharpe_90pct_range"] = validate.bootstrap_sharpe(r.returns[start:])
    x["avg_exposure"] = float(r.gross[start:].mean())
    x["cost_per_year"] = float(r.cost[start:].sum() / x["days"] * 365)
    x["funding_per_year"] = float(r.funding[start:].sum() / x["days"] * 365)
    x["trades"] = int((r.weights[start:].diff().abs() > 1e-9).sum().sum()) if (r.weights % 1 == 0).all().all() else None
    return x


def main(root: Path) -> dict:
    h = load_hourly(root)
    out = {}
    for name, (a, b) in PERIODS.items():
        a, b = (pd.Timestamp(x, tz="UTC") for x in (a, b))
        past = {k: v[v.index < b] for k, v in h.items()}
        live = past["open"].index >= a - pd.Timedelta(hours=1)      # the decision before the first open

        def targets(contracts, **kw):
            cols = list(contracts)
            return target({k: v[cols] for k, v in past.items()}, Config(universes=(len(cols),), **kw))[live]

        full, two, both = target(past)[live], targets(venue.NANO), targets(venue.NANO, short=True)
        o, f, band = past["open"], past["funding"], Config().band
        res = {
            "original: 30 coins, Binance fees": engine.run(full, o, f, band=band),
            "BTC and ETH only, Binance fees": engine.run(two, o, f, band=band),
        }
        for eq in (10_000, 25_000, 100_000):
            res[f"IBKR nano, ${eq:,}"] = venue.run(two, o, f, venue.NANO, eq, band)
        res["IBKR nano, $10,000, double costs"] = venue.run(two, o, f, venue.NANO, 10_000, band, 2.0)
        res["IBKR nano, $10,000, long and short"] = venue.run(both, o, f, venue.NANO, 10_000, band)
        six = targets(venue.CME_MICRO)
        for eq in (25_000, 100_000):
            res[f"IBKR CME micro, 6 coins, ${eq:,}"] = venue.run(six, o, f, venue.CME_MICRO, eq, band)
        out[name] = {k: summary(r, a) for k, r in res.items()}
        btc = pd.DataFrame(1.0, full.index, ["BTCUSDT"])
        out[name]["BTC buy and hold"] = summary(engine.run(btc, o, f), a)
    return out


if __name__ == "__main__":
    res = main(Path(sys.argv[1]))
    Path("research/results/venue.json").write_text(json.dumps(res, indent=1, default=float))
    for p, rows in res.items():
        print(p)
        t = pd.DataFrame(rows).T
        print(t.drop(columns=["sharpe_90pct_range", "days"]).astype(float).round(4).to_string())
        print({k: v["sharpe_90pct_range"] for k, v in rows.items()})
