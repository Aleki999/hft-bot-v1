"""Study 8: should the bot trade more coins?

    python research/more_coins.py data fetch     # Binance history for the extra coins, and Coinbase's contract prices
    python research/more_coins.py data           # writes research/results/more_coins.json

Fixed before the first run. Candidates are all 20 crypto perpetuals on IBKR's commission page. Four books:

    current       BTC and ETH
    four          plus SOL and XRP
    affordable    every contract that costs under 30 bps a side at today's price and trades over $1 million a day
    all           all 20

No coin is ever chosen or dropped for its past result. A wider book is adopted only if it beats the current one on
both Sharpe and worst fall, at normal and at double costs, on 2020-2024 and on the contracts' own prices.

Known flattery: today's list holds coins that did well enough to get a future. On the contracts' own prices a coin
joins only once its contract exists, which removes most of that.
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from hftbot import coinbase, data, engine, venue
from hftbot.strategy import WARMUP_HOURS, Config, target

H = pd.Timedelta(hours=1)
FIELDS = ("open", "close", "quote_volume", "funding")


def fetch(root: Path) -> None:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    old = data.load_hourly(root)
    extra = [s for s in venue.PERPS if s not in old["close"]]
    with httpx.Client(timeout=60) as c, ThreadPoolExecutor(12) as ex:
        keys = [k for s in extra for d in (f"klines/{s}/1h/", f"fundingRate/{s}/") for k in data._list(c, data.UM + d)]

        def one(k):
            body = data._get(c, k)
            if not data.matches(body, data._get(c, k + ".CHECKSUM").decode()):
                raise ValueError(f"{k} does not match its checksum")
            return k, body

        rows = {f: {s: [] for s in extra} for f in FIELDS}
        for k, body in ex.map(one, keys):
            s = k.split("/")[-3] if "/klines/" in k else k.split("/")[-2]
            if "/klines/" in k:
                d = data._klines((io.BytesIO(body), s)).set_index("ts")
                for f in FIELDS[:3]:
                    rows[f][s].append(d[f])
            else:
                d = data._read(io.BytesIO(body), ["calc_time", "funding_interval_hours", "last_funding_rate"])
                ts = pd.to_datetime(d["calc_time"], unit="ms", utc=True).dt.round("h")
                rows["funding"][s].append(pd.Series(d["last_funding_rate"].to_numpy(float), ts))
        for f in FIELDS:
            x = pd.DataFrame({s: pd.concat(v).groupby(level=0).last() for s, v in rows[f].items()})
            mine = [s for s in venue.PERPS if s in old["close"]]
            x = old[f][mine].join(x.reindex(old[f].index))[list(venue.PERPS)]
            x.to_parquet(root / f"panel/perps_{f}.parquet")
        real, spread = {}, {}
        for s, spec in venue.PERPS.items():
            p = coinbase.PRODUCTS[spec.symbol]
            q = coinbase.quote(c, p)
            if not np.isclose(q["size"], spec.size):
                raise ValueError(f"{spec.symbol}: size {q['size']}")
            spread[s] = {"spread_ticks": (q["ask"] - q["bid"]) / spec.tick, "funding_a_year": q["funding"] * 24 * 365}
            real[s] = coinbase.candles(c, p, coinbase.LISTED, now)
    for f in ("open", "close", "volume"):
        pd.DataFrame({s: d[f] for s, d in real.items()}).to_parquet(root / f"panel/contracts_{f}.parquet")
    (root / "panel/contracts_quotes.json").write_text(json.dumps(spread))


def costs(contracts, price, dollar_volume, quotes) -> dict:
    """What one side costs at today's price: fees plus the slippage in venue.PERPS."""
    out = {}
    for s, c in contracts.items():
        bps = c.cost(price[s]) / (c.size * price[s]) * 1e4
        out[s] = {"symbol": c.symbol, "contract_usd": c.size * price[s], "bps_a_side": bps, "usd_a_day": dollar_volume[s],
                  "affordable": bool(bps < 30 and dollar_volume[s] > 1e6), **quotes[s]}
    return out


def weights(h, cols, start, end):
    w = target({k: v.loc[v.index < end, cols] for k, v in h.items()}, Config(universes=(len(cols),)))
    return w[w.index >= start - H]


def book(h, w, equity=10_000, mult=1.0):
    return venue.run(w, h["open"], h["funding"], {s: venue.PERPS[s] for s in w}, equity, Config().band, mult)


def spliced(h, op, cl):
    """Contract prices from each listing onwards; before it, Binance prices scaled to join, for the rules only."""
    ix = pd.date_range(coinbase.LISTED - WARMUP_HOURS * H, cl.index[-1], freq="1h")
    o, c = op.reindex(ix), cl.reindex(ix).ffill()
    bo, bc = h["open"].reindex(ix), h["close"].reindex(ix)
    vol = c * 0 + 1.0                              # a coin is eligible from the first month after its listing
    vol[list(venue.NANO)] = 1.0                    # the two current ones from the start
    for s in c:
        first = o[s].first_valid_index()
        k = o[s][first] / bo[s][first]
        before = ix < first
        o.loc[before, s], c.loc[before, s] = bo.loc[before, s] * k, bc.loc[before, s] * k
    o = o.fillna(c.shift())
    return {"open": o, "close": c, "quote_volume": vol, "funding": h["funding"].reindex(ix).fillna(0.0)}


def difference_range(a, b, n=4000, block=20):
    rng = np.random.default_rng(0)
    st = rng.integers(0, len(a), (n, len(a) // block + 1))
    ix = (st[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(a)] % len(a)
    s = lambda x: x.mean(-1) / x.std(-1) * 365**0.5  # noqa: E731
    d = s(a.to_numpy()[ix]) - s(b.to_numpy()[ix])
    return [float(np.quantile(d, q)) for q in (0.05, 0.95)]


def main(root: Path) -> dict:
    h = {f: pd.read_parquet(root / f"panel/perps_{f}.parquet") for f in FIELDS}
    h["funding"] = h["funding"].fillna(0.0)
    h["quote_volume"] = h["close"].notna().astype(float).where(h["close"].notna())
    op, cl, vol = (pd.read_parquet(root / f"panel/contracts_{f}.parquet") for f in ("open", "close", "volume"))
    quotes = json.loads((root / "panel/contracts_quotes.json").read_text())
    size = pd.Series({s: c.size for s, c in venue.PERPS.items()})
    usd = (vol * cl * size).resample("1D").sum().iloc[-31:-1].mean()
    table = costs(venue.PERPS, cl.ffill().iloc[-1], usd, quotes)
    real = spliced(h, op, cl)
    books = {"current": list(venue.NANO), "four": [*venue.NANO, "SOLUSDT", "XRPUSDT"],
             "affordable": [s for s in venue.PERPS if table[s]["affordable"]], "all": list(venue.PERPS)}
    T = lambda x: pd.Timestamp(x, tz="UTC")  # noqa: E731
    periods = {"2020-08 to 2024-12": (h, T("2020-08-01"), T("2025-01-01")),
               "2025-01 to 2026-11": (h, T("2025-01-01"), T("2026-12-01")),
               "contract prices, 2025-07-21 to today": (real, coinbase.LISTED, cl.index[-1] + H)}
    out = {"contracts": table, "books": books, "results": {}, "by_coin": {}}
    for name, (x, a, b) in periods.items():
        res, base = {}, None
        for k, cols in books.items():
            row, w = {}, weights(x, cols, a, b)
            for tag, eq, m in (("", 10_000, 1.0), (" double costs", 10_000, 2.0), (" $50,000", 50_000, 1.0)):
                r = book(x, w, eq, m)
                st = engine.stats(r.returns[a:])
                row[tag.strip() or "normal"] = {**{q: st[q] for q in ("total", "cagr", "sharpe", "max_dd", "vol")},
                                                "exposure": float(r.gross[a:].mean()), "cost_a_year": float(r.cost[a:].sum() / st["days"] * 365)}
                if not tag:
                    d = engine.daily(r.returns[a:])
            if base is None:
                base = d
            else:
                row["sharpe_vs_current"] = difference_range(d, base)
            res[k] = row
        out["results"][name] = res
        w = weights(x, books["affordable"], a, b)
        for s in w:                                                        # same decisions, one coin alone or left out
            alone = engine.stats(book(x, w * (w.columns == s)).returns[a:])
            rest = engine.stats(book(x, w * (w.columns != s)).returns[a:])
            out["by_coin"].setdefault(s, {})[name] = {"alone": alone["total"], "sharpe_without": rest["sharpe"], "total_without": rest["total"]}
    ps = [p for p in periods if p != "2025-01 to 2026-11"]
    for k in list(books)[1:]:
        out["results"].setdefault("adopt", {})[k] = all(
            out["results"][p][k][c][m] > out["results"][p]["current"][c][m]
            for p in ps for c in ("normal", "double costs") for m in ("sharpe", "max_dd"))
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "fetch" in sys.argv:
        fetch(root)
        sys.exit()
    res = main(root)
    Path("research/results/more_coins.json").write_text(json.dumps(res, indent=1, default=float))
    print(pd.DataFrame(res["contracts"]).T.to_string())
    print(res["books"], res["results"].get("adopt"))
    for p, r in res["results"].items():
        if p != "adopt":
            print(p)
            print(pd.DataFrame({(k, t): v for k, x in r.items() for t, v in x.items() if isinstance(v, dict)}).T.round(4).to_string())
            print({k: np.round(x["sharpe_vs_current"], 2) for k, x in r.items() if "sharpe_vs_current" in x})
    print(pd.DataFrame({s: {(p[:9], k): v for p, x in d.items() for k, v in x.items()} for s, d in res["by_coin"].items()}).T.round(3).to_string())
