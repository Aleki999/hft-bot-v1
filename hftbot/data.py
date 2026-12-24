"""Binance public archive (data.binance.vision) -> tidy panels.

Everything here is free and needs no key. `download` fetches the monthly zips; `build` turns them
into parquet panels. The coin universe is every USDT perpetual that already had data in June 2020,
so a coin that later died (EOS) stays in: picking today's survivors would flatter a backtest.
"""
from __future__ import annotations

import argparse
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
UNIVERSE_MONTH = "2020-06"
FAST_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
UM = "data/futures/um/monthly/"
OPT = "data/option/daily/"


# -- download ------------------------------------------------------------------------------------
def _list(client, prefix: str, folders: bool = False) -> list[str]:
    out, marker = [], ""
    while True:
        t = client.get(BUCKET, params=dict(delimiter="/", prefix=prefix, marker=marker)).text
        pat = r"<CommonPrefixes><Prefix>([^<]*)" if folders else r"<Key>([^<]*\.zip)</Key>"
        out += re.findall(pat, t)
        if "<IsTruncated>true" not in t:
            return out
        marker = re.findall(r"<NextMarker>([^<]*)", t)[0]


def download(root: Path) -> None:
    import httpx

    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60) as c, ThreadPoolExecutor(16) as ex:
        syms = [p.split("/")[-2] for p in _list(c, UM + "klines/", folders=True)]
        syms = [s for s in syms if s.endswith("USDT") and "_" not in s]
        listing = dict(zip(syms, ex.map(lambda s: _list(c, f"{UM}klines/{s}/1h/"), syms)))
        uni = [s for s, k in listing.items() if any(f"-{UNIVERSE_MONTH}.zip" in x for x in k)]
        keys = [k for s in uni for k in listing[s]]
        for f in ex.map(lambda s: _list(c, f"{UM}fundingRate/{s}/"), uni):
            keys += f
        for s in FAST_SYMBOLS:
            keys += _list(c, f"{UM}klines/{s}/1m/")
        for s in ("BTC", "ETH"):
            keys += _list(c, f"{OPT}EOHSummary/{s}USDT/") + _list(c, f"{OPT}BVOLIndex/{s}BVOLUSDT/")

        def get(key: str) -> None:
            f = raw / key.split("/", 1)[1].replace("/", "_")
            if f.exists():
                return
            r = c.get(FILES + key)
            r.raise_for_status()
            tmp = f.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(f)

        print(f"{len(uni)} coins, {len(keys)} files")
        list(ex.map(get, keys))


# -- parsing -------------------------------------------------------------------------------------
KCOLS = ["ts", "open", "high", "low", "close", "volume", "close_ts", "quote_volume", "trades",
         "taker_buy", "taker_buy_quote", "x"]


def _read(path: Path, cols: list[str] | None) -> pd.DataFrame:
    """Archive files have a header in some months and none in others."""
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        first = f.readline().decode()
    has_header = not first.split(",")[0].strip().isdigit()
    return pd.read_csv(path, header=0 if has_header else None,
                       names=cols if cols and not has_header else None)


def _klines(args) -> pd.DataFrame:
    path, sym = args
    d = _read(path, KCOLS)
    d.columns = KCOLS[: d.shape[1]]
    ts = d["ts"].astype("int64")
    ts = np.where(ts > 10**14, ts // 1000, ts)  # some files are in microseconds
    d["ts"] = pd.to_datetime(ts, unit="ms", utc=True)
    d["sym"] = sym
    return d[["ts", "sym", "open", "high", "low", "close", "quote_volume", "taker_buy_quote"]]


def build(root: Path) -> None:
    raw, out = root / "raw", root / "panel"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as ex:
        for iv in ("1h", "1m"):
            files = sorted(raw.glob(f"futures_um_monthly_klines_*_{iv}_*.zip"))
            jobs = [(f, f.name.split("_")[4]) for f in files]
            d = pd.concat(ex.map(_klines, jobs, chunksize=16))
            d = d.drop_duplicates(["ts", "sym"]).sort_values(["sym", "ts"]).reset_index(drop=True)
            d.to_parquet(out / f"klines_{iv}.parquet")
            print(iv, d.shape, d.ts.min(), d.ts.max())
    fund = []
    for f in sorted(raw.glob("futures_um_monthly_fundingRate_*.zip")):
        d = _read(f, ["calc_time", "funding_interval_hours", "last_funding_rate"])
        d = d.rename(columns={"calc_time": "ts", "last_funding_rate": "rate"})[["ts", "rate"]]
        d["ts"] = pd.to_datetime(d["ts"], unit="ms", utc=True).dt.round("h")
        d["sym"] = f.name.split("_")[4]
        fund.append(d)
    pd.concat(fund).drop_duplicates(["ts", "sym"]).to_parquet(out / "funding.parquet")
    for coin in ("BTC", "ETH"):
        files = sorted(raw.glob(f"option_daily_EOHSummary_{coin}USDT_*.zip"))
        d = pd.concat([_read(f, None) for f in files])
        d["ts"] = pd.to_datetime(d["date"].astype(str), utc=True) + pd.to_timedelta(d["hour"].astype(int), unit="h")
        d["expiry"] = pd.to_datetime(d["symbol"].str.split("-").str[1], format="%y%m%d", utc=True) + pd.Timedelta(hours=8)
        d["k"] = d["symbol"].str.split("-").str[2].astype(float)
        num = ["best_bid_price", "best_ask_price", "best_bid_qty", "best_ask_qty", "mark_price", "mark_iv", "delta", "gamma", "vega", "theta"]
        d[num] = d[num].apply(pd.to_numeric, errors="coerce")
        d[["ts", "symbol", "type", "k", "expiry", *num]].drop_duplicates(["ts", "symbol"]).to_parquet(out / f"options_{coin}.parquet")
        files = sorted(raw.glob(f"option_daily_BVOLIndex_{coin}BVOLUSDT_*.zip"))
        frames = []
        for f in files:
            v = _read(f, None).rename(columns={"calc_time": "ts", "index_value": "iv"})
            v["ts"] = pd.to_datetime(v["ts"], unit="ms", utc=True)
            frames.append(v.set_index("ts")["iv"].astype(float).resample("1h").last())
        pd.concat(frames).to_frame().to_parquet(out / f"bvol_{coin}.parquet")


# -- loading -------------------------------------------------------------------------------------
def load_hourly(root: Path) -> dict[str, pd.DataFrame]:
    """Wide hourly frames (rows = bar open time, columns = coin). funding = rate paid at that hour."""
    d = pd.read_parquet(root / "panel/klines_1h.parquet")
    out = {c: d.pivot(index="ts", columns="sym", values=c) for c in ("open", "high", "low", "close", "quote_volume")}
    idx = pd.date_range(out["open"].index[0], out["open"].index[-1], freq="1h")
    out = {k: v.reindex(idx) for k, v in out.items()}
    f = pd.read_parquet(root / "panel/funding.parquet").pivot(index="ts", columns="sym", values="rate")
    out["funding"] = f.reindex(index=idx, columns=out["open"].columns).fillna(0.0)
    return out


def load_minute(root: Path, sym: str) -> pd.DataFrame:
    d = pd.read_parquet(root / "panel/klines_1m.parquet", filters=[("sym", "==", sym)])
    return d.drop(columns="sym").set_index("ts").asfreq("1min").ffill()


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch the free Binance archive and build the panels")
    p.add_argument("step", choices=["download", "build", "all"])
    p.add_argument("--root", type=Path, default=Path("data"))
    a = p.parse_args()
    if a.step in ("download", "all"):
        download(a.root)
    if a.step in ("build", "all"):
        build(a.root)


if __name__ == "__main__":
    main()
