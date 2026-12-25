"""Public prices for the nano perpetual futures, from Coinbase, whose US exchange lists them. No account or key.

These are the same contracts Interactive Brokers trades (BIP and ETP), so the paper trader can run on them
without a broker login. Endpoints as documented in https://github.com/coinbase/coinbase-advanced-py.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd

from .ibkr import tidy
from .strategy import WARMUP_HOURS
from .venue import PERPS, Contract

API = "https://api.coinbase.com/api/v3/brokerage/market"
PRODUCTS = {c.symbol: f"{c.symbol}-20DEC30-CDE" for c in PERPS.values()}
LISTED = pd.Timestamp("2025-07-21", tz="UTC")
PAGE = 300                                       # hours per request; the limit is 350


def _get(c: httpx.Client, path: str, tries: int = 5, **params) -> dict:
    for i in range(tries):
        try:
            r = c.get(API + path, params=params)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r.json()
        except httpx.TransportError:
            pass
        time.sleep(2**i / 2)
    raise ConnectionError(f"Coinbase did not answer: {path}")


def candles(c: httpx.Client, product: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly open, high, low, close and volume (contracts), by bar open time. Hours without a trade are missing."""
    out, t = {}, start.floor("h")
    while t < end:
        stop = min(t + pd.Timedelta(hours=PAGE - 1), end)
        for x in _get(c, f"/products/{product}/candles", start=int(t.timestamp()), end=int(stop.timestamp()),
                      granularity="ONE_HOUR")["candles"]:
            out[pd.Timestamp(int(x["start"]), unit="s", tz="UTC")] = [float(x[k]) for k in ("open", "high", "low", "close", "volume")]
        t += pd.Timedelta(hours=PAGE)
    return pd.DataFrame.from_dict(out, orient="index", columns=["open", "high", "low", "close", "volume"]).sort_index()


def quote(c: httpx.Client, product: str) -> dict:
    """Contract size, best bid and ask, and the funding rate for the current hour (positive: longs pay)."""
    d = _get(c, f"/products/{product}")["future_product_details"]
    b = _get(c, "/product_book", product_id=product, limit=1)["pricebook"]
    return {"size": float(d["contract_size"]), "funding": float(d["funding_rate"] or 0.0),
            "bid": float(b["bids"][0]["price"]), "ask": float(b["asks"][0]["price"])}


def fetch(contracts: dict[str, Contract], now: pd.Timestamp) -> dict:
    """What PaperAccount.step needs, for live prices."""
    def one(spec: Contract):
        q = quote(c, PRODUCTS[spec.symbol])
        if abs(q["size"] / spec.size - 1) > 1e-9:
            raise ValueError(f"{spec.symbol} is {q['size']} coins per contract, expected {spec.size}")
        return q["funding"], candles(c, PRODUCTS[spec.symbol], now - pd.Timedelta(hours=WARMUP_HOURS), now)["close"]

    with httpx.Client(timeout=20) as c, ThreadPoolExecutor(4) as ex:
        got = dict(zip(contracts, ex.map(one, contracts.values())))
    return {**tidy({k: b for k, (_, b) in got.items()}, now), "funding_now": {k: f for k, (f, _) in got.items()}}
