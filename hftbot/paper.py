"""Paper trader: runs the strategy on live public prices with pretend money.

    python -m hftbot.paper --state state/paper.json          # one step; run hourly from cron
    python -m hftbot.paper --state state/paper.json --loop   # or keep it running

There is no order code in this repository. Prices come from Binance's public futures API, which is
blocked in some regions.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .engine import cost_bps
from .risk import CircuitBreaker, Snapshot, apply
from .strategy import WARMUP_HOURS, Config, target

API = "https://fapi.binance.com/fapi/v1"
COINS = ("ADA ALGO ATOM BAT BCH BNB BTC COMP DASH ETC ETH IOST IOTA KNC LINK LTC NEO ONT QTUM THETA TRX VET "
         "XLM XMR XRP XTZ ZEC ZIL ZRX").split()


def fetch(symbols, now: pd.Timestamp, hours: int = WARMUP_HOURS) -> dict[str, pd.DataFrame]:
    """Closed hourly bars only: the bar still forming is dropped."""
    import httpx

    close, vol, fund = {}, {}, {}
    with httpx.Client(timeout=20) as c:
        for s in symbols:
            rows, start = [], int((now - pd.Timedelta(hours=hours)).timestamp() * 1000)
            while True:
                r = c.get(f"{API}/klines", params=dict(symbol=s, interval="1h", startTime=start, limit=1500))
                r.raise_for_status()
                got = r.json()
                rows += got
                if len(got) < 1500:
                    break
                start = got[-1][0] + 1
            rows = [x for x in rows if x[6] < now.timestamp() * 1000]
            ix = pd.to_datetime([x[0] for x in rows], unit="ms", utc=True)
            close[s] = pd.Series([float(x[4]) for x in rows], ix)
            vol[s] = pd.Series([float(x[7]) for x in rows], ix)
            r = c.get(f"{API}/fundingRate", params=dict(symbol=s, limit=100))
            r.raise_for_status()
            fund[s] = pd.Series({pd.Timestamp(x["fundingTime"], unit="ms", tz="UTC").round("h"): float(x["fundingRate"]) for x in r.json()})
    return {"close": pd.DataFrame(close).asfreq("1h"), "quote_volume": pd.DataFrame(vol).asfreq("1h"),
            "funding": pd.DataFrame(fund)}


class PaperAccount:
    def __init__(self, path: Path, equity: float = 10_000.0, cfg: Config = Config()):
        self.path, self.cfg = Path(path), cfg
        self.breaker = CircuitBreaker(self.path.with_suffix(".LOCKED"))
        if self.path.exists():
            self.s = json.loads(self.path.read_text())
        else:
            self.s = dict(equity=equity, peak=equity, last=None, units={}, px={}, history=[])

    def step(self, data: dict[str, pd.DataFrame], now: pd.Timestamp) -> dict:
        s, close = self.s, data["close"]
        bar = close.index[-1]
        if s["last"] and bar <= pd.Timestamp(s["last"]):
            return {"action": "no new bar"}
        px = close.ffill().iloc[-1]
        pnl = sum(u * (px[k] - s["px"][k]) for k, u in s["units"].items())
        if s["last"]:                                    # funding that fell due while we held
            f = data["funding"]
            due = f[(f.index > pd.Timestamp(s["last"]) + pd.Timedelta(hours=1)) & (f.index <= bar + pd.Timedelta(hours=1))]
            pnl -= sum(u * px[k] * float(due[k].fillna(0).sum()) for k, u in s["units"].items() if k in due)
        s["equity"] += pnl
        s["peak"] = max(s["peak"], s["equity"])
        eq = s["equity"]

        def since(days):
            past = [e for t, e in s["history"] if pd.Timestamp(t) >= bar - pd.Timedelta(days=days)]
            return eq / past[0] - 1 if past else 0.0

        age = (now - (bar + pd.Timedelta(hours=1))).total_seconds()
        state, why = self.breaker.evaluate(Snapshot(since(1), since(7), eq / s["peak"] - 1, age))
        held = {k: u * px[k] / eq for k, u in s["units"].items()}
        want = {k: float(v) for k, v in target(data, self.cfg).iloc[-1].fillna(0).items()}
        want = apply(state, want, held)
        costs, trades = dict(zip(close.columns, cost_bps(close.columns) / 1e4)), {}
        for k in set(want) | set(held):
            w, h = want.get(k, 0.0), held.get(k, 0.0)
            if abs(w - h) > self.cfg.band or (w == 0 and h != 0):
                s["equity"] -= abs(w - h) * eq * costs[k]
                trades[k] = round(w - h, 4)
                held[k] = w
        s["units"] = {k: w * eq / px[k] for k, w in held.items() if w}
        s["px"] = {k: float(px[k]) for k in s["units"]}
        s["last"] = str(bar)
        s["history"] = [x for x in s["history"] if pd.Timestamp(x[0]) >= bar - pd.Timedelta(days=8)] + [[str(bar), s["equity"]]]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s))
        tmp.replace(self.path)
        rec = dict(bar=str(bar), equity=round(s["equity"], 2), state=state.value, why=why, trades=trades,
                   held={k: round(v, 4) for k, v in held.items() if v})
        with self.path.with_suffix(".log.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-trade the trend strategy on live prices")
    p.add_argument("--state", type=Path, default=Path("state/paper.json"))
    p.add_argument("--equity", type=float, default=10_000)
    p.add_argument("--loop", action="store_true")
    a = p.parse_args()
    acct = PaperAccount(a.state, a.equity)
    while True:
        now = pd.Timestamp.now(tz="UTC")
        try:
            print(json.dumps(acct.step(fetch([c + "USDT" for c in COINS], now), now)), flush=True)
        except Exception as e:
            if not a.loop:
                raise
            print(f"step failed, will retry next hour: {e!r}", flush=True)
        if not a.loop:
            break
        time.sleep(3600 - time.time() % 3600 + 20)


if __name__ == "__main__":
    main()
