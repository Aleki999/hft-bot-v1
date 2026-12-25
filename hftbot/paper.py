"""Paper trader: the strategy on live prices of the nano perpetual futures, in whole contracts, with pretend money.

    python -m hftbot.paper --state state/paper.json             # one step; run hourly from cron
    python -m hftbot.paper --state state/paper.json --loop      # or keep it running
    python -m hftbot.paper --state state/paper.json --submit    # also mirror it in an IBKR *paper* account
    python -m hftbot.paper --check                              # which contracts that IBKR login can see

Prices come from Coinbase, whose US exchange lists the contracts, and need no account. `--prices ibkr` and
`--submit` need TWS or IB Gateway logged in to a paper account (`pip install -e ".[ibkr]"`). Orders can only
reach a paper account; see `hftbot/ibkr.py`.

The ledger is in US dollars. It assumes a fill at the last price plus one tick and all fees, and charges funding
at the current hourly rate when the price source gives one (Coinbase does, IBKR does not).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .risk import CircuitBreaker, Snapshot, apply
from .strategy import Config, target
from .venue import BOOK, Contract, rebalance


class PaperAccount:
    def __init__(self, path: Path, equity: float = 10_000.0, cfg: Config | None = None,
                 contracts: dict[str, Contract] = BOOK):
        self.path, self.contracts = Path(path), contracts
        self.cfg = cfg or Config(universes=(len(contracts),))
        self.breaker = CircuitBreaker(self.path.with_suffix(".LOCKED"))
        if self.path.exists():
            self.s = json.loads(self.path.read_text())
        else:
            self.s = dict(equity=equity, peak=equity, last=None, units={}, px={}, history=[])   # units = contracts

    def step(self, data: dict[str, pd.DataFrame], now: pd.Timestamp) -> dict:
        """One hourly decision. `data["feed_time"]`, if given, is when the oldest price feed last had a trade."""
        s, spec, close = self.s, self.contracts, data["close"]
        bar = close.index[-1]
        if s["last"] and bar <= pd.Timestamp(s["last"]):
            return {"action": "no new bar"}
        px = close.ffill().iloc[-1]
        pnl = sum(u * spec[k].size * (px[k] - s["px"][k]) for k, u in s["units"].items())
        if s["last"]:                                    # positive rate: longs pay
            hours = (bar - pd.Timestamp(s["last"])) / pd.Timedelta(hours=1)
            rate = data.get("funding_now", {})
            pnl -= sum(u * spec[k].size * px[k] * rate.get(k, 0.0) * hours for k, u in s["units"].items())
        s["equity"] += pnl
        s["peak"] = max(s["peak"], s["equity"])
        eq = s["equity"]

        def since(days):
            past = [e for t, e in s["history"] if pd.Timestamp(t) >= bar - pd.Timedelta(days=days)]
            return eq / past[0] - 1 if past else 0.0

        age = (now - data.get("feed_time", bar + pd.Timedelta(hours=1))).total_seconds()
        state, why = self.breaker.evaluate(Snapshot(since(1), since(7), eq / s["peak"] - 1, age))
        held = {k: u * spec[k].size * px[k] / eq for k, u in s["units"].items()}
        want = {k: float(v) for k, v in target(data, self.cfg).iloc[-1].fillna(0).items()}
        want = apply(state, want, held)
        units, trades = {}, {}
        for k, c in spec.items():
            old = s["units"].get(k, 0)
            new = rebalance(want.get(k, 0.0), old, eq, float(px[k]), c.size, self.cfg.band)
            if new != old:
                s["equity"] -= abs(new - old) * c.cost(float(px[k]))
                trades[c.symbol] = new - old
            if new:
                units[k] = new
        s["units"] = units
        s["px"] = {k: float(px[k]) for k in s["units"]}
        s["last"] = str(bar)
        s["history"] = [x for x in s["history"] if pd.Timestamp(x[0]) >= bar - pd.Timedelta(days=8)] + [[str(bar), s["equity"]]]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s))
        tmp.replace(self.path)
        rec = dict(bar=str(bar), equity=round(s["equity"], 2), state=state.value, why=why, trades=trades,
                   held={spec[k].symbol: n for k, n in units.items()})
        with self.path.with_suffix(".log.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def main() -> None:
    from . import coinbase
    from .ibkr import PaperBroker

    p = argparse.ArgumentParser(description="Paper-trade the trend strategy on live prices")
    p.add_argument("--state", type=Path, default=Path("state/paper.json"))
    p.add_argument("--equity", type=float, default=10_000, help="pretend US dollars to start with")
    p.add_argument("--prices", choices=["coinbase", "ibkr"], default="coinbase")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=4002, help="4002 = IB Gateway paper, 7497 = TWS paper")
    p.add_argument("--submit", action="store_true", help="also place the trades in the IBKR paper account")
    p.add_argument("--check", action="store_true", help="list which contracts IBKR shows this login, then stop")
    p.add_argument("--loop", action="store_true")
    a = p.parse_args()
    acct = PaperAccount(a.state, a.equity)
    if a.check:
        with PaperBroker(a.host, a.port, acct.contracts) as broker:
            for k, c in acct.contracts.items():
                print(f"{k.removesuffix('USDT'):9} {c.symbol:4} {broker.missing.get(k, 'listed')}")
        return
    while True:
        try:
            now = pd.Timestamp.now(tz="UTC")
            if a.prices == "coinbase":
                prices = coinbase.fetch(acct.contracts, now)
            if a.prices == "ibkr" or a.submit:
                with PaperBroker(a.host, a.port, acct.contracts, readonly=not a.submit) as broker:
                    if a.prices == "ibkr":
                        prices = broker.fetch(now)
                    rec = acct.step(prices, now)
                    if a.submit:
                        rec["broker"] = broker.sync(acct.s["units"], prices["close"].iloc[-1].to_dict())
            else:
                rec = acct.step(prices, now)
            print(json.dumps(rec), flush=True)
        except Exception as e:
            if not a.loop:
                raise
            print(f"step failed, will retry next hour: {e!r}", flush=True)
        if not a.loop:
            break
        time.sleep(3600 - time.time() % 3600 + 20)


if __name__ == "__main__":
    main()
