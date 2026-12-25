"""Interactive Brokers connection for the paper trader. Paper accounts only, checked three ways.

It refuses any port but the two paper ones, any login that includes an account id not starting with "D"
(IBKR's paper prefix), and sending orders on a read-only connection. There is no live-trading switch.
"""
from __future__ import annotations

import math

import pandas as pd

from .strategy import WARMUP_HOURS
from .venue import Contract

PAPER_PORTS = {4002, 7497}          # IB Gateway, TWS


class NotPaper(RuntimeError):
    pass


def check_port(port: int) -> None:
    if port not in PAPER_PORTS:
        raise NotPaper(f"port {port} is not a paper port {sorted(PAPER_PORTS)}")


def check_accounts(accounts: list[str]) -> str:
    if not accounts or any(not a.upper().startswith("D") for a in accounts):
        raise NotPaper("this login is not limited to a paper account")
    if len(accounts) > 1:
        raise NotPaper("more than one paper account; log in to a single one")
    return accounts[0]


def pick(details: list, spec: Contract):
    """The listed contract to trade: right size, US dollars, one exchange, furthest expiry.

    The perpetual-style contracts carry a far-off expiry date, so the furthest one is the perpetual.
    """
    good = [d.contract for d in details
            if d.contract.symbol == spec.symbol and d.contract.currency == "USD"
            and math.isclose(float(d.contract.multiplier or 0), spec.size)]
    if not good:
        raise LookupError(f"IBKR lists no USD {spec.symbol} future of {spec.size} coins")
    if len({c.exchange for c in good}) > 1:
        raise LookupError(f"{spec.symbol} is listed on several exchanges: {sorted({c.exchange for c in good})}")
    return max(good, key=lambda c: c.lastTradeDateOrContractMonth)


def tidy(bars: dict[str, pd.Series], now: pd.Timestamp) -> dict:
    """Closed hourly bars on one clock. Hours without a trade repeat the last price; the feed's age is kept."""
    hour = pd.Timedelta(hours=1)
    bars = {k: b[b.index + hour <= now] for k, b in bars.items()}
    if any(b.empty for b in bars.values()):
        raise LookupError("no price history from IBKR; is the market data subscription active?")
    first = max(b.index[0] for b in bars.values())
    last = max(b.index[-1] for b in bars.values())
    if last - first < pd.Timedelta(hours=WARMUP_HOURS) * 0.95:
        raise LookupError(f"only {(last - first).days} days of prices; the rules need {WARMUP_HOURS // 24}")
    close = pd.DataFrame(bars).reindex(pd.date_range(first, last, freq="1h")).ffill()
    # every contract is always eligible, so volume only has to be equal and positive
    return {"close": close, "quote_volume": close * 0 + 1.0, "feed_time": min(b.index[-1] for b in bars.values()) + hour}


class PaperBroker:
    def __init__(self, host: str, port: int, contracts: dict[str, Contract], readonly: bool = True,
                 client_id: int = 17, ib=None):
        check_port(port)
        if ib is None:
            from ib_async import IB
            ib = IB()
        self.ib, self.specs, self.readonly = ib, contracts, readonly
        self.args = dict(host=host, port=port, clientId=client_id, timeout=20, readonly=readonly)

    def __enter__(self) -> PaperBroker:
        from ib_async import Contract as IBContract

        self.ib.connect(**self.args)
        try:
            self.account = check_accounts(self.ib.managedAccounts())
            self.listed, self.missing = {}, {}
            for k, c in self.specs.items():
                try:
                    self.listed[k] = pick(self.ib.reqContractDetails(
                        IBContract(secType="FUT", symbol=c.symbol, currency="USD")), c)
                except LookupError as e:                 # the other coins can still trade
                    self.missing[k] = str(e)
            if not self.listed:
                raise LookupError(f"IBKR lists none of the contracts: {self.missing}")
        except BaseException:
            self.ib.disconnect()
            raise
        return self

    def __exit__(self, *_) -> None:
        self.ib.disconnect()

    def fetch(self, now: pd.Timestamp) -> dict:
        """Hourly trade prices for the warm-up window, asked for a month at a time."""
        if self.missing:
            raise LookupError(f"no IBKR prices for {self.missing}; use --prices coinbase")
        out = {}
        for k, c in self.listed.items():
            got = {}
            for i in range(math.ceil(WARMUP_HOURS / 24 / 30)):
                end = now - pd.Timedelta(days=30 * i)
                for b in self.ib.reqHistoricalData(c, end.to_pydatetime(), "31 D", "1 hour", "TRADES",
                                                   useRTH=False, formatDate=2):
                    got[pd.Timestamp(b.date).tz_convert("UTC")] = float(b.close)
            out[k] = pd.Series(got, dtype=float).sort_index()
        return tidy(out, now)

    def sync(self, want: dict[str, int], last: dict[str, float], wait_s: float = 60) -> dict:
        """Trade the paper account to the ledger's contracts with limit orders 10 ticks through the last price.

        Whatever hasn't filled in a minute is cancelled and tried again next hour.
        """
        from ib_async import LimitOrder

        if self.readonly:
            raise NotPaper("read-only connection: not sending orders")
        check_accounts(self.ib.managedAccounts())
        held = self._held()
        trades = []
        for k, c in self.listed.items():
            n = want.get(k, 0) - held[k]
            if n:
                tick = self.specs[k].tick
                limit = round(last[k] / tick + (10 if n > 0 else -10)) * tick
                o = LimitOrder("BUY" if n > 0 else "SELL", abs(n), round(limit, 8), tif="DAY", outsideRth=True,
                               account=self.account)
                trades.append(self.ib.placeOrder(c, o))
        for _ in range(int(wait_s)):
            if all(t.isDone() for t in trades):
                break
            self.ib.sleep(1)
        for t in trades:
            if not t.isDone():
                self.ib.cancelOrder(t.order)
        if trades:
            self.ib.sleep(1)
        now = self._held()
        out = {self.specs[k].symbol: dict(held=now[k], wanted=want.get(k, 0)) for k in self.listed if now[k] or want.get(k)}
        return out | {self.specs[k].symbol: "not listed by IBKR" for k in self.missing if want.get(k)}

    def _held(self) -> dict[str, int]:
        by_id = {p.contract.conId: int(p.position) for p in self.ib.positions(self.account)}
        return {k: by_id.get(c.conId, 0) for k, c in self.listed.items()}
