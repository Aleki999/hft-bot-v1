"""Replay the strategy's target weights through NautilusTrader's matching engine and margin account.

An independent check of our own backtester: same decisions, different accounting. Nautilus gets the
same fee + slippage as a taker fee. Funding is left out on both sides, as Nautilus bars carry none.
"""
import json
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig, StrategyConfig
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import AccountType, AggregationSource, BarAggregation, OmsType, OrderSide, PriceType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, TraderId, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from hftbot import engine
from hftbot.data import load_hourly
from hftbot.strategy import Config, target
from hftbot.validate import LOCK

VENUE, START_EQ = Venue("BINANCE"), 1_000_000
TARGETS: dict[int, dict[str, float]] = {}


class Follow(Strategy):
    def __init__(self, cfg: StrategyConfig, types):
        super().__init__(cfg)
        self.types, self.px = types, {}
        self.curve = []

    def on_start(self):
        for bt in self.types.values():
            self.subscribe_bars(bt)
        self.clock.set_timer("decide", pd.Timedelta(hours=1), callback=self.decide,
                             start_time=pd.Timestamp(self.clock.utc_now()).ceil("h") + pd.Timedelta(seconds=1))

    def on_bar(self, bar):
        self.px[bar.bar_type.instrument_id] = float(bar.close)

    def decide(self, event):
        t = event.ts_event // 3_600_000_000_000
        acct = self.portfolio.account(VENUE)
        upnl = sum(m.as_double() for m in self.portfolio.unrealized_pnls(VENUE).values())
        eq = acct.balance_total(USDT).as_double() + upnl
        self.curve.append((t, eq))
        w = TARGETS.get(t)
        if w is None:
            return
        for sym, bt in self.types.items():
            iid = bt.instrument_id
            if iid not in self.px:
                continue
            q = float(self.portfolio.net_position(iid))
            have, want = q * self.px[iid] / eq, w.get(sym, 0.0)
            if abs(want - have) > 0.02 or (want == 0 and q != 0):
                d = want * eq / self.px[iid] - q
                inst = self.cache.instrument(iid)
                qty = inst.make_qty(abs(d))
                if qty > 0:
                    self.submit_order(self.order_factory.market(iid, OrderSide.BUY if d > 0 else OrderSide.SELL, qty))


def main(root: Path):
    h = load_hourly(root)
    w = target(h, Config())
    w = w[w.index >= LOCK]
    used = [c for c in w if w[c].abs().max() > 0]
    w = w[used].fillna(0.0)
    for ts, row in zip(w.index, w.to_numpy()):            # row decided at the close of bar ts
        TARGETS[int(ts.timestamp()) // 3600 + 1] = dict(zip(used, row))
    e = BacktestEngine(BacktestEngineConfig(trader_id=TraderId("HFTBOT-001"), logging=LoggingConfig(log_level="ERROR")))
    e.add_venue(VENUE, OmsType.NETTING, AccountType.MARGIN, starting_balances=[Money(START_EQ, USDT)], base_currency=None,
                default_leverage=Decimal(5))
    types = {}
    for s, bps in zip(used, engine.cost_bps(used)):
        iid = InstrumentId(Symbol(s), VENUE)
        e.add_instrument(CryptoPerpetual(
            instrument_id=iid, raw_symbol=Symbol(s), base_currency=Currency.from_str(s[:-4]), quote_currency=USDT,
            settlement_currency=USDT, is_inverse=False, price_precision=6, size_precision=5,
            price_increment=Price.from_str("0.000001"), size_increment=Quantity.from_str("0.00001"),
            margin_init=Decimal("0.05"), margin_maint=Decimal("0.025"), maker_fee=Decimal("0.0002"),
            taker_fee=Decimal(str(round(bps / 1e4, 6))), ts_event=0, ts_init=0))
        bt = BarType(iid, BarSpecification(1, BarAggregation.HOUR, PriceType.LAST), AggregationSource.EXTERNAL)
        types[s] = bt
        d = pd.DataFrame({k: h[k][s] for k in ("open", "high", "low", "close")}).loc[LOCK:].dropna()
        ns = (d.index.as_unit("ns").asi8 + 3_600_000_000_000)
        e.add_data([Bar(bt, *(Price(x, 6) for x in r), Quantity(1e7, 5), int(t), int(t)) for r, t in zip(d.to_numpy(), ns)])
    st = Follow(StrategyConfig(strategy_id="FOLLOW-001"), types)
    e.add_strategy(st)
    e.run()
    n = len(e.trader.generate_order_fills_report())
    c = pd.Series(dict(st.curve))
    c.index = pd.to_datetime(c.index * 3600, unit="s", utc=True)
    e.dispose()
    naut = c.pct_change().dropna()
    ours = engine.run(w, h["open"].loc[LOCK:], band=0.02)
    a, b = engine.daily(naut), engine.daily(ours.returns)
    j = pd.concat([a, b], axis=1).dropna()
    return {"nautilus": engine.stats(naut), "own_engine_without_funding": engine.stats(ours.returns), "fills": n,
            "daily_return_correlation": float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1])}


if __name__ == "__main__":
    r = main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
    Path("research/results/nautilus_check.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
