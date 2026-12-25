"""Study 7: the same bot on the real contracts' own prices, July 2025 to today, against Binance's prices.

    python research/contract_check.py data    # downloads Coinbase's public candles, writes results/contract_check.json

Only the prices change. Before the contracts were listed, Binance prices (scaled to join up) warm up the rules.
December 2026 had never been looked at in any earlier study. Coinbase publishes only the current funding rate, so
history uses Binance's funding, plus two runs with a fixed yearly rate to show how much that matters.
"""
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from hftbot import coinbase, engine, validate, venue
from hftbot.data import load_hourly
from hftbot.strategy import WARMUP_HOURS, Config, target

UNSEEN = pd.Timestamp("2026-12-01", tz="UTC")


def main(root: Path) -> dict:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    h = {k: v[list(venue.NANO)] for k, v in load_hourly(root).items()}
    start = coinbase.LISTED
    warm = h["close"].index >= start - pd.Timedelta(hours=WARMUP_HOURS)
    out, raw = {"spread_bps": {}, "funding_a_year_now": {}}, {}
    with httpx.Client(timeout=20) as c:
        for k, spec in venue.NANO.items():
            p = coinbase.PRODUCTS[spec.symbol]
            raw[k] = coinbase.candles(c, p, start, now)
            q = coinbase.quote(c, p)
            out["spread_bps"][spec.symbol] = (q["ask"] / q["bid"] - 1) * 1e4
            out["funding_a_year_now"][spec.symbol] = q["funding"] * 24 * 365
    ix = pd.date_range(h["close"][warm].index[0], now - pd.Timedelta(hours=1), freq="1h")
    close = pd.DataFrame({k: v["close"] for k, v in raw.items()}).reindex(ix)
    op = pd.DataFrame({k: v["open"] for k, v in raw.items()}).reindex(ix)
    b_close, b_open = h["close"].reindex(ix), h["open"].reindex(ix)
    old = ix < start
    for k in close:
        close[k] = close[k].ffill()
        first = op[k].first_valid_index()
        ratio = op[k][first] / b_open[k][first]
        close.loc[ix < first, k] = b_close.loc[ix < first, k] * ratio
        op.loc[ix < first, k] = b_open.loc[ix < first, k] * ratio
    op = op.fillna(close.shift())                       # an hour without a trade opens at the last price
    fund = h["funding"].reindex(ix).fillna(0.0)

    cfg = Config(universes=(2,))
    seen = ix < UNSEEN

    def book(cl, o, f):
        w = target({"close": cl, "quote_volume": cl * 0 + 1.0}, cfg)
        live = cl.index >= start - pd.Timedelta(hours=1)
        return venue.run(w[live], o, f, venue.NANO, 10_000, cfg.band)

    real = book(close, op, fund)
    proxy = book(b_close[seen], b_open[seen], fund[seen])
    runs = {"Binance prices": proxy.returns[start:], "contract prices": real.returns[start:UNSEEN - pd.Timedelta(hours=1)]}
    for rate in (0.10, 0.20):
        flat = pd.DataFrame(rate / 365 / 24, ix, close.columns)
        runs[f"contract prices, funding {rate:.0%} a year"] = book(close, op, flat).returns[start:UNSEEN - pd.Timedelta(hours=1)]
    out["2025-07-21 to 2026-11-30"] = {k: engine.stats(r) for k, r in runs.items()}
    a, b = (engine.daily(runs[k]) for k in ("Binance prices", "contract prices"))
    out["daily_return_correlation"] = float(a.corr(b))
    out["sharpe_90pct_range"] = validate.bootstrap_sharpe(runs["contract prices"])
    gap = (close / b_close - 1)[seen & ~old].abs() * 1e4
    out["price_gap_bps"] = {venue.NANO[k].symbol: {"median": float(gap[k].median()), "99%": float(gap[k].quantile(0.99))} for k in gap}
    hours = (now - start) / pd.Timedelta(hours=1)
    out["hours_without_a_trade"] = {venue.NANO[k].symbol: int(hours - (raw[k].index < now).sum()) for k in raw}
    r = real.returns[UNSEEN:]
    out[f"unseen: 2026-12-01 to {now:%Y-%m-%d}"] = {
        "bot": float((1 + r).prod() - 1), "bot_worst_fall": engine.stats(r)["max_dd"],
        "hours_invested": float((real.gross[UNSEEN:] > 0).mean()),
        "BTC": float(close["BTCUSDT"].iloc[-1] / op["BTCUSDT"][UNSEEN] - 1),
        "ETH": float(close["ETHUSDT"].iloc[-1] / op["ETHUSDT"][UNSEEN] - 1)}
    assert np.isfinite(real.returns).all()
    return out


if __name__ == "__main__":
    res = main(Path(sys.argv[1]))
    Path("research/results/contract_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
