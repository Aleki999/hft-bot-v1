"""The strategy that came out of the research: an average of trend rules, gated by market state.

It deliberately does not use the best-scoring variant. Picking the best past variant every quarter
lost money in the walk-forward test, while the plain average of the slow variants did not.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import signals

D = 24
DONCHIAN = {
    "days": [2 * D, 5 * D, 10 * D, 20 * D],
    "weeks": [10 * D, 20 * D, 30 * D, 60 * D],
    "ensemble": [5 * D, 10 * D, 20 * D, 30 * D, 60 * D, 90 * D],
}
EWMA = {
    "days": [(D, 4 * D), (2 * D, 8 * D), (4 * D, 16 * D)],
    "weeks": [(4 * D, 16 * D), (8 * D, 32 * D), (16 * D, 64 * D)],
}
WARMUP_HOURS = 200 * D


@dataclass(frozen=True)
class Config:
    short: bool = False                 # long or flat
    gate: bool = True                   # hold nothing while BTC is in MEAN_REVERT_CHOP
    universes: tuple[int, ...] = (3, 10, 30)
    decide_every_h: int = 4
    band: float = 0.02                  # leave a coin alone until it is 2% of equity off target


def target(h: dict[str, pd.DataFrame], cfg: Config = Config()) -> pd.DataFrame:
    """Target weights per coin decided at each bar's close, from hourly close and quote_volume."""
    c = h["close"]
    sigs = [signals.ensemble(c, n, cfg.short) for n in DONCHIAN.values()]
    for pairs in EWMA.values():
        s = signals.ewmac(c, pairs)
        sigs.append(s if cfg.short else s.clip(lower=0))
    vol = signals.realized_vol(c, 30 * D)
    out = 0.0
    for top in cfg.universes:
        ok = signals.liquid(h["quote_volume"], top)
        for s in sigs:
            out = out + signals.size(s, vol, ok).fillna(0.0)
    w = out / (len(sigs) * len(cfg.universes))
    if cfg.gate:
        w = w.mul((signals.regime(c["BTCUSDT"]) != 2).astype(float), axis=0)
    k = cfg.decide_every_h
    return w[w.index.hour % k == k - 1].reindex(w.index).ffill()
