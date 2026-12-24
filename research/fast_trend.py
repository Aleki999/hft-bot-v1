"""Study 1: does trend following work at minute speeds? Development data only (before 2025)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hftbot import engine, signals, validate
from hftbot.data import FAST_SYMBOLS, load_minute

LOOKBACKS = (5, 15, 30, 60, 120, 240, 720)       # minutes
COSTS = {"free": 0.0, "maker": 2.0, "taker": 6.0}  # bps per side; maker = every passive order fills


def main(root: Path) -> list[dict]:
    rows = []
    px = {s: load_minute(root, s) for s in FAST_SYMBOLS}
    for sym, d in px.items():
        d = d[d.index < validate.LOCK]
        c, o = d[["close"]].set_axis([sym], axis=1), d[["open"]].set_axis([sym], axis=1)
        vol = signals.realized_vol(c, 1440, 525_600)
        for n in LOOKBACKS:
            for rule in ("breakout", "momentum"):
                sig = signals.donchian(c, n, short=True) if rule == "breakout" else signals.tsmom(c, n)
                w = (sig * 0.25 / vol.clip(lower=0.1)).clip(-1, 1)
                if rule == "momentum":           # re-decide once per lookback, not every minute
                    w = w[np.arange(len(w)) % n == 0].reindex(w.index).ffill()
                for name, bps in COSTS.items():
                    r = engine.run(w, o, costs=np.array([bps]), band=0.05)
                    s = engine.stats(r.returns)
                    rows.append(dict(sym=sym, rule=rule, minutes=n, cost=name, sharpe=round(s["sharpe"], 2),
                                     cagr=round(s["cagr"], 3), turnover_per_day=round(float(r.turnover.sum() / s["days"]), 2),
                                     gross_bps_per_trade=None))
                    if name == "free":
                        rows[-1]["gross_bps_per_trade"] = round(1e4 * float(r.returns.sum() / r.turnover.sum()), 2)
    return rows


if __name__ == "__main__":
    out = main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
    Path("research/results").mkdir(exist_ok=True)
    Path("research/results/fast_trend.json").write_text(json.dumps(out, indent=1))
    t = pd.DataFrame(out)
    print(t.pivot_table(index=["rule", "minutes"], columns=["cost", "sym"], values="sharpe").to_string())
    print(t[t.cost == "free"].pivot_table(index=["rule", "minutes"], columns="sym", values="gross_bps_per_trade").to_string())
