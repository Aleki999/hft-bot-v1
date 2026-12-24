"""Circuit breaker: plain rules that sit between the strategy and any order.

Based on the article's green / yellow / orange / red machine. Two changes: a stale feed freezes new
trades instead of locking the bot for good, and there is a limit on the fall from the equity peak
(the 15% from the other thread), because daily and weekly limits alone miss a slow bleed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path


class State(str, Enum):
    GREEN = "GREEN"      # trade normally
    YELLOW = "YELLOW"    # half size
    ORANGE = "ORANGE"    # may only reduce positions
    RED = "RED"          # flatten and stay locked until a person deletes the lock file


@dataclass(frozen=True)
class Snapshot:
    day_pnl: float            # fractions of equity: -0.02 = down 2%
    week_pnl: float
    drawdown: float           # from the equity peak, <= 0
    feed_age_s: float
    slippage_ratio: float = 1.0
    positions_match: bool = True


@dataclass(frozen=True)
class Limits:
    day_yellow: float = -0.02
    day_orange: float = -0.04
    week_red: float = -0.06
    drawdown_red: float = -0.15
    max_feed_age_s: float = 2 * 3600.0
    max_slippage_ratio: float = 2.5


class CircuitBreaker:
    def __init__(self, lock_file: Path, limits: Limits = Limits()):
        self.lock_file, self.limits = Path(lock_file), limits

    def evaluate(self, s: Snapshot) -> tuple[State, str]:
        x = self.limits
        if self.lock_file.exists():
            return State.RED, "locked earlier; delete the lock file to resume"
        for bad, why in ((s.week_pnl <= x.week_red, "weekly loss limit"),
                         (s.drawdown <= x.drawdown_red, "drawdown limit"),
                         (not s.positions_match, "positions differ from the exchange")):
            if bad:
                self.lock_file.parent.mkdir(parents=True, exist_ok=True)
                self.lock_file.write_text(json.dumps({"why": why, **asdict(s)}))
                return State.RED, why
        if not s.feed_age_s <= x.max_feed_age_s:       # also catches NaN
            return State.ORANGE, "stale prices"
        if s.day_pnl <= x.day_orange:
            return State.ORANGE, "daily loss limit"
        if s.slippage_ratio > x.max_slippage_ratio:
            return State.ORANGE, "fills far worse than modelled"
        if s.day_pnl <= x.day_yellow:
            return State.YELLOW, "daily loss warning"
        return State.GREEN, "ok"


def apply(state: State, target: dict[str, float], held: dict[str, float]) -> dict[str, float]:
    """Weights the bot may actually go to in this state."""
    if state is State.RED:
        return {k: 0.0 for k in held}
    if state is State.GREEN:
        return dict(target)
    if state is State.YELLOW:
        return {k: 0.5 * v for k, v in target.items()}
    out = {}
    for k in set(target) | set(held):                  # ORANGE: move toward zero only
        w, h = target.get(k, 0.0), held.get(k, 0.0)
        out[k] = max(0.0, min(w, h)) if h >= 0 else min(0.0, max(w, h))
    return out
