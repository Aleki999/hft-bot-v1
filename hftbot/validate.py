"""Exams a strategy has to pass before it earns the locked test.

Ideas from the article (purged walk-forward, doubled costs, consistency across folds), plus the
one it leaves out: a correction for how many variants were tried.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .engine import daily, stats

LOCK = pd.Timestamp("2025-01-01", tz="UTC")   # nothing from here on is read while developing


def folds(index: pd.DatetimeIndex, train_days: int = 360, embargo_days: int = 20, test_days: int = 90):
    """Rolling (train, test) date ranges with a gap, test ranges back to back."""
    d = pd.Timedelta(days=1)
    start = index[0]
    while start + (train_days + embargo_days + test_days) * d <= index[-1] + d:
        tr_end = start + train_days * d
        te = tr_end + embargo_days * d
        yield (start, tr_end), (te, te + test_days * d)
        start += test_days * d


def walk_forward(returns: dict[str, pd.Series], **kw) -> tuple[pd.Series, list[str]]:
    """In each fold, pick the best training Sharpe and keep only what it did in the next test range."""
    R = pd.DataFrame({k: daily(v) for k, v in returns.items()}).fillna(0.0)
    out, picks = [], []
    for (a, b), (c, e) in folds(R.index, **kw):
        tr = R[(R.index >= a) & (R.index < b)]
        best = (tr.mean() / tr.std().replace(0, np.nan)).idxmax()
        out.append(R.loc[(R.index >= c) & (R.index < e), best])
        picks.append(best)
    return pd.concat(out), picks


def deflated_sharpe(r: pd.Series, trial_sharpes: list[float]) -> float:
    """Probability that the true Sharpe is above zero after picking the best of N trials.

    Bailey & Lopez de Prado (2014), SSRN 2460551. trial_sharpes are annualised.
    """
    d = daily(r)
    sr = d.mean() / d.std()
    n = max(len(trial_sharpes), 2)
    v = np.std(np.array(trial_sharpes) / 365**0.5, ddof=1)
    g = 0.5772156649
    sr0 = v * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e)))
    sk, ku = d.skew(), d.kurt() + 3
    return float(norm.cdf((sr - sr0) * (len(d) - 1) ** 0.5 / (1 - sk * sr + (ku - 1) / 4 * sr**2) ** 0.5))


def bootstrap_sharpe(r: pd.Series, n: int = 2000, block: int = 20, seed: int = 0) -> tuple[float, float]:
    """90% range of the annualised Sharpe from a circular block bootstrap."""
    d = daily(r).to_numpy()
    rng = np.random.default_rng(seed)
    k = int(np.ceil(len(d) / block))
    st = rng.integers(0, len(d), (n, k))
    idx = (st[:, :, None] + np.arange(block)).reshape(n, -1)[:, : len(d)] % len(d)
    x = d[idx]
    s = x.mean(1) / x.std(1) * 365**0.5
    return float(np.quantile(s, 0.05)), float(np.quantile(s, 0.95))


def fold_share(r: pd.Series, test_days: int = 90) -> float:
    d = daily(r)
    g = (1 + d).groupby((np.arange(len(d)) // test_days)).prod() - 1
    return float((g > 0).mean())


def exam(r: pd.Series, r2x: pd.Series, bench: pd.Series, trial_sharpes: list[float]) -> dict:
    s, s2, b = stats(r), stats(r2x), stats(bench)
    checks = {
        "positive at double costs": s2["sharpe"] > 0.3,
        "beats buy and hold on Sharpe": s["sharpe"] > b["sharpe"],
        "smaller drawdown than buy and hold": s["max_dd"] > b["max_dd"],
        "positive in 60% of quarters": fold_share(r) >= 0.60,
        "deflated Sharpe above 95%": deflated_sharpe(r, trial_sharpes) >= 0.95,
    }
    return {**s, "sharpe_2x": s2["sharpe"], "bench_sharpe": b["sharpe"], "fold_share": fold_share(r),
            "dsr": deflated_sharpe(r, trial_sharpes), "checks": checks, "passed": all(checks.values())}
