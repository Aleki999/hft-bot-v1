"""Study 6: do ideas from the 20 repositories improve the bot? Development data only (to December 2024).

    pip install -e ".[ml]"
    python research/ml_overlay.py data        # writes research/results/ml_overlay.json

Fixed before the first run: five variants, no parameter search, and one rule for adopting a variant. It must
beat the current bot's Sharpe on the same dates, with the 90% range of the difference above zero, both at normal
and at double costs. The book is the one that is paper traded: BTC and ETH nano futures, $10,000, whole contracts.

    CatBoost filter     hold the trend position only while the model expects the coin to rise over 5 days
    DLinear filter      the same, with the linear forecaster from "Are Transformers Effective ..." (ridge fit)
    tsfresh filter      CatBoost on automatically extracted shape features instead of plain lags
    CatBoost alone      the model decides, the trend rules don't
    More indicators     adaptive average, directional index and chandelier exit join the average of rules

Models learn from all 30 coins, are refitted every quarter on everything before it, and skip the last 10 days so
that no training answer overlaps the test. The lag features come from mlforecast.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from mlforecast import MLForecast
from mlforecast.lag_transforms import ExponentiallyWeightedMean, RollingMean, RollingStd
from numba import njit

from hftbot import engine, signals, venue
from hftbot.data import load_hourly
from hftbot.strategy import Config, target
from hftbot.validate import LOCK

HORIZON, EMBARGO, LOOK = 5, 10, 60
FIRST_TEST = pd.Timestamp("2021-07-01")
DAY = pd.Timedelta(days=1)


# -- features: the row for day t uses closes up to the end of day t-1 ------------------------------
def lag_features(ret: pd.DataFrame) -> pd.DataFrame:
    long = ret.rename_axis("ds").reset_index().melt("ds", var_name="unique_id", value_name="y").dropna()
    f = MLForecast(models=[], freq="D", lags=[1, 2, 3, 5, 10, 20], lag_transforms={1: [
        RollingMean(5), RollingMean(20), RollingMean(60), RollingStd(5), RollingStd(20), RollingStd(60),
        ExponentiallyWeightedMean(0.1), ExponentiallyWeightedMean(0.03)]})
    x = f.preprocess(long, static_features=[]).set_index(["ds", "unique_id"]).drop(columns="y")
    btc = x.xs("BTCUSDT", level=1).add_prefix("btc_")
    return x.join(btc, on="ds").sort_index()


def shape_features(ret: pd.DataFrame, every: int = 3) -> pd.DataFrame:
    from tsfresh import extract_features

    calc = {"mean": None, "standard_deviation": None, "skewness": None, "kurtosis": None, "abs_energy": None,
            "cid_ce": [{"normalize": True}], "autocorrelation": [{"lag": k} for k in (1, 2, 5, 10)],
            "linear_trend": [{"attr": a} for a in ("slope", "rvalue", "stderr")],
            "longest_strike_above_mean": None, "longest_strike_below_mean": None,
            "last_location_of_maximum": None, "last_location_of_minimum": None,
            "ratio_beyond_r_sigma": [{"r": 2}], "time_reversal_asymmetry_statistic": [{"lag": 1}],
            "quantile": [{"q": q} for q in (0.1, 0.9)]}
    rows, keys = [], []
    for coin in ret:
        v = ret[coin].to_numpy()
        step = 1 if coin in venue.NANO else every
        for t in range(LOOK, len(v) + 1, step):
            w = v[t - LOOK:t]
            if not np.isnan(w).any():
                keys.append((ret.index[0] + t * DAY, coin))
                rows.append(w)
    n = len(rows)
    long = pd.DataFrame({"id": np.repeat(np.arange(n), LOOK), "t": np.tile(np.arange(LOOK), n), "v": np.concatenate(rows)})
    x = extract_features(long, column_id="id", column_sort="t", column_value="v", default_fc_parameters=calc,
                         disable_progressbar=True)
    x.index = pd.MultiIndex.from_tuples([keys[i] for i in x.index], names=["ds", "unique_id"])
    return x.sort_index()


def windows(ret: pd.DataFrame) -> pd.DataFrame:
    """DLinear's input: the last 60 returns split into a 25-day moving average and what is left."""
    out = []
    for coin in ret:
        r = ret[coin]
        z = r / r.rolling(LOOK).std()
        x = pd.concat({k: z.shift(k) for k in range(1, LOOK + 1)}, axis=1)
        pad = np.pad(x.to_numpy(), ((0, 0), (12, 12)), mode="edge")
        trend = np.lib.stride_tricks.sliding_window_view(pad, 25, axis=1).mean(-1)
        x = pd.DataFrame(np.hstack([x.to_numpy() - trend, trend]), ret.index)
        x.index = pd.MultiIndex.from_product([ret.index, [coin]], names=["ds", "unique_id"])
        out.append(x.dropna())
    return pd.concat(out).sort_index()


# -- models ----------------------------------------------------------------------------------------
def catboost(xtr, ytr, xte):
    m = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.03, l2_leaf_reg=10, random_seed=0,
                           verbose=False, allow_writing_files=False, thread_count=4)
    m.fit(xtr, (ytr > 0).astype(int))
    return m.predict_proba(xte)[:, 1] - 0.5


def ridge(xtr, ytr, xte, lam=1e3):
    a = xtr.to_numpy()
    mu = a.mean(0)
    b = np.linalg.solve((a - mu).T @ (a - mu) + lam * np.eye(a.shape[1]), (a - mu).T @ (ytr.to_numpy() - ytr.mean()))
    return (xte.to_numpy() - mu) @ b + ytr.mean()


def walk(x: pd.DataFrame, y: pd.Series, model) -> pd.DataFrame:
    """Out-of-sample scores for BTC and ETH; above zero means the model expects a rise."""
    y = y.reindex(x.index)
    ds, coin = x.index.get_level_values(0), x.index.get_level_values(1)
    out, q = [], FIRST_TEST
    while q < LOCK.tz_localize(None):
        end = q + pd.DateOffset(months=3)
        tr = (ds < q - EMBARGO * DAY) & y.notna().to_numpy()
        te = (ds >= q) & (ds < end) & coin.isin(list(venue.NANO))
        out.append(pd.Series(model(x[tr], y[tr], x[te]), x.index[te]))
        q = end
    return pd.concat(out).unstack()


# -- indicator rules, written from their public formulas; long or flat, on daily bars ---------------
@njit(cache=False)
def _kama(c, n, fast, slow):
    out = np.full(len(c), np.nan)
    out[n] = c[n]
    for t in range(n + 1, len(c)):
        path = np.abs(c[t - n + 1:t + 1] - c[t - n:t]).sum()
        er = abs(c[t] - c[t - n]) / path if path > 0 else 0.0
        a = (er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
        out[t] = out[t - 1] + a * (c[t] - out[t - 1])
    return out


def extra_rules(hi: pd.DataFrame, lo: pd.DataFrame, c: pd.DataFrame) -> list[pd.DataFrame]:
    kama = c.apply(lambda s: pd.Series(_kama(s.to_numpy(copy=True).ravel(), 10, 2, 30), s.index))
    tr = np.maximum(hi, c.shift()) - np.minimum(lo, c.shift())
    up, dn = hi.diff(), -lo.diff()
    wilder = {"alpha": 1 / 14, "min_periods": 14}
    atr = tr.ewm(**wilder).mean()
    pdi = up.where((up > dn) & (up > 0), 0.0).ewm(**wilder).mean() / atr
    mdi = dn.where((dn > up) & (dn > 0), 0.0).ewm(**wilder).mean() / atr
    adx = ((pdi - mdi).abs() / (pdi + mdi)).ewm(**wilder).mean() * 100
    long_stop = hi.rolling(22).max() - 3 * tr.rolling(22).mean()
    short_stop = lo.rolling(22).min() + 3 * tr.rolling(22).mean()
    chand = pd.DataFrame(np.select([c > short_stop.shift(), c < long_stop.shift()], [1.0, 0.0], np.nan), c.index, c.columns).ffill()
    return [(c > kama).astype(float), ((pdi > mdi) & (adx > 20)).astype(float), chand.fillna(0.0)]


# -- comparison ------------------------------------------------------------------------------------
def sharpe(d):
    return d.mean(axis=-1) / d.std(axis=-1) * 365**0.5


def difference_range(a: pd.Series, b: pd.Series, n=4000, block=20):
    """90% range of Sharpe(a) - Sharpe(b), resampling the same blocks of days for both."""
    rng = np.random.default_rng(0)
    st = rng.integers(0, len(a), (n, len(a) // block + 1))
    ix = (st[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(a)] % len(a)
    d = sharpe(a.to_numpy()[ix]) - sharpe(b.to_numpy()[ix])
    return [float(np.quantile(d, q)) for q in (0.05, 0.95)]


def main(root: Path) -> dict:
    h = {k: v[v.index < LOCK] for k, v in load_hourly(root).items()}
    two = {k: v[list(venue.NANO)] for k, v in h.items()}
    cfg = Config(universes=(2,))
    base = target(two, cfg)

    close = h["close"].resample("1D").last()
    close.index = close.index.tz_localize(None)
    close = close.ffill().where(close.bfill().notna())        # a few coins miss a day or two in the archive
    ret = np.log(close).diff()
    # what happens over days t .. t+4, in units of that coin's volatility up to the day before
    ahead = ret[::-1].rolling(HORIZON).sum()[::-1] / ret.rolling(LOOK).std().shift()
    y = ahead.rename_axis("ds").rename_axis("unique_id", axis=1).stack()

    lag = walk(lag_features(ret), y, catboost)
    scores = {"CatBoost filter": lag, "DLinear filter": walk(windows(ret), y, ridge),
              "tsfresh filter": walk(shape_features(ret), y, catboost)}

    def hourly(daily: pd.DataFrame) -> pd.DataFrame:
        """A score known before day t applies to decisions from the last bar of day t-1."""
        d = daily.copy()
        d.index = d.index.tz_localize("UTC") - pd.Timedelta(hours=1)
        return d.reindex(base.index, method="ffill")[base.columns]

    books = {"current bot": base}
    for name, s in scores.items():
        books[name] = base * (hourly(s) > 0)
    vol = signals.realized_vol(two["close"], 30 * 24)
    every = two["close"].notna()
    books["CatBoost alone"] = signals.size((hourly(lag) > 0).astype(float), vol, every)
    d = {k: two[k].resample("1D").agg(f) for k, f in (("high", "max"), ("low", "min"), ("close", "last"))}
    extra = 0.0
    for r in extra_rules(d["high"], d["low"], d["close"]):
        r.index = r.index + pd.Timedelta(hours=23)
        extra = extra + signals.size(r.reindex(base.index, method="ffill").fillna(0.0), vol, every).fillna(0.0)
    gate = (signals.regime(two["close"]["BTCUSDT"]) != 2).astype(float)
    books["More indicators"] = base * 5 / 8 + (extra / 8).mul(gate, axis=0)

    start = FIRST_TEST.tz_localize("UTC")
    live = base.index >= start - pd.Timedelta(hours=1)
    daily = {}
    for name, w in books.items():
        for m in (1.0, 2.0):
            r = venue.run(w[live], two["open"], two["funding"], venue.NANO, 10_000, cfg.band, m)
            daily[name, m] = (r, engine.daily(r.returns[start:]))
    out = {}
    for name in books:
        r, d1 = daily[name, 1.0]
        x = engine.stats(r.returns[start:])
        x["sharpe_2x"] = float(sharpe(daily[name, 2.0][1].to_numpy()))
        x["avg_exposure"] = float(r.gross[start:].mean())
        if name != "current bot":
            x["vs_current"] = difference_range(d1, daily["current bot", 1.0][1])
            x["vs_current_2x"] = difference_range(daily[name, 2.0][1], daily["current bot", 2.0][1])
            x["adopt"] = x["vs_current"][0] > 0 and x["vs_current_2x"][0] > 0
        out[name] = x
    truth = ahead[list(venue.NANO)]
    for name, s in scores.items():
        t = truth.reindex(s.index)[s.columns]
        ok = t.notna() & s.notna()
        out[name]["hit_rate"] = float(((s > 0) == (t > 0)).where(ok).stack().mean())
        out[name]["share_of_days_up"] = float((t > 0).where(ok).stack().mean())
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    res = main(Path(sys.argv[1]))
    Path("research/results/ml_overlay.json").write_text(json.dumps(res, indent=1, default=float))
    print(pd.DataFrame(res).T.to_string())
