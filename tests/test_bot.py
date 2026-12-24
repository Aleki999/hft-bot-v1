import json

import numpy as np
import pandas as pd
import pytest

from hftbot import engine, greeks as g, signals, validate, volbook
from hftbot.paper import PaperAccount
from hftbot.risk import CircuitBreaker, Snapshot, State, apply
from hftbot.strategy import WARMUP_HOURS, Config, target


@pytest.fixture(scope="module")
def market():
    n, cols = 24 * 330, ["BTCUSDT", "ETHUSDT", "ADAUSDT", "XRPUSDT", "LTCUSDT"]
    rng = np.random.default_rng(3)
    ix = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    drift = np.repeat(rng.normal(0, 4e-4, (n // 480 + 1, 5)), 480, axis=0)[:n]
    c = pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, 0.006, (n, 5)), axis=0)), ix, cols)
    v = pd.DataFrame(np.tile([5e8, 3e8, 2e8, 1e8, 5e7], (n, 1)), ix, cols)
    return {"close": c, "open": c.shift(1).bfill(), "quote_volume": v, "funding": c * 0 + 1e-5}


# -- the strategy never sees the future ----------------------------------------------------------
@pytest.mark.parametrize("cfg", [Config(), Config(short=True, gate=False)])
def test_targets_do_not_change_when_the_future_is_removed(market, cfg):
    full = target(market, cfg)
    for cut in (24 * 250, 24 * 290 + 7):
        part = target({k: v.iloc[:cut] for k, v in market.items()}, cfg)
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_freq=False)
    assert full.abs().sum().sum() > 0


def test_live_warmup_window_gives_nearly_the_backtest_targets(market):
    full = target(market).iloc[-1]
    live = target({k: v.iloc[-WARMUP_HOURS:] for k, v in market.items()}).iloc[-1]
    assert (full - live).abs().max() < 0.005


# -- accounting ----------------------------------------------------------------------------------
def test_engine_fills_at_next_open_and_charges_costs_and_funding():
    ix = pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")
    o = pd.DataFrame({"X": [100.0, 100, 110, 110, 110]}, ix)
    w = pd.DataFrame({"X": [0.5, 0.5, 0, 0, 0]}, ix)
    f = pd.DataFrame({"X": [0, 0.01, 0.01, 0, 0]}, ix)
    r = engine.run(w, o, f, costs=np.array([10.0]))
    assert r.returns.iloc[0] == 0
    # bought 0.5 at t1 for 5 bps of equity, +10% move; not holding when the t1 funding was paid
    assert r.returns.iloc[1] == pytest.approx(0.05 - 0.0005)
    h = 0.55 / 1.0495
    assert r.funding.iloc[2] == pytest.approx(-h * 0.01)
    assert r.returns.iloc[3] == pytest.approx(-abs(0 - h * 1.0 / (1 + r.returns.iloc[2])) * 0.001, rel=0.05)


def test_random_signals_lose_about_their_costs():
    rng = np.random.default_rng(0)
    n = 40_000
    ix = pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC")
    o = pd.DataFrame({"X": np.exp(np.cumsum(rng.normal(0, 0.005, n)))}, ix)
    w = pd.DataFrame({"X": rng.choice([-0.1, 0.1], n)}, ix)
    r = engine.run(w, o, costs=np.array([6.0]))
    assert r.returns.sum() == pytest.approx(-r.cost.sum(), abs=0.4)
    assert engine.stats(r.returns)["sharpe"] < 0


def test_missing_prices_force_the_position_to_zero():
    ix = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    o = pd.DataFrame({"X": [1, 1, 1, np.nan, np.nan, np.nan]}, ix)
    r = engine.run(pd.DataFrame({"X": 1.0}, ix), o, costs=np.array([0.0]))
    assert r.weights["X"].tolist()[3:] == [0, 0, 0]


# -- validation ----------------------------------------------------------------------------------
def test_walk_forward_leaves_a_gap_and_never_reuses_test_days():
    ix = pd.date_range("2020-01-01", "2024-01-01", freq="1D", tz="UTC")
    last = None
    for (a, b), (c, d) in validate.folds(ix):
        assert c - b == pd.Timedelta(days=20) and a < b < c < d
        assert last is None or c == last
        last = d


def test_deflated_sharpe_falls_as_more_variants_are_tried():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.01, 800), pd.date_range("2020-01-01", periods=800, freq="1D", tz="UTC"))
    few, many = rng.normal(0, 0.7, 3), np.tile(rng.normal(0, 0.7, 50), 4)
    assert validate.deflated_sharpe(r, list(few)) > validate.deflated_sharpe(r, list(many))


# -- greeks --------------------------------------------------------------------------------------
S, K, T, V, H = 30_000.0, 32_000.0, 30 / 365, 0.55, 1e-4


@pytest.mark.parametrize("cp", [1, -1])
def test_greeks_match_finite_differences(cp):
    P = lambda s=S, t=T, v=V: g.price(s, K, t, v, cp)  # noqa: E731
    dS, dv, dt = S * H, H, T * H
    assert g.delta(S, K, T, V, cp) == pytest.approx((P(S + dS) - P(S - dS)) / (2 * dS), rel=1e-5)
    assert g.gamma(S, K, T, V) == pytest.approx((P(S + dS) - 2 * P() + P(S - dS)) / dS**2, rel=1e-3)
    assert g.vega(S, K, T, V) == pytest.approx((P(v=V + dv) - P(v=V - dv)) / (2 * dv), rel=1e-5)
    assert g.theta(S, K, T, V) == pytest.approx(-(P(t=T + dt) - P(t=T - dt)) / (2 * dt), rel=1e-5)
    D = lambda t=T, v=V: g.delta(S, K, t, v, cp)  # noqa: E731
    assert g.vanna(S, K, T, V) == pytest.approx((D(v=V + dv) - D(v=V - dv)) / (2 * dv), rel=1e-4)
    assert g.charm(S, K, T, V) == pytest.approx(-(D(t=T + dt) - D(t=T - dt)) / (2 * dt), rel=1e-4)
    assert g.volga(S, K, T, V) == pytest.approx((g.vega(S, K, T, V + dv) - g.vega(S, K, T, V - dv)) / (2 * dv), rel=1e-4)


def test_put_call_parity_and_symmetry():
    assert g.price(S, K, T, V, 1) - g.price(S, K, T, V, -1) == pytest.approx(S - K)
    assert g.price(S, K, T, V, 1) == pytest.approx(K / S * g.price(S, S * S / K, T, V, -1))


def test_hedged_straddle_breaks_even_when_realised_equals_implied():
    rng = np.random.default_rng(5)
    n, out = 720, []
    for _ in range(300):
        x = np.r_[0, np.cumsum(rng.normal(0, 0.5 / g.YEAR_H**0.5, n) - 0.125 / g.YEAR_H)]
        _, gross, _ = volbook.straddle(100 * np.exp(x), np.full(n + 1, 0.5), 1, n, n, 1, 0.0, 0.0)
        out.append(gross)
    assert abs(np.mean(out)) < 0.0015          # premium is about 0.11 of spot


# -- circuit breaker -----------------------------------------------------------------------------
OK = dict(day_pnl=0.0, week_pnl=0.0, drawdown=0.0, feed_age_s=1.0)


@pytest.mark.parametrize("change,state", [
    ({}, State.GREEN), ({"day_pnl": -0.02}, State.YELLOW), ({"day_pnl": -0.04}, State.ORANGE),
    ({"feed_age_s": 1e6}, State.ORANGE), ({"feed_age_s": float("nan")}, State.ORANGE),
    ({"week_pnl": -0.06}, State.RED), ({"drawdown": -0.15}, State.RED), ({"positions_match": False}, State.RED)])
def test_breaker_states(tmp_path, change, state):
    assert CircuitBreaker(tmp_path / "LOCK").evaluate(Snapshot(**{**OK, **change}))[0] is state


def test_red_stays_locked_after_restart(tmp_path):
    CircuitBreaker(tmp_path / "LOCK").evaluate(Snapshot(**{**OK, "week_pnl": -0.1}))
    assert CircuitBreaker(tmp_path / "LOCK").evaluate(Snapshot(**OK))[0] is State.RED
    (tmp_path / "LOCK").unlink()
    assert CircuitBreaker(tmp_path / "LOCK").evaluate(Snapshot(**OK))[0] is State.GREEN


def test_orange_only_reduces():
    held = {"A": 0.2, "B": -0.2, "C": 0.1}
    got = apply(State.ORANGE, {"A": 0.3, "B": -0.1, "C": -0.1, "D": 0.2}, held)
    assert got == {"A": 0.2, "B": -0.1, "C": 0.0, "D": 0.0}
    assert set(apply(State.RED, {"A": 1.0}, held).values()) == {0.0}


# -- paper trader --------------------------------------------------------------------------------
def test_paper_trader_tracks_the_backtest_and_survives_restarts(market, tmp_path):
    f, cfg = tmp_path / "p.json", Config(gate=False, universes=(3, 5))
    end = len(market["close"])
    steps = range(end - 96, end + 1)
    for i in steps:
        d = {k: v.iloc[:i] for k, v in market.items()}
        now = d["close"].index[-1] + pd.Timedelta(hours=1, seconds=5)
        rec = PaperAccount(f, 10_000, cfg).step(d, now)          # a new object each hour = a restart
    s = json.loads(f.read_text())
    first = market["close"].index[steps[0] - 1]
    w = target(market, cfg)
    w = w[w.index >= first]
    r = engine.run(w, market["open"], market["funding"], band=cfg.band)
    assert s["equity"] / 10_000 - 1 == pytest.approx((1 + r.returns).prod() - 1, abs=0.003)
    assert rec["held"] and rec["state"] == "GREEN"
    assert PaperAccount(f, 10_000, cfg).step(d, now) == {"action": "no new bar"}
