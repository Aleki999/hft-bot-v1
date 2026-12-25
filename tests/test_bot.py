import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from hftbot import coinbase, data, engine, greeks as g, signals, validate, venue, volbook
from hftbot.ibkr import NotPaper, PaperBroker, tidy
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


# -- data and research ---------------------------------------------------------------------------
def test_a_corrupted_download_is_never_saved(tmp_path, monkeypatch):
    good = b"prices"
    line = data.hashlib.sha256(good).hexdigest() + "  x.zip"
    assert data.matches(good, line) and not data.matches(b"pricez", line)
    monkeypatch.setattr(data, "_keys", lambda c, ex: ["data/x.zip"])
    monkeypatch.setattr(data, "_get", lambda c, k: line.encode() if k.endswith("CHECKSUM") else b"pricez")
    with pytest.raises(ValueError, match="checksum"):
        data.download(tmp_path)
    assert not list((tmp_path / "raw").iterdir())
    monkeypatch.setattr(data, "_get", lambda c, k: line.encode() if k.endswith("CHECKSUM") else good)
    data.download(tmp_path)
    assert data.verify(tmp_path) == []
    (tmp_path / "raw/x.zip").write_bytes(b"tampered")
    assert data.verify(tmp_path) == ["x.zip"]


def test_model_features_never_see_the_day_they_predict():
    pytest.importorskip("catboost"), pytest.importorskip("mlforecast"), pytest.importorskip("tsfresh")
    from research import ml_overlay as m

    ix = pd.date_range("2024-01-01", periods=170)
    r = pd.DataFrame(np.random.default_rng(0).normal(0, 0.03, (170, 2)), ix, ["BTCUSDT", "ETHUSDT"])
    changed = r.copy()
    changed.iloc[150:] += 0.5                                              # rewrite day 150 and later
    for f in (m.lag_features, m.windows, m.shape_features):
        a, b = (f(x).loc[ix[140]:ix[150]] for x in (r, changed))            # day 150's row must not move
        assert len(a) == 22
        pd.testing.assert_frame_equal(a, b)
        assert not f(r).loc[ix[151]].equals(f(changed).loc[ix[151]])


# -- whole contracts and Interactive Brokers -----------------------------------------------------
SPECS = {"BTCUSDT": venue.Contract("BIP", 0.5, 0.31, 0.1), "ETHUSDT": venue.Contract("ETP", 0.1, 0.31, 0.05)}


def test_rebalance_rounds_holds_inside_the_band_and_exits():
    assert venue.rebalance(0.30, 0, 10_000, 100, 1, 0.02) == 30
    assert venue.rebalance(0.31, 30, 10_000, 100, 1, 0.02) == 30          # inside the band
    assert venue.rebalance(-0.30, 30, 10_000, 100, 1, 0.02) == -30
    assert venue.rebalance(0.0, 1, 10_000, 100, 1, 0.02) == 0             # an exit ignores the band
    assert venue.rebalance(0.04, 0, 10_000, 1000, 1, 0.02) == 0           # less than half a contract


def test_contract_engine_books_dollars():
    ix = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    o = pd.DataFrame({"A": [100.0, 100.0, 110.0, 110.0]}, ix)
    f = pd.DataFrame({"A": [0.0, 0.0, 0.001, 0.0]}, ix)
    w = pd.DataFrame({"A": [0.5, 0.5, 0.0, 0.0]}, ix)
    r = venue.run(w, o, f, {"A": venue.Contract("A", 1.0, 2.0, 1.0)}, 1000, 0.1)
    # buy 5 at $3 each, +$10 a coin, pay 0.1% funding on $550, sell 5 at $3 each
    assert r.weights["A"].tolist() == [0, 5, 5, 0]
    assert 1000 * (1 + r.returns).prod() == pytest.approx(1000 - 15 + 50 - 0.55 - 15)


def test_contract_engine_matches_the_weight_engine_when_contracts_are_tiny(market):
    cols = ["BTCUSDT", "ETHUSDT"]
    w = target({k: v[cols] for k, v in market.items()}, Config(universes=(2,)))
    a = engine.run(w, market["open"], market["funding"], band=0.02, costs=np.zeros(2)).returns
    free = {c: venue.Contract(c, 1e-5, 0.0, 0.0) for c in cols}
    b = venue.run(w, market["open"], market["funding"], free, 10_000, 0.02).returns
    assert (1 + a).prod() == pytest.approx((1 + b).prod(), abs=1e-4)


class FakeIB:
    """Just enough of ib_async.IB: hourly bars, one contract per symbol, orders that fill at once."""
    def __init__(self, close, accounts=("DU1",), fills=True):
        self.close, self.accounts, self.fills, self.pos, self.sent = close, accounts, fills, {}, []

    def connect(self, **kw): self.kw = kw
    def disconnect(self): self.kw = None
    def managedAccounts(self): return list(self.accounts)
    def sleep(self, s): pass
    def cancelOrder(self, o): self.cancelled = True
    def positions(self, account): return [NS(contract=c, position=n) for c, n in self.pos.values()]

    def reqContractDetails(self, q):
        spec = next(c for c in SPECS.values() if c.symbol == q.symbol)
        return [NS(contract=NS(symbol=q.symbol, currency="USD", exchange="X", multiplier=str(m), conId=hash((q.symbol, e)),
                               lastTradeDateOrContractMonth=e))
                for m, e in ((spec.size, "20301220"), (spec.size, "20270129"), (spec.size * 10, "20351220"))]

    def reqHistoricalData(self, c, end, duration, *a, **kw):
        s = self.close[next(k for k, v in SPECS.items() if v.symbol == c.symbol)]
        end = pd.Timestamp(end)
        s = s[(s.index <= end) & (s.index > end - pd.Timedelta(days=int(duration.split()[0])))]
        return [NS(date=t.to_pydatetime(), close=x) for t, x in s.items()]

    def placeOrder(self, c, o):
        self.sent.append(o)
        if self.fills:
            n = self.pos.get(c.conId, (c, 0))[1] + (1 if o.action == "BUY" else -1) * o.totalQuantity
            self.pos[c.conId] = (c, n)
        return NS(order=o, isDone=lambda: self.fills)


def test_only_paper_ports_and_accounts_are_accepted(market):
    for port in (4001, 7496, 1234):
        with pytest.raises(NotPaper):
            PaperBroker("127.0.0.1", port, SPECS)
    for ids in ((), ("U123",), ("DU1", "U123"), ("DU1", "DU2")):
        ib = FakeIB(market["close"], ids)
        with pytest.raises(NotPaper), PaperBroker("127.0.0.1", 4002, SPECS, ib=ib):
            pass
        assert ib.kw is None                                              # hung up


def test_ibkr_prices_give_the_same_targets_as_the_panel_and_drop_the_open_bar(market):
    now = market["close"].index[-1] + pd.Timedelta(minutes=30)            # the last bar is still forming
    with PaperBroker("127.0.0.1", 4002, SPECS, ib=FakeIB(market["close"])) as b:
        assert b.listed["BTCUSDT"].lastTradeDateOrContractMonth == "20301220"
        d = b.fetch(now)
        with pytest.raises(NotPaper):
            b.sync({"BTCUSDT": 1}, {})                                      # read-only by default
    assert d["close"].index[-1] == market["close"].index[-2]
    cfg = Config(universes=(2,), gate=False)
    want = target({k: v[list(SPECS)].iloc[:-1] for k, v in market.items()}, cfg).iloc[-1]
    assert (target(d, cfg).iloc[-1] - want).abs().max() < 0.01


def test_sync_reaches_the_ledger_and_retries_unfilled_orders(market):
    last = market["close"].iloc[-1].to_dict()
    ib = FakeIB(market["close"], fills=False)
    with PaperBroker("127.0.0.1", 4002, SPECS, readonly=False, ib=ib) as b:
        assert b.sync({"BTCUSDT": 3}, last, wait_s=1)["BIP"] == dict(held=0, wanted=3) and ib.cancelled
        ib.fills = True
        assert b.sync({"BTCUSDT": 3}, last)["BIP"]["held"] == 3
        n = len(ib.sent)
        b.sync({"BTCUSDT": 3}, last)
        assert len(ib.sent) == n                                          # already there, nothing sent
        assert b.sync({}, last) == {} and ib.sent[-1].action == "SELL" and not any(n for _, n in ib.pos.values())


def test_a_coin_the_broker_does_not_list_is_reported_and_the_rest_still_trade(market):
    last = market["close"].iloc[-1].to_dict()
    specs = {**SPECS, "ADAUSDT": venue.Contract("ADP", 1000, 0.31, 1e-4)}
    ib = FakeIB(market["close"])
    ask = ib.reqContractDetails
    ib.reqContractDetails = lambda q: [] if q.symbol == "ADP" else ask(q)
    with PaperBroker("127.0.0.1", 4002, specs, readonly=False, ib=ib) as b:
        got = b.sync({"BTCUSDT": 3, "ADAUSDT": 1}, last)
        assert got["BIP"]["held"] == 3 and got["ADP"] == "not listed by IBKR"
        with pytest.raises(LookupError, match="coinbase"):
            b.fetch(market["close"].index[-1])


def test_slippage_is_a_tick_or_the_measured_gap_whichever_is_more():
    c = venue.Contract("X", 10, 0.3, 0.01, slip_bps=5)
    assert c.cost(1.0) == pytest.approx(0.3 + 0.01 * 10)
    assert c.cost(100.0) == pytest.approx(0.3 + 0.05 * 10)
    assert len(venue.PERPS) == 20 and len(venue.BOOK) == 15


def test_a_dead_feed_freezes_the_account(market, tmp_path):
    old = market["close"][list(SPECS)].copy()
    now = old.index[-1] + pd.Timedelta(hours=1)
    old.loc[old.index[-5]:, "ETHUSDT"] = np.nan                           # one contract stops trading
    d = tidy({k: old[k].dropna() for k in SPECS}, now)
    assert PaperAccount(tmp_path / "p.json", contracts=SPECS).step(d, now)["why"] == "stale prices"


def test_coinbase_prices_page_through_history_and_check_the_contract(market, monkeypatch):
    c = market["close"]
    now = c.index[-1] + pd.Timedelta(minutes=30)
    calls = []

    def fake(client, path, **q):
        if path == "/product_book":
            return {"pricebook": {"bids": [{"price": "99"}], "asks": [{"price": "101"}]}}
        spec = next(s for s in SPECS.values() if coinbase.PRODUCTS[s.symbol] in path)
        if not path.endswith("candles"):
            return {"future_product_details": {"contract_size": str(spec.size), "funding_rate": "0.00001"}}
        calls.append(q)
        s = c[next(k for k, v in SPECS.items() if v is spec)]
        s = s[(s.index.as_unit("s").asi8 >= q["start"]) & (s.index.as_unit("s").asi8 <= q["end"])]
        assert len(s) <= 350                                              # Coinbase's limit
        return {"candles": [{"start": str(int(t.timestamp())), **dict.fromkeys(("open", "high", "low", "close", "volume"), str(x))}
                            for t, x in s.items()][::-1]}

    monkeypatch.setattr(coinbase, "_get", fake)
    d = coinbase.fetch(SPECS, now)
    want = c[list(SPECS)].iloc[:-1]                                       # the last bar is still forming
    pd.testing.assert_frame_equal(d["close"], want.loc[d["close"].index[0]:], check_freq=False)
    assert len(calls) > 2 and d["funding_now"] == {"BTCUSDT": 1e-5, "ETHUSDT": 1e-5}
    with pytest.raises(ValueError, match="coins per contract"):
        coinbase.fetch({**SPECS, "BTCUSDT": venue.Contract("BIP", 0.7, 0.3, 5.0)}, now)


def test_the_ledger_charges_funding_for_every_hour_held(market, tmp_path):
    two = {k: v[list(SPECS)] for k, v in market.items()}
    cfg, eq = Config(gate=False, universes=(2,)), []
    for rate in (0.0, 1e-3):
        acct = PaperAccount(tmp_path / f"{rate}.json", 10_000, cfg, SPECS)
        for i in (-6, -5):                                                # one hour, same prices, two rates
            d = {k: v.iloc[:i] for k, v in two.items()} | {"funding_now": dict.fromkeys(SPECS, rate)}
            value = sum(n * SPECS[k].size * d["close"][k].iloc[-1] for k, n in acct.s["units"].items())
            acct.step(d, d["close"].index[-1] + pd.Timedelta(hours=1))
        eq.append(acct.s["equity"])
    assert value > 0 and eq[0] - eq[1] == pytest.approx(value * 1e-3)


# -- paper trader --------------------------------------------------------------------------------
def test_paper_trader_tracks_the_backtest_and_survives_restarts(market, tmp_path):
    f, cfg = tmp_path / "p.json", Config(gate=False, universes=(2,))
    two = {k: v[list(SPECS)] for k, v in market.items()}
    end = len(two["close"])
    steps = range(end - 96, end + 1)
    for i in steps:
        d = {k: v.iloc[:i] for k, v in two.items()}
        now = d["close"].index[-1] + pd.Timedelta(hours=1, seconds=5)
        rec = PaperAccount(f, 10_000, cfg, SPECS).step(d, now)       # a new object each hour = a restart
    s = json.loads(f.read_text())
    w = target(two, cfg)
    w = w[w.index >= two["close"].index[steps[0] - 1]]
    nxt = w.index[-1] + pd.Timedelta(hours=1)                             # so the last hour's move counts
    w.loc[nxt] = w.iloc[-1]
    o = two["close"].shift(1)
    o.loc[nxt] = two["close"].iloc[-1]
    r = venue.run(w, o, o * 0, SPECS, 10_000, cfg.band)
    assert s["equity"] / 10_000 - 1 == pytest.approx((1 + r.returns).prod() - 1, abs=0.001)
    assert rec["held"] and rec["state"] == "GREEN"
    assert PaperAccount(f, 10_000, cfg, SPECS).step(d, now) == {"action": "no new bar"}
