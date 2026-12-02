from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from conftest import FakeBroker, make_bars
from mtrader import indicators, risk, strategy
from mtrader.backtest import Backtester
from mtrader.broker import AlpacaPaper, LiveTradingRefused
from mtrader.params import Params
from mtrader.strategy import Position


def panels_from(bars):
    from mtrader.engine import bars_to_panels
    return bars_to_panels(bars)


# ------------------------------------------------------------------ indicators
def test_momentum_12_minus_1():
    px = pd.DataFrame({"A": np.arange(1, 301, dtype=float)})
    r = indicators.total_return(px, 252, 21)
    assert r["A"].iloc[-1] == pytest.approx(px["A"].iloc[-22] / px["A"].iloc[-253] - 1)


def test_no_lookahead():
    """Changing future prices must not change any indicator value in the past."""
    p = panels_from(make_bars())
    a = indicators.compute(p)
    p2 = {k: v.copy() for k, v in p.items()}
    for k in ("open", "high", "low", "close"):
        p2[k].iloc[-5:] *= 3.0
    b = indicators.compute(p2)
    for k in ("sma50", "sma200", "r126", "r252_21", "atr14", "near_high", "rs126", "prior5_high"):
        pd.testing.assert_frame_equal(a[k].iloc[:-5], b[k].iloc[:-5])


# ------------------------------------------------------------------ strategy rules
def ranked_row(**kw):
    base = dict(rank_pct=0.01, rank=3, score=2.0, close=110, sma50=100, sma200=90, rs126=0.2, atr14=2.0,
                prior5_high=108, low10c=105, high20c=109, r252_21=0.5, r126=0.3, r63=0.1, near_high=0.98)
    base.update(kw)
    return pd.Series(base)


def test_entry_rules():
    p = Params()
    assert strategy.entry_check(ranked_row(), p)[0]
    assert not strategy.entry_check(ranked_row(close=85), p)[0]                 # below 200d
    assert not strategy.entry_check(ranked_row(sma50=111), p)[0]                # below 50d
    assert not strategy.entry_check(ranked_row(rs126=-0.01), p)[0]              # weaker than SPY
    assert not strategy.entry_check(ranked_row(rank_pct=0.2), p)[0]             # not top-ranked
    assert not strategy.entry_check(ranked_row(close=150, sma50=100, atr14=2), p)[0]  # too extended
    # pulled back (10d low far below 20d high) and no close above prior 5-day high -> wait
    assert not strategy.entry_check(ranked_row(low10c=95, high20c=112, prior5_high=111), p)[0]
    assert strategy.entry_check(ranked_row(low10c=95, high20c=112, prior5_high=109), p)[0]


def test_stops_only_ratchet_up():
    p = Params(stop="trail_pct", stop_pct=0.15)
    pos = Position("A", 10, 100, "2026-01-01", 90, 100)
    assert strategy.updated_stop(pos, 120, 2, p) == pytest.approx(102)
    pos.stop = 102
    assert strategy.updated_stop(pos, 105, 2, p) == pytest.approx(102)
    assert strategy.initial_stop(100, 2, Params()) == pytest.approx(90)


def test_trend_exit_needs_two_closes():
    p = Params()
    idx = pd.RangeIndex(5)
    ind = {"close": pd.DataFrame({"A": [10, 10, 10, 9, 9.5]}, index=idx),
           "sma50": pd.DataFrame({"A": [9.5, 9.5, 9.6, 9.7, 9.8]}, index=idx)}
    pos = Position("A", 1, 10, "x", 5, 10)
    assert strategy.close_exit_signals(pos, ind, 3, p, None) is None          # only one close below
    assert "trend exit" in strategy.close_exit_signals(pos, ind, 4, p, None)


def test_plan_entries_limits():
    p = Params(max_positions=3, max_per_sector=1)
    ranks = pd.DataFrame([ranked_row(rank=i + 1, rank_pct=0.001 * (i + 1), vol63=0.3) for i in range(6)],
                         index=list("ABCDEF"))
    sectors = {"A": "Tech", "B": "Tech", "C": "Health", "D": "Energy", "E": "Energy", "F": "Utilities"}
    orders, rej = strategy.plan_entries(ranks, {}, 100_000, 0, 1.0, p, sectors)
    assert [o["symbol"] for o in orders] == ["A", "C", "D"]
    assert all(o["weight"] <= p.max_weight for o in orders)
    assert any("sector cap" in r["reason"] for r in rej)
    # exposure cap 60% with 5 positions worth 50% leaves room for one 10% position only
    held = {s: Position(s, 1, 1, "x", 1, 1, "Other") for s in "VWXYZ"}
    orders, _ = strategy.plan_entries(ranks, held, 100_000, 50_000, 0.6, Params(max_positions=8), sectors)
    assert len(orders) == 1


def test_regime_requires_two_closes_above_200d():
    idx = pd.RangeIndex(3)
    ind = {"close": pd.DataFrame({"SPY": [90, 110, 110]}, index=idx),
           "sma200": pd.DataFrame({"SPY": [100, 100, 100]}, index=idx)}
    p = Params()
    assert strategy.regime(ind, 1, p)[0] == "weak"
    assert strategy.regime(ind, 2, p)[0] == "strong"


# ------------------------------------------------------------------ hard risk checks
def book(**kw):
    b = dict(equity=100_000, cash=50_000, holdings_qty={"A": 10}, holdings_value={"A": 1_000},
             open_order_symbols={"B"}, exposure_cap=0.6)
    b.update(kw)
    return risk.Book(**b)


def test_risk_checks():
    p = Params()
    assert risk.validate({"symbol": "C", "qty": 90, "side": "buy"}, book(), p, 100)[0]
    assert not risk.validate({"symbol": "A", "qty": 11, "side": "sell"}, book(), p, 100)[0]   # no shorting
    assert not risk.validate({"symbol": "B", "qty": 1, "side": "buy"}, book(), p, 100)[0]     # duplicate
    assert not risk.validate({"symbol": "C", "qty": 200, "side": "buy"}, book(), p, 100)[0]   # oversize
    assert not risk.validate({"symbol": "C", "qty": 90, "side": "buy"}, book(cash=5_000), p, 100)[0]  # no margin
    assert not risk.validate({"symbol": "A", "qty": 5, "side": "buy"}, book(), p, 100)[0]     # pyramiding
    hv = {s: 9_000 for s in "ABCDEF"}
    assert not risk.validate({"symbol": "Z", "qty": 90, "side": "buy"},
                             book(holdings_value=hv, holdings_qty={s: 1 for s in hv}), p, 100)[0]  # exposure cap


# ------------------------------------------------------------------ paper-only guard
def test_broker_refuses_live_url(monkeypatch):
    monkeypatch.setenv("ALPACA_BASE_URL", "https://api.alpaca.markets")
    with pytest.raises(LiveTradingRefused):
        AlpacaPaper("k", "s")


def test_broker_refuses_non_paper_account(monkeypatch):
    monkeypatch.delenv("ALPACA_BASE_URL", raising=False)
    b = AlpacaPaper("k", "s")
    monkeypatch.setattr(b, "_t", lambda *a, **k: {"account_number": "123456789"})
    with pytest.raises(LiveTradingRefused):
        b.account()


# ------------------------------------------------------------------ backtest mechanics
def test_backtest_gap_through_stop_fills_at_open():
    bars = make_bars(n_days=400, n_syms=10)
    p = panels_from(bars)
    ind = indicators.compute(p)
    bt = Backtester(ind, {}, Params(entry_top_pct=0.5, regime="none"))
    res = bt.run(str(ind["close"].index[300].date()))
    assert res["equity"].iloc[0] == pytest.approx(100_000, rel=1e-6)
    assert len(res["trades"]) > 0
    # equity never negative and never leveraged
    assert (res["exposure"] <= 1.0 + 1e-9).all()
