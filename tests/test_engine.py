from datetime import date, datetime

import pandas as pd
import pytest

from conftest import FakeBroker, make_bars
from mtrader import engine, storage
from mtrader.params import Params

TODAY = date(2026, 12, 1)   # Tuesday; bars run through Monday 2026-11-30
P = Params(min_dollar_vol=1e6, entry_top_pct=0.5, max_extension_atr=99, breakout="none")


@pytest.fixture
def setup(state_dir, monkeypatch):
    bars = make_bars(end="2026-11-30")
    syms = sorted(set(bars.symbol) - {"SPY", "MTUM", "GLD"})
    monkeypatch.setattr(engine, "load_universe", lambda: (syms, {s: f"Sec{int(s[1:]) % 6}" for s in syms}))
    monkeypatch.setenv("TRADING_MODE", "active")
    return bars


def eng(broker, hhmm="08:15"):
    h, m = map(int, hhmm.split(":"))
    return engine.Engine(broker=broker, params=P, now=datetime(2026, 12, 1, h, m, tzinfo=engine.ET))


def test_preopen_run_places_opg_orders_once(setup):
    b = FakeBroker(setup, TODAY)
    msg = eng(b).run()
    buys = [o for o in b.orders if o["side"] == "buy"]
    assert buys and all(o["time_in_force"] == "opg" for o in buys), msg
    assert len(buys) <= P.max_positions
    assert sum(int(o["qty"]) * 60 for o in buys) < 100_000            # never more than cash
    # second invocation in the same session must not place anything new
    n = len(b.orders)
    msg2 = eng(b, "08:45").run()
    assert len(b.orders) == n and "already" in msg2
    # decision record and reasons were written
    assert (storage.STATE / "decisions" / "2026-12-01.json").exists()
    assert all("entry:" in r["reason"] for r in storage.read_jsonl("orders.jsonl"))


def test_fills_are_logged_and_stops_placed(setup):
    b = FakeBroker(setup, TODAY)
    eng(b).run()
    last = setup[setup.date == setup.date.max()].set_index("symbol")["close"]
    b.fill_all(lambda s: float(last[s]))
    b.is_open = True
    eng(b, "10:45").run()                                               # reconcile + ensure_stops
    trades = storage.read_csv("trades.csv")
    assert trades and all(t["reason"].startswith("entry:") for t in trades)
    stops = [o for o in b.orders if o["type"] == "stop" and o["status"] == "new"]
    assert {o["symbol"] for o in stops} == set(b.pos)
    for o in stops:
        assert float(o["stop_price"]) < float(last[o["symbol"]])


def test_holiday_does_nothing(setup):
    b = FakeBroker(setup, TODAY, holidays={TODAY})
    msg = eng(b).run()
    assert not b.orders and "closed" in msg


def test_kill_switch_paused(setup, monkeypatch):
    monkeypatch.setenv("TRADING_MODE", "paused")
    b = FakeBroker(setup, TODAY)
    msg = eng(b).run()
    assert not b.orders and "PAUSED" in msg


def test_stale_data_blocks_trading(setup):
    stale = setup[setup.date < pd.Timestamp("2026-11-30")]           # missing the previous session
    b = FakeBroker(stale, TODAY)
    with pytest.raises(engine.DataUnreliable):
        eng(b).run()
    assert not [o for o in b.orders if o["type"] == "market"]
    assert storage.read_jsonl("alerts.jsonl")


def test_too_late_in_session(setup):
    b = FakeBroker(setup, TODAY, is_open=True)
    msg = eng(b, "15:45").run()
    assert not b.orders and "too late" in msg


def test_engine_main_records_errors(setup, monkeypatch, capsys):
    monkeypatch.setattr(engine, "Engine", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert engine.main(["run"]) == 1
    assert storage.read_jsonl("runs.jsonl")[-1]["status"] == "error"


def test_dashboard_builds(setup, tmp_path, monkeypatch):
    from mtrader import report
    b = FakeBroker(setup, TODAY)
    e = eng(b); e.run()
    monkeypatch.chdir(tmp_path)
    storage.upsert_equity({"date": "2026-12-01", "equity": 100500, "cash": 30000, "invested": 70500,
                           "n_positions": 7, "spy_close": 600, "mtum_close": 200, "regime": "strong"})
    out = report.build(backtest_file="nope.json")
    html = out.read_text(encoding="utf-8")
    assert "const DATA = {" in html and "Strategy" in html
