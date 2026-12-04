"""Reproduces the failures seen on the first live day (2026-12-03)."""
from datetime import date, datetime

import pytest
from conftest import FakeBroker, make_bars
from mtrader import engine, storage
from mtrader.broker import AlpacaPaper, BrokerError
from test_engine import P, TODAY, eng, setup  # noqa: F401


def test_symbols_translated_and_bad_ones_skipped(monkeypatch):
    monkeypatch.delenv("ALPACA_BASE_URL", raising=False)
    b = AlpacaPaper("k", "s")

    def req(method, url, **kw):
        syms = kw["params"]["symbols"].split(",")
        for s in syms:
            if "-" in s or s == "GONE":
                raise BrokerError(f'HTTP 400: {{"message":"invalid symbol: {s}"}}')
        return {"bars": {s: [dict(t="2026-12-02T05:00:00Z", o=1, h=1, l=1, c=1, v=1)] for s in syms}}
    monkeypatch.setattr(b, "_req", req)
    assert set(b.daily_bars(["BF-B", "GONE", "SPY"], "x", "y").symbol) == {"BF-B", "SPY"}
    monkeypatch.setattr(b, "_req", lambda *a, **k: (_ for _ in ()).throw(BrokerError("HTTP 403: no")))
    with pytest.raises(BrokerError):
        b.daily_bars(["SPY"], "x", "y")


def test_eod_stays_outside_last_15_minutes_and_waits_for_close(setup):  # noqa: F811
    b = FakeBroker(setup, TODAY); ends = []
    real = b.daily_bars
    b.daily_bars = lambda s, st, end, feed="sip": (ends.append(end), real(s, st, end))[1]
    b.is_open = True
    assert "not closed" in eng(b, "15:00").eod() and not ends
    b.is_open = False
    e = eng(b, "16:30"); e.meta["baseline_session"] = "2026-11-30"; e.eod()
    assert ends and all((e.now - datetime.fromisoformat(x)).total_seconds() >= 16 * 60 for x in ends)
    assert storage.read_csv("equity.csv")


def test_failed_monday_still_gets_weekly_review(setup):  # noqa: F811
    storage.write_json("meta.json", {"start_date": "2026-11-20", "end_date": "2027-05-20",
                                     "last_decision_session": "2026-11-27"})
    b = FakeBroker(setup, TODAY)          # Tuesday; Monday's decision never happened
    eng(b).run()
    assert any(o["side"] == "buy" for o in b.orders)


def test_failure_before_first_decision_does_not_start_clock(setup, monkeypatch):  # noqa: F811
    b = FakeBroker(setup, TODAY)
    b.daily_bars = lambda *a, **k: (_ for _ in ()).throw(BrokerError("down"))
    monkeypatch.setattr(engine, "Engine", lambda: _E(b))
    assert engine.main(["run"]) == 1
    assert not (storage.STATE / "meta.json").exists()


_Real = engine.Engine


def _E(b):
    return _Real(broker=b, params=P, now=datetime(2026, 12, 1, 8, 15, tzinfo=engine.ET))


def test_watchdog_fails_if_nothing_ever_succeeded(state_dir):
    storage.append_jsonl("runs.jsonl", {"time": storage.now_iso(), "mode": "run", "status": "error", "message": ""})
    with pytest.raises(SystemExit):
        engine.watchdog()
