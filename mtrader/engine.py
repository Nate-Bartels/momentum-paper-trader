"""Live paper-trading engine. Invoked by the scheduler several times a day; every invocation is idempotent.

    python -m mtrader.engine run      # reconcile, (once per session) decide + trade, maintain stops
    python -m mtrader.engine eod      # after the close: equity snapshot, reports, dashboard
    python -m mtrader.engine watchdog # alert if the system has stopped running

Decisions use completed daily bars up to the previous session's close and are executed in the current
session: market-on-open orders when run before 09:28 ET, otherwise plain market orders.
"""
from __future__ import annotations

import logging
import os
import sys
import traceback
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import alerts, indicators, risk, storage, strategy
from .broker import AlpacaPaper, BrokerError, LiveTradingRefused
from .params import Params, load
from .strategy import Position

ET = ZoneInfo("America/New_York")
log = logging.getLogger("mtrader.engine")
BENCH = ["SPY", "MTUM"]
EXPERIMENT_MONTHS = 6


def trading_mode() -> str:
    """Kill switch. Set the GitHub repository variable TRADING_MODE to active | paused | liquidate."""
    m = os.environ.get("TRADING_MODE", "active").strip().lower()
    return m if m in ("active", "paused", "liquidate") else "paused"


def load_universe() -> tuple[list[str], dict[str, str]]:
    u = pd.concat([pd.read_csv("config/universe.csv"), pd.read_csv("config/universe_extra.csv")])
    u = u.drop_duplicates("symbol")
    return list(u.symbol), dict(zip(u.symbol, u.sector))


def bars_to_panels(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {f: df.pivot(index="date", columns="symbol", values=f).sort_index()
            for f in ("open", "high", "low", "close", "volume")}


class DataUnreliable(RuntimeError):
    pass


def validate_data(panels, prev_session: date, universe: list[str], holdings) -> None:
    c = panels["close"]
    if c.empty or c.index[-1].date() != prev_session:
        raise DataUnreliable(f"latest bar {c.index[-1].date() if len(c) else None} != previous session {prev_session}")
    last = c.iloc[-1]
    for b in BENCH:
        if not np.isfinite(last.get(b, np.nan)):
            raise DataUnreliable(f"benchmark {b} missing for {prev_session}")
    cov = last.reindex(universe).notna().mean()
    if cov < 0.90:
        raise DataUnreliable(f"only {cov:.0%} of the universe has a bar for {prev_session}")
    for s in holdings:
        if not (last.get(s, np.nan) > 0):
            raise DataUnreliable(f"no valid close for held position {s}")
    if len(c) < 260:
        raise DataUnreliable(f"only {len(c)} sessions of history")


class Engine:
    def __init__(self, broker: AlpacaPaper | None = None, params: Params | None = None, now: datetime | None = None):
        self.p, self.meta_cfg = (params, {}) if params else load()
        self.b = broker or AlpacaPaper()
        self.now = now or datetime.now(ET)
        self.meta = storage.read_json("meta.json", {})
        self.pos = storage.load_positions()
        self.universe, self.sectors = load_universe()

    # ------------------------------------------------------------------ helpers
    def sessions(self, start: date, end: date) -> list[date]:
        return [date.fromisoformat(d["date"]) for d in self.b.calendar(start.isoformat(), end.isoformat())]

    def heartbeat(self, mode: str, status: str, msg: str) -> None:
        storage.append_jsonl("runs.jsonl", {"time": storage.now_iso(), "mode": mode, "status": status,
                                            "message": msg, "trading_mode": trading_mode(),
                                            "strategy": self.p.fingerprint()})
        log.info("[%s] %s: %s", mode, status, msg)

    def record_trade(self, o: dict, reason: str, session: str, realized=None) -> None:
        qty = float(o.get("filled_qty") or 0)
        px = float(o.get("filled_avg_price") or 0)
        storage.append_csv("trades.csv", {
            "time": o.get("filled_at"), "session": session, "symbol": o["symbol"], "side": o["side"], "qty": qty,
            "price": round(px, 4), "notional": round(qty * px, 2), "reason": reason, "order_id": o["id"],
            "client_order_id": o.get("client_order_id"), "realized_pnl": "" if realized is None else round(realized, 2),
            "strategy_version": self.meta.get("strategy_fingerprint", self.p.fingerprint())}, storage.TRADE_FIELDS)

    # ------------------------------------------------------------------ reconciliation
    def reconcile(self) -> None:
        """Make local state agree with the broker and log every fill with the reason it was placed."""
        reasons = storage.read_json("order_reasons.json", {})
        seen = set(storage.read_json("recorded_fills.json", []))
        since = (self.now - timedelta(days=10)).isoformat()
        if self.meta.get("start_time"):
            since = max(since, self.meta["start_time"])
        for o in self.b.orders_since(since):
            if o["status"] not in ("filled", "partially_filled") or o["id"] in seen:
                continue
            if o["status"] == "partially_filled":
                continue  # wait until complete
            why = reasons.get(o.get("client_order_id") or "", {}).get("reason")
            if not why and o.get("type") == "stop":
                why = f"stop-loss: resting stop order at {o.get('stop_price')} triggered"
            why = why or "unknown (order not placed by this engine)"
            realized = None
            sym = o["symbol"]
            if o["side"] == "sell" and sym in self.pos:
                realized = float(o["filled_qty"]) * (float(o["filled_avg_price"]) - self.pos[sym].entry_price)
            if o["side"] == "buy" and sym in self.pos and self.pos[sym].qty == 0:
                self.pos[sym].entry_price = float(o["filled_avg_price"])
                self.pos[sym].highest_close = max(self.pos[sym].highest_close, float(o["filled_avg_price"]))
                info = reasons.get(o.get("client_order_id"), {})
                self.pos[sym].stop = strategy.initial_stop(self.pos[sym].entry_price, info.get("atr14", np.nan), self.p)
            self.record_trade(o, why, o.get("filled_at", "")[:10], realized)
            seen.add(o["id"])
        storage.write_json("recorded_fills.json", sorted(seen))
        broker_pos = {p_["symbol"]: p_ for p_ in self.b.positions()}
        for sym in list(self.pos):
            if sym not in broker_pos:
                if self.pos[sym].qty > 0 or self.pos[sym].entry_date < self.now.date().isoformat():
                    del self.pos[sym]     # sold (stop / exit) or a buy that never filled
            else:
                self.pos[sym].qty = int(float(broker_pos[sym]["qty"]))
        for sym, bp in broker_pos.items():
            if sym not in self.pos:      # position we did not know about (e.g. state restored from backup)
                px = float(bp["avg_entry_price"])
                self.pos[sym] = Position(sym, int(float(bp["qty"])), px, self.now.date().isoformat(),
                                         px * (1 - self.p.stop_pct), px, self.sectors.get(sym, "Unknown"),
                                         "adopted from broker during reconciliation")
                alerts.alert("Unknown position adopted", f"{sym} found at broker but not in local state")
            elif self.pos[sym].entry_price <= 0:
                self.pos[sym].entry_price = float(bp["avg_entry_price"])
        storage.save_positions(self.pos)

    def ensure_stops(self) -> None:
        """Every position must carry exactly one GTC stop order for its full quantity at the current stop."""
        if trading_mode() == "paused":
            pass  # stops are protective; keep them even when paused
        orders = self.b.open_orders()
        stops = {o["symbol"]: o for o in orders if o["type"] == "stop" and o["side"] == "sell"}
        busy = {o["symbol"] for o in orders if o["type"] != "stop"}
        for sym, pos in self.pos.items():
            if pos.qty <= 0 or sym in busy:
                continue
            o = stops.get(sym)
            if o is None:
                cid = f"mt-stop-{sym}-{self.now:%Y%m%d%H%M}"
                self.b.submit_order(sym, pos.qty, "sell", "gtc", cid, type_="stop", stop_price=pos.stop)
                self.remember_reason(cid, f"stop-loss: protective stop at {pos.stop:.2f}")
            elif int(float(o["qty"])) != pos.qty or abs(float(o["stop_price"]) - round(pos.stop, 2)) >= 0.01:
                self.b.replace_stop(o["id"], pos.qty, pos.stop)
        for sym, o in stops.items():
            if sym not in self.pos:
                self.b.cancel(o["id"])

    def remember_reason(self, cid: str, reason: str, **extra) -> None:
        r = storage.read_json("order_reasons.json", {})
        r[cid] = {"reason": reason, **extra}
        storage.write_json("order_reasons.json", r)

    # ------------------------------------------------------------------ main daily decision
    def run(self) -> str:
        acct = self.b.account()                      # also verifies this is a PAPER account
        clock = self.b.clock()
        today = self.now.date()
        sess = self.sessions(today - timedelta(days=10), today)
        if today not in sess:
            self.reconcile()
            return "market closed today (weekend/holiday); reconciled only"
        prev_session = [d for d in sess if d < today][-1]
        if not self.meta.get("start_date"):
            self.meta.update(start_date=today.isoformat(), start_time=self.now.isoformat(),
                             end_date=(pd.Timestamp(today) + pd.DateOffset(months=EXPERIMENT_MONTHS)).date().isoformat(),
                             start_equity=float(acct["equity"]), strategy_fingerprint=self.p.fingerprint(),
                             strategy_params=self.p.to_dict(), baseline_session=prev_session.isoformat())
            storage.write_json("meta.json", self.meta)
        self.reconcile()
        mode = trading_mode()
        if today.isoformat() >= self.meta["end_date"] and not self.meta.get("finished"):
            return self.finish("six-month experiment complete")
        if self.meta.get("finished"):
            return "experiment finished; no trading"
        if mode == "liquidate":
            return self.finish("kill switch set to LIQUIDATE", final=False)
        if mode == "paused":
            self.ensure_stops()
            return "kill switch PAUSED: no new orders (protective stops maintained)"
        if self.meta.get("last_decision_session") == today.isoformat():
            self.ensure_stops()
            return "decisions already made this session; stops maintained"
        if self.meta.get("halted"):
            return f"HALTED: {self.meta['halted']} (clear meta.halted after fixing)"
        t = self.now.time()
        pre_open = t < datetime.strptime("09:28", "%H:%M").time()
        if not pre_open and (not clock["is_open"] or t > datetime.strptime("15:30", "%H:%M").time()):
            self.ensure_stops() if clock["is_open"] else None
            return "too late in the session to trade safely; will decide next session"
        return self.decide_and_trade(acct, today, prev_session, tif="opg" if pre_open else "day")

    def decide_and_trade(self, acct, today, prev_session, tif) -> str:
        p = self.p
        syms = list(dict.fromkeys(self.universe + BENCH + list(self.pos)))
        start = (pd.Timestamp(prev_session) - pd.Timedelta(days=420)).date().isoformat()
        bars = self.b.daily_bars(syms, start, prev_session.isoformat())
        panels = bars_to_panels(bars)
        try:
            validate_data(panels, prev_session, self.universe, self.pos)
        except DataUnreliable as e:
            alerts.alert("Data unreliable - trading halted for this session", str(e), "error")
            self.ensure_stops()
            raise
        ind = indicators.compute(panels)
        i = len(ind["close"]) - 1
        snap = strategy.snapshot(ind, i)
        ranks = strategy.rank_universe(snap, p)
        state, cap, why_regime = strategy.regime(ind, i, p)
        # compared with the last decision that SUCCEEDED, so a failed Monday only delays the weekly review
        last_dec = self.meta.get("last_decision_session")
        last_dec = date.fromisoformat(last_dec) if last_dec else None
        week_start = last_dec is None or today.isocalendar()[:2] != last_dec.isocalendar()[:2]
        month_start = last_dec is not None and (today.year, today.month) != (last_dec.year, last_dec.month)
        equity, cash = float(acct["equity"]), float(acct["cash"])
        last = ind["close"].iloc[i]
        vals = {s: pos.qty * float(last.get(s, pos.entry_price)) for s, pos in self.pos.items()}
        for s, pos in self.pos.items():
            pos.stop = strategy.updated_stop(pos, float(last[s]), float(ind["atr14"][s].iloc[i]), p)

        sells: dict[str, str] = {}
        for s, pos in self.pos.items():
            if pos.qty <= 0:
                continue
            why = strategy.close_exit_signals(pos, ind, i, p, ranks if week_start else None)
            if why:
                sells[s] = why
        rem = {s: h for s, h in self.pos.items() if s not in sells and h.qty > 0}
        for s, why in strategy.regime_trims(rem, {s: vals[s] for s in rem}, equity, cap, ranks):
            sells[s] = why
        rem = {s: h for s, h in self.pos.items() if s not in sells and h.qty > 0}
        trims = {}
        if month_start:
            for s in rem:
                if vals[s] / equity > p.trim_above_weight:
                    q = int((vals[s] - p.target_weight * equity) / float(last[s]))
                    if 0 < q < rem[s].qty:
                        trims[s] = q
        buys, rejected = [], []
        if week_start:
            rets = ind["daily_ret"].iloc[max(0, i - 62): i + 1]
            buys, rejected = strategy.plan_entries(ranks, rem, equity, sum(vals[s] for s in rem), cap, p,
                                                   self.sectors, rets)

        # ---------------- execute with hard checks
        open_orders = self.b.open_orders()
        working = {o["symbol"] for o in open_orders if o["type"] != "stop"}
        stop_ids = {o["symbol"]: o["id"] for o in open_orders if o["type"] == "stop"}
        book = risk.Book(equity, cash + 0.0, {s: h.qty for s, h in self.pos.items() if h.qty > 0}, vals, working, cap)
        sess = today.strftime("%Y%m%d")
        log_rows = []

        def place(sym, qty, side, reason, **extra):
            ok, chk = risk.validate({"symbol": sym, "qty": qty, "side": side}, book, p, float(last.get(sym, np.nan)))
            row = {"time": storage.now_iso(), "session": today.isoformat(), "symbol": sym, "side": side, "qty": qty,
                   "reason": reason, "check": chk, "tif": tif}
            if not ok:
                row["status"] = "BLOCKED"
                alerts.alert("Order blocked by risk check", f"{side} {qty} {sym}: {chk}")
            else:
                if side == "sell" and sym in stop_ids:
                    self.b.cancel(stop_ids[sym])
                cid = f"mt-{sess}-{sym}-{side}"
                self.remember_reason(cid, reason, **extra)
                try:
                    o = self.b.submit_order(sym, qty, side, tif, cid)
                    row.update(status="SUBMITTED", order_id=o["id"], client_order_id=cid)
                    book.open_order_symbols.add(sym)
                    if side == "buy":
                        book.pending_buy_value += qty * float(last[sym]) * 1.02
                        book.n_pending_buys += 1
                    else:
                        book.cash += qty * float(last[sym]) * 0.98
                except BrokerError as e:
                    row.update(status="REJECTED", error=str(e)[:300])
                    alerts.alert("Order rejected by broker", f"{side} {qty} {sym}: {e}", "error")
            storage.append_jsonl("orders.jsonl", row)
            log_rows.append(row)

        for s, why in sells.items():
            place(s, self.pos[s].qty, "sell", why)
            book.holdings_qty.pop(s, None); book.holdings_value.pop(s, None)
        for s, q in trims.items():
            place(s, q, "sell", f"monthly rebalance: weight {vals[s] / equity:.0%} > {p.trim_above_weight:.0%}, trim to target")
        for od in buys:
            qty = int(od["dollars"] // (float(last[od["symbol"]]) * 1.02))
            if qty <= 0:
                continue
            reason = "entry: " + od["reason"]
            place(od["symbol"], qty, "buy", reason, atr14=od["atr14"])
            if log_rows[-1]["status"] == "SUBMITTED":
                st = strategy.initial_stop(float(last[od["symbol"]]), od["atr14"], p)
                self.pos[od["symbol"]] = Position(od["symbol"], 0, float(last[od["symbol"]]), today.isoformat(), st,
                                                  float(last[od["symbol"]]), od["sector"], reason)
        storage.save_positions(self.pos)

        # ---------------- decision record (what the engine saw and why)
        top = ranks.head(40)[["score", "rank_pct", "r252_21", "r126", "r63", "rs126", "near_high", "vol_ratio",
                              "atr_pct", "close", "sma50", "sma200"]].round(4)
        top.insert(0, "sector", [self.sectors.get(s, "Unknown") for s in top.index])
        watch = ["SN", "CPAY", "REGN", "IDXX", "ABNB", "HNGE"]
        watch_rows = {}
        for s in watch:
            if s in ranks.index:
                ok, why = strategy.entry_check(ranks.loc[s], p)
                watch_rows[s] = {"rank": int(ranks.at[s, "rank"]), "rank_pct": round(float(ranks.at[s, "rank_pct"]), 4),
                                 "eligible": ok, "detail": why}
            else:
                watch_rows[s] = {"rank": None, "eligible": False, "detail": "not ranked (liquidity/history filter)"}
        gld = {"close": float(last.get("GLD", np.nan)) if "GLD" in last else None}
        storage.write_json(f"decisions/{today.isoformat()}.json", {
            "session": today.isoformat(), "data_through": prev_session.isoformat(), "regime": state,
            "regime_detail": why_regime, "exposure_cap": cap, "weekly_review": week_start, "monthly_rebalance": month_start,
            "universe_ranked": len(ranks), "equity": equity, "cash": cash, "orders": log_rows, "rejected": rejected[:30],
            "top_ranked": top.reset_index(names="symbol").to_dict("records"), "watchlist": watch_rows,
            "strategy_fingerprint": p.fingerprint()})
        storage.write_json("latest_rankings.json", {"data_through": prev_session.isoformat(),
                                                    "rows": top.reset_index(names="symbol").to_dict("records")})
        self.meta.update(last_decision_session=today.isoformat(), regime=state, regime_detail=why_regime,
                         first_review_done=True)
        storage.write_json("meta.json", self.meta)
        n_sub = sum(r["status"] == "SUBMITTED" for r in log_rows)
        return (f"decided on data through {prev_session}: regime {state} (cap {cap:.0%}); {len(sells)} exits, "
                f"{len(trims)} trims, {len(buys)} entries; {n_sub} orders submitted ({tif})")

    def finish(self, why: str, final: bool = True) -> str:
        for o in self.b.open_orders():
            self.b.cancel(o["id"])
        n = 0
        clock = self.b.clock()
        tif = "day" if clock["is_open"] else "opg"
        for s, pos in self.pos.items():
            if pos.qty > 0:
                cid = f"mt-{self.now:%Y%m%d}-{s}-sell"
                self.remember_reason(cid, f"liquidation: {why}")
                try:
                    self.b.submit_order(s, pos.qty, "sell", tif, cid); n += 1
                except BrokerError as e:
                    alerts.alert("Liquidation order failed", f"{s}: {e}", "error")
        if final:
            self.meta.update(finished=True, finished_reason=why, finished_at=storage.now_iso())
        storage.write_json("meta.json", self.meta)
        alerts.alert("Liquidation", f"{why}: {n} sell orders submitted", "warning")
        return f"{why}: liquidating {n} positions"

    # ------------------------------------------------------------------ end of day
    def eod(self) -> str:
        acct = self.b.account()
        self.reconcile()
        if self.pos:
            try:
                self.ensure_stops()
            except BrokerError as e:
                alerts.alert("Could not maintain stops", str(e), "error")
        today = self.now.date()
        if today not in self.sessions(today, today):
            return "no session today"
        if self.b.clock()["is_open"] or self.now.time() < datetime.strptime("13:00", "%H:%M").time():
            return "market has not closed yet; no end-of-day snapshot taken"
        # the free data plan refuses anything from the last 15 minutes
        end = (self.now - timedelta(minutes=20)).isoformat(timespec="seconds")
        bars = self.b.daily_bars(BENCH, (today - timedelta(days=7)).isoformat(), end)
        bm = {s: float(g.sort_values("date").iloc[-1]["close"]) for s, g in bars.groupby("symbol")
              if g["date"].max().date() == today}
        positions = self.b.positions()
        storage.upsert_equity({"date": today.isoformat(), "equity": float(acct["equity"]), "cash": float(acct["cash"]),
                               "invested": sum(float(x["market_value"]) for x in positions),
                               "n_positions": len(positions), "spy_close": bm.get("SPY", ""),
                               "mtum_close": bm.get("MTUM", ""), "regime": self.meta.get("regime", "")})
        storage.write_json("positions_broker.json", positions)
        if self.meta.get("baseline_session"):
            # total-return (dividend-adjusted) benchmark series, re-fetched in full each day so that
            # dividends paid during the test are reflected consistently from the baseline onwards
            bb = self.b.daily_bars(BENCH, self.meta["baseline_session"], end)
            wide = bb.pivot(index="date", columns="symbol", values="close").sort_index()
            wide.index = wide.index.date
            wide.to_csv(storage.STATE / "benchmarks.csv", index_label="date")
        return f"equity {float(acct['equity']):,.2f}, {len(positions)} positions"


def watchdog(max_hours: float = 30.0) -> str:
    runs = storage.read_jsonl("runs.jsonl")
    ok = [r for r in runs if r["status"] == "ok"]
    if not ok:
        raise SystemExit("STALE: the engine has never completed a successful run")
    last = datetime.fromisoformat(ok[-1]["time"])
    age = (datetime.now(last.tzinfo) - last).total_seconds() / 3600
    if age > max_hours and datetime.now(ET).weekday() < 5:
        alerts.alert("Engine not running", f"last successful run was {age:.0f}h ago", "error")
        raise SystemExit(f"STALE: last successful run {age:.0f}h ago")
    return f"last successful run {age:.1f}h ago"


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    mode = (argv or sys.argv[1:] or ["run"])[0]
    if mode == "watchdog":
        print(watchdog()); return 0
    eng = None
    try:
        eng = Engine()
        msg = eng.run() if mode == "run" else eng.eod() if mode == "eod" else None
        if msg is None:
            raise SystemExit(f"unknown mode {mode}")
        eng.heartbeat(mode, "ok", msg)
        if mode == "eod":
            from . import report
            report.build()
        return 0
    except LiveTradingRefused as e:
        alerts.alert("LIVE TRADING REFUSED", str(e), "error")
        raise
    except Exception as e:
        tb = traceback.format_exc(limit=5)
        if eng is not None and not eng.meta.get("last_decision_session"):
            (storage.STATE / "meta.json").unlink(missing_ok=True)  # never traded: six months not started
        storage.append_jsonl("runs.jsonl", {"time": storage.now_iso(), "mode": mode, "status": "error",
                                            "message": f"{type(e).__name__}: {e}", "trading_mode": trading_mode()})
        alerts.alert(f"Engine error in '{mode}' run", f"{type(e).__name__}: {e}", "error")
        print(tb, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
