"""Analytics + static dashboard (docs/index.html, served by GitHub Pages) + markdown report."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import storage

DOCS = Path("docs")
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
START_CAPITAL = 100_000.0


def _num(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return float(x)


def live_metrics() -> dict:
    meta = storage.read_json("meta.json", {})
    eq = pd.DataFrame(storage.read_csv("equity.csv"))
    trades = pd.DataFrame(storage.read_csv("trades.csv"))
    out: dict = {"meta": meta, "generated": storage.now_iso()}
    start_eq = float(meta.get("start_equity", START_CAPITAL))
    if eq.empty:
        out["empty"] = True
        return out
    eq["date"] = pd.to_datetime(eq["date"]); eq = eq.set_index("date").sort_index()
    v = eq["equity"].astype(float)
    base_day = pd.Timestamp(meta.get("baseline_session", v.index[0]))
    curve = pd.concat([pd.Series([start_eq], index=[base_day]), v[v.index > base_day]])
    r = curve.pct_change().dropna()
    dd = curve / curve.cummax() - 1
    series = {"Strategy": curve}
    bfile = storage.STATE / "benchmarks.csv"
    if bfile.exists():
        b = pd.read_csv(bfile, index_col=0, parse_dates=True).sort_index()
        b = b[b.index >= base_day]
        for s in ("SPY", "MTUM"):
            if s in b and b[s].notna().any():
                bs = b[s].dropna()
                series[s] = START_CAPITAL * start_eq / START_CAPITAL * bs / bs.iloc[0]
    def stats(c: pd.Series) -> dict:
        rr = c.pct_change().dropna()
        d = c / c.cummax() - 1
        return {"value": _num(c.iloc[-1]), "total_return": _num(c.iloc[-1] / c.iloc[0] - 1),
                "max_dd": _num(d.min()), "vol": _num(rr.std() * math.sqrt(252)) if len(rr) > 2 else None,
                "sharpe": _num(rr.mean() / rr.std() * math.sqrt(252)) if len(rr) > 2 and rr.std() > 0 else None,
                "sortino": _num(rr.mean() / rr[rr < 0].std() * math.sqrt(252)) if (rr < 0).sum() > 2 else None}
    out["stats"] = {k: stats(s) for k, s in series.items()}
    st = out["stats"]["Strategy"]
    if "SPY" in series and len(r) > 5:
        br = series["SPY"].pct_change().reindex(r.index).fillna(0)
        st["beta_spy"] = _num(np.cov(r, br)[0, 1] / br.var()) if br.var() > 0 else None
    for s in ("SPY", "MTUM"):
        if s in out["stats"]:
            st[f"excess_vs_{s}"] = _num(st["total_return"] - out["stats"][s]["total_return"])
    out["curve"] = {k: [[d.strftime("%Y-%m-%d"), round(float(x), 2)] for d, x in s.items()] for k, s in series.items()}
    out["drawdown"] = [[d.strftime("%Y-%m-%d"), round(float(x), 5)] for d, x in dd.items()]
    out["pnl"] = {"total": _num(curve.iloc[-1] - start_eq), "start_equity": start_eq,
                  "cash": _num(float(eq["cash"].iloc[-1])), "invested": _num(float(eq["invested"].iloc[-1]))}
    def period(rule):
        rows = []
        for k, s in series.items():
            pr = s.resample(rule).last().pct_change()
            pr.iloc[0] = s.resample(rule).last().iloc[0] / s.iloc[0] - 1
            rows.append(pr.rename(k))
        t = pd.concat(rows, axis=1).dropna(how="all")
        return [{"period": i.strftime("%Y-%m-%d"), **{c: _num(t.at[i, c]) for c in t.columns}} for i in t.index]
    out["daily"] = period("D")[-15:]
    out["weekly"] = period("W-FRI")[-12:]
    out["monthly"] = period("ME")
    # holdings
    pos = storage.read_json("positions_broker.json", [])
    local = storage.read_json("positions.json", {})
    hold = []
    tot_eq = float(v.iloc[-1])
    for x in pos:
        s = x["symbol"]; lp = local.get(s, {})
        hold.append({"symbol": s, "qty": float(x["qty"]), "avg_entry": float(x["avg_entry_price"]),
                     "price": float(x["current_price"]), "value": float(x["market_value"]),
                     "weight": float(x["market_value"]) / tot_eq, "unrealized": float(x["unrealized_pl"]),
                     "unrealized_pct": float(x["unrealized_plpc"]), "stop": lp.get("stop"),
                     "sector": lp.get("sector", ""), "entry_date": lp.get("entry_date", ""),
                     "entry_reason": lp.get("entry_reason", "")})
    out["holdings"] = sorted(hold, key=lambda h: -h["value"])
    out["unrealized"] = sum(h["unrealized"] for h in hold)
    # trades / realized
    if not trades.empty:
        trades["realized_pnl"] = pd.to_numeric(trades["realized_pnl"], errors="coerce")
        closed = trades[(trades.side == "sell") & trades.realized_pnl.notna()]
        wins, losses = closed[closed.realized_pnl > 0], closed[closed.realized_pnl <= 0]
        notional = pd.to_numeric(closed["notional"], errors="coerce")
        rets = closed.realized_pnl / (notional - closed.realized_pnl)
        out["trade_stats"] = {"n_closed": len(closed), "win_rate": _num(len(wins) / len(closed)) if len(closed) else None,
                              "avg_win": _num(rets[closed.realized_pnl > 0].mean()) if len(wins) else None,
                              "avg_loss": _num(rets[closed.realized_pnl <= 0].mean()) if len(losses) else None,
                              "avg_win_usd": _num(wins.realized_pnl.mean()) if len(wins) else None,
                              "avg_loss_usd": _num(losses.realized_pnl.mean()) if len(losses) else None,
                              "realized": _num(closed.realized_pnl.sum())}
        out["trades"] = trades.fillna("").to_dict("records")[::-1]
    else:
        out["trade_stats"] = {"n_closed": 0, "realized": 0.0}
        out["trades"] = []
    out["runs"] = storage.read_jsonl("runs.jsonl")[-25:][::-1]
    out["alerts"] = storage.read_jsonl("alerts.jsonl")[-15:][::-1]
    out["rankings"] = storage.read_json("latest_rankings.json", {})
    decs = sorted((storage.STATE / "decisions").glob("*.json")) if (storage.STATE / "decisions").exists() else []
    out["last_decision"] = json.loads(decs[-1].read_text()) if decs else None
    return out


def build(backtest_file: str = "results/backtest_summary.json") -> Path:
    data = {"live": live_metrics()}
    bt = Path(backtest_file)
    data["backtest"] = json.loads(bt.read_text()) if bt.exists() else None
    import os
    data["trading_mode"] = os.environ.get("TRADING_MODE", "active")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(data, default=str))
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("")
    write_markdown(data["live"])
    return DOCS / "index.html"


def write_markdown(m: dict) -> None:
    meta = m.get("meta", {})
    lines = [f"# Momentum paper-trading report", f"_Generated {m.get('generated')}_", ""]
    if m.get("empty"):
        lines.append("No equity snapshots yet.")
    else:
        st = m["stats"]
        lines += [f"Experiment: {meta.get('start_date')} -> {meta.get('end_date')}  |  strategy `{meta.get('strategy_fingerprint')}`", "",
                  "| | Value | Return | Max drawdown | Sharpe | Volatility |", "|---|---:|---:|---:|---:|---:|"]
        for k, s in st.items():
            f = lambda x, p=True: "n/a" if x is None else (f"{x:+.2%}" if p else f"{x:.2f}")
            lines.append(f"| {k} | ${s['value']:,.0f} | {f(s['total_return'])} | {f(s['max_dd'])} | {f(s['sharpe'], False)} | {f(s['vol'])} |")
        lines += ["", "## Monthly returns", "| Month | " + " | ".join(st) + " |", "|---|" + "---:|" * len(st)]
        for row in m["monthly"]:
            lines.append(f"| {row['period'][:7]} | " + " | ".join("n/a" if row.get(k) is None else f"{row[k]:+.2%}" for k in st) + " |")
        ts = m["trade_stats"]
        lines += ["", f"Closed trades: {ts.get('n_closed')}, win rate: {ts.get('win_rate')}, realized P&L: {ts.get('realized')}"]
    Path("docs/report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print(build())
