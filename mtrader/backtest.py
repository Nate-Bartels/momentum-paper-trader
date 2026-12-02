"""Event-driven daily backtester using exactly the same rules as the live engine (mtrader.strategy).

Timing: signals use the close of day t; orders fill at the OPEN of day t+1 with slippage. Protective
stops rest at the "broker" and fill intraday at min(open, stop) - slippage, so overnight gaps through a
stop are filled at the (worse) open price, as they would be in reality.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import indicators, strategy
from .params import Params
from .strategy import Position


def load_panels(hist_dir="data/hist", symbols=None, start=None) -> dict[str, pd.DataFrame]:
    frames = {}
    for f in sorted(Path(hist_dir).glob("*.csv")):
        if symbols is not None and f.stem not in symbols:
            continue
        frames[f.stem] = pd.read_csv(f, index_col=0, parse_dates=True)
    idx = frames["SPY"].index
    if start:
        idx = idx[idx >= pd.Timestamp(start)]
    out = {}
    for fld in ("open", "high", "low", "close", "volume", "raw_close"):
        out[fld] = pd.DataFrame({s: d[fld] for s, d in frames.items() if fld in d}).reindex(idx)
    return out


class Backtester:
    def __init__(self, ind: dict, sectors: dict[str, str], p: Params, capital: float = 100_000.0,
                 raw_close: pd.DataFrame | None = None):
        self.ind, self.sectors, self.p, self.capital = ind, sectors, p, capital
        self.raw_close = raw_close
        self.dates = ind["close"].index
        self.syms = list(ind["close"].columns)
        self.col = {s: k for k, s in enumerate(self.syms)}
        A = lambda k: ind[k].to_numpy(dtype=float)
        self.O, self.H, self.L, self.C, self.ATR = A("open"), A("high"), A("low"), A("close"), A("atr14")
        self.lastC = ind["close"].ffill().to_numpy(dtype=float)

    def run(self, start: str, end: str | None = None) -> dict:
        p, slip = self.p, self.p.slippage_bps / 1e4
        d = self.dates
        i0 = int(d.searchsorted(pd.Timestamp(start)))
        i1 = len(d) - 1 if end is None else int(d.searchsorted(pd.Timestamp(end), side="right")) - 1
        cash, hold = self.capital, {}
        pend_sell: dict[str, str] = {}
        pend_buy: list[dict] = []
        trades, equity, expo = [], [], []

        def sell(sym, px, i, why):
            nonlocal cash
            pos = hold.pop(sym)
            cash += pos.qty * px - p.commission_per_share * pos.qty
            trades.append({"symbol": sym, "entry_date": pos.entry_date, "exit_date": str(d[i].date()),
                           "entry": pos.entry_price, "exit": px, "qty": pos.qty,
                           "pnl": pos.qty * (px - pos.entry_price), "ret": px / pos.entry_price - 1,
                           "entry_reason": pos.entry_reason, "exit_reason": why})

        for i in range(i0, i1 + 1):
            # 1) execute orders decided at yesterday's close, at today's open
            for sym, why in list(pend_sell.items()):
                if sym in hold:
                    k = self.col[sym]
                    o = self.O[i, k] if np.isfinite(self.O[i, k]) else self.lastC[i, k]
                    sell(sym, o * (1 - slip), i, why)
            pend_sell.clear()
            for od in pend_buy:
                k = self.col[od["symbol"]]
                o = self.O[i, k]
                if not np.isfinite(o) or od["symbol"] in hold:
                    continue
                px = o * (1 + slip)
                qty = int(min(od["dollars"], cash) // px)
                if qty <= 0:
                    continue
                cash -= qty * px + p.commission_per_share * qty
                hold[od["symbol"]] = Position(od["symbol"], qty, px, str(d[i].date()),
                                              strategy.initial_stop(px, od["atr14"], p), px,
                                              od["sector"], od["reason"])
            pend_buy = []
            # 2) resting stop orders, intraday
            for sym in list(hold):
                k = self.col[sym]
                lo, o = self.L[i, k], self.O[i, k]
                if np.isfinite(lo) and lo <= hold[sym].stop:
                    fill = min(o, hold[sym].stop) if np.isfinite(o) else hold[sym].stop
                    gap = " (gapped through stop at open)" if np.isfinite(o) and o < hold[sym].stop else ""
                    sell(sym, fill * (1 - slip), i, f"stop-loss hit at {hold[sym].stop:.2f}{gap}")
            # 3) mark to market at the close
            vals = {s: h.qty * self.lastC[i, self.col[s]] for s, h in hold.items()}
            eq = cash + sum(vals.values())
            equity.append((d[i], eq)); expo.append(sum(vals.values()) / eq if eq else 0)
            if i == i1:
                break
            # 4) decisions at the close for tomorrow's open
            for s, h in hold.items():
                h.stop = strategy.updated_stop(h, self.lastC[i, self.col[s]], self.ATR[i, self.col[s]], p)
            week_end = d[i + 1].isocalendar()[1] != d[i].isocalendar()[1] or (d[i + 1] - d[i]).days > 3
            month_end = d[i + 1].month != d[i].month
            state, cap, _ = strategy.regime(self.ind, i, p)
            ranks = None
            if week_end or state == "weak":
                snap = strategy.snapshot(self.ind, i)
                rc = self.raw_close.iloc[i] if self.raw_close is not None else None
                ranks = strategy.rank_universe(snap, p, rc)
            for s, h in hold.items():
                why = strategy.close_exit_signals(h, self.ind, i, p, ranks if week_end else None)
                if why:
                    pend_sell[s] = why
            remaining = {s: h for s, h in hold.items() if s not in pend_sell}
            for s, why in strategy.regime_trims(remaining, {s: vals[s] for s in remaining}, eq, cap, ranks):
                pend_sell[s] = why
            remaining = {s: h for s, h in hold.items() if s not in pend_sell}
            if month_end:  # monthly rebalance: trim winners that grew far above target
                for s in remaining:
                    if vals[s] / eq > p.trim_above_weight:
                        excess = int((vals[s] - p.target_weight * eq) / self.lastC[i, self.col[s]])
                        if 0 < excess < hold[s].qty:
                            px = self.lastC[i + 1, self.col[s]] if np.isfinite(self.O[i + 1, self.col[s]]) else None
                            o = self.O[i + 1, self.col[s]]
                            if np.isfinite(o):  # executed next open
                                cash += excess * o * (1 - slip)
                                hold[s].qty -= excess
                                trades.append({"symbol": s, "entry_date": hold[s].entry_date,
                                               "exit_date": str(d[i + 1].date()), "entry": hold[s].entry_price,
                                               "exit": o * (1 - slip), "qty": excess,
                                               "pnl": excess * (o * (1 - slip) - hold[s].entry_price),
                                               "ret": o * (1 - slip) / hold[s].entry_price - 1,
                                               "entry_reason": hold[s].entry_reason,
                                               "exit_reason": f"monthly trim: weight above {p.trim_above_weight:.0%}"})
            if week_end:
                invested = sum(vals[s] for s in remaining)
                rets = self.ind["daily_ret"].iloc[max(0, i - 62): i + 1]
                orders, _ = strategy.plan_entries(ranks, remaining, eq, invested, cap, p, self.sectors, rets)
                pend_buy = orders
        # close book at the end, mark-to-market
        for s in list(hold):
            sell(s, self.lastC[i1, self.col[s]], i1, "end of backtest (mark-to-market)")
        eq = pd.Series(dict(equity), name="equity")
        return {"equity": eq, "trades": pd.DataFrame(trades), "exposure": pd.Series(expo, index=eq.index)}


# --------------------------------------------------------------------------- metrics
def metrics(eq: pd.Series, trades: pd.DataFrame | None = None, bench: pd.Series | None = None) -> dict:
    r = eq.pct_change().dropna()
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    dd = eq / eq.cummax() - 1
    out = {
        "total_return": eq.iloc[-1] / eq.iloc[0] - 1,
        "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
        "vol": r.std() * math.sqrt(252),
        "sharpe": r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else np.nan,
        "sortino": r.mean() / r[r < 0].std() * math.sqrt(252) if (r < 0).any() else np.nan,
        "max_dd": dd.min(),
    }
    out["calmar"] = out["cagr"] / abs(out["max_dd"]) if out["max_dd"] < 0 else np.nan
    if trades is not None and len(trades):
        w, l = trades[trades.pnl > 0], trades[trades.pnl <= 0]
        out.update(n_trades=len(trades), win_rate=len(w) / len(trades),
                   avg_win=w.ret.mean() if len(w) else 0.0, avg_loss=l.ret.mean() if len(l) else 0.0,
                   profit_factor=w.pnl.sum() / -l.pnl.sum() if l.pnl.sum() < 0 else np.nan)
    if bench is not None:
        b = bench.reindex(eq.index).ffill()
        br = b.pct_change().dropna()
        out["bench_total"] = b.iloc[-1] / b.iloc[0] - 1
        out["bench_cagr"] = (b.iloc[-1] / b.iloc[0]) ** (1 / yrs) - 1
        out["excess_cagr"] = out["cagr"] - out["bench_cagr"]
        cov = np.cov(r.reindex(br.index).fillna(0), br)
        out["beta"] = cov[0, 1] / cov[1, 1]
        # how often does a 6-month (126 session) holding period beat the benchmark?
        s6 = eq.pct_change(126).dropna(); b6 = b.pct_change(126).reindex(s6.index)
        out["pct_6m_windows_beating"] = float((s6 > b6).mean()) if len(s6) else np.nan
        out["median_6m_excess"] = float((s6 - b6).median()) if len(s6) else np.nan
    return out
