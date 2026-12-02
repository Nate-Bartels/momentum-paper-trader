"""Pure strategy logic shared by the backtester and the live paper engine.

Nothing here talks to a broker or the network. Every function receives data "as of" the close of
one trading day and returns decisions to execute at the next session, so the backtest and the live
engine cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .indicators import zscore_row
from .params import Params

NON_STOCKS = {"SPY", "MTUM", "GLD", "QQQ", "IWM"}
SNAP_FIELDS = ["open", "high", "low", "close", "volume", "sma20", "sma50", "sma200", "r63", "r126",
               "r252_21", "rs126", "rs252_21", "vol63", "atr14", "atr_pct", "near_high", "prior5_high",
               "dollar_vol50", "vol_ratio", "history_len", "high20c", "low10c"]


@dataclass
class Position:
    symbol: str
    qty: int
    entry_price: float
    entry_date: str
    stop: float
    highest_close: float
    sector: str = "Unknown"
    entry_reason: str = ""

    def to_dict(self):
        return asdict(self)


def snapshot(ind: dict[str, pd.DataFrame], i: int, fields=SNAP_FIELDS) -> pd.DataFrame:
    """All indicator values at row i, one row per symbol."""
    return pd.DataFrame({f: ind[f].iloc[i] for f in fields if f in ind})


# --------------------------------------------------------------------------- regime
def regime(ind: dict[str, pd.DataFrame], i: int, p: Params, bench: str = "SPY") -> tuple[str, float, str]:
    """Return (state, exposure cap, explanation) using closes up to row i."""
    if p.regime == "none":
        return "strong", p.strong_exposure, "regime filter disabled"
    c = ind["close"][bench].iloc[: i + 1]
    m200 = ind["sma200"][bench].iloc[: i + 1]
    n = p.regime_confirm_days
    if len(c) < n or m200.iloc[-n:].isna().any():
        return "weak", p.weak_exposure, "insufficient SPY history"
    above = bool((c.iloc[-n:] > m200.iloc[-n:]).all())
    why = f"SPY {'above' if above else 'not above'} 200d MA for last {n} closes"
    ok = above
    if p.regime == "sma200_and_50":
        m50 = ind["sma50"][bench].iloc[i]
        ok = above and m50 > m200.iloc[-1]
        why += f"; 50d MA {'>' if m50 > m200.iloc[-1] else '<='} 200d MA"
    return ("strong", p.strong_exposure, why) if ok else ("weak", p.weak_exposure, why)


# --------------------------------------------------------------------------- ranking
def rank_universe(snap: pd.DataFrame, p: Params, raw_close: pd.Series | None = None) -> pd.DataFrame:
    """Score every liquid stock; returns a frame sorted best-first with score, rank_pct and components."""
    s = snap.drop(index=[x for x in NON_STOCKS if x in snap.index])
    px = raw_close.reindex(s.index) if raw_close is not None else s["close"]
    liquid = (px >= p.min_price) & (s["dollar_vol50"] >= p.min_dollar_vol) & (s["history_len"] >= p.min_history)
    s = s[liquid & s[["r63", "r126", "r252_21", "sma200", "near_high"]].notna().all(axis=1)].copy()
    if s.empty:
        return s.assign(score=[], rank_pct=[])
    m12, m6, m3 = s["r252_21"], s["r126"], s["r63"]
    if p.vol_adjust:
        v = s["vol63"].clip(lower=0.10)
        m12, m6, m3 = m12 / v, m6 / v, m3 / v
    comps = {
        "z_mom12_1": zscore_row(m12), "z_mom6": zscore_row(m6), "z_mom3": zscore_row(m3),
        "z_near_high": zscore_row(s["near_high"]), "z_volume": zscore_row(np.log(s["vol_ratio"].clip(0.2, 5))),
    }
    for k, v in comps.items():
        s[k] = v.fillna(0.0)
    s["score"] = (p.w_mom12_1 * s["z_mom12_1"] + p.w_mom6 * s["z_mom6"] + p.w_mom3 * s["z_mom3"]
                  + p.w_near_high * s["z_near_high"] + p.w_volume * s["z_volume"])
    s = s.sort_values("score", ascending=False)
    s["rank"] = np.arange(1, len(s) + 1)
    s["rank_pct"] = s["rank"] / len(s)          # 0.01 = top 1%
    return s


def entry_check(row: pd.Series, p: Params) -> tuple[bool, str]:
    """Objective entry rules for one ranked stock. Returns (ok, reason-or-failure)."""
    if row["rank_pct"] > p.entry_top_pct:
        return False, f"rank {row['rank_pct']:.1%} outside top {p.entry_top_pct:.0%}"
    if not row["close"] > row["sma200"]:
        return False, "below 200d MA"
    if not row["close"] > row["sma50"]:
        return False, "below 50d MA"
    if p.require_rs_positive and not (row.get("rs126", np.nan) > 0):
        return False, "6m return not above SPY"
    ext = (row["close"] - row["sma50"]) / row["atr14"] if row["atr14"] > 0 else np.inf
    if ext > p.max_extension_atr:
        return False, f"too extended ({ext:.1f} ATR above 50d MA)"
    if p.breakout == "always" and not row["close"] > row["prior5_high"]:
        return False, "no breakout above prior 5-day high"
    if p.breakout == "pullback":
        pulled = row["low10c"] <= row["high20c"] * (1 - p.pullback_depth)
        if pulled and not row["close"] > row["prior5_high"]:
            return False, "in pullback without close above prior 5-day high"
    why = (f"rank #{int(row['rank'])} ({row['rank_pct']:.1%}), score {row['score']:.2f}; "
           f"12-1m {row['r252_21']:+.0%}, 6m {row['r126']:+.0%} (vs SPY {row.get('rs126', np.nan):+.0%}), "
           f"3m {row['r63']:+.0%}; above 50/200d MA; {row['near_high']:.0%} of 52w high")
    return True, why


# --------------------------------------------------------------------------- stops & exits
def initial_stop(entry: float, atr: float, p: Params) -> float:
    if p.stop in ("atr", "trail_atr") and np.isfinite(atr) and atr > 0:
        return entry - p.stop_atr_mult * atr
    return entry * (1 - p.stop_pct)


def updated_stop(pos: Position, close: float, atr: float, p: Params) -> float:
    """Stops only ever ratchet up."""
    pos.highest_close = max(pos.highest_close, close)
    new = pos.stop
    if p.stop == "trail_atr" and np.isfinite(atr):
        new = max(new, pos.highest_close - p.stop_atr_mult * atr)
    elif p.stop == "trail_pct":
        new = max(new, pos.highest_close * (1 - p.stop_pct))
    return new


def close_exit_signals(pos: Position, ind: dict, i: int, p: Params, ranks: pd.DataFrame | None) -> str | None:
    """Exit rules evaluated on closing prices (executed next session). First rule that fires wins."""
    sym = pos.symbol
    n = p.trend_exit_days                      # 0 disables the 50-day-MA trend exit
    if n > 0 and i - n + 1 >= 0:
        c = ind["close"][sym].iloc[i - n + 1: i + 1]
        m = ind["sma50"][sym].iloc[i - n + 1: i + 1]
        if len(c) == n and (c < m).all():
            return f"trend exit: closed below 50d MA {n} sessions in a row"
    if ind["close"][sym].iloc[i] <= pos.stop:
        return f"stop: close {ind['close'][sym].iloc[i]:.2f} at/below stop {pos.stop:.2f}"
    if ranks is not None and p.exit_rank_pct > 0:
        if sym not in ranks.index:
            return "momentum deterioration: no longer ranked (failed liquidity/data filter)"
        rp = ranks.at[sym, "rank_pct"]
        if rp > p.exit_rank_pct:
            return f"momentum deterioration: rank fell to {rp:.0%} (exit threshold top {p.exit_rank_pct:.0%})"
    return None


# --------------------------------------------------------------------------- portfolio construction
def size_weight(row: pd.Series, p: Params, median_vol: float) -> float:
    if p.sizing == "risk":
        stop_dist = (p.stop_atr_mult * row["atr14"] / row["close"]) if p.stop in ("atr", "trail_atr") else p.stop_pct
        w = p.risk_per_trade / max(stop_dist, 1e-4)
    elif p.sizing == "inv_vol":
        w = p.target_weight * median_vol / max(row["vol63"], 0.05)
    else:
        w = p.target_weight
    return float(min(w, p.max_weight))


def plan_entries(ranks: pd.DataFrame, holdings: dict[str, Position], equity: float, invested: float,
                 exposure_cap: float, p: Params, sectors: dict[str, str],
                 returns: pd.DataFrame | None = None) -> tuple[list[dict], list[dict]]:
    """Pick new buys. Returns (orders, rejections) where each order = {symbol, weight, dollars, reason}."""
    orders, rejected = [], []
    slots = p.max_positions - len(holdings)
    room = exposure_cap * equity - invested
    sec_count: dict[str, int] = {}
    for h in holdings.values():
        sec_count[h.sector] = sec_count.get(h.sector, 0) + 1
    median_vol = float(ranks["vol63"].median()) if len(ranks) else 0.3
    for sym, row in ranks.iterrows():
        if slots <= 0 or room < 0.02 * equity:
            break
        if row["rank_pct"] > p.entry_top_pct:
            break
        if sym in holdings:
            continue
        ok, why = entry_check(row, p)
        if not ok:
            rejected.append({"symbol": sym, "reason": why}); continue
        sec = sectors.get(sym, "Unknown")
        if sec_count.get(sec, 0) >= p.max_per_sector:
            rejected.append({"symbol": sym, "reason": f"sector cap ({sec} already {p.max_per_sector})"}); continue
        if returns is not None and holdings:
            held = [h for h in holdings if h in returns.columns] + [o["symbol"] for o in orders]
            if held and sym in returns.columns:
                cm = returns[held].corrwith(returns[sym]).max()
                if np.isfinite(cm) and cm > p.max_corr:
                    rejected.append({"symbol": sym, "reason": f"correlation {cm:.2f} with existing holding"}); continue
        w = min(size_weight(row, p, median_vol), room / equity)
        if w < 0.02:
            break
        orders.append({"symbol": sym, "weight": w, "dollars": w * equity, "reason": why, "sector": sec,
                       "atr14": float(row["atr14"]), "close": float(row["close"])})
        sec_count[sec] = sec_count.get(sec, 0) + 1
        slots -= 1
        room -= w * equity
    return orders, rejected


def regime_trims(holdings: dict[str, Position], values: dict[str, float], equity: float, cap: float,
                 ranks: pd.DataFrame | None, tolerance: float = 0.05) -> list[tuple[str, str]]:
    """If gross exposure exceeds the cap (+tolerance) sell weakest-ranked positions until it doesn't."""
    gross = sum(values.values())
    if gross <= (cap + tolerance) * equity:
        return []
    def rk(s):
        return ranks.at[s, "rank_pct"] if ranks is not None and s in ranks.index else 1.0
    out = []
    for s in sorted(holdings, key=rk, reverse=True):
        if gross <= cap * equity:
            break
        out.append((s, f"regime: market weak, exposure {gross / equity:.0%} > cap {cap:.0%}; sold weakest-ranked"))
        gross -= values.get(s, 0.0)
    return out
