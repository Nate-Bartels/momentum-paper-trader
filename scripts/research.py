"""Strategy research: compare variants on a TRAINING period, confirm on VALIDATION, then run the chosen
configuration exactly once on the untouched OUT-OF-SAMPLE period and freeze it into config/strategy.toml.

Selection rule (fixed before looking at any result):
  1. every variant is run on train (2006-2015) and validation (2016-2020), each from a fresh $100k;
  2. candidates = top 4 by training Sharpe ratio;
  3. pick the candidate with the best validation Sharpe, but only if it also beats the baseline's
     validation Sharpe; otherwise keep the baseline;
  4. the pick is then run once on 2021-01 .. latest (out-of-sample) and reported whatever the result.

Usage: python scripts/research.py [--quick]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtrader import indicators  # noqa: E402
from mtrader.backtest import Backtester, load_panels, metrics  # noqa: E402
from mtrader.params import Params  # noqa: E402

TRAIN = ("2006-01-01", "2015-12-31")
VALID = ("2016-01-01", "2020-12-31")
TEST = ("2021-01-01", None)
FULL = ("2006-01-01", None)

BASE = Params()
VARIANTS = {
    "baseline (proposal as given)": {},
    "stop: 3xATR fixed": {"stop": "atr"},
    "stop: 3xATR trailing": {"stop": "trail_atr"},
    "stop: 15% trailing": {"stop": "trail_pct", "stop_pct": 0.15},
    "stop: 20% trailing": {"stop": "trail_pct", "stop_pct": 0.20},
    "entry: no breakout rule": {"breakout": "none"},
    "entry: always require 5d breakout": {"breakout": "always"},
    "entry: no extension filter": {"max_extension_atr": 99.0},
    "rank: volatility-adjusted momentum": {"vol_adjust": True},
    "rank: no volume factor": {"w_volume": 0.0, "w_mom6": 0.35, "w_mom12_1": 0.35},
    "rank: pure 12-1 + 6m": {"w_mom12_1": 0.5, "w_mom6": 0.5, "w_mom3": 0.0, "w_near_high": 0.0, "w_volume": 0.0},
    "exit: looser rank exit (top 50%)": {"exit_rank_pct": 0.50},
    "exit: no rank exit": {"exit_rank_pct": 0.0},
    "exit: 50d trend exit after 3 closes": {"trend_exit_days": 3},
    "regime: 30% cap when weak": {"weak_exposure": 0.30},
    "regime: SPY>200d AND 50d>200d": {"regime": "sma200_and_50"},
    "regime: none (always 100%)": {"regime": "none"},
    "size: 1% risk-based": {"sizing": "risk"},
    "size: inverse volatility": {"sizing": "inv_vol"},
    "portfolio: 10 names, top 10%": {"max_positions": 10, "entry_top_pct": 0.10},
    "portfolio: 10 names x 10% (fully invested)": {"max_positions": 10},
    "portfolio: 12 names x 8.3%": {"max_positions": 12, "target_weight": 0.083, "max_weight": 0.083},
    "cost stress: 25 bps slippage": {"slippage_bps": 25.0},
    # ---- round 2 (added after round 1 showed the tight stop / 50d exits whipsaw; still selected on 2006-2020 only)
    "R2: wide exits, 8 names, regime 30%": {"breakout": "none", "stop_pct": 0.25, "trend_exit_days": 0,
        "exit_rank_pct": 0.20, "max_per_sector": 3, "weak_exposure": 0.30},
    "R2: wide exits, 10 names, regime 30%": {"breakout": "none", "stop_pct": 0.25, "trend_exit_days": 0,
        "exit_rank_pct": 0.20, "max_per_sector": 4, "weak_exposure": 0.30, "max_positions": 10},
    "R2: wide exits, 10 names, regime 30%, 15% stop": {"breakout": "none", "stop_pct": 0.15, "trend_exit_days": 0,
        "exit_rank_pct": 0.20, "max_per_sector": 4, "weak_exposure": 0.30, "max_positions": 10},
    "R2: wide exits, 10 names, regime 30%, 10d trend exit": {"breakout": "none", "stop_pct": 0.25, "trend_exit_days": 10,
        "exit_rank_pct": 0.20, "max_per_sector": 4, "weak_exposure": 0.30, "max_positions": 10},
    "R2: wide exits, 10 names, regime 0% when weak": {"breakout": "none", "stop_pct": 0.25, "trend_exit_days": 0,
        "exit_rank_pct": 0.20, "max_per_sector": 4, "weak_exposure": 0.0, "max_positions": 10},
}


def main(quick=False):
    t0 = time.time()
    uni = pd.concat([pd.read_csv("config/universe.csv"), pd.read_csv("config/universe_extra.csv")]).drop_duplicates("symbol")
    sectors = dict(zip(uni.symbol, uni.sector))
    panels = load_panels(symbols=set(uni.symbol) | {"SPY", "MTUM", "GLD"}, start="2004-01-01")
    print(f"loaded {panels['close'].shape[1]} symbols x {len(panels['close'])} days in {time.time()-t0:.0f}s", flush=True)
    ind = indicators.compute(panels)
    raw = panels["raw_close"]
    spy = panels["close"]["SPY"]
    # equal-weight universe benchmark (same survivorship-biased universe => controls for that bias)
    dr = ind["daily_ret"].drop(columns=["SPY", "MTUM", "GLD"], errors="ignore")
    liquid = (ind["dollar_vol50"].shift(1) >= BASE.min_dollar_vol) & (ind["history_len"].shift(1) >= 260)
    ew = (1 + dr.where(liquid).clip(-0.5, 1.0).mean(axis=1).fillna(0)).cumprod()

    def run(p: Params, period):
        bt = Backtester(ind, sectors, p, raw_close=raw)
        res = bt.run(period[0], period[1])
        m = metrics(res["equity"], res["trades"], spy)
        m["avg_exposure"] = float(res["exposure"].mean())
        return m, res

    rows = []
    names = list(VARIANTS)[: 4 if quick else None]
    for name in names:
        p = BASE.replace(**VARIANTS[name])
        t = time.time()
        mt, _ = run(p, TRAIN)
        mv, _ = run(p, VALID)
        rows.append({"name": name, **{f"train_{k}": v for k, v in mt.items()}, **{f"valid_{k}": v for k, v in mv.items()}})
        print(f"{name:42s} train CAGR {mt['cagr']:+.1%} SR {mt['sharpe']:.2f} DD {mt['max_dd']:.0%} | "
              f"valid CAGR {mv['cagr']:+.1%} SR {mv['sharpe']:.2f} DD {mv['max_dd']:.0%}  ({time.time()-t:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/variants.csv", index=False)

    # ---- selection (rule fixed in the docstring)
    base_valid = df.loc[df.name == names[0], "valid_sharpe"].iloc[0]
    eligible = df[~df.name.str.startswith("cost stress")]  # stress test is informational, not selectable
    cands = eligible.sort_values("train_sharpe", ascending=False).head(4)
    best = cands.sort_values("valid_sharpe", ascending=False).iloc[0]
    chosen = best["name"] if best["valid_sharpe"] > base_valid else names[0]
    # try combining the two best single changes if both improved train AND valid Sharpe vs baseline
    base_train = df.loc[df.name == names[0], "train_sharpe"].iloc[0]
    good = df[(df.train_sharpe > base_train) & (df.valid_sharpe > base_valid) & (df.name != names[0])
              & ~df.name.str.startswith("cost stress")]
    combo_note = ""
    if len(good) >= 2:
        g = good.sort_values("train_sharpe", ascending=False)
        merged = {}
        conflict = False
        for n in g.name.head(2):
            for k, v in VARIANTS[n].items():
                conflict |= k in merged and merged[k] != v
                merged[k] = v
        if not conflict:
            pc = BASE.replace(**merged)
            mt, _ = run(pc, TRAIN); mv, _ = run(pc, VALID)
            cname = "combo: " + " + ".join(g.name.head(2))
            VARIANTS[cname] = merged
            df = pd.concat([df, pd.DataFrame([{"name": cname, **{f"train_{k}": v for k, v in mt.items()},
                                                **{f"valid_{k}": v for k, v in mv.items()}}])], ignore_index=True)
            df.to_csv("results/variants.csv", index=False)
            sel = df[df.name == chosen].iloc[0]
            if mt["sharpe"] > sel["train_sharpe"] and mv["sharpe"] > sel["valid_sharpe"]:
                chosen = cname
            combo_note = f"Combination tested: {cname} (train SR {mt['sharpe']:.2f}, valid SR {mv['sharpe']:.2f})."
            print(combo_note, flush=True)
    print("CHOSEN:", chosen, flush=True)
    pf = BASE.replace(**VARIANTS[chosen])

    # ---- the one out-of-sample run + full period + baseline for reference
    periods = []
    for label, per in (("Training", TRAIN), ("Validation", VALID), ("Out-of-sample test", TEST), ("Full 2006-latest", FULL)):
        m, res = run(pf, per)
        e = res["equity"]
        ew_c = ew.reindex(e.index); ew_ret = ew_c.iloc[-1] / ew_c.iloc[0] - 1
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        m["ew_cagr"] = (1 + ew_ret) ** (1 / yrs) - 1
        periods.append({"period": label, "dates": f"{e.index[0].date()} – {e.index[-1].date()}", **m})
        if label.startswith("Full"):
            full_res = res
        print(label, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}, flush=True)
    mb, _ = run(BASE, TEST)
    e = full_res["equity"]
    curve = {"Strategy": e, "SPY": spy.reindex(e.index) / spy.reindex(e.index).iloc[0] * 100_000,
             "Equal-weight universe": ew.reindex(e.index) / ew.reindex(e.index).iloc[0] * 100_000}
    wk = lambda s: [[d.strftime("%Y-%m-%d"), round(float(v), 0)] for d, v in pd.concat([s.iloc[::5], s.iloc[-1:]]).dropna().items()]
    yearly = pd.DataFrame({k: v.resample("YE").last().pct_change() for k, v in curve.items()})
    yearly.iloc[0] = pd.Series({k: v.resample("YE").last().iloc[0] / v.iloc[0] - 1 for k, v in curve.items()})
    full_res["trades"].to_csv("results/full_period_trades.csv", index=False)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o

    summary = clean({
        "chosen": chosen, "params": pf.to_dict(), "fingerprint": pf.fingerprint(),
        "note": (f"Chosen configuration: '{chosen}'. Selected using training/validation data only; the out-of-sample "
                 f"row (2021–latest) was run once after the choice was frozen. Universe = current S&P 1500 members "
                 f"(survivorship-biased: delisted losers are missing), so compare against the equal-weight universe "
                 f"column as well as SPY. Fills at next open with {pf.slippage_bps:.0f} bps slippage per side; stops fill "
                 f"at the worse of stop or opening gap. {combo_note} Baseline (as proposed) out-of-sample: CAGR "
                 f"{mb['cagr']:+.1%}, Sharpe {mb['sharpe']:.2f}, max DD {mb['max_dd']:.0%}."),
        "periods": periods,
        "baseline_oos": mb,
        "variants": df[["name", "train_cagr", "train_sharpe", "train_max_dd", "valid_cagr", "valid_sharpe",
                        "valid_max_dd", "train_win_rate", "train_n_trades"]].to_dict("records"),
        "curve": {k: wk(v) for k, v in curve.items()},
        "yearly": {str(i.year): {k: yearly.at[i, k] for k in yearly.columns} for i in yearly.index},
    })
    Path("results/backtest_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
