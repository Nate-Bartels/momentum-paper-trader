"""Strategy parameters. The live run loads config/strategy.toml, which is frozen before the test starts."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Params:
    # --- universe / liquidity ---
    min_price: float = 10.0
    min_dollar_vol: float = 20e6          # 50-day average daily dollar volume
    min_history: int = 260                # trading days of history needed (12-1 momentum + 200d MA)
    # --- scoring weights (applied to cross-sectional z-scores) ---
    w_mom12_1: float = 0.30
    w_mom6: float = 0.30
    w_mom3: float = 0.15
    w_near_high: float = 0.15
    w_volume: float = 0.10
    vol_adjust: bool = False              # divide momentum returns by 63d volatility before ranking
    # --- entry filters ---
    entry_top_pct: float = 0.05           # must rank in top X% of the eligible universe
    require_rs_positive: bool = True      # 6-month return must beat SPY
    breakout: str = "pullback"            # none | always | pullback
    pullback_depth: float = 0.05          # "pulled back" = 10-day low close <= 20-day high close * (1-depth)
    max_extension_atr: float = 10.0       # skip if (close - SMA50) / ATR is above this (too extended)
    # --- portfolio construction ---
    max_positions: int = 8
    target_weight: float = 0.10
    max_weight: float = 0.10              # hard cap at entry, fraction of current equity
    sizing: str = "fixed"                 # fixed | risk | inv_vol
    risk_per_trade: float = 0.01          # for sizing="risk": equity fraction lost if stop hits
    max_per_sector: int = 3
    max_corr: float = 0.85                # 63d return correlation with any holding
    # --- market regime ---
    regime: str = "sma200"                # sma200 | sma200_and_50 | none
    regime_confirm_days: int = 2
    weak_exposure: float = 0.60
    strong_exposure: float = 1.00
    # --- exits ---
    stop: str = "fixed"                   # fixed | atr | trail_atr | trail_pct
    stop_pct: float = 0.10
    stop_atr_mult: float = 3.0
    trend_exit_days: int = 2              # closes below SMA50 in a row (0 = off)
    exit_rank_pct: float = 0.30           # weekly: exit if rank falls out of the top X% (0 = off)
    trim_above_weight: float = 0.20       # monthly: trim positions above this weight back to target
    # --- execution assumptions (backtest) ---
    slippage_bps: float = 10.0
    commission_per_share: float = 0.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def replace(self, **kw) -> "Params":
        return dataclasses.replace(self, **kw)


def load(path: str | Path = "config/strategy.toml") -> tuple[Params, dict]:
    """Return (params, meta). Unknown keys are an error so a typo can't silently fall back to a default."""
    raw = tomllib.loads(Path(path).read_text())
    meta = raw.get("meta", {})
    p = raw.get("strategy", {})
    known = {f.name for f in dataclasses.fields(Params)}
    bad = set(p) - known
    if bad:
        raise ValueError(f"unknown strategy keys in {path}: {sorted(bad)}")
    return Params(**p), meta
