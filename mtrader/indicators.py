"""Technical indicators computed on wide panels (index = trading dates, columns = symbols).

Every value at row t uses only data up to and including the close of day t, so a signal
computed at row t may be acted on no earlier than the next session (t+1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(px: pd.DataFrame, n: int) -> pd.DataFrame:
    return px.rolling(n, min_periods=n).mean()


def total_return(px: pd.DataFrame, n: int, skip: int = 0) -> pd.DataFrame:
    """Return from t-n to t-skip (e.g. n=252, skip=21 -> classic 12-minus-1-month momentum)."""
    return px.shift(skip) / px.shift(n) - 1.0


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    prev = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev).abs(), (low - prev).abs()))
    return tr.rolling(n, min_periods=n).mean()


def compute(panels: dict[str, pd.DataFrame], benchmark: str = "SPY") -> dict[str, pd.DataFrame]:
    """Compute every indicator the strategy uses. `panels` needs open/high/low/close/volume."""
    c, h, l, v = panels["close"], panels["high"], panels["low"], panels["volume"]
    ind: dict[str, pd.DataFrame] = {k: panels[k] for k in ("open", "high", "low", "close", "volume")}
    ind["sma20"], ind["sma50"], ind["sma200"] = sma(c, 20), sma(c, 50), sma(c, 200)
    ind["r63"] = total_return(c, 63)
    ind["r126"] = total_return(c, 126)
    ind["r252_21"] = total_return(c, 252, 21)
    daily = c.pct_change(fill_method=None)
    ind["vol63"] = daily.rolling(63, min_periods=50).std() * np.sqrt(252)
    ind["atr14"] = atr(h, l, c, 14)
    ind["atr_pct"] = ind["atr14"] / c
    ind["high252"] = c.rolling(252, min_periods=200).max()
    ind["near_high"] = c / ind["high252"]
    ind["prior5_high"] = h.shift(1).rolling(5, min_periods=5).max()
    ind["dollar_vol50"] = (c * v).rolling(50, min_periods=40).mean()
    ind["vol_ratio"] = v.rolling(20, min_periods=15).mean() / v.rolling(50, min_periods=40).mean()
    ind["history_len"] = c.notna().cumsum()
    if benchmark in c.columns:
        b = c[benchmark]
        ind["rs126"] = ind["r126"].sub(total_return(b.to_frame(), 126)[benchmark], axis=0)
        ind["rs252_21"] = ind["r252_21"].sub(total_return(b.to_frame(), 252, 21)[benchmark], axis=0)
    ind["daily_ret"] = daily
    add_pullback_fields(ind)
    return ind


def zscore_row(s: pd.Series, clip: float = 3.0) -> pd.Series:
    """Cross-sectional z-score, winsorised at +/-clip to stop one outlier dominating."""
    s = s.astype(float)
    sd = s.std()
    if not np.isfinite(sd) or sd == 0:
        return s * 0.0
    return ((s - s.mean()) / sd).clip(-clip, clip)


def add_pullback_fields(ind: dict[str, pd.DataFrame]) -> None:
    c = ind["close"]
    ind["high20c"] = c.rolling(20, min_periods=20).max()
    ind["low10c"] = c.rolling(10, min_periods=10).min()
