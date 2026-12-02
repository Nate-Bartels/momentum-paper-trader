"""Download adjusted daily OHLCV history for backtesting (research only; the live engine uses Alpaca data).

Source: Yahoo Finance chart endpoint. Prices are split- and dividend-adjusted (total-return basis).
Usage: python scripts/fetch_history.py [start=2004-01-01]
"""
import sys, time, pathlib, datetime as dt, requests, pandas as pd

OUT = pathlib.Path("data/hist"); OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research)"}

def fetch(sym, start):
    p1 = int(pd.Timestamp(start).timestamp()); p2 = int(time.time())
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{sym}"
    for attempt in range(6):
        r = requests.get(url, params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,split",
                                      "includeAdjustedClose": "true"}, headers=UA, timeout=30)
        if r.status_code == 429:
            time.sleep(10 * (attempt + 1)); continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        res = r.json()["chart"]["result"]
        if not res or "timestamp" not in res[0]:
            return None
        res = res[0]; q = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
        df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                           "volume": q["volume"], "adjclose": adj or q["close"]},
                          index=pd.to_datetime(res["timestamp"], unit="s").tz_localize("UTC")
                          .tz_convert("America/New_York").normalize().tz_localize(None))
        df = df.dropna(subset=["close"])
        df = df[~df.index.duplicated(keep="last")]
        f = df["adjclose"] / df["close"]
        for c in ("open", "high", "low"):
            df[c] = df[c] * f
        df["raw_close"] = df["close"]; df["close"] = df["adjclose"]
        return df.drop(columns="adjclose")
    raise RuntimeError("rate limited")

def main(start="2004-01-01"):
    syms = pd.concat([pd.read_csv("config/universe.csv"), pd.read_csv("config/universe_extra.csv")])["symbol"]
    syms = list(dict.fromkeys(["SPY", "MTUM", "GLD", *syms]))
    missing = []
    for i, s in enumerate(syms):
        f = OUT / f"{s}.csv"
        if f.exists():
            continue
        try:
            df = fetch(s, start)
            if df is None or df.empty:
                missing.append(s)
            else:
                df.to_csv(f)
        except Exception as e:
            missing.append(s); print("ERR", s, e, flush=True)
        if i % 50 == 0:
            print(i, len(syms), s, flush=True)
        time.sleep(0.35)
    print("done; missing:", missing)

if __name__ == "__main__":
    main(*sys.argv[1:])
