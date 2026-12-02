"""Build the scan universe (S&P 500 + 400 + 600 = S&P 1500) with GICS sectors from Wikipedia.

Output: config/universe.csv  (symbol, name, sector, index)
Liquidity / price filters are applied later at scan time using live data.
"""
import io, sys, pathlib, requests, pandas as pd

PAGES = {
    "SP500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "SP400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "SP600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
UA = {"User-Agent": "momentum-paper-trader/1.0 (research script)"}

def fetch(idx, url):
    html = requests.get(url, headers=UA, timeout=30).text
    for t in pd.read_html(io.StringIO(html)):
        cols = {c.lower(): c for c in map(str, t.columns)}
        sym = next((cols[c] for c in cols if c in ("symbol", "ticker symbol", "ticker")), None)
        sec = next((cols[c] for c in cols if "gics sector" in c), None)
        name = next((cols[c] for c in cols if c in ("security", "company")), None)
        if sym and sec:
            out = pd.DataFrame({"symbol": t[sym].astype(str).str.strip().str.replace(".", "-", regex=False),
                                "name": t[name] if name else "", "sector": t[sec], "index": idx})
            return out
    raise RuntimeError(f"no constituent table found for {idx}")

def main(out="config/universe.csv"):
    frames = [fetch(k, v) for k, v in PAGES.items()]
    df = pd.concat(frames).drop_duplicates("symbol")
    pathlib.Path(out).parent.mkdir(exist_ok=True, parents=True)
    df.sort_values("symbol").to_csv(out, index=False)
    print(df["index"].value_counts().to_string(), "\ntotal", len(df))

if __name__ == "__main__":
    main(*sys.argv[1:])
