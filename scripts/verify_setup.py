"""Read-only check of the Alpaca PAPER credentials and data access. Places no orders.

    ALPACA_API_KEY_ID=... ALPACA_API_SECRET_KEY=... python scripts/verify_setup.py
"""
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtrader.broker import AlpacaPaper  # noqa: E402

b = AlpacaPaper()
a = b.account()
print(f"paper account {a['account_number']}  status={a['status']}  equity=${float(a['equity']):,.2f}  cash=${float(a['cash']):,.2f}")
print("market clock:", b.clock())
end = date.today() - timedelta(days=1)
bars = b.daily_bars(["SPY", "MTUM", "SN", "HNGE"], (end - timedelta(days=10)).isoformat(), end.isoformat())
print(bars.groupby("symbol").tail(1).to_string(index=False))
print("positions:", len(b.positions()), " open orders:", len(b.open_orders()))
if abs(float(a["equity"]) - 100_000) > 1:
    print("NOTE: equity is not $100,000 - reset the paper account to $100,000 in the Alpaca dashboard before starting.")
print("OK - credentials work and point at the paper endpoint.")
