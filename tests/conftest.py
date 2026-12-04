import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_bars(n_days=320, n_syms=30, end="2026-11-30", seed=0):
    """Synthetic long-format daily bars: half the stocks trend up strongly, half drift; SPY/MTUM gentle uptrend."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=n_days)
    rows = []
    syms = [f"S{i:02d}" for i in range(n_syms)] + ["SPY", "MTUM", "GLD"]
    for k, s in enumerate(syms):
        drift = 0.003 if (k < n_syms // 2) else -0.0002
        if s in ("SPY", "MTUM", "GLD"):
            drift = 0.0005
        r = drift + rng.normal(0, 0.01, n_days)
        c = 50 * np.exp(np.cumsum(r))
        for d, px in zip(dates, c):
            rows.append((s, d, px * 0.995, px * 1.01, px * 0.99, px, 2_000_000))
    return pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"])


class FakeBroker:
    """In-memory stand-in for AlpacaPaper used by the engine tests."""
    def __init__(self, bars, today: date, is_open=False, holidays=()):
        self.bars, self.today, self.is_open, self.holidays = bars, today, is_open, set(holidays)
        self.orders, self.pos, self.cash = [], {}, 100_000.0

    def account(self):
        inv = sum(p["qty"] * p["price"] for p in self.pos.values())
        return {"account_number": "PA123", "equity": str(self.cash + inv), "cash": str(self.cash)}

    def clock(self):
        return {"is_open": self.is_open}

    def calendar(self, start, end):
        ds = pd.bdate_range(start, end)
        return [{"date": d.date().isoformat()} for d in ds if d.date() not in self.holidays]

    def positions(self):
        return [{"symbol": s, "qty": str(p["qty"]), "avg_entry_price": str(p["price"]), "current_price": str(p["price"]),
                 "market_value": str(p["qty"] * p["price"]), "unrealized_pl": "0", "unrealized_plpc": "0"}
                for s, p in self.pos.items()]

    def open_orders(self):
        return [o for o in self.orders if o["status"] == "new"]

    def orders_since(self, after):
        return list(self.orders)

    def submit_order(self, symbol, qty, side, tif, client_order_id, type_="market", stop_price=None):
        if any(o["client_order_id"] == client_order_id for o in self.orders):
            from mtrader.broker import BrokerError
            raise BrokerError("HTTP 422 duplicate client_order_id")
        o = {"id": f"o{len(self.orders)}", "symbol": symbol, "qty": str(qty), "side": side, "time_in_force": tif,
             "client_order_id": client_order_id, "type": type_, "stop_price": stop_price, "status": "new",
             "filled_qty": "0", "filled_avg_price": None, "filled_at": None}
        self.orders.append(o)
        return o

    def replace_stop(self, oid, qty, stop):
        for o in self.orders:
            if o["id"] == oid:
                o["qty"], o["stop_price"] = str(qty), stop

    def cancel(self, oid):
        for o in self.orders:
            if o["id"] == oid:
                o["status"] = "canceled"

    def daily_bars(self, symbols, start, end, feed="sip"):
        b = self.bars
        return b[b.symbol.isin(symbols) & (b.date >= pd.Timestamp(start)) & (b.date <= pd.Timestamp(str(end)[:10]))]

    def fill_all(self, price_of):
        """Simulate the open: fill every working market order."""
        for o in self.orders:
            if o["status"] == "new" and o["type"] == "market":
                px = price_of(o["symbol"]); q = int(o["qty"])
                o.update(status="filled", filled_qty=str(q), filled_avg_price=str(px), filled_at="2026-12-01T14:30:00Z")
                if o["side"] == "buy":
                    self.cash -= q * px; self.pos[o["symbol"]] = {"qty": q, "price": px}
                else:
                    self.cash += q * px; self.pos.pop(o["symbol"], None)


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    from mtrader import storage
    monkeypatch.setattr(storage, "STATE", tmp_path / "state")
    return tmp_path / "state"
