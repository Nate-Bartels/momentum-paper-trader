"""Alpaca PAPER trading + market data client.

SAFETY: this module can only ever talk to Alpaca's paper-trading endpoint. The URL is a constant, any
attempt to configure another trading URL raises, and the account itself is checked to be a paper
account before any order is sent. There is no code path to a live brokerage.
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

import pandas as pd
import requests

PAPER_URL = "https://paper-api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"
log = logging.getLogger("mtrader.broker")


class LiveTradingRefused(RuntimeError):
    pass


class BrokerError(RuntimeError):
    pass


class AlpacaPaper:
    def __init__(self, key: str | None = None, secret: str | None = None, session: requests.Session | None = None):
        configured = os.environ.get("ALPACA_BASE_URL", PAPER_URL).rstrip("/")
        if configured != PAPER_URL:
            raise LiveTradingRefused(f"ALPACA_BASE_URL={configured!r} is not the paper endpoint; refusing to run")
        self.key = key or os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID")
        self.secret = secret or os.environ.get("ALPACA_API_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
        if not self.key or not self.secret:
            raise BrokerError("Alpaca paper API credentials missing (ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY)")
        self.s = session or requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret})
        self._paper_verified = False

    # ------------------------------------------------------------------ http with retries
    def _req(self, method: str, url: str, retries: int = 5, **kw) -> Any:
        assert url.startswith(PAPER_URL) or url.startswith(DATA_URL), url  # belt and braces
        delay = 2.0
        for attempt in range(retries):
            try:
                r = self.s.request(method, url, timeout=30, **kw)
            except requests.RequestException as e:
                err = f"network error: {e}"
            else:
                if r.status_code in (429, 500, 502, 503, 504):
                    err = f"HTTP {r.status_code}: {r.text[:200]}"
                elif r.status_code >= 400:
                    raise BrokerError(f"{method} {url} -> HTTP {r.status_code}: {r.text[:500]}")
                else:
                    return r.json() if r.content else None
            log.warning("%s %s failed (%s); retry %d/%d in %.0fs", method, url, err, attempt + 1, retries, delay)
            time.sleep(delay)
            delay = min(delay * 2, 60)
        raise BrokerError(f"{method} {url} failed after {retries} attempts: {err}")

    def _t(self, method, path, **kw):
        return self._req(method, PAPER_URL + path, **kw)

    # ------------------------------------------------------------------ account
    def account(self) -> dict:
        a = self._t("GET", "/v2/account")
        if not str(a.get("account_number", "")).upper().startswith("PA"):
            raise LiveTradingRefused(f"account {a.get('account_number')} does not look like a paper account")
        self._paper_verified = True
        return a

    def positions(self) -> list[dict]:
        return self._t("GET", "/v2/positions")

    def open_orders(self) -> list[dict]:
        return self._t("GET", "/v2/orders", params={"status": "open", "limit": 500, "nested": "false"})

    def orders_since(self, after_iso: str) -> list[dict]:
        return self._t("GET", "/v2/orders", params={"status": "all", "after": after_iso, "limit": 500,
                                                    "direction": "asc"})

    def clock(self) -> dict:
        return self._t("GET", "/v2/clock")

    def calendar(self, start: str, end: str) -> list[dict]:
        return self._t("GET", "/v2/calendar", params={"start": start, "end": end})

    def asset(self, symbol: str) -> dict:
        return self._t("GET", f"/v2/assets/{symbol}")

    # ------------------------------------------------------------------ orders
    def submit_order(self, symbol: str, qty: int, side: str, tif: str, client_order_id: str,
                     type_: str = "market", stop_price: float | None = None) -> dict:
        if not self._paper_verified:
            self.account()
        body = {"symbol": symbol, "qty": str(int(qty)), "side": side, "type": type_, "time_in_force": tif,
                "client_order_id": client_order_id[:48]}
        if stop_price is not None:
            body["stop_price"] = f"{stop_price:.2f}"
        return self._t("POST", "/v2/orders", json=body, retries=2)

    def replace_stop(self, order_id: str, qty: int, stop_price: float) -> dict:
        return self._t("PATCH", f"/v2/orders/{order_id}", json={"qty": str(int(qty)), "stop_price": f"{stop_price:.2f}"},
                       retries=2)

    def cancel(self, order_id: str) -> None:
        try:
            self._t("DELETE", f"/v2/orders/{order_id}", retries=2)
        except BrokerError as e:
            if "422" not in str(e) and "404" not in str(e):  # already filled / cancelled is fine
                raise

    # ------------------------------------------------------------------ market data
    def daily_bars(self, symbols: list[str], start: str, end: str, feed: str = "sip") -> pd.DataFrame:
        """Split+dividend adjusted daily bars as a long frame (symbol, date, o, h, l, c, v)."""
        # Our lists write share classes as BF-B; Alpaca wants BF.B. Results are mapped back.
        back = {s.replace("-", "."): s for s in symbols}
        wanted = list(back)
        rows = []
        for k in range(0, len(wanted), 200):
            chunk = wanted[k:k + 200]
            token = None
            while chunk:
                params = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": start, "end": end,
                          "adjustment": "all", "feed": feed, "limit": 10000}
                if token:
                    params["page_token"] = token
                try:
                    js = self._req("GET", DATA_URL + "/v2/stocks/bars", params=params)
                except BrokerError as e:
                    # One unknown ticker rejects the whole batch: drop only that ticker and retry.
                    # (validate_data still stops trading if too many stocks, or any holding, are missing.)
                    bad = re.search(r"invalid symbol: ([A-Za-z0-9.\-/]+)", str(e))
                    if not bad or bad.group(1) not in chunk:
                        raise
                    log.warning("Alpaca does not know %s; skipping it", bad.group(1))
                    chunk = [s for s in chunk if s != bad.group(1)]
                    continue
                for sym, bars in (js.get("bars") or {}).items():
                    for b in bars:
                        rows.append((back.get(sym, sym), b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"]))
                token = js.get("next_page_token")
                if not token:
                    break
        df = pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"])
        return df
