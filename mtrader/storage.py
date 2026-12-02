"""Persistent state kept as plain files in state/ (committed to git after every run => full audit trail)."""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .strategy import Position

STATE = Path(os.environ.get("MTRADER_STATE_DIR", "state"))

TRADE_FIELDS = ["time", "session", "symbol", "side", "qty", "price", "notional", "reason", "order_id",
                "client_order_id", "realized_pnl", "strategy_version"]
EQUITY_FIELDS = ["date", "equity", "cash", "invested", "n_positions", "spy_close", "mtum_close", "regime"]


def _p(name: str) -> Path:
    f = STATE / name
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(name: str, default):
    f = _p(name)
    return json.loads(f.read_text()) if f.exists() else default


def write_json(name: str, obj) -> None:
    f = _p(name)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(f)  # atomic, so a crash mid-write can't corrupt state


def append_jsonl(name: str, obj) -> None:
    with _p(name).open("a") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")


def read_jsonl(name: str) -> list[dict]:
    f = _p(name)
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def append_csv(name: str, row: dict, fields: list[str]) -> None:
    f = _p(name)
    new = not f.exists()
    with f.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_csv(name: str) -> list[dict]:
    f = _p(name)
    if not f.exists():
        return []
    with f.open(newline="") as fh:
        return list(csv.DictReader(fh))


def upsert_equity(row: dict) -> None:
    rows = [r for r in read_csv("equity.csv") if r["date"] != row["date"]]
    rows.append({k: row.get(k, "") for k in EQUITY_FIELDS})
    rows.sort(key=lambda r: r["date"])
    with _p("equity.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EQUITY_FIELDS)
        w.writeheader(); w.writerows(rows)


def load_positions() -> dict[str, Position]:
    return {s: Position(**d) for s, d in read_json("positions.json", {}).items()}


def save_positions(pos: dict[str, Position]) -> None:
    write_json("positions.json", {s: p.to_dict() for s, p in sorted(pos.items())})
