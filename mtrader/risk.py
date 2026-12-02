"""Hard pre-trade checks. Every order passes through validate() and is blocked if any check fails."""
from __future__ import annotations

from dataclasses import dataclass

from .params import Params


@dataclass
class Book:
    equity: float
    cash: float                     # settled cash available (never margin buying power)
    holdings_qty: dict[str, int]
    holdings_value: dict[str, float]
    open_order_symbols: set[str]    # symbols with a working non-stop order
    exposure_cap: float
    pending_buy_value: float = 0.0
    n_pending_buys: int = 0


def validate(order: dict, book: Book, p: Params, last_price: float) -> tuple[bool, str]:
    sym, side, qty = order["symbol"], order["side"], int(order["qty"])
    if qty <= 0:
        return False, "non-positive quantity"
    if not (last_price > 0):
        return False, "no valid last price"
    if sym in book.open_order_symbols:
        return False, "duplicate: a working order already exists for this symbol"
    if side == "sell":
        held = book.holdings_qty.get(sym, 0)
        if qty > held:
            return False, f"would go short (selling {qty} > held {held}); short selling disabled"
        return True, "ok"
    if side != "buy":
        return False, f"unknown side {side}"
    notional = qty * last_price * 1.02          # allow for an opening gap
    if sym in book.holdings_qty:
        return False, "already holding; pyramiding not allowed"
    if notional > p.max_weight * book.equity * 1.03:
        return False, f"oversized: {notional:,.0f} > {p.max_weight:.0%} of equity {book.equity:,.0f}"
    if notional > book.cash - book.pending_buy_value:
        return False, f"insufficient cash ({book.cash - book.pending_buy_value:,.0f}); no margin allowed"
    if len(book.holdings_qty) + book.n_pending_buys + 1 > p.max_positions:
        return False, f"max positions ({p.max_positions}) reached"
    gross = sum(book.holdings_value.values()) + book.pending_buy_value + notional
    if gross > book.exposure_cap * book.equity * 1.03:
        return False, f"exposure {gross / book.equity:.0%} would exceed cap {book.exposure_cap:.0%}"
    return True, "ok"
