"""What everybody can ask of any run. The names and answers are those that people and programs use already."""

from time import time_ns
from typing import Any

from qx.actions import Action
from qx.live import seen
from qx.live.live import Live
from qx.orders import Book, Orders
from qx.strategy import has


def get_state(run: Live) -> dict[str, Any]:
    now = time_ns()
    exchanges = seen.state(run, now)["exchanges"]
    return {
        "timestamp": seen.iso(now),
        "total_capital": round(run.standing(now)["equity"], 2),
        "instruments": list(run.names),
        "is_warmup": False,
        "is_simulation": False,
        "exchanges": exchanges,
        "paused": run.paused,
    }


def get_universe(names: tuple[str, ...]) -> dict[str, Any]:
    return {"instruments": list(names), "count": len(names)}


def get_positions(run: Live) -> dict[str, Any]:
    return {
        "positions": {
            name: {
                "quantity": p["qty"],
                "avg_price": p["avg_price"],
                "market_price": p["price"],
                "unrealized_pnl": round(p["unrealized"], 2),
                "realized_pnl": round(p["made"] - p["unrealized"], 2),
                "market_value": round(p["worth"], 2),
            }
            for name, p in run.standing(time_ns())["positions"].items()
        }
    }


def get_orders(run: Live, symbol: str = "") -> dict[str, Any]:
    wanted = _which(run.names, symbol)
    found = [order for order in run.orders() if order["instrument"] in wanted]
    return {"orders": [{"instrument": order["instrument"], **seen.order(order)} for order in found]}


def get_total_capital(run: Live) -> dict[str, Any]:
    return {"total_capital": round(run.standing(time_ns())["equity"], 2)}


def close_position(book: Book, orders: Orders, names: tuple[str, ...], symbol: str) -> dict[str, Any]:
    (name,) = _which(names, symbol)
    amount = float(book.qty[names.index(name)])
    _close(names.index(name), orders)
    return {"closed": True, "amount": amount, "instrument": name}


def close_positions(book: Book, orders: Orders, names: tuple[str, ...]) -> dict[str, Any]:
    held = {name: qty for name, qty in zip(names, book.qty.tolist(), strict=True) if qty}
    for i in range(len(names)):  # also where an order could still open one
        _close(i, orders)
    return {"closed": held}


def cancel_orders(orders: Orders, names: tuple[str, ...], symbol: str = "") -> dict[str, Any]:
    for name in _which(names, symbol):
        orders.cancel_all(names.index(name))
    return {"cancelled": True}


def pause(run: Live) -> str:
    if heard := [name for name in ("on_data", "on_fill", "on_order") if has(run.strategy, name)]:
        raise ValueError(f"the strategy also trades in {', '.join(heard)}, which a pause does not stop: end the run")
    run.paused = True
    return "no decisions until resume; positions and open orders stay"


def resume(run: Live) -> str:
    run.paused = False
    return "it decides again"


EVERY_RUN = [
    Action(get_state, "Snapshot of the account: positions, orders, capital", read_only=True, category="diagnostics"),
    Action(get_universe, "The instruments it trades", read_only=True, category="universe"),
    Action(get_positions, "Positions with their P&L", read_only=True, category="diagnostics"),
    Action(get_orders, "Open orders", read_only=True, category="diagnostics"),
    Action(get_total_capital, "What the account is worth", read_only=True, category="diagnostics"),
    Action(
        close_position,
        "Cancel the orders of one instrument and close it. The next decision may open it again: pause first",
        dangerous=True,
        category="trading",
    ),
    Action(
        close_positions,
        "Cancel all orders and close everything. The next decision may open it again: pause first",
        dangerous=True,
        category="trading",
    ),
    Action(cancel_orders, "Cancel open orders, of one instrument or of all", dangerous=True, category="trading"),
    Action(pause, "Make no decisions, also after a restart, until resume", category="trading"),
    Action(resume, "Decide again", category="trading"),
]


def _close(i: int, orders: Orders) -> None:
    orders.cancel_all(i)
    orders.target(i, 0.0)


def _which(names: tuple[str, ...], symbol: str) -> list[str]:
    """`symbol` is a whole name or what follows the exchange, if that is one instrument only; empty: all."""
    if not symbol:
        return list(names)
    found = [name for name in names if symbol in (name, name.partition(":")[2])]
    if len(found) != 1:
        raise ValueError(f"{symbol!r} is {'more than one' if found else 'none'} of its instruments")
    return found
