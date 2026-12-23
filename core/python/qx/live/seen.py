"""A live run as others read it from Redis: `state:<name>:state`, written every few seconds, and `state:<name>:info`."""

import math
import sys
from importlib import metadata
from typing import Any

from qx.live.live import Live, Open
from qx.live.rows import iso
from qx.live.standing import Position
from qx.strategy import AnyStrategy

# a venue would say these; paper has no limits of its own
UNKNOWN = ("instrument_leverage", "max_instrument_leverage", "max_notional", "initial_margin", "maint_margin")


def state(live: Live, t: int) -> dict[str, Any]:
    """The money of an account for all exchanges is with the first one."""
    account, heard = live.standing(t), live.pulse(t)["heard"]
    accounts, quotes = account["accounts"], {i.name: i.quote for i in live.instruments}
    exchanges: dict[str, Any] = {}
    for name, p in account["positions"].items():
        if name not in quotes:  # it has left the universe
            continue
        exchange, _, symbol = name.partition(":")
        if exchange not in exchanges:
            whole = p["account"] == exchange or not exchanges
            money = accounts[p["account"]]["equity"] if whole else 0.0
            exchanges[exchange] = _exchange(p["account"], money, quotes[name])
        its, equity = exchanges[exchange], accounts[p["account"]]["equity"]
        leverage = p["worth"] / equity if equity > 0 else 0.0
        its["positions"][symbol] = _position(p, leverage)
        its["net_leverage"] += leverage
        its["gross_leverage"] += abs(leverage)
        its["open_positions"] += p["qty"] != 0
    for one in live.orders():
        exchange, _, symbol = one["instrument"].partition(":")
        exchanges[exchange]["orders"].setdefault(symbol, []).append(order(one))
    times = {exchange: {stream: iso(at) for stream, at in its.items()} for exchange, its in heard.items()}
    return finite({"timestamp": iso(t), "exchanges": exchanges, "last_event_times": times})


def info(strategy: AnyStrategy, started: int, exports: dict[str, list[str]]) -> dict[str, Any]:
    named = ((d.metadata["Name"], d.version) for d in metadata.distributions())
    packages = {name.lower(): version for name, version in named if name}
    kind = type(strategy)
    top = kind.__module__.split(".")[0]
    package = next(iter(metadata.packages_distributions().get(top, [top]))).lower()
    return {
        "schema_version": 1,
        "started_at": iso(started),
        "python": ".".join(map(str, sys.version_info[:3])),
        "qubx": packages.get("qubx-core"),
        "strategy": {
            "package": package,
            "version": packages.get(package),
            "class": f"{kind.__module__}.{kind.__name__}",
        },
        "packages": packages,
        "exports": exports,
    }


def finite(value: Any) -> Any:
    """What is not a number is null: readers in other languages refuse the rest."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _exchange(account: str, equity: float, currency: str) -> dict[str, Any]:
    money = {"total": equity, "free": equity, "locked": 0.0}
    return {
        "account": account,
        "capital": {"total": equity, "available": equity},
        "balances": {currency: money} if equity else {},
        "net_leverage": 0.0,
        "gross_leverage": 0.0,
        "open_positions": 0,
        "positions": {},
        "orders": {},
    }


def _position(p: Position, leverage: float) -> dict[str, Any]:
    return {
        "quantity": p["qty"],
        "dust": False,
        "tradeable_quantity": p["qty"],
        "avg_price": p["avg_price"],
        "market_value": p["worth"],
        "unrealized_pnl": p["unrealized"],
        "current_price": p["price"],
        "leverage": leverage,
        "notional": p["worth"],
        **dict.fromkeys(UNKNOWN),
    }


def order(of: Open) -> dict[str, Any]:
    return {
        "id": str(of["id"]),
        "type": of["type"].upper(),
        "side": "BUY" if of["qty"] > 0 else "SELL",
        "quantity": abs(of["qty"]),
        "price": of["price"] or None,
        "status": of["status"],
    }
