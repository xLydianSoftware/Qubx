"""What a record of the journal is in the tables and streams that others read already. Their names stay as they are."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from qx.live.store import Record
from qx.orders import LIMIT, MARKET, QUOTE_ASK, QUOTE_BID, REDUCE_ONLY, STOP, TARGET

KINDS = {MARKET: "market", LIMIT: "limit", STOP: "stop", TARGET: "target", QUOTE_BID: "quote", QUOTE_ASK: "quote"}
BEHIND = {"copy": "state_persistence_stale"}

type Row = dict[str, Any]


def where(name: str) -> Row:
    exchange, _, symbol = name.partition(":")
    return {"symbol": symbol, "exchange": exchange}


class Instruments:
    """What a journal says of the instruments of its run: at a start, and when it has others."""

    def __init__(self) -> None:
        self._known: dict[str, dict[str, str]] = {}

    def learn(self, told: Iterable[dict[str, Any]]) -> None:
        for body in told:
            self._known |= body["instruments"]

    def quote(self, name: str) -> str:
        return self._known[name]["quote"]

    def row(self, name: str) -> Row:
        its = self._known[name]
        return where(name) | {"asset": its["base"], "quote": its["quote"]}


def iso(time: int) -> str:
    return str(np.datetime64(time, "ns"))


def order_kind(record: Record) -> str | None:
    """None: a cancel or a change of an order, or one of a run that sends none."""
    return KINDS.get(record.body["code"] % REDUCE_ONLY) if record.body["sent"] else None


def metrics(record: Record, known: Instruments) -> list[Row]:
    """The standard numbers of an account record: name, value, and the instrument that some are of."""
    account = record.body
    positions = account["positions"]
    whole = {
        "total_capital": account["equity"],
        "net_leverage": account["net"],
        "gross_leverage": account["gross"],
        "universe_size": len(positions),
        "position_count": sum(p["qty"] != 0 for p in positions.values()),
    }
    rows: list[Row] = [{"metric_name": name, "value": value} for name, value in whole.items()]
    for name, p in positions.items():
        each = {
            "price": p["price"],
            "position_pnl": p["made"] - p["fees"],  # these tables have the fees apart
            "position_unrealized_pnl": p["unrealized"],
            "position_leverage": 100 * p["worth"] / account["equity"] if account["equity"] > 0 else None,
        }
        rows += [{"metric_name": m, "value": v} | known.row(name) for m, v in each.items() if v is not None]
    return rows


def health(record: Record) -> list[Row]:
    """How a run is doing: 0 or 1 whether something is wrong and a row for each such thing, and what is measured."""
    now = record.body
    wrong = [("data_late", stream) for stream in now["late"]] + [
        (BEHIND.get(name, "sink_behind"), name) for name in now["trouble"]
    ]
    rows: list[Row] = [
        {"metric_name": "queue_size", "value": now["waiting"]},
        {"metric_name": "context_status", "value": float(bool(wrong))},
        {"metric_name": "paused", "value": float(now["paused"])},
        *({"metric_name": "context_degradation", "value": 1.0, "reason": why, "scope": of} for why, of in wrong),
        *(
            {"metric_name": f"connection_{what}", "value": seen[what], "scope": name}
            for name, seen in now["connections"].items()
            for what in ("failed", "torn", "raised")
        ),
        *({"metric_name": "behind_s", "value": s, "scope": name} for name, s in now["behind"].items()),
    ]
    if now["delay"] is not None:
        rows.append({"metric_name": "decision_delay_s", "value": now["delay"]})
    return rows


def shown(record: Record, known: Instruments) -> list[Row]:
    """The values that a strategy showed, as metrics."""
    body = record.body
    rows: list[Row] = [{"metric_name": name, "value": value} for name, value in body["one"].items()]
    for name, values in body["each"].items():
        rows += [{"metric_name": name, "value": value} | known.row(of) for of, value in values.items()]
    return rows


def table(part: dict[str, Any], known: Instruments) -> list[Row]:
    """The rows of a table that a strategy showed: one per instrument, or one if nothing in it is by instrument."""
    one, each = part["one"], part["each"]
    if not each:
        return [one] if one else []
    names = dict.fromkeys(of for column in each.values() for of in column)
    return [{name: column[of] for name, column in each.items() if of in column} | one | known.row(of) for of in names]


def deal(record: Record, known: Instruments) -> Row:
    fill = record.body
    return {
        "amount": fill["qty"],
        "price": fill["price"],
        "aggressive": not fill["maker"],
        "fee_amount": 0.0 - fill["fee"],
        "fee_currency": known.quote(fill["instrument"]),
        "deal_id": fill.get("trade", ""),
        "order_id": str(fill["order"]),
        **known.row(fill["instrument"]),
    }


def signal(record: Record, known: Instruments) -> Row | None:
    """An order, as a signal: what a target asks for, or what else an order trades."""
    order = record.body
    if (kind := order_kind(record)) is None:
        return None
    priced = order["mark"] == order["mark"]
    return {
        "signal": order["qty"],
        "price": order["price"] or None,
        "reference_price": order["mark"] if priced else None,
        "target_leverage": 100 * abs(order["qty"] * order["mark"]) / order["equity"]
        if priced and kind == "target" and order["equity"] > 0
        else None,
        "group_name": str(order["tag"]) if order["tag"] else "",
        "comment": kind,
        "is_service": False,
        **known.row(order["instrument"]),
    }
