"""A record of the journal as rows of the logs: executions, signals, targets, positions, portfolio and balance."""

from qx.live import rows
from qx.live.rows import Instruments, Row
from qx.live.store import Record


def logs(record: Record, market: str, known: Instruments) -> dict[str, list[Row]]:
    """By table. `market`: the type of market that all of them are from."""
    if record.kind == "account":
        positions = [_position(market, record, name) for name in record.body["positions"]]
        return {
            "positions": positions,
            "portfolio": [_held(row) for row in positions],
            "balance": [_balance(record, known)],
        }
    if record.kind == "fill":
        return {"executions": [_execution(market, record, known)]}
    if record.kind == "order" and (row := rows.signal(record, known)):
        found = {"signals": [_signal(market, record, row)]}
        return found | ({"targets": [_target(market, record, row)]} if row["comment"] == "target" else {})
    return {}


def _whose(market: str, record: Record, name: str) -> Row:
    of = rows.where(name)
    return {
        "timestamp": rows.iso(record.time),
        "symbol": of["symbol"],
        "exchange": of["exchange"],
        "market_type": market,
    }


def _position(market: str, record: Record, name: str) -> Row:
    p = record.body["positions"][name]
    return _whose(market, record, name) | {
        "pnl_quoted": p["made"] - p["fees"],
        "funding_pnl_quoted": p["funding"],
        "realized_pnl_quoted": p["made"] - p["fees"] - p["unrealized"],
        "quantity": p["qty"],
        "notional": p["worth"],
        "avg_position_price": p["avg_price"],
        "current_price": p["price"],
        "market_value_quoted": p["unrealized"],
        "commissions_quoted": 0.0 - p["fees"],
    }


def _execution(market: str, record: Record, known: Instruments) -> Row:
    f = record.body
    return _whose(market, record, f["instrument"]) | {
        "side": "buy" if f["qty"] > 0 else "sell",
        "filled_qty": f["qty"],
        "price": f["price"],
        "commissions": 0.0 - f["fee"],
        "commissions_quoted": known.quote(f["instrument"]),
        "order_id": f["order"],
        "order_type": "MAKER" if f["maker"] else "TAKER",
    }


def _signal(market: str, record: Record, row: Row) -> Row:
    return _whose(market, record, record.body["instrument"]) | {
        "signal": row["signal"],
        "reference_price": row["reference_price"],
        "price": row["price"],
        "take": None,
        "stop": None,
        "group": row["group_name"],
        "comment": row["comment"],
        "service": False,
        "options": None,
    }


def _target(market: str, record: Record, row: Row) -> Row:
    return _whose(market, record, record.body["instrument"]) | {
        "target_position": row["signal"],
        "entry_price": row["price"],
        "take_price": None,
        "stop_price": None,
        "options": None,
    }


def _held(position: Row) -> Row:
    left_out = ("funding_pnl_quoted", "notional")
    kept = {k: v for k, v in position.items() if k not in left_out}
    return kept | {"exchange_time": position["timestamp"], "cumulative_funding": position["funding_pnl_quoted"]}


def _balance(record: Record, known: Instruments) -> Row:
    names = record.body["positions"]
    of = known.row(next(iter(names))) if names else {"exchange": "", "quote": ""}
    total = {"total": record.body["equity"], "locked": 0.0}
    return {"timestamp": rows.iso(record.time), "exchange": of["exchange"], "currency": of["quote"]} | total
