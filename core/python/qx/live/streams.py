"""Orders, targets and position changes of a live run as Redis streams, for followers that read these already."""

from typing import Any

import redis

from qx.live import rows
from qx.live.copy import LIMITS
from qx.live.store import Record

KEEP = 1000


class Streams:
    """A sink. `strategy:<name>:signals`, `:targets` and `:position_changes`, all values as text."""

    def __init__(self, url: str, name: str):
        self.name, self._of = "streams", f"strategy:{name}:"
        self._redis = redis.Redis.from_url(url, decode_responses=True, **LIMITS)

    @property
    def exports(self) -> dict[str, list[str]]:
        return {kind: [self._of + kind] for kind in ("signals", "targets", "position_changes")}

    def write(self, records: list[Record]) -> None:
        with self._redis.pipeline(transaction=True) as send:
            for record in records:
                for kind, row in messages(record):
                    send.xadd(self._of + kind, {k: str(v) for k, v in row.items()}, maxlen=KEEP, approximate=True)
            send.execute()

    def close(self) -> None:
        self._redis.close()


def messages(record: Record) -> list[tuple[str, dict[str, Any]]]:
    if record.kind not in ("fill", "order"):
        return []
    body, of = record.body, rows.instrument(record.body["instrument"])
    whose = {"timestamp": rows.iso(record.time), "symbol": of["symbol"], "exchange": of["exchange"]}
    if record.kind == "fill":
        leverage = body["held"] * body["price"] / body["equity"] if body["equity"] else 0.0
        size = {"price": body["price"], "target_quantity": body["held"], "target_leverage": round(leverage, 4)}
        return [("position_changes", whose | size)]
    if (kind := rows.order_kind(record)) is None:
        return []
    qty, mark = body["qty"], body["mark"]
    said = {"direction": qty, "strength": abs(qty), "reference_price": mark if mark == mark else ""}
    found = [("signals", whose | said | {"group": body["tag"] or "", "metadata": ""})]
    if kind == "target":
        found.append(("targets", whose | {"target_size": qty, "price": body["price"] or ""}))
    return found
