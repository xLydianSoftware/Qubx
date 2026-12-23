"""The journal of a live run in QuestDB, in the tables that dashboards read already."""

import json
import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from qx.live import rows
from qx.live.rows import Instruments, Row
from qx.live.sinks import Unwritable
from qx.live.store import Record

logger = logging.getLogger(__name__)

WAITS = 5.0  # seconds for an answer
OF_INSTRUMENT = {"symbol": "SYMBOL", "exchange": "SYMBOL", "asset": "VARCHAR", "quote": "VARCHAR"}
OF_RUN = {
    "strategy": "SYMBOL",
    "environment": "SYMBOL",
    "run_id": "VARCHAR",
    "bot_id": "SYMBOL INDEX",
    "instance_id": "VARCHAR",
    "is_live": "BOOLEAN",
}
METRICS = (
    {"metric_name": "SYMBOL INDEX", "value": "DOUBLE", "type": "SYMBOL"}
    | OF_INSTRUMENT
    | OF_RUN
    | {"custom": "VARCHAR"}
)
SIGNALS = (
    {name: "DOUBLE" for name in ("signal", "price", "stop", "take", "reference_price", "target_leverage")}
    | {"group_name": "SYMBOL", "comment": "STRING", "is_service": "BOOLEAN", "record": "LONG"}
    | OF_INSTRUMENT
    | OF_RUN
)
DEALS = (
    {"amount": "DOUBLE", "price": "DOUBLE", "aggressive": "BOOLEAN", "fee_amount": "DOUBLE", "fee_currency": "SYMBOL"}
    | {"deal_id": "STRING", "order_id": "STRING", "record": "LONG"}
    | OF_INSTRUMENT
    | OF_RUN
)
HEALTH = (
    {"metric_name": "SYMBOL INDEX", "value": "DOUBLE", "type": "SYMBOL"}
    | {name: "SYMBOL" for name in ("event_type", "reason", "scope", "exchange")}
    | OF_RUN
)
OF_VALUE = ("bot_id", "exchange", "symbol")
OF_RECORD = ("bot_id", "record")  # an order may fill twice at one time and price
# columns, partition, how long rows are kept, and what names a row besides its time, so that one that comes twice stands
# once. The last three only count for a table that this makes
TABLES = {
    "qubx.metrics": (METRICS, "DAY", "30 DAYS", ("metric_name", "type", *OF_VALUE)),
    "qubx.health": (HEALTH, "DAY", "30 DAYS", ("metric_name", "bot_id", "reason", "scope")),
    "qubx.signals": (SIGNALS, "WEEK", "14 WEEKS", OF_RECORD),
    "qubx.deals": (DEALS, "WEEK", "14 WEEKS", OF_RECORD),
}
SYMBOLS = {name for columns, *_ in TABLES.values() for name, kind in columns.items() if kind.startswith("SYMBOL")}
KEY = re.compile(r"([ ,=\\])")


class Refusal(RuntimeError):
    def __init__(self, code: int, text: str):
        super().__init__(f"QuestDB refuses ({code}): {text}")
        self.code = code


class QuestDB:
    """
    A sink. `run`: what tells its rows from those of others. bot_id stays the same when a run is started again and is
    no other run's; strategy; and environment, run_id, instance_id if you like. Anything else goes to the column
    `custom` of the metrics. What a strategy shows is in the metrics too, with the type `shown`, and each table of its
    own in `<strategy>_<name>`.

    When an answer is lost, rows are sent again. In the tables that this makes they still stand once. A table that is
    there already is left as it is: without such keys the rows stand twice, which a warning says.
    """

    name = "questdb"

    def __init__(self, url: str, run: Mapping[str, str]):
        if missing := {"bot_id", "strategy"} - run.keys():
            raise ValueError(f"run needs {' and '.join(sorted(missing))}: they name its rows and tables")
        self.url, self.run = url.rstrip("/"), {k: v for k, v in run.items() if k in OF_RUN} | {"is_live": True}
        rest = {k: v for k, v in run.items() if k not in OF_RUN}
        self.custom = {"custom": json.dumps(rest)} if rest else {}
        self.known = Instruments()
        self._made: dict[str, bool] = {}  # by table, whether it has the column `record`

    def write(self, records: list[Record]) -> None:
        found: list[tuple[str, int, Row]] = []
        for record in records:
            if record.kind == "account":
                stats = {"type": "stats"} | self.custom
                found += [("qubx.metrics", record.time, row | stats) for row in rows.metrics(record, self.known)]
            elif record.kind == "health":
                found += [("qubx.health", record.time, row | {"type": "health"}) for row in rows.health(record)]
            elif record.kind == "shown":
                shown = {"type": "shown"} | self.custom
                found += [("qubx.metrics", record.time, row | shown) for row in rows.shown(record, self.known)]
                for name, part in record.body["tables"].items():
                    found += [
                        (f"{self.run['strategy']}_{name}", record.time, row) for row in rows.table(part, self.known)
                    ]
            elif record.kind == "fill":
                found.append(("qubx.deals", record.time, rows.deal(record, self.known) | {"record": record.id}))
            elif record.kind == "order" and (row := rows.signal(record, self.known)):
                found.append(("qubx.signals", record.time, row | {"record": record.id}))
        for table, _, row in found:
            if table not in self._made:
                self._made[table] = self._make(table, row)
            if not self._made[table]:
                row.pop("record", None)
        if found:
            lines = [line(table, row | self.run, time) for table, time, row in found]
            try:
                self._ask(Request(f"{self.url}/write?precision=n", "\n".join([*lines, ""]).encode()))
            except Refusal as why:
                if why.code == 400:  # a line of it
                    raise Unwritable(str(why)) from why
                raise

    def close(self) -> None:
        pass

    def _make(self, table: str, row: Row) -> bool:
        its_own = {name: "DOUBLE" for name in row if name not in OF_INSTRUMENT} | OF_INSTRUMENT | OF_RUN
        columns, partition, kept, keys = TABLES.get(table, (its_own, "DAY", "52 WEEKS", OF_VALUE))
        named = ", ".join(f'"{name}" {kind}' for name, kind in {"timestamp": "TIMESTAMP", **columns}.items())
        self.execute(
            f"CREATE TABLE IF NOT EXISTS '{table}' ({named}) TIMESTAMP(timestamp) PARTITION BY {partition} "
            f"TTL {kept} WAL DEDUP UPSERT KEYS({', '.join(('timestamp', *keys))})"
        )
        if not self.execute(f"select dedup from tables() where table_name = '{table}'")["dataset"][0][0]:
            logger.warning("%s has no DEDUP UPSERT KEYS: rows that are sent again stand twice", table)
        return ["record"] in self.execute(f"select \"column\" from table_columns('{table}')")["dataset"]

    def execute(self, sql: str) -> dict[str, Any]:
        return json.loads(self._ask(Request(f"{self.url}/exec?{urlencode({'query': sql})}")))

    def _ask(self, request: Request) -> bytes:
        try:
            with urlopen(request, timeout=WAITS) as answer:
                return answer.read()
        except HTTPError as why:
            raise Refusal(why.code, why.read().decode(errors="replace")[:300]) from why


def line(table: str, row: Row, time: int) -> str:
    """A row in the line protocol: first the symbols, then the others. What is unknown is left out."""
    known = {name: value for name, value in row.items() if value is not None and value == value and value != ""}
    symbols = [name for name in known if name in SYMBOLS]
    head = "".join(f",{_key(name)}={_key(str(known.pop(name)))}" for name in symbols)
    return f"{_key(table)}{head} {','.join(f'{_key(name)}={_value(value)}' for name, value in known.items())} {time}"


def _key(text: str) -> str:
    return KEY.sub(r"\\\1", text.replace("\n", " "))


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "t" if value else "f"
    if isinstance(value, int):
        return f"{value}i"
    if isinstance(value, float):
        return repr(value)
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\\n") + '"'
