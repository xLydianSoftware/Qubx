"""The logs of a live run in Postgres, in the tables that are read already."""

from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from qx.live.logs import logs
from qx.live.rows import Instruments, Row
from qx.live.sinks import Unwritable
from qx.live.store import Record

WAITS = "-c statement_timeout=10000 -c timezone=UTC"
NUMBER, TIME = "DOUBLE PRECISION", "TIMESTAMPTZ"
WHOSE = {"timestamp": f"{TIME} NOT NULL"} | dict.fromkeys(("symbol", "exchange", "market_type"), "TEXT NOT NULL")
EPISODE = {"episode_start_time": TIME} | dict.fromkeys(
    ("realized_pnl_at_open_quoted", "commissions_at_open_quoted", "funding_at_open_quoted"), NUMBER
)
NUMBERS = {
    "positions": ("pnl_quoted", "funding_pnl_quoted", "realized_pnl_quoted", "quantity", "notional",
                  "avg_position_price", "current_price", "market_value_quoted", "commissions_quoted"),
    "portfolio": ("pnl_quoted", "quantity", "realized_pnl_quoted", "avg_position_price", "current_price",
                  "market_value_quoted", "commissions_quoted", "cumulative_funding"),
    "executions": ("filled_qty", "price", "commissions"),
    "signals": ("reference_price", "price", "take", "stop"),
    "targets": ("target_position", "entry_price", "take_price", "stop_price"),
    "balance": ("total", "locked"),
}  # fmt: skip
OTHERS = {
    "positions": WHOSE | EPISODE | {"last_funding_time": TIME},
    "portfolio": WHOSE | EPISODE | {"exchange_time": TIME},
    "executions": WHOSE | {"side": "TEXT NOT NULL"} | dict.fromkeys(("commissions_quoted", "order_id"), "TEXT")
    | {"order_type": "TEXT"},
    "signals": WHOSE | dict.fromkeys(("signal", "group_name", "comment"), "TEXT")
    | {"service": "BOOLEAN", "options": "JSONB"},
    "targets": WHOSE | {"options": "JSONB"},
    "balance": {"timestamp": f"{TIME} NOT NULL", "exchange": "TEXT NOT NULL", "currency": "TEXT NOT NULL"},
}  # fmt: skip
OF_RUN = ("run_id", "account_id", "strategy_name")
RENAMED = {"group": "group_name"}


class Postgres:
    """
    A sink. `<prefix>_positions`, `_portfolio`, `_executions`, `_signals`, `_targets`, `_balance`, made if they are not
    there and else left as they are. `<prefix>_delivered` has what has arrived, written with it, so that nothing is
    there twice when an answer is lost. `name`: that of the run, no other's.
    """

    name = "postgres"

    def __init__(
        self,
        url: str,
        name: str,
        strategy: str,
        account: str = "main",
        run_id: str = "",
        prefix: str = "qubx_logs",
        market: str = "SWAP",
    ):
        self.url, self.run, self.prefix, self.market = url, name, prefix, market
        self.whose = (run_id, account, strategy)
        self.known = Instruments()
        self._made = False
        self._open: psycopg.Connection[Any] | None = None

    def write(self, records: list[Record]) -> None:
        found = [(record, its) for record in records if (its := logs(record, self.market, self.known))]
        if not found:
            return
        try:
            db = self._connected()
            with db.transaction():
                new = self._new(db, [record for record, _ in found])
                for table in NUMBERS:
                    here = (row for record, its in found if record.id in new for row in its.get(table, ()))
                    self._insert(db, table, list(here))
        except (psycopg.DataError, psycopg.IntegrityError) as why:
            raise Unwritable(str(why)) from why
        except psycopg.Error:
            self.close()
            raise

    def close(self) -> None:
        if self._open:
            self._open.close()
            self._open = None

    def _connected(self) -> psycopg.Connection[Any]:
        if self._open is None:
            self._open = psycopg.connect(self.url, autocommit=True, connect_timeout=5, options=WAITS)
            self._make(self._open)
        return self._open

    def _table(self, name: str) -> sql.Identifier:
        return sql.Identifier(f"{self.prefix}_{name}")

    def _make(self, db: psycopg.Connection[Any]) -> None:
        if self._made:
            return
        for table, numbers in NUMBERS.items():
            columns = dict.fromkeys(OF_RUN, "TEXT NOT NULL") | OTHERS[table] | dict.fromkeys(numbers, NUMBER)
            said = ", ".join(f"{name} {kind}" for name, kind in columns.items())
            made = "CREATE TABLE IF NOT EXISTS {} (id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ DEFAULT NOW(), {})"
            db.execute(sql.SQL(made).format(self._table(table), sql.SQL(said)))  # ty: ignore[invalid-argument-type]
            index = sql.Identifier(f"idx_{self.prefix}_{table}_strategy_ts")
            on = sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (strategy_name, timestamp)")
            db.execute(on.format(index, self._table(table)))
        arrived = (
            "CREATE TABLE IF NOT EXISTS {} (run TEXT, record BIGINT, time BIGINT, PRIMARY KEY (run, record, time))"
        )
        db.execute(sql.SQL(arrived).format(self._table("delivered")))
        self._made = True

    def _new(self, db: psycopg.Connection[Any], records: list[Record]) -> set[int]:
        """Those that have not arrived before. The time tells a journal from an earlier one of the same name."""
        ask = sql.SQL(
            "INSERT INTO {} SELECT %s, * FROM unnest(%s::bigint[], %s::bigint[]) "
            "ON CONFLICT DO NOTHING RETURNING record"
        )
        values = (self.run, [r.id for r in records], [r.time for r in records])
        return {row[0] for row in db.execute(ask.format(self._table("delivered")), values)}

    def _insert(self, db: psycopg.Connection[Any], table: str, found: list[Row]) -> None:
        if not found:
            return
        columns = [*OF_RUN, *(RENAMED.get(name, name) for name in found[0])]
        ask = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            self._table(table),
            sql.SQL(", ").join(map(sql.Identifier, columns)),
            sql.SQL(", ").join(sql.Placeholder() * len(columns)),
        )
        with db.cursor() as cursor:
            cursor.executemany(ask, [(*self.whose, *map(_plain, row.values())) for row in found])


def _plain(value: Any) -> Any:
    return Jsonb(value) if isinstance(value, dict) else value
