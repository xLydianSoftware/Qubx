"""
What a restart needs and what a day leaves behind: saved state and the journal, in one SQLite file.

docs/live.md lists the kinds of records in the journal. Others can read it meanwhile, and `qx.live.sinks` brings its
records to where they are looked at.
"""

import json
import sqlite3
from base64 import b64decode, b64encode
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

SCHEMA = """
create table if not exists state (strategy text primary key, time integer not null, body text not null);
create table if not exists journal (
    id integer primary key, time integer not null, kind text not null, body text not null
);
create index if not exists journal_time on journal (kind, time);
create table if not exists places (sink text primary key, id integer not null);
"""

PATIENCE = 60.0  # seconds that a write waits for whoever else writes to the file

type Saved = dict[str, float | Saved]


class Record(NamedTuple):
    id: int  # counts up from 1
    time: int
    kind: str
    body: dict[str, Any]


def packed(data: bytes) -> str:
    return b64encode(data).decode()


def unpacked(text: str) -> bytes:
    return b64decode(text)


class Store:
    def __init__(self, path: str | Path, safe: bool = True):
        """`safe`: what is written also survives a machine that loses its power."""
        self._db = sqlite3.connect(path, timeout=PATIENCE, isolation_level=None)
        self._db.executescript(
            f"pragma journal_mode = wal; pragma synchronous = {'full' if safe else 'normal'};" + SCHEMA
        )

    @contextmanager
    def step(self) -> Generator[None]:
        """All that is written within is kept, or nothing: a run that dies in the middle goes on from before it."""
        # not a plain begin: that reads first and fails when it then writes and a sink has written meanwhile
        self._db.execute("begin immediate")
        try:
            yield
        except BaseException:
            if self._db.in_transaction:  # a full disk has ended it already
                self._db.execute("rollback")
            raise
        self._db.execute("commit")

    def save_state(self, strategy: str, time: int, state: dict[str, Any]) -> None:
        """`state` is column -> name -> value, so it survives a change of the universe."""
        row = (strategy, time, json.dumps(state))
        self._db.execute("insert or replace into state values (?, ?, ?)", row)

    def load_state(self, strategy: str) -> dict[str, Any] | None:
        row = self._db.execute("select body from state where strategy = ?", (strategy,)).fetchone()
        return None if row is None else json.loads(row[0])

    def record(self, time: int, kind: str, **body: object) -> None:
        self._db.execute("insert into journal (time, kind, body) values (?, ?, ?)", (time, kind, json.dumps(body)))

    def forget(self, kinds: Sequence[str], before: int, until: int) -> None:
        """Deletes the records of these kinds from before that time, as far as the record `until`."""
        places = ", ".join("?" * len(kinds))
        which = f"delete from journal where kind in ({places}) and time < ? and id <= ?"
        self._db.execute(which, (*kinds, before, until))

    def journal(self, *kinds: str) -> list[dict[str, Any]]:
        """The records of these kinds, in the order they were written."""
        places = ", ".join("?" * len(kinds))
        rows = self._db.execute(f"select time, kind, body from journal where kind in ({places}) order by id", kinds)
        return [{"time": time, "kind": kind, **json.loads(body)} for time, kind, body in rows]

    def after(self, id: int, most: int = 1000) -> list[Record]:
        """What was written next."""
        rows = self._db.execute("select id, time, kind, body from journal where id > ? order by id limit ?", (id, most))
        return [Record(id, time, kind, json.loads(body)) for id, time, kind, body in rows]

    def newest(self, kind: str | None = None) -> int:
        """The id of the last record, of this kind if one is named; 0: there is none."""
        which, of = ("", ()) if kind is None else (" where kind = ?", (kind,))
        return self._db.execute("select max(id) from journal" + which, of).fetchone()[0] or 0

    def place(self, sink: str) -> int | None:
        """The last record that this sink has delivered."""
        row = self._db.execute("select id from places where sink = ?", (sink,)).fetchone()
        return None if row is None else row[0]

    def reached(self, sink: str, id: int) -> None:
        self._db.execute("insert or replace into places values (?, ?)", (sink, id))

    def version(self) -> int:
        """Another number whenever another connection has written something."""
        return self._db.execute("pragma data_version").fetchone()[0]

    def moment(self, after: int) -> tuple[list[Record], dict[str, Any]]:
        """The records after this one and, of the same moment, all that is not a record."""
        self._db.execute("begin")
        try:
            states = {name: [time, body] for name, time, body in self._db.execute("select * from state")}
            places = dict(self._db.execute("select sink, id from places"))
            return self.after(after, most=-1), {"states": states, "places": places}
        finally:
            self._db.execute("commit")

    def restore(self, records: list[Record], kept: dict[str, Any]) -> None:
        """Writes what `moment` gave, in this or another file."""
        rows = [(r.id, r.time, r.kind, json.dumps(r.body)) for r in records]
        with self.step():
            self._db.executemany("insert into journal values (?, ?, ?, ?)", rows)
            states = [(name, *its) for name, its in kept["states"].items()]
            self._db.executemany("insert or replace into state values (?, ?, ?)", states)
            self._db.executemany("insert or replace into places values (?, ?)", kept["places"].items())

    def close(self) -> None:
        self._db.close()
