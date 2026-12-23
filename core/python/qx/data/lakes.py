"""
The Iceberg lake as a `Source`. What its catalog says is kept on disk, pinned to one snapshot per table.

Its conventions: a table called `..._1h` has intervals of an hour stamped with their start; `symbol` says whose a row
is, also next to a column `base`; `ts_recv` is when a row was received.
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pyarrow as pa

from qx.data.settings import cache_dir
from qx.data.source import About, Part, Wanted
from qx.data.store import write_atomic


class Lake:
    def __init__(self, max_age: str):
        self._max_age = pd.Timedelta(max_age).total_seconds()
        # raise the number with any change to what the files hold
        self._home = cache_dir() / "catalog-3"

    def tables(self) -> list[str]:
        path = self._home / "tables.json"
        if not self._fresh(path):
            write_atomic(path, json.dumps(_network().list_tables()).encode())
        return json.loads(path.read_text())

    def describe(self, table: str, version: int | str | None) -> About:
        head = self._home / f"{table}.json"
        snapshot = version
        if snapshot is None and self._fresh(head):
            snapshot = json.loads(head.read_text())
        path = self._home / f"{table}@{snapshot}.json"
        if path.exists():
            about = json.loads(path.read_text())
            parts = tuple(Part(id, rows, a, b, keys and tuple(keys)) for id, rows, a, b, keys in about.pop("parts"))
            return About(parts=parts, **about)
        about = _network().describe(table, snapshot)
        text = asdict(about) | {"parts": [[p.id, p.rows, p.first, p.last, p.keys] for p in about.parts]}
        write_atomic(self._home / f"{table}@{about.version}.json", json.dumps(text).encode())
        if version is None:
            write_atomic(head, json.dumps(about.version).encode())
        return about

    def read(self, table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
        return _network().read(table, part, columns, wanted)

    def _fresh(self, path: Path) -> bool:
        return path.exists() and time.time() - path.stat().st_mtime < self._max_age


def _network():
    from qx.data import lake  # slow to import, and not needed when all is on disk

    return lake
