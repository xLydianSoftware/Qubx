"""Talks to the Iceberg lake. Nothing here is imported or called when all that is asked for is on local disk."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from threading import Lock

import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow.fs import S3FileSystem
from pyiceberg.catalog.rest import RestCatalog
from pyiceberg.types import DateType

from qx.data import settings
from qx.data.naming import interval_of
from qx.data.source import About, Part, Wanted, clock, read_groups

SKIP = ("scratch", "ops")
# the network is full at 48 requests in flight
REQUESTS = 48
SECONDS_BEFORE_NEW_KEYS = 1800

POOL = ThreadPoolExecutor(REQUESTS, "qx-lake")
pa.set_io_thread_count(REQUESTS)


@cache
def _catalog() -> RestCatalog:
    return RestCatalog("lake", **settings.lake())


def list_tables() -> list[str]:
    spaces = [n for n in _catalog().list_namespaces() if n[0].split("_")[0] not in SKIP]
    return sorted(".".join(t) for found in POOL.map(_catalog().list_tables, spaces) for t in found)


def describe(name: str, snapshot: int | None) -> About:
    """What the catalog keeps of a table: its schema, rules and the data files of one snapshot (default: the last)."""
    table = _catalog().load_table(name)
    pinned = table.current_snapshot() if snapshot is None else table.snapshot_by_id(snapshot)
    if pinned is None:
        raise LookupError(f"{name} has no snapshot {snapshot or ''}")
    schema, rules = table.schema(), table.properties
    columns = {f.name: str(f.field_type) for f in schema.fields}
    time, key = clock(columns, name), "symbol" if "symbol" in columns else None
    interval = interval_of(name)
    entries = POOL.map(lambda m: m.fetch_manifest_entry(table.io), pinned.manifests(table.io))
    files = [e.data_file for found in entries for e in found]
    partitions = [str(f.transform) for f in table.spec().fields]
    bounds = _Bounds(schema, table.spec(), time, key)
    return About(
        columns,
        tuple(bounds.part(f) for f in files if f.record_count),
        pinned.snapshot_id,
        # a clock of another name may be the start of what the row tells
        interval or ("end" if time in ("timestamp", "ts_event") else "unsaid"),
        time,
        "ts_recv" if "ts_recv" in columns and not interval else None,
        key,
        {k.removeprefix("dvault.agg."): v for k, v in rules.items() if k.startswith("dvault.agg.")},
        partitions == ["month"],
    )


class _Bounds:
    """Reads the range of times and symbols of a data file from what the catalog says about it."""

    def __init__(self, schema, spec, time: str, key: str | None):
        self.time, self.days = (
            schema.find_field(time).field_id,
            isinstance(schema.find_field(time).field_type, DateType),
        )
        self.key = key and schema.find_field(key).field_id
        self.by_key = next((k for k, f in enumerate(spec.fields) if f.source_id == self.key), None)

    def part(self, f) -> Part:
        if f.content.name != "DATA":
            raise NotImplementedError(f"{f.file_path}: delete files are not supported")
        ns = 86_400 * 10**9 if self.days else 1000
        first, last = (
            int.from_bytes(b[self.time], "little", signed=True) * ns for b in (f.lower_bounds, f.upper_bounds)
        )
        return Part(f.file_path, f.record_count, first, last, self._keys(f))

    def _keys(self, f) -> tuple[str, str] | None:
        if self.by_key is not None:
            return f.partition[self.by_key], f.partition[self.by_key]
        if self.key is None:
            return None
        # a long upper bound is cut and rounded up, maybe inside a character
        low, high = (b[self.key].decode(errors="replace") for b in (f.lower_bounds, f.upper_bounds))
        return low, high


@dataclass
class _Access:
    opened: float
    system: S3FileSystem


_access: dict[str, _Access] = {}
_access_lock = Lock()


def _files(table: str) -> S3FileSystem:
    """The lake hands out keys per table, and they expire."""
    with _access_lock:
        known = _access.get(table)
        if known is None or time.monotonic() - known.opened > SECONDS_BEFORE_NEW_KEYS:
            keys = _catalog().load_table(table).io.properties
            system = S3FileSystem(
                endpoint_override=keys["s3.endpoint"],
                access_key=keys["s3.access-key-id"],
                secret_key=keys["s3.secret-access-key"],
                session_token=keys.get("s3.session-token"),
                region=keys["s3.region"],
                connect_timeout=10,
                request_timeout=60,
            )
            known = _access[table] = _Access(time.monotonic(), system)
        return known.system


def read(table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
    with _files(table).open_input_file(part.removeprefix("s3://")) as file:
        return read_groups(pq.ParquetFile(file, pre_buffer=True), columns, wanted)
