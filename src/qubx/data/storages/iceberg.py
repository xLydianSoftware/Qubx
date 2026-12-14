"""Qubx `IStorage`/`IReader` over an Iceberg data lake behind a REST catalog (e.g. R2 Data Catalog).

Install with `qubx[iceberg]`. Read-only: the lake is written elsewhere.

A lake table is `<venue>_<market>.<name>` (a provider's own namespace, such as
`coingecko`, has no market part), where the name is either a canonical
raw data type or `<kernel>_<interval>`; provider and lineage are table
properties (`dvault.*`), not name segments. Namespace and properties together
decode into a Qubx `DataType` plus the exchange/market pair Qubx addresses
readers by. "All data columns" is every column of the table; a raw table's
`ts_event` (exchange time) is presented as `timestamp`, and its `ts_recv`
(receive time) is kept as a column.

A read fetches each data file's Parquet footer and then only the column
chunks of the row groups whose statistics admit it, and filters each row group
as it decodes it. A storage keeps those bytes, and the manifests, in memory and
on local disk (`disk_cache_mb`).

A resample to a timeframe that a rollup (`_1h`) divides takes the rollup's
whole intervals and the base table's rows for the rest, when every column it
reads composes (sum, min, max, first, last). A resampled OHLC read of every
column leaves out the averages (`vwap`, `twap`), as QuestDB's `ohlc` does.
"""

import bisect
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyiceberg.catalog import Catalog
from pyiceberg.catalog.rest import RestCatalog
from pyiceberg.io import FileIO, InputFile, InputStream, OutputFile
from pyiceberg.io.pyarrow import schema_to_pyarrow
from pyiceberg.manifest import DataFile, DataFileContent, FileFormat
from pyiceberg.schema import Schema
from pyiceberg.table import Table

from qubx import logger
from qubx.config import get_settings
from qubx.core.basics import DataType
from qubx.data.containers import RawData, RawMultiData
from qubx.data.registry import storage
from qubx.data.storage import IReader, IStorage, Transformable
from qubx.utils.misc import get_local_data_cache_folder
from qubx.utils.time import handle_start_stop

# - column names the lake speaks in
TIME_COLUMN = "timestamp"
SYMBOL_COLUMN = "symbol"
RAW_TIME_COLUMN = "ts_event"

# - namespaces the lake owns nothing in: scratch runs and operational tables
SKIP_ROOTS = frozenset({"scratch", "ops"})

# - a derived table's `<stem>_<interval>` name
FEATURE_NAME_RE = re.compile(r"^(?P<stem>.+)_(?P<interval>\d+[a-zA-Z]+)$")

# - pyarrow's S3 client aborts a request stalled for 3 s by default; R2 stalls that long often enough
_S3_TIMEOUTS = {"s3.connect-timeout": "10", "s3.request-timeout": "60"}

# - default size of a storage's memory cache of lake file bytes; 0 turns it off
FILE_CACHE_MB = 512.0
# - default cap of a storage's disk cache of lake file bytes; 0 turns it off
DISK_CACHE_MB = 4096.0
# - a lake file's Parquet footer is tens of KB: one request this long reads it together with its length
FOOTER_READ_BYTES = 256 * 1024
# - column chunks closer than this are fetched in one request, up to RANGE_MAX_BYTES a request
RANGE_HOLE_BYTES = 512 * 1024
RANGE_MAX_BYTES = 16 * 2**20
# - threads of each process-wide pool (`io` and `files`): the store gave nothing past 8 requests in flight, and lost
# - nothing at 16
FETCH_WORKERS = 16

_OP_SQL = {
    "sum": "sum({x})",
    "avg": "avg({x})",
    "min": "min({x})",
    "max": "max({x})",
    "first": "arg_min({x}, timestamp)",
    "last": "arg_max({x}, timestamp)",
}
# - QuestDB stores a NaN double as null, so the lake's rollups skip a NaN minute in these; first/last keep it
_SKIPS_NAN = frozenset({"sum", "avg", "min", "max"})
MINUTES_PER_DAY = 1440


def is_lake_namespace(namespace: str, *, prefix: str = "") -> bool:
    """With a `prefix` (a scratch instance), exactly the namespaces carrying it; without one,
    everything but the reserved roots. The roots stay reserved under a prefix too."""
    if prefix and not namespace.startswith(prefix):
        return False
    return namespace[len(prefix) :].split("_", 1)[0] not in SKIP_ROOTS


@dataclass(frozen=True)
class IcebergConfig:
    uri: str
    warehouse: str
    token: str


def build_catalog(cfg: IcebergConfig, name: str = "r2") -> Catalog:
    """R2 vends data-file credentials, so the bearer token is the only credential."""
    return RestCatalog(name, uri=cfg.uri, warehouse=cfg.warehouse, token=cfg.token, **_S3_TIMEOUTS)


def _reopened(catalog: Catalog) -> Catalog:
    """A catalog of `catalog`'s class, name and properties, with connections of its own."""
    return type(catalog)(catalog.name, **catalog.properties)


def resample_minutes(timeframe: str) -> int | None:
    """The minutes of `timeframe` if a minute table can be resampled to it: a whole number of minutes that divides a
    day, so every bar starts at a midnight or a whole number of its own length after one. None otherwise."""
    try:
        seconds = _seconds(timeframe)
    except (ValueError, TypeError):
        return None
    if seconds <= 0 or seconds % 60 or MINUTES_PER_DAY % (seconds // 60):
        return None
    return int(seconds // 60)


def _column_sql(data: pa.Table, c: str, op: str) -> str:
    x = f'"{c}"'
    if op in _SKIPS_NAN and pa.types.is_floating(data.schema.field(c).type):
        x = f"CASE WHEN isnan({x}) THEN NULL ELSE {x} END"
    return _OP_SQL[op].format(x=x)


def aggregate(data: pa.Table, aggs: dict[str, str], interval: str) -> pa.Table:
    """Resample (timestamp, symbol, ...) rows to `interval` (see `resample_minutes`) with one aggregation per column,
    each column keeping its type: the rows the lake's `_1h`/`_1d` rollup tables are built with."""
    minutes = resample_minutes(interval)
    if minutes is None:
        raise ValueError(f"cannot resample to {interval!r}: not a whole number of minutes that divides a day")
    selects = "".join(f', {_column_sql(data, c, op)} AS "{c}"' for c, op in aggs.items())
    sql = (
        f"SELECT time_bucket(INTERVAL {minutes} MINUTE, timestamp) AS timestamp, symbol{selects} "
        f"FROM data GROUP BY 1, 2 ORDER BY symbol, timestamp"
    )
    con = duckdb.connect()
    try:
        con.register("data", data)
        rel = con.sql(sql)
        # - duckdb >= 1.5 renames fetch_arrow_table() to to_arrow_table()
        out = rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table()
    finally:
        con.close()
    return out.cast(pa.schema([data.schema.field(n) for n in out.column_names]))


# - the rollup tables the lake builds next to a minute table; a coarser request without one is resampled in DuckDB
ROLLUP_INTERVALS = ("1h", "1d")
OHLC_AGGS = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
# - aggregations whose value over an interval is the same aggregation of its parts' values; not `avg`: a rollup row
# - does not say how many minutes it averaged
COMPOSABLE_AGGS = frozenset({"sum", "min", "max", "first", "last"})
DISCOVERY_ROLLUP = "1d"
DISCOVERY_PARTITIONS = 7
# - a day in the `_1d` rollup stands for the whole day of the minute table
DAY_END = dt.timedelta(hours=23, minutes=59)

# - load_table is latency-bound: 16 in flight beat 8 on a cold R2 enumeration
DISCOVERY_WORKERS = 16

# - lake namespace -> (EXCHANGE, MARKET)
VENUE_MAP: dict[str, tuple[str, str]] = {
    "binance_perp": ("BINANCE.UM", "SWAP"),
    "binance_spot": ("BINANCE", "SPOT"),
    "hyperliquid_perp": ("HYPERLIQUID.F", "SWAP"),
    "okx_perp": ("OKX.F", "SWAP"),
    "bybit_perp": ("BYBIT.F", "SWAP"),
    "gateio_perp": ("GATEIO.F", "SWAP"),
    "kraken_perp": ("KRAKEN.F", "SWAP"),
    "whitebit_perp": ("WHITEBIT.F", "SWAP"),
    "kucoin_perp": ("KUCOIN.F", "SWAP"),
    "cryptocom_perp": ("CRYPTOCOM.F", "SWAP"),
    "bitget_perp": ("BITGET.F", "SWAP"),
    "bingx_perp": ("BINGX.F", "SWAP"),
    "deribit_options": ("DERIBIT", "OPTION"),
    "deribit_perp": ("DERIBIT", "SWAP"),
    "lighter_perp": ("LIGHTER", "SWAP"),
    # - venue-less provider data, addressed as Qubx's QuestDB storage addresses it
    "global_crypto": ("COINGECKO", "FUNDAMENTAL"),
    # - CoinGecko's own tables, keyed by coin id
    "coingecko": ("COINGECKO", "MARKET"),
}

_FEATURE_DTYPES = {"candles": DataType.OHLC, "quotes": DataType.QUOTE}
_RAW_DTYPES = {"trades": DataType.TRADE, "quotes": DataType.QUOTE}
# - a Qubx data-type request answers to these lake stems besides its own name
_STEM_ALIASES: dict[str, tuple[str, ...]] = {"ohlc": ("candles",), "quote": ("quotes",), "trade": ("trades",)}


def _seconds(timeframe: str) -> float:
    return pd.Timedelta(timeframe).total_seconds()


def _tf_name(seconds: int) -> str | None:
    """`1m`, `4h`, `1d`: the largest whole unit; None for a span that is no whole number of minutes."""
    if seconds <= 0 or seconds % 60:
        return None
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return None


def _canonical_timeframe(value: str) -> str:
    try:
        return _tf_name(int(_seconds(value))) or value.lower()
    except (ValueError, TypeError):
        return value.lower()


def _suffixed(name: str) -> tuple[str, str] | None:
    """`(stem, canonical timeframe)` of a `<stem>_<interval>` name; a suffix that is no interval is part of the name."""
    parsed = FEATURE_NAME_RE.match(name)
    if parsed is None:
        return None
    try:
        seconds = int(_seconds(parsed["interval"]))
    except (ValueError, TypeError):
        return None
    return parsed["stem"], _tf_name(seconds) or parsed["interval"].lower()


def _known_dtype(name: str) -> DataType | None:
    resolved, _ = DataType.from_str(name)
    return None if resolved == DataType.NONE else resolved


@dataclass(frozen=True)
class LakeTable:
    identifier: tuple[str, ...]
    kind: str
    provider: str
    dtype: DataType
    alias: str | None
    timeframe: str | None
    aggs: dict[str, str]
    rollups: dict[str, tuple[str, ...]]
    # - the table a rollup aggregates
    base: tuple[str, ...] | None = None

    @property
    def time_column(self) -> str:
        return RAW_TIME_COLUMN if self.kind == "raw" else TIME_COLUMN

    @property
    def name_key(self) -> str:
        """The request name this table answers to: the kernel for a feature
        table, the data type for a raw one."""
        last = self.identifier[-1]
        if self.timeframe and last.endswith(f"_{self.timeframe}"):
            return last[: -len(self.timeframe) - 1]
        return last

    @property
    def request(self) -> str:
        base = self.alias or str(self.dtype)
        return f"{base}({self.timeframe})" if self.timeframe else base


def decode_table(identifier: tuple[str, ...], properties: dict[str, str], *, prefix: str = "") -> LakeTable | None:
    if len(identifier) != 2 or not is_lake_namespace(identifier[0], prefix=prefix):
        return None
    kind = properties.get("dvault.kind")
    if not kind:
        # - every lake table carries dvault.kind; one without it was not written by the lake
        logger.warning(f"[iceberg] {'.'.join(identifier)} carries no dvault.kind property; skipped")
        return None
    name = identifier[1]
    provider = properties.get("dvault.provider", "")
    aggs = {k.removeprefix("dvault.agg."): v for k, v in properties.items() if k.startswith("dvault.agg.")}

    if kind == "raw":
        dtype = _RAW_DTYPES.get(name, DataType.RECORD)
        alias = name if dtype == DataType.RECORD else None
        return LakeTable(tuple(identifier), kind, provider, dtype, alias, None, aggs, {})

    kernel, interval = properties.get("dvault.kernel"), properties.get("dvault.interval")
    if not kernel or not interval:
        kernel, interval = _suffixed(name) or (name, None)
    dtype = _FEATURE_DTYPES.get(kernel) or _known_dtype(kernel) or DataType.RECORD
    alias = kernel if dtype == DataType.RECORD else None
    base = tuple(rollup_of.split(".")) if (rollup_of := properties.get("dvault.rollup_of")) else None
    return LakeTable(tuple(identifier), kind, provider, dtype, alias, interval, aggs, {}, base)


def _record_batch(data: pa.Table) -> pa.RecordBatch:
    batches = data.combine_chunks().to_batches()
    if len(batches) > 1:
        # - a RawData holds one RecordBatch; only >2GiB of one variable-width column keeps several chunks
        raise ValueError(f"{data.num_rows} rows do not fit one Arrow record batch: read a narrower range")
    if not batches:
        return pa.RecordBatch.from_pylist([], schema=data.schema)
    return batches[0]


def _raw_data(data_id: str, dtype: DataType | str, data: pa.Table) -> RawData:
    return RawData.from_record_batch(data_id, dtype, _record_batch(data))


def _bound_to_datetime64(raw: bytes) -> np.datetime64:
    """Iceberg column bounds are the type's single-value serialization: a
    timestamp is int64 microseconds, little-endian."""
    return np.datetime64(int.from_bytes(raw, "little", signed=True), "us")


# - lake files hold strings and binaries with 32-bit offsets, and pyiceberg reads them so
_SMALL_TYPES = {pa.large_string(): pa.string(), pa.large_binary(): pa.binary()}


def _arrow_schema(schema: Schema) -> pa.Schema:
    arrow = schema_to_pyarrow(schema, include_field_ids=False)
    return pa.schema([f.with_type(_SMALL_TYPES.get(f.type, f.type)) for f in arrow])


def _shape(data: pa.Table, time_column: str) -> pa.Table:
    """The reader's column layout: the time column presented as `timestamp`,
    then `symbol`, then everything else in schema order."""
    if time_column != TIME_COLUMN:
        data = data.rename_columns([TIME_COLUMN if n == time_column else n for n in data.column_names])
    rest = [n for n in data.column_names if n not in (TIME_COLUMN, SYMBOL_COLUMN)]
    return data.select([TIME_COLUMN, SYMBOL_COLUMN, *rest])


def _containers(data: pa.Table, dtype: DataType | str, data_id: str | list[str]) -> Transformable:
    data = data.sort_by([(SYMBOL_COLUMN, "ascending"), (TIME_COLUMN, "ascending")])
    empty = data.drop_columns([SYMBOL_COLUMN]).slice(0, 0)
    per_symbol, offset = {}, 0
    for group in pc.value_counts(data.column(SYMBOL_COLUMN)).to_pylist():
        rows = group["counts"]
        per_symbol[group["values"]] = data.slice(offset, rows).drop_columns([SYMBOL_COLUMN])
        offset += rows

    if isinstance(data_id, str):
        return _raw_data(data_id, dtype, per_symbol.get(data_id, empty))
    return RawMultiData([_raw_data(s, dtype, part) for s, part in per_symbol.items()])


def _row_chunks(batches: Iterator[pa.RecordBatch], chunksize: int) -> Iterator[pa.Table]:
    """Regroup a batch stream into tables of exactly `chunksize` rows (the last
    one shorter), holding at most one chunk plus one batch."""
    pending: list[pa.Table] = []
    rows = 0
    for batch in batches:
        table = pa.Table.from_batches([batch])
        while rows + table.num_rows >= chunksize:
            pending.append(table.slice(0, chunksize - rows))
            # - files can differ in string width, as `to_table` allows, so the chunk is promoted
            yield pa.concat_tables(pending, promote_options="permissive")
            table = table.slice(chunksize - rows)
            pending, rows = [], 0
        if table.num_rows:
            pending.append(table)
            rows += table.num_rows
    if rows:
        yield pa.concat_tables(pending, promote_options="permissive")


class FileBytesCache:
    """
    Byte strings by key, the least recently used dropped first once `max_bytes` is reached; one larger than that
    is not kept.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.size = 0
        self.hits = 0
        self.misses = 0
        self.dropped = 0
        self._files: OrderedDict[str, pa.Buffer] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, location: str) -> pa.Buffer | None:
        with self._lock:
            data = self._files.get(location)
            if data is None:
                self.misses += 1
                return None
            self._files.move_to_end(location)
            self.hits += 1
            return data

    def put(self, location: str, data: pa.Buffer) -> None:
        if data.size > self.max_bytes:
            return
        with self._lock:
            if (old := self._files.pop(location, None)) is not None:
                self.size -= old.size
            self._files[location] = data
            self.size += data.size
            while self.size > self.max_bytes:
                _, gone = self._files.popitem(last=False)
                self.size -= gone.size
                self.dropped += 1

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
            self.size = 0


# - one thread of a process in `_locked` at a time: a process's file lock does not exclude its own threads
_FILE_LOCK = threading.Lock()


@contextlib.contextmanager
def _locked(path: str) -> Iterator[None]:
    """An exclusive lock on the file at `path`, across processes and threads. A forked child does not hold it."""
    with _FILE_LOCK, open(path, "a+b") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            # - a POSIX record lock belongs to this process alone and is not inherited by a fork. Closing any of the
            # - process's descriptors of the file releases it, and only this function opens the file
            fcntl.lockf(f, fcntl.LOCK_EX)
            yield


class DiskCache:
    """
    Parts of lake files (column chunks, footers, whole manifests) on local disk, by file location and part name.
    Past `max_bytes` the least recently read are deleted, down to `EVICT_TO` of it; a read stamps a part's mtime.
    Processes share a directory through its size file, which every write updates under a file lock; an eviction
    recounts the store from disk. A lake file is never rewritten in place, so a stored part stays valid. A part is
    synced before it is named and ends with its length, so one cut short by a crash is found on read and deleted.
    """

    EVICT_TO = 0.8
    SIZE_FILE = ".size"
    LOCK_FILE = ".lock"
    TRAILER = 8

    def __init__(self, root: str, max_bytes: int) -> None:
        self.root = os.path.expanduser(root)
        self.max_bytes = max_bytes
        self.evicted = 0

    def _path(self, location: str, part: str) -> str:
        digest = hashlib.sha1(location.encode()).hexdigest()
        return os.path.join(self.root, digest[:2], digest, part)

    def _walk(self) -> Iterator[tuple[str, int, float]]:
        for folder, _, names in os.walk(self.root):
            for name in names:
                if folder == self.root:
                    continue
                path = os.path.join(folder, name)
                try:
                    stat = os.stat(path)
                except FileNotFoundError:
                    continue
                yield path, stat.st_size, stat.st_mtime

    def get(self, location: str, part: str) -> pa.Buffer | None:
        path = self._path(location, part)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            return None
        size = len(data) - self.TRAILER
        if size < 0 or int.from_bytes(data[size:], "little") != size:
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
            return None
        self.touch(location, part)
        return pa.py_buffer(memoryview(data)[:size])

    def touch(self, location: str, part: str) -> None:
        """Stamp a part as read now."""
        with contextlib.suppress(FileNotFoundError):
            os.utime(self._path(location, part))

    def put(self, location: str, part: str, data: pa.Buffer) -> None:
        path = self._path(location, part)
        stored = data.size + self.TRAILER
        if stored > self.max_bytes or os.path.exists(path):
            return
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(data)
                f.write(data.size.to_bytes(self.TRAILER, "little"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except FileNotFoundError:
            # - an eviction removed the part's folder or its half-written file
            return
        with _locked(os.path.join(self.root, self.LOCK_FILE)):
            size = self._stored_size()
            size = sum(f[1] for f in self._walk()) if size is None else size + stored
            if size > self.max_bytes:
                size = self._evict()
            with open(os.path.join(self.root, self.SIZE_FILE), "w") as f:
                f.write(str(size))

    def _stored_size(self) -> int | None:
        try:
            with open(os.path.join(self.root, self.SIZE_FILE)) as f:
                return int(f.read())
        except (FileNotFoundError, ValueError):
            return None

    def _evict(self) -> int:
        """Delete the least recently read parts, and folders left empty, down to `EVICT_TO` of the cap; the size
        left on disk."""
        files = sorted(self._walk(), key=lambda f: f[2])
        size = sum(f[1] for f in files)
        for path, file_size, _ in files:
            if size <= self.max_bytes * self.EVICT_TO:
                break
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
                self.evicted += 1
            folder = os.path.dirname(path)
            with contextlib.suppress(OSError):
                os.rmdir(folder)
                os.rmdir(os.path.dirname(folder))
            size -= file_size
        return size


class _Requests:
    """
    The lake requests of this process in flight. Arrow's S3 clients share one read-write lock: a request holds it
    shared, and building a client takes it whole. A child forked during a request finds it held by a thread it
    does not have, and hangs building its first client. So a fork waits for the requests in flight, and new ones
    wait for the fork. A request section never encloses another, so a fork cannot wait on itself. Arrow S3 calls
    made outside this module are not held.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._changed = threading.Condition()
        self._busy = 0
        # - the thread whose fork holds new requests back
        self._holder: int | None = None
        # - forked while a request was in flight: an S3 client built here would hang
        self._split = False

    @contextlib.contextmanager
    def request(self) -> Iterator[None]:
        with self._changed:
            if self._split:
                raise RuntimeError("this process was forked during a lake request, so it cannot read the lake")
            self._changed.wait_for(lambda: self._holder is None)
            self._busy += 1
        try:
            yield
        finally:
            with self._changed:
                self._busy -= 1
                self._changed.notify_all()

    def quiet(self) -> None:
        """Wait for the requests in flight, and hold new ones until `resume`. Interrupted, it holds none."""
        with self._changed:
            self._changed.wait_for(lambda: self._holder is None)
            try:
                self._holder = threading.get_ident()
                self._changed.wait_for(lambda: self._busy == 0)
            except BaseException:
                self._holder = None
                self._changed.notify_all()
                raise

    def resume(self) -> None:
        """Let new requests in, if this thread held them."""
        with self._changed:
            if self._holder == threading.get_ident():
                self._holder = None
                self._changed.notify_all()

    def after_fork_in_child(self) -> None:
        split = self._busy > 0
        self.reset()
        self._split = split


# - every call into a lake FileIO or catalog that may reach the store runs in a `_REQUESTS.request()` section
_REQUESTS = _Requests()

# - names of the parts of a lake file the caches keep
WHOLE_FILE = "file"
FOOTER = "footer"


class _CachedInputFile(InputFile):
    """A metadata file, read whole through the storage's caches."""

    def __init__(self, inner: InputFile, files: "LakeFiles") -> None:
        super().__init__(inner.location)
        self._inner = inner
        self._files = files

    def __len__(self) -> int:
        with _REQUESTS.request():
            return len(self._inner)

    def exists(self) -> bool:
        with _REQUESTS.request():
            return self._inner.exists()

    def open(self, seekable: bool = True) -> InputStream:
        data = self._files.get(self.location, WHOLE_FILE)
        if data is None:
            with _REQUESTS.request(), self._inner.open(seekable=False) as f:
                data = pa.py_buffer(f.read())
            self._files.count(data.size)
            self._files.put(self.location, WHOLE_FILE, data)
        return pa.BufferReader(data)


class _LakeIO(FileIO):
    """
    A loaded table's FileIO: manifests (`.avro`) are read whole through the storage's caches, data files by byte
    range on handles kept open, so a file is opened once. A forked child reads through a client and handles of its
    own.
    """

    HANDLES_KEPT = 256

    def __init__(self, inner: FileIO, files: "LakeFiles") -> None:
        super().__init__(inner.properties)
        self._inner = inner
        self._files = files
        self._handles: OrderedDict[str, InputStream] = OrderedDict()
        self._lock = threading.Lock()
        _FORK_AWARE.add(self)

    def _after_fork(self) -> None:
        _INHERITED.append((self._inner, self._handles))
        self._inner = type(self._inner)(self._inner.properties)
        self._handles = OrderedDict()
        self._lock = threading.Lock()

    def new_input(self, location: str) -> InputFile:
        """A manifest, read whole through the caches. A data file is read by range only (`read_range`)."""
        if not location.endswith(".avro"):
            raise ValueError(f"{location}: the lake reader reads a data file by range only")
        # - the first input of a store builds the FileIO's client for it
        with _REQUESTS.request():
            inner = self._inner.new_input(location)
        return _CachedInputFile(inner, self._files)

    def new_output(self, location: str) -> OutputFile:
        with _REQUESTS.request():
            return self._inner.new_output(location)

    def delete(self, location: str | InputFile | OutputFile) -> None:
        with _REQUESTS.request():
            self._inner.delete(location)

    def read_range(self, location: str, offset: int, length: int) -> pa.Buffer:
        with self._lock:
            handle = self._handles.get(location)
            if handle is not None:
                self._handles.move_to_end(location)
        if handle is None:
            with _REQUESTS.request():
                handle = self._inner.new_input(location).open(seekable=True)
            self._files.count(0)
            with self._lock:
                self._handles[location] = handle
                while len(self._handles) > self.HANDLES_KEPT:
                    self._handles.popitem(last=False)
        with _REQUESTS.request():
            data = handle.read_at(length, offset)  # type: ignore[attr-defined]
        if len(data) != length:
            raise OSError(f"{location}: read {len(data)} of {length} bytes at {offset}")
        self._files.count(len(data))
        return pa.py_buffer(data)


_POOLS: dict[str, ThreadPoolExecutor] = {}
_POOLS_LOCK = threading.Lock()
# - this process's lake objects that hold clients, handles or locks, each with an `_after_fork()`
_FORK_AWARE = weakref.WeakSet()
# - what a forked child took over from its parent: never used, and never freed, since freeing a client closes
# - connections the parent still reads on
_INHERITED: list[object] = []


def _after_fork_in_child() -> None:
    """A forked child has none of its parent's threads and shares its sockets: its pools and locks start new, and
    every lake object sets its parent's clients and handles aside for its own. It assumes nothing of the fork's
    `quiet`, which a signal can interrupt."""
    global _POOLS_LOCK, _FILE_LOCK
    _REQUESTS.after_fork_in_child()
    _FILE_LOCK = threading.Lock()
    _POOLS.clear()
    _POOLS_LOCK = threading.Lock()
    for o in list(_FORK_AWARE):
        o._after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_REQUESTS.quiet, after_in_parent=_REQUESTS.resume, after_in_child=_after_fork_in_child)


def _pool(name: str) -> ThreadPoolExecutor:
    """Process-wide pools: `io` runs requests and never waits on another task; `files` runs file reads, which wait
    on `io`; `tables` runs table reads, which wait on `files`. No two of them share threads."""
    with _POOLS_LOCK:
        pool = _POOLS.get(name)
        if pool is None:
            pool = _POOLS[name] = ThreadPoolExecutor(max_workers=FETCH_WORKERS, thread_name_prefix=f"lake-{name}")
        return pool


_UNIT_NS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
_PARQUET_UNIT_NS = {
    "milliseconds": 10**6,
    "microseconds": 10**3,
    "nanoseconds": 1,
    "TIMESTAMP_MILLIS": 10**6,
    "TIMESTAMP_MICROS": 10**3,
}


def _naive_utc(value: pd.Timestamp | None) -> pd.Timestamp | None:
    """A stamp as the lake's tables hold it: UTC, no time zone."""
    return value.tz_convert(None) if value is not None and value.tzinfo is not None else value


def _ticks(value: pd.Timestamp | None, unit: str) -> int | None:
    """`value` in whole `unit`s since the epoch, rounded up: a stamp is at or after `value` exactly when its ticks
    are at or above these."""
    return None if value is None else -(-pd.Timestamp(value).value // _UNIT_NS[unit])


@dataclass(frozen=True)
class _Plan:
    """What a read of one table takes from each of its data files."""

    schema: pa.Schema  # the projected columns, typed as the table types them
    field_ids: tuple[int, ...]
    time_column: str
    unit: str  # of the time column
    start: int | None  # ticks of `unit`, inclusive
    stop: int | None  # exclusive
    symbols: tuple[str, ...] | None  # sorted

    def admits_symbols(self, low: str | None, high: str | None) -> bool:
        """Whether a symbol of the read can lie in [low, high]; a missing bound admits."""
        if not self.symbols:
            return True
        i = 0 if low is None else bisect.bisect_left(self.symbols, low)
        return i < len(self.symbols) and (high is None or self.symbols[i] <= high)

    def admits_times(self, low: int | None, high: int | None) -> bool:
        """Whether [low, high] (ticks) meets [start, stop); a missing bound admits."""
        if self.stop is not None and low is not None and low >= self.stop:
            return False
        return self.start is None or high is None or high >= self.start

    def covers_times(self, low: int | None, high: int | None) -> bool:
        """Whether all of [low, high] (ticks) lies in [start, stop); a missing bound does not."""
        if self.start is not None and (low is None or low < self.start):
            return False
        return self.stop is None or (high is not None and high < self.stop)


@dataclass(frozen=True)
class _FileEntry:
    """A live data file of a table snapshot and its manifest bounds on the time and symbol columns. A string bound
    may be a truncated prefix, rounded up when it is the upper one: it stays a bound."""

    data_file: DataFile
    time_low: int | None
    time_high: int | None
    symbol_low: str | None
    symbol_high: str | None

    def admits(self, plan: _Plan) -> bool:
        return (
            self.data_file.record_count > 0
            and plan.admits_times(self.time_low, self.time_high)
            and plan.admits_symbols(self.symbol_low, self.symbol_high)
        )


def _entry_order(entry: _FileEntry) -> tuple[int, int]:
    """Files inside a symbol partition are time-contiguous, so a file's lower bound on the time column orders the
    stream; a file without one goes last."""
    return (1, 0) if entry.time_low is None else (0, entry.time_low)


def _int_bound(raw: bytes | None) -> int | None:
    return None if raw is None else int.from_bytes(raw, "little", signed=True)


def _str_bound(raw: bytes | None) -> str | None:
    if raw is None:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


@dataclass(frozen=True)
class _FileColumns:
    """Where a plan's columns are in one data file: by Iceberg field id when the file carries ids, else by name."""

    names: dict[int, str]  # field id -> top-level Parquet name
    leaves: list[int]  # Parquet leaf columns of the projection
    time: int | None  # leaf of the time column, with nanoseconds per unit of its statistics
    time_scale: int | None
    symbol: int | None


def _file_columns(metadata: pq.FileMetaData, plan: _Plan) -> _FileColumns:
    fields = metadata.schema.to_arrow_schema()
    ids = {
        int(f.metadata[b"PARQUET:field_id"]): f.name for f in fields if f.metadata and b"PARQUET:field_id" in f.metadata
    }
    if not ids:
        present = set(fields.names)
        ids = {i: n for i, n in zip(plan.field_ids, plan.schema.names) if n in present}
    names = {i: ids[i] for i in plan.field_ids if i in ids}
    wanted = set(names.values())
    time_name = names.get(plan.field_ids[plan.schema.names.index(plan.time_column)])
    symbol_name = names.get(plan.field_ids[plan.schema.names.index(SYMBOL_COLUMN)])
    leaves, time, scale, symbol = [], None, None, None
    for i in range(metadata.num_columns):
        column = metadata.schema.column(i)
        path = column.path
        if path in wanted or path.split(".", 1)[0] in wanted:
            leaves.append(i)
        if path == time_name and column.physical_type == "INT64":
            logical = json.loads(column.logical_type.to_json())
            unit = logical.get("timeUnit") if logical.get("Type") == "Timestamp" else column.converted_type
            time, scale = i, _PARQUET_UNIT_NS.get(unit)
        elif path == symbol_name:
            symbol = i
    return _FileColumns(names, leaves, time if scale else None, scale, symbol)


def _group_times(group: pq.RowGroupMetaData, columns: _FileColumns, plan: _Plan) -> tuple[int | None, int | None]:
    """A row group's [min, max] on the time column in ticks of the plan's unit, rounded outwards, from its
    statistics; (None, None) without them."""
    if columns.time is None or columns.time_scale is None:
        return None, None
    stats = group.column(columns.time).statistics
    if stats is None or not stats.has_min_max:
        return None, None
    unit = _UNIT_NS[plan.unit]
    return stats.min_raw * columns.time_scale // unit, -(-stats.max_raw * columns.time_scale // unit)


def _group_admits(group: pq.RowGroupMetaData, columns: _FileColumns, plan: _Plan) -> bool:
    """Whether a row group's min/max statistics allow a row of the read; a column without them admits."""
    if not plan.admits_times(*_group_times(group, columns, plan)):
        return False
    if plan.symbols and columns.symbol is not None:
        stats = group.column(columns.symbol).statistics
        if stats is not None and stats.has_min_max and isinstance(stats.min, str) and isinstance(stats.max, str):
            return plan.admits_symbols(stats.min, stats.max)
    return True


def _chunk_range(chunk: pq.ColumnChunkMetaData) -> tuple[int, int]:
    """The bytes of a column chunk, its dictionary page first; the offsets checked as Arrow checks them."""
    start = chunk.data_page_offset
    if chunk.has_dictionary_page and 0 < chunk.dictionary_page_offset < start:
        start = chunk.dictionary_page_offset
    return start, chunk.total_compressed_size


def _merged(ranges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Sorted ranges grouped into requests: a hole of up to RANGE_HOLE_BYTES is read through, a request stays within
    RANGE_MAX_BYTES unless one range is larger."""
    groups: list[list[tuple[int, int]]] = []
    for offset, length in ranges:
        last = groups[-1] if groups else None
        if (
            last is not None
            and offset - (last[-1][0] + last[-1][1]) <= RANGE_HOLE_BYTES
            and offset + length - last[0][0] <= RANGE_MAX_BYTES
        ):
            last.append((offset, length))
        else:
            groups.append([(offset, length)])
    return groups


class _SparseFile:
    """A read-only file over the fetched byte ranges of a lake file. Arrow reads a column chunk in one read, so a
    footer-planned read stays inside them; a read outside them is an error."""

    def __init__(self, location: str, size: int, segments: dict[int, pa.Buffer]) -> None:
        self._location = location
        self._size = size
        self._starts = sorted(segments)
        self._segments = segments
        self._pos = 0
        self.closed = False

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset if whence == 0 else (self._pos + offset if whence == 1 else self._size + offset)
        return self._pos

    def read(self, n: int = -1) -> pa.Buffer:
        n = self._size - self._pos if n < 0 else min(n, self._size - self._pos)
        pos, self._pos = self._pos, self._pos + n
        i = bisect.bisect_right(self._starts, pos) - 1
        if i >= 0:
            start = self._starts[i]
            segment = self._segments[start]
            if pos + n <= start + segment.size:
                return segment.slice(pos - start, n)
        raise OSError(f"{self._location}: a read of {n} bytes at {pos} is outside the column chunks its footer names")

    def close(self) -> None:
        self.closed = True


def _conform(data: pa.Table, columns: _FileColumns, plan: _Plan) -> pa.Table:
    """A file's columns under the table's current names and types; a column the file predates is null."""
    arrays = [
        _typed(data.column(columns.names[i]), f.type) if i in columns.names else pa.nulls(data.num_rows, f.type)
        for f, i in zip(plan.schema, plan.field_ids)
    ]
    return pa.Table.from_arrays(arrays, schema=plan.schema)


def _typed(column: pa.ChunkedArray, type_: pa.DataType) -> pa.ChunkedArray:
    """`column` as `type_`; a cast to its own type is skipped, since every compute call releases and retakes the
    GIL once per row group."""
    return column if column.type == type_ else column.cast(type_)


def _row_mask(data: pa.Table, plan: _Plan, times: bool = True) -> pa.ChunkedArray | None:
    """`times=False` leaves out the time bounds, for rows known to lie inside them."""
    stamps = data.column(plan.time_column)
    masks = []
    if times and plan.start is not None:
        masks.append(pc.greater_equal(stamps, pa.scalar(plan.start, stamps.type)))
    if times and plan.stop is not None:
        masks.append(pc.less(stamps, pa.scalar(plan.stop, stamps.type)))
    if plan.symbols:
        symbols = data.column(SYMBOL_COLUMN)
        masks.append(pc.is_in(symbols, value_set=pa.array(plan.symbols, symbols.type)))
    mask = None
    for m in masks:
        mask = m if mask is None else pc.and_(mask, m)
    return mask


class LakeFiles:
    """
    What the readers of one storage share: the loaded tables, the live data files of each table snapshot (decoded
    from its manifests once), Parquet footers, and the bytes read from the lake, kept in memory and, with a disk
    cache, on local disk. `requests` and `fetched` count what was read from the lake itself. A forked child keeps
    only the disk cache: it opens its own catalog and tables, and starts with empty memory caches and new locks.
    """

    # - a loaded table is reused this long, then loaded again so a long-lived reader sees new snapshots. Each load
    # - brings its own FileIO (an S3 client with threads and eventfds): one per read piles up faster than it is freed
    TABLE_TTL_SECONDS = 600.0
    # - a parsed footer takes several times its bytes in memory; its bytes stay in the caches
    FOOTERS_KEPT = 256

    def __init__(
        self,
        catalog: Catalog,
        memory_bytes: int = int(FILE_CACHE_MB * 2**20),
        disk: DiskCache | None = None,
        connect: Callable[[], Catalog] | None = None,
    ) -> None:
        """`connect` opens the catalog of a forked child; by default one of `catalog`'s class, name and
        properties."""
        self._catalog: Catalog | None = catalog
        self._connect = connect or partial(_reopened, catalog)
        self.memory = FileBytesCache(memory_bytes) if memory_bytes > 0 else None
        self.disk = disk
        self.requests = 0
        self.fetched = 0
        self._tables: dict[tuple[str, ...], tuple[Table, float]] = {}
        self._entries: dict[tuple[str, ...], tuple[int, list[_FileEntry]]] = {}
        self._footers: OrderedDict[str, pq.FileMetaData] = OrderedDict()
        self._lock = threading.Lock()
        _FORK_AWARE.add(self)

    def _after_fork(self) -> None:
        _INHERITED.append((self._catalog, self._tables))
        self._catalog = None
        self._tables = {}
        self._entries = {}
        self._footers = OrderedDict()
        self.memory = FileBytesCache(self.memory.max_bytes) if self.memory is not None else None
        self._lock = threading.Lock()

    @property
    def catalog(self) -> Catalog:
        """This process's catalog."""
        with self._lock:
            if self._catalog is None:
                self._catalog = self._connect()
            return self._catalog

    def table(self, identifier: tuple[str, ...]) -> Table:
        now = time.monotonic()
        with self._lock:
            hit = self._tables.get(identifier)
        if hit is not None and now - hit[1] < self.TABLE_TTL_SECONDS:
            return hit[0]
        catalog = self.catalog
        with _REQUESTS.request():
            table = catalog.load_table(identifier)
        table.io = _LakeIO(table.io, self)
        with self._lock:
            self._tables[identifier] = (table, now)
        return table

    def count(self, nbytes: int) -> None:
        with self._lock:
            self.requests += 1
            self.fetched += nbytes

    def get(self, location: str, part: str) -> pa.Buffer | None:
        key = f"{location}#{part}"
        if self.memory is not None and (hit := self.memory.get(key)) is not None:
            if self.disk is not None:
                self.disk.touch(location, part)
            return hit
        if self.disk is None or (data := self.disk.get(location, part)) is None:
            return None
        if self.memory is not None:
            self.memory.put(key, data)
        return data

    def put(self, location: str, part: str, data: pa.Buffer) -> None:
        if self.memory is not None:
            self.memory.put(f"{location}#{part}", data)
        if self.disk is not None:
            self.disk.put(location, part, data)

    def entries(self, identifier: tuple[str, ...], table: Table, time_column: str) -> list[_FileEntry]:
        """The live data files of the table's current snapshot with their time and symbol bounds."""
        snapshot = table.current_snapshot()
        if snapshot is None:
            return []
        with self._lock:
            hit = self._entries.get(identifier)
        if hit is not None and hit[0] == snapshot.snapshot_id:
            return hit[1]
        schema = table.schema()
        time_id = schema.find_field(time_column).field_id
        symbol_id = schema.find_field(SYMBOL_COLUMN).field_id
        manifests = snapshot.manifests(table.io)
        decoded = list(_pool("io").map(lambda m: m.fetch_manifest_entry(table.io, discard_deleted=True), manifests))
        found = []
        for entry in (e for part in decoded for e in part):
            data_file = entry.data_file
            if data_file.content != DataFileContent.DATA:
                raise ValueError(f"{'.'.join(identifier)} has delete files, which this reader does not apply")
            if data_file.file_format != FileFormat.PARQUET:
                raise ValueError(f"{'.'.join(identifier)}: {data_file.file_path} is no Parquet file")
            lows, highs = data_file.lower_bounds or {}, data_file.upper_bounds or {}
            found.append(
                _FileEntry(
                    data_file,
                    _int_bound(lows.get(time_id)),
                    _int_bound(highs.get(time_id)),
                    _str_bound(lows.get(symbol_id)),
                    _str_bound(highs.get(symbol_id)),
                )
            )
        with self._lock:
            self._entries[identifier] = (snapshot.snapshot_id, found)
        return found

    def footer(self, io: _LakeIO, location: str, size: int) -> tuple[pq.FileMetaData, pa.Buffer | None]:
        """A data file's parsed footer, and the file's last bytes when they were fetched for it: a chunk inside
        them needs no request of its own."""
        with self._lock:
            parsed = self._footers.get(location)
            if parsed is not None:
                self._footers.move_to_end(location)
                return parsed, None
        last = None
        footer = self.get(location, FOOTER)
        if footer is None:
            last = io.read_range(location, size - min(size, FOOTER_READ_BYTES), min(size, FOOTER_READ_BYTES))
            if last.size < 8 or last.slice(last.size - 4).to_pybytes() != b"PAR1":
                raise ValueError(f"{location} is no Parquet file")
            need = int.from_bytes(last.slice(last.size - 8, 4).to_pybytes(), "little") + 8
            if need > size:
                raise ValueError(f"{location}: its footer claims {need} of {size} bytes")
            if need > last.size:
                last = io.read_range(location, size - need, need)
            # - a copy, so a cached footer does not hold the rest of the tail read
            footer = pa.py_buffer(last.slice(last.size - need).to_pybytes())
            self.put(location, FOOTER, footer)
        # - Arrow parses a footer from any buffer that ends with it and starts with the magic
        parsed = pq.read_metadata(pa.BufferReader(pa.py_buffer(b"PAR1" + footer.to_pybytes())))
        with self._lock:
            self._footers[location] = parsed
            while len(self._footers) > self.FOOTERS_KEPT:
                self._footers.popitem(last=False)
        return parsed, last

    def chunks(
        self, io: _LakeIO, location: str, size: int, wanted: list[tuple[int, int]], last: pa.Buffer | None = None
    ) -> dict[int, pa.Buffer]:
        """The bytes of the column chunks `(offset, length)`: from the caches, from the file's `last` bytes, or
        fetched in merged ranges."""
        have: dict[int, pa.Buffer] = {}
        missing = []
        for offset, length in wanted:
            data = self.get(location, f"{offset}-{length}")
            if data is None and last is not None and offset >= size - last.size:
                data = pa.py_buffer(last.slice(offset - (size - last.size), length).to_pybytes())
                self.put(location, f"{offset}-{length}", data)
            if data is None:
                missing.append((offset, length))
            else:
                have[offset] = data

        def fetch(group: list[tuple[int, int]]) -> None:
            start = group[0][0]
            data = io.read_range(location, start, group[-1][0] + group[-1][1] - start)
            for offset, length in group:
                # - a copy, so a cached chunk does not hold the holes of its request
                part = pa.py_buffer(data.slice(offset - start, length).to_pybytes())
                self.put(location, f"{offset}-{length}", part)
                have[offset] = part

        list(_pool("io").map(fetch, _merged(sorted(missing))))
        return have

    def _groups(
        self, io: _LakeIO, entry: _FileEntry, plan: _Plan
    ) -> tuple[pq.FileMetaData, pa.Buffer | None, _FileColumns, list[int]]:
        """A data file's footer and the row groups whose statistics admit the plan."""
        metadata, last = self.footer(io, entry.data_file.file_path, entry.data_file.file_size_in_bytes)
        columns = _file_columns(metadata, plan)
        groups = [g for g in range(metadata.num_row_groups) if _group_admits(metadata.row_group(g), columns, plan)]
        return metadata, last, columns, groups

    def _read_groups(
        self,
        io: _LakeIO,
        entry: _FileEntry,
        plan: _Plan,
        metadata: pq.FileMetaData,
        last: pa.Buffer | None,
        columns: _FileColumns,
        groups: list[int],
    ) -> pa.Table:
        """The plan's rows of some row groups of a data file: only their column chunks are fetched, and each group is
        filtered as soon as it is decoded, so a file read holds one decoded group at a time."""
        if not groups:
            return plan.schema.empty_table()
        location, size = entry.data_file.file_path, entry.data_file.file_size_in_bytes
        wanted = [_chunk_range(metadata.row_group(g).column(c)) for g in groups for c in columns.leaves]
        sparse = _SparseFile(location, size, self.chunks(io, location, size, wanted, last))
        parquet = pq.ParquetFile(sparse, metadata=metadata, pre_buffer=False)
        names = list(columns.names.values())
        parts = []
        for g in groups:
            data = _conform(parquet.read_row_group(g, columns=names, use_threads=False), columns, plan)
            inside = plan.covers_times(*_group_times(metadata.row_group(g), columns, plan))
            mask = _row_mask(data, plan, times=not inside)
            parts.append(data if mask is None else data.filter(mask))
        return pa.concat_tables(parts)

    def read_file(self, io: _LakeIO, entry: _FileEntry, plan: _Plan) -> pa.Table:
        """The plan's rows of one data file."""
        metadata, last, columns, groups = self._groups(io, entry, plan)
        return self._read_groups(io, entry, plan, metadata, last, columns, groups)

    def stream_file(self, io: _LakeIO, entry: _FileEntry, plan: _Plan) -> Iterator[pa.Table]:
        """The plan's rows of one data file, one row group at a time."""
        metadata, last, columns, groups = self._groups(io, entry, plan)
        for g in groups:
            yield self._read_groups(io, entry, plan, metadata, last, columns, [g])

    def read(self, io: _LakeIO, entries: list[_FileEntry], plan: _Plan) -> list[pa.Table]:
        return list(_pool("files").map(lambda e: self.read_file(io, e, plan), entries))

    def close(self) -> None:
        with self._lock:
            self._tables.clear()
            self._entries.clear()
            self._footers.clear()
        if self.memory is not None:
            self.memory.clear()


def bar_windows(
    start: pd.Timestamp | None, stop: pd.Timestamp | None, source: str, target: str, chunksize: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Windows of about `chunksize` rows per symbol of the `source` timeframe read, cut on the `target` bar grid so
    no bar is split between two windows; none for an open-ended range."""
    if start is None or stop is None:
        return []
    bar = pd.Timedelta(target)
    step = max(bar, (pd.Timedelta(source) * chunksize) // bar * bar)
    windows, low = [], start
    while low < stop:
        high = min(low.floor(bar) + step, stop)
        windows.append((low, high))
        low = high
    return windows


class IcebergLakeReader(IReader):
    """Reads one (exchange, market) slice of the lake."""

    def __init__(
        self,
        catalog: Catalog | None,
        exchange: str,
        market: str,
        tables: list[LakeTable] | Callable[[], list[LakeTable]],
        names: Callable[[], list[tuple[str, ...]]] | None = None,
        load: Callable[[tuple[str, ...]], LakeTable | None] | None = None,
        files: LakeFiles | None = None,
    ) -> None:
        """`tables` enumerates the slice; `names` and `load` let a single request
        resolve from table names and load only what it reads. Without them the
        enumeration stands in for both. `files` holds the loaded tables and the
        bytes read, shared with the other readers of the same storage; without
        it the reader reads through `catalog` alone."""
        if files is None:
            if catalog is None:
                raise ValueError("a lake reader needs a catalog or the files of its storage")
            files = LakeFiles(catalog)
        self.exchange = exchange
        self.market = market
        self._source = tables
        self._names = names or (lambda: [t.identifier for t in self.tables])
        self._load = load or (lambda identifier: {t.identifier: t for t in self.tables}.get(identifier))
        self._resolved: list[LakeTable] | None = None
        self._symbols: dict[tuple[str, ...], list[str]] = {}
        self._days: dict[tuple[str, ...], dict[str, tuple[np.datetime64, np.datetime64]]] = {}
        self._files = files

    def _table(self, identifier: tuple[str, ...]) -> Table:
        return self._files.table(identifier)

    def _discover(self) -> None:
        """Layout discovery costs a namespace walk and one `load_table` per
        table, so it waits for the first request instead of running when a
        reader is handed out."""
        if self._resolved is not None:
            return
        resolved = self._source() if callable(self._source) else list(self._source)
        self._claim(((t.name_key, t.timeframe), f"{t.name_key}({t.timeframe})", t.identifier) for t in resolved)
        # - `_resolved` says "discovery is done", so it is published only once the clash check passed
        self._resolved = resolved

    def _claim(self, entries: Iterable[tuple[Hashable, str, tuple[str, ...]]]) -> dict:
        """`key -> identifier`, refusing two tables that answer one request."""
        claimed: dict = {}
        for key, request, identifier in entries:
            if key in claimed:
                raise ValueError(
                    f"{self.exchange}/{self.market}: {'.'.join(claimed[key])} and {'.'.join(identifier)} "
                    f"both answer {request}"
                )
            claimed[key] = identifier
        return claimed

    @property
    def tables(self) -> list[LakeTable]:
        self._discover()
        return self._resolved  # type: ignore[return-value]

    def _candidates(self, name: str) -> dict[tuple[str, ...], tuple[LakeTable | None, str | None]]:
        """Every table answering `name`, by identifier: a suffixed name carries its
        timeframe and stays unloaded; a bare one is loaded, since only its
        properties say whether it has a timeframe. Tables the lake did not
        write are dropped."""
        stems = (name, *_STEM_ALIASES.get(name, ()))
        found: dict[tuple[str, ...], tuple[LakeTable | None, str | None]] = {}
        for identifier in self._names():
            suffixed = _suffixed(identifier[-1])
            if suffixed:
                if suffixed[0] in stems:
                    found[identifier] = (None, suffixed[1])
            elif identifier[-1] in stems and (table := self._load(identifier)) is not None:
                found[identifier] = (table, table.timeframe)
        return found

    def _resolve(self, dtype: DataType | str) -> tuple[LakeTable, str | None]:
        """Map a request to the table that answers it and the timeframe it must
        be resampled to (None when the table is already at the right one)."""
        request = str(dtype)
        name, _, params = request.partition("(")
        name = name.strip().lower()
        timeframe = _canonical_timeframe(params.rstrip(")").strip()) if params else None
        missing = f"no lake table for {request!r} in {self.exchange}/{self.market}"

        candidates = self._candidates(name)
        if not candidates:
            raise ValueError(missing)
        claimed = self._claim((tf, f"{name}({tf})", i) for i, (_, tf) in sorted(candidates.items()))

        resample, table = None, None
        if timeframe is None:
            chosen = claimed.get(None) or claimed[min((tf for tf in claimed if tf), key=_seconds)]
        elif timeframe in claimed:
            chosen = claimed[timeframe]
        else:
            finer = sorted((tf for tf in claimed if tf and _seconds(tf) < _seconds(timeframe)), key=_seconds)
            if finer and resample_minutes(timeframe) is None:
                raise ValueError(
                    f"{request!r}: no {timeframe} rollup, and only a whole number of minutes that divides a day "
                    "can be resampled"
                )
            # - a resample resolves to a base table, never another rollup; its read takes whole intervals from a
            # - rollup only where every column composes (`_rollup_for`)
            for tf in reversed(finer):
                if _seconds(timeframe) % _seconds(tf):
                    continue
                table = candidates[claimed[tf]][0] or self._load(claimed[tf])
                if table is not None and table.kind != "rollup":
                    chosen, resample = claimed[tf], timeframe
                    break
            else:
                raise ValueError(f"no lake table at or below {timeframe} for {request!r}")

        table = table or candidates[chosen][0] or self._load(chosen)
        if table is None:
            # - a namespace with no lake table at all answers with the storage's own error
            self._discover()
            raise ValueError(missing)
        if table.timeframe is None or table.kind in ("raw", "event"):
            return table, resample
        return replace(table, rollups=self._rollups_by_name(chosen)), resample

    def _rollups_by_name(self, identifier: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        suffixed = _suffixed(identifier[-1])
        stem = suffixed[0] if suffixed else identifier[-1]
        names = set(self._names())
        rollups = {i: (*identifier[:-1], f"{stem}_{i}") for i in ROLLUP_INTERVALS}
        return {i: r for i, r in rollups.items() if r in names and r != identifier}

    def _aggs_for(self, table: LakeTable, columns: list[str]) -> dict[str, str]:
        fixed = OHLC_AGGS if table.dtype == DataType.OHLC else {}
        aggs = {c: fixed.get(c) or table.aggs.get(c) for c in columns}
        missing = sorted(c for c, op in aggs.items() if not op)
        if missing:
            raise ValueError(f"{'.'.join(table.identifier)}: no aggregation known for {missing}")
        return aggs

    def _data_columns(self, table: LakeTable) -> list[str]:
        """Every data column of the table, in its schema's order."""
        names = self._table(table.identifier).schema().column_names
        return [n for n in names if n not in (table.time_column, SYMBOL_COLUMN)]

    def _answer_columns(self, table: LakeTable, resample: str | None, columns: list[str] | None) -> list[str] | None:
        """The data columns a read answers with, None for every one. A resampled OHLC read of every column leaves out
        those that do not compose (`vwap`, `twap`), as QuestDB's `ohlc` does."""
        if columns is not None or resample is None or table.dtype != DataType.OHLC:
            return columns
        names = self._data_columns(table)
        aggs = self._aggs_for(table, names)
        return [n for n in names if aggs[n] in COMPOSABLE_AGGS]

    def _rollup_for(self, table: LakeTable, resample: str | None, columns: list[str] | None) -> str | None:
        """The coarsest rollup interval finer than `resample` that divides it, when every column read composes;
        None when the resample reads the table alone."""
        if resample is None or not table.rollups:
            return None
        names = self._data_columns(table) if columns is None else columns
        if any(op not in COMPOSABLE_AGGS for op in self._aggs_for(table, names).values()):
            return None
        fits = [i for i in table.rollups if _seconds(i) < _seconds(resample) and _seconds(resample) % _seconds(i) == 0]
        return max(fits, key=_seconds, default=None)

    def _layout(self, table: LakeTable, columns: list[str]) -> pa.Schema:
        """The column layout, in the table's types, of a read of `columns`."""
        shaped = _shape(_arrow_schema(self._table(table.identifier).schema()).empty_table(), table.time_column)
        keep = {TIME_COLUMN, SYMBOL_COLUMN, *columns}
        return shaped.select([n for n in shaped.column_names if n in keep]).schema

    def answers(self, dtype: DataType | str) -> bool:
        """Whether a table of this slice answers `dtype`, at its own timeframe or by a resample."""
        try:
            self._resolve(dtype)
        except ValueError:
            return False
        return True

    def schema(self, dtype: DataType | str) -> pa.Schema:
        """The columns a read of `dtype` answers with, `timestamp` first and no `symbol`; a resample keeps the
        types of the table it aggregates."""
        table, resample = self._resolve(dtype)
        columns = self._answer_columns(table, resample, None)
        layout = self._layout(table, self._data_columns(table) if columns is None else columns)
        return layout.remove(layout.get_field_index(SYMBOL_COLUMN))

    def aggregations(self, dtype: DataType | str) -> dict[str, str]:
        """The aggregation of each data column (`first`, `last`, `sum`, `avg`, `min`, `max`) that `dtype`'s table
        family is resampled and rolled up with."""
        table, _ = self._resolve(dtype)
        return self._aggs_for(table, [n for n in self.schema(dtype).names if n != TIME_COLUMN])

    def _plan(
        self,
        identifier: tuple[str, ...],
        time_column: str,
        symbols: list[str] | None,
        start,
        stop,
        columns: list[str] | None = None,
    ) -> tuple[Table, _Plan, list[_FileEntry]]:
        """The loaded table, what a read of it takes from each data file, and the files whose manifest bounds
        admit the read, oldest first."""
        source = self._table(identifier)
        schema = source.schema()
        names = schema.column_names
        if columns is None:
            projection = list(names)
        else:
            missing = sorted(set(columns) - set(names))
            if missing:
                raise ValueError(f"{'.'.join(identifier)} has no column(s) {missing}")
            keep = {time_column, SYMBOL_COLUMN, *columns}
            projection = [n for n in names if n in keep]
        selected = schema.select(*projection)
        target = _arrow_schema(selected)
        unit = target.field(time_column).type.unit
        plan = _Plan(
            target,
            tuple(f.field_id for f in selected.fields),
            time_column,
            unit,
            _ticks(start, unit),
            _ticks(stop, unit),
            tuple(sorted(set(symbols))) if symbols else None,
        )
        if plan.start is not None and plan.stop is not None and plan.start >= plan.stop:
            return source, plan, []
        entries = self._files.entries(identifier, source, time_column)
        return source, plan, sorted((e for e in entries if e.admits(plan)), key=_entry_order)

    def _read(
        self,
        identifier: tuple[str, ...],
        time_column: str,
        symbols: list[str] | None,
        start,
        stop,
        columns: list[str] | None = None,
    ) -> pa.Table:
        """The table's rows in [start, stop) of `symbols` (all when None), in the reader's column layout."""
        source, plan, entries = self._plan(identifier, time_column, symbols, start, stop, columns)
        parts = self._files.read(source.io, entries, plan)  # type: ignore[arg-type]
        data = pa.concat_tables(parts) if parts else plan.schema.empty_table()
        return _shape(data, time_column)

    def _bars(self, table: LakeTable, symbols: list[str] | None, start, stop, columns: list[str] | None) -> pa.Table:
        """The table's rows in [start, stop). A rollup's row stands for its whole interval, so the interval `stop`
        falls inside comes from the base table, aggregated from the interval's start up to `stop`."""
        if table.base is None or stop is None or not table.timeframe:
            return self._read(table.identifier, table.time_column, symbols, start, stop, columns)
        edge = stop.floor(pd.Timedelta(table.timeframe))
        head = self._read(table.identifier, table.time_column, symbols, start, edge, columns)
        if edge == stop or (start is not None and start > edge):
            return head
        base = self._load(table.base)
        if base is None:
            raise ValueError(f"{'.'.join(table.identifier)} rolls up {'.'.join(table.base)}, which is no lake table")
        names = [n for n in head.column_names if n not in (TIME_COLUMN, SYMBOL_COLUMN)]
        rows = self._read(base.identifier, base.time_column, symbols, edge, stop, names)
        tail = aggregate(rows, self._aggs_for(base, names), table.timeframe)
        return pa.concat_tables([head, tail.cast(head.schema)])

    def _composed(
        self, table: LakeTable, interval: str, symbols: list[str] | None, start, stop, columns: list[str] | None
    ) -> pa.Table:
        """The rows a resample of the table aggregates: the `interval` rollup's for the whole intervals of
        [start, stop) inside the rollup's span, the table's own for the rest (part of an interval at either end, and
        anything outside that span). No part reads before `start` or at or after `stop`."""
        names = self._data_columns(table) if columns is None else columns
        rollup = table.rollups[interval]
        parts = [(table.identifier, table.time_column, start, stop)]
        span = self._span(rollup, TIME_COLUMN)
        if span is not None:
            step = pd.Timedelta(interval)
            first, end = pd.Timestamp(span[0]), pd.Timestamp(span[1]) + step
            low = first if start is None else max(start.ceil(step), first)
            high = end if stop is None else min(stop.floor(step), end)
            if low < high:
                parts = [(rollup, TIME_COLUMN, low, high)]
                if start is None or start < low:
                    parts.append((table.identifier, table.time_column, start, low))
                if stop is None or high < stop:
                    parts.append((table.identifier, table.time_column, high, stop))
        layout = self._layout(table, names)

        def read(part: tuple) -> pa.Table:
            identifier, time_column, low, high = part
            return self._read(identifier, time_column, symbols, low, high, names).select(layout.names).cast(layout)

        return pa.concat_tables(list(_pool("tables").map(read, parts)))

    def _block(
        self,
        table: LakeTable,
        resample: str | None,
        dtype: DataType | str,
        data_id: str | list[str],
        symbols: list[str] | None,
        start,
        stop,
        columns: list[str] | None = None,
    ) -> Transformable:
        rollup = table.rollups.get(resample) if resample else None
        if rollup:
            source = replace(table, identifier=rollup, timeframe=resample, rollups={}, base=table.identifier)
        else:
            source = table
        via = self._rollup_for(table, resample, columns) if rollup is None else None
        if via:
            data = self._composed(table, via, symbols, start, stop, columns)
        else:
            data = self._bars(source, symbols, start, stop, columns)
        if resample and rollup is None:
            columns = [n for n in data.column_names if n not in (TIME_COLUMN, SYMBOL_COLUMN)]
            data = aggregate(data, self._aggs_for(table, columns), resample)
        return _containers(data, dtype, data_id)

    def _stream(
        self,
        table: LakeTable,
        dtype: DataType | str,
        data_id: str | list[str],
        symbols: list[str] | None,
        start,
        stop,
        chunksize: int,
        columns: list[str] | None = None,
    ) -> Iterator[Transformable]:
        """A table with no native timeframe has no windows to cut, so `chunksize`
        counts rows: plan once, then read the files oldest first, one row group at a time."""
        source, plan, entries = self._plan(table.identifier, table.time_column, symbols, start, stop, columns)
        groups = (data for e in entries for data in self._files.stream_file(source.io, e, plan))  # type: ignore[arg-type]
        batches = (b for data in groups for b in data.to_batches())
        for chunk in _row_chunks(batches, chunksize):
            yield _containers(_shape(chunk, table.time_column), dtype, data_id)

    def read(
        self,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
        chunksize=0,
        **kwargs,
    ) -> Iterator[Transformable] | Transformable:
        table, resample = self._resolve(dtype)
        columns = kwargs.get("columns")
        if columns is not None:
            columns = [columns] if isinstance(columns, str) else list(columns)
        columns = self._answer_columns(table, resample, columns)
        if isinstance(data_id, str):
            symbols = [data_id]
        else:
            symbols = list(data_id) or None

        start_ts, stop_ts = (_naive_utc(t) for t in handle_start_stop(start, stop, convert=pd.Timestamp))
        if chunksize <= 0:
            return self._block(table, resample, dtype, data_id, symbols, start_ts, stop_ts, columns)

        timeframe = resample or table.timeframe or ""
        if not timeframe:
            return self._stream(table, dtype, data_id, symbols, start_ts, stop_ts, chunksize, columns)
        windows = []
        if start_ts is not None and stop_ts is not None:
            for low, high, source in self._sources(table, resample, columns, start_ts, stop_ts):
                windows += bar_windows(low, high, source, timeframe, chunksize)
        # - an open-ended range has no windows to cut: read it as one block
        windows = windows or [(start_ts, stop_ts)]
        return (self._block(table, resample, dtype, data_id, symbols, w0, w1, columns) for w0, w1 in windows)

    def _sources(
        self, table: LakeTable, resample: str | None, columns: list[str] | None, start: pd.Timestamp, stop: pd.Timestamp
    ) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
        """[start, stop) in consecutive parts, each with the timeframe of the table its rows are read from: a rollup
        a resample composes from over the bars inside the rollup's span, the table's own elsewhere. Parts meet on the
        bar grid."""
        own = table.timeframe or resample or ""
        if resample and resample in table.rollups:
            return [(start, stop, resample)]
        via = self._rollup_for(table, resample, columns)
        span = self._span(table.rollups[via], TIME_COLUMN) if via else None
        if span is None:
            return [(start, stop, own)]
        bar = pd.Timedelta(resample)
        first = min(max(pd.Timestamp(span[0]).ceil(bar), start), stop)
        end = max(min((pd.Timestamp(span[1]) + pd.Timedelta(via)).floor(bar), stop), first)
        parts = [(start, first, own), (first, end, via), (end, stop, own)]
        return [p for p in parts if p[0] < p[1]]

    def time_span(self, dtype: DataType | str) -> tuple[np.datetime64, np.datetime64]:
        """First and last stamp, across all symbols, of the table that answers `dtype` (the base table of a
        resample), from its manifests' column bounds: no data file is read."""
        table, _ = self._resolve(dtype)
        span = self._span(table.identifier, table.time_column)
        if span is None:
            raise ValueError(f"{'.'.join(table.identifier)} has no rows")
        return span

    def _span(self, identifier: tuple[str, ...], time_column: str) -> tuple[np.datetime64, np.datetime64] | None:
        """First and last stamp of a table across all symbols, from its manifests' column bounds; None when it has
        no rows."""
        source = self._table(identifier)
        unit = _arrow_schema(source.schema()).field(time_column).type.unit
        live = [e for e in self._files.entries(identifier, source, time_column) if e.data_file.record_count]
        if not live:
            return None
        if any(e.time_low is None or e.time_high is None for e in live):
            raise ValueError(f"{'.'.join(identifier)}: a data file carries no {time_column} bounds")
        return (
            np.datetime64(min(e.time_low for e in live), unit),  # type: ignore[type-var]
            np.datetime64(max(e.time_high for e in live), unit),  # type: ignore[type-var]
        )

    def _discovery_table(self, table: LakeTable) -> tuple[str, ...] | None:
        """The `_1d` rollup a feature family is discovered through: its symbols
        and their spans, one small file per year, instead of the minute table's
        whole history. A `_1d` table is its own; a raw table has neither."""
        rollup = table.rollups.get(DISCOVERY_ROLLUP)
        if rollup is not None:
            return rollup
        return table.identifier if table.timeframe == DISCOVERY_ROLLUP else None

    def _day_index(self, identifier: tuple[str, ...]) -> dict[str, tuple[np.datetime64, np.datetime64]]:
        """First and last day of every symbol in a `_1d` table, cached for the
        life of the reader: one projected read answers every later call."""
        cached = self._days.get(identifier)
        if cached is not None:
            return cached
        data = self._read(identifier, TIME_COLUMN, None, None, None, [])
        spans = data.group_by(SYMBOL_COLUMN).aggregate([(TIME_COLUMN, "min"), (TIME_COLUMN, "max")])
        index = {
            row[SYMBOL_COLUMN]: (
                np.datetime64(row[f"{TIME_COLUMN}_min"]),
                np.datetime64(row[f"{TIME_COLUMN}_max"] + DAY_END),
            )
            for row in spans.to_pylist()
        }
        self._days[identifier] = index
        return index

    def _symbols_of(self, table: LakeTable) -> list[str]:
        discovery = self._discovery_table(table)
        if discovery is not None:
            return sorted(self._day_index(discovery))
        cached = self._symbols.get(table.identifier)
        if cached is not None:
            return cached
        source = self._table(table.identifier)
        partitions = [f.name for f in source.spec().fields]
        values = source.inspect.partitions().column("partition").to_pylist()
        if SYMBOL_COLUMN in partitions:
            found = sorted({v[SYMBOL_COLUMN] for v in values if v.get(SYMBOL_COLUMN)})
        else:
            found = sorted(self._scan_symbols(table, partitions, values))
        self._symbols[table.identifier] = found
        return found

    def _scan_symbols(self, table: LakeTable, partitions: list[str], values: list[dict]) -> list[str]:
        """For a family with no `_1d` rollup. Feature tables partition
        by time, so symbols only exist in the data: read the column out of the
        most recent partitions rather than all of them."""
        days = sorted(v[partitions[0]] for v in values) if partitions else []
        days = [d for d in days if isinstance(d, dt.date)]
        since = pd.Timestamp(days[-DISCOVERY_PARTITIONS:][0]) if days else None
        data = self._read(table.identifier, table.time_column, None, since, None, [])
        return pc.unique(data.column(SYMBOL_COLUMN)).to_pylist()

    def get_data_id(self, dtype: DataType | str = DataType.ALL) -> list[str]:
        if str(dtype) == str(DataType.ALL):
            found: set[str] = set()
            for table in self.tables:
                found.update(self._symbols_of(table))
            return sorted(found)
        table, _ = self._resolve(dtype)
        return list(self._symbols_of(table))

    def get_data_types(self, data_id: str) -> list[DataType]:
        return [t.request for t in self.tables if data_id in self._symbols_of(t)]  # type: ignore[misc]

    def get_time_range(self, data_id: str, dtype: DataType | str) -> tuple[np.datetime64, np.datetime64]:
        table, _ = self._resolve(dtype)
        discovery = self._discovery_table(table)
        if discovery is not None:
            span = self._day_index(discovery).get(data_id)
            if span is None:
                raise ValueError(f"{'.'.join(discovery)} has no data for {data_id}")
            return span

        source = self._table(table.identifier)
        if SYMBOL_COLUMN in [f.name for f in source.spec().fields]:
            return self._range_from_files(source, table, data_id)
        return self._range_from_scan(table, data_id)

    def _range_from_scan(self, table: LakeTable, data_id: str) -> tuple[np.datetime64, np.datetime64]:
        """For a family with no `_1d` rollup: only the data itself says
        how far a symbol runs."""
        data = self._read(table.identifier, table.time_column, [data_id], None, None, [])
        if data.num_rows == 0:
            raise ValueError(f"{'.'.join(table.identifier)} has no data for {data_id}")
        column = data.column(TIME_COLUMN)
        return np.datetime64(pc.min(column).as_py()), np.datetime64(pc.max(column).as_py())

    @staticmethod
    def _range_from_files(source: Table, table: LakeTable, data_id: str) -> tuple[np.datetime64, np.datetime64]:
        """Symbol-partitioned tables answer from file statistics — no data read."""
        field_id = source.schema().find_field(table.time_column).field_id
        lows, highs = [], []
        for row in source.inspect.files().to_pylist():
            if row["partition"].get(SYMBOL_COLUMN) != data_id:
                continue
            lows.append(dict(row["lower_bounds"])[field_id])
            highs.append(dict(row["upper_bounds"])[field_id])
        if not lows:
            raise ValueError(f"{'.'.join(table.identifier)} has no files for {data_id}")
        return min(map(_bound_to_datetime64, lows)), max(map(_bound_to_datetime64, highs))

    def close(self) -> None:
        self._symbols.clear()
        self._days.clear()


@storage("iceberg")
class IcebergLakeStorage(IStorage):
    """Lake-wide entry point: `StorageRegistry.get("iceberg::r2")` or
    `IcebergLakeStorage()` build the R2 catalog from configuration, and
    `from_catalog` wraps any pyiceberg catalog directly."""

    def __init__(
        self,
        account: str = "r2",
        *,
        uri: str | None = None,
        warehouse: str | None = None,
        token: str | None = None,
        namespace_prefix: str = "",
        file_cache_mb: float = FILE_CACHE_MB,
        disk_cache_mb: float = DISK_CACHE_MB,
        disk_cache_dir: str | None = None,
    ) -> None:
        """`file_cache_mb` caps the bytes of lake files kept in memory and shared by the readers. `disk_cache_mb`
        caps those kept on disk under `disk_cache_dir` (default `~/.qubx/data/cached/iceberg`), which processes
        can share; past it the least recently read are deleted. 0 turns either cache off."""
        prefix = _resolve_namespace_prefix(account, namespace_prefix)
        connect = partial(build_catalog, _resolve_config(account, uri, warehouse, token), name=account)
        self._setup(
            connect(),
            connect=connect,
            namespace_prefix=prefix,
            file_cache_mb=file_cache_mb,
            disk_cache_mb=disk_cache_mb,
            disk_cache_dir=disk_cache_dir,
        )

    @classmethod
    def from_catalog(
        cls,
        catalog: Catalog,
        *,
        connect: Callable[[], Catalog] | None = None,
        namespace_prefix: str | None = None,
        file_cache_mb: float = FILE_CACHE_MB,
        disk_cache_mb: float = DISK_CACHE_MB,
        disk_cache_dir: str | None = None,
    ) -> "IcebergLakeStorage":
        """`namespace_prefix` omitted (`None`) falls back to
        `DVAULT_ICEBERG_NAMESPACE_PREFIX`, same as `__init__`; there is no
        `account` here, so `~/.qubx/config.json`'s per-account prefix does not
        apply. An explicit value -- including `""` -- always wins.

        `connect` opens the catalog a forked child reads through. By default
        it is a new catalog of `catalog`'s class, name and properties, which
        loses any state kept outside the properties: the tables of an
        in-memory catalog are not in the child's. Such a catalog holds no
        connection, so `connect=lambda: catalog` lets the child read through
        the one it inherited."""
        instance = cls.__new__(cls)
        prefix = namespace_prefix if namespace_prefix is not None else _namespace_prefix_from_env()
        instance._setup(
            catalog,
            connect=connect,
            namespace_prefix=prefix,
            file_cache_mb=file_cache_mb,
            disk_cache_mb=disk_cache_mb,
            disk_cache_dir=disk_cache_dir,
        )
        return instance

    def _setup(
        self,
        catalog: Catalog,
        *,
        connect: Callable[[], Catalog] | None,
        namespace_prefix: str,
        file_cache_mb: float,
        disk_cache_mb: float,
        disk_cache_dir: str | None,
    ) -> None:
        disk = None
        if disk_cache_mb > 0:
            disk = DiskCache(disk_cache_dir or get_local_data_cache_folder("iceberg"), int(disk_cache_mb * 2**20))
        self._files = LakeFiles(catalog, int(file_cache_mb * 2**20), disk, connect)
        self._namespace_prefix = namespace_prefix
        self._namespaces: dict[tuple[str, str], str] | None = None
        self._names: dict[str, list[tuple[str, ...]]] = {}
        self._tables: dict[str, list[LakeTable]] = {}
        self._decoded: dict[tuple[str, ...], LakeTable | None] = {}
        # - one lock per table held across its load; `_table_lock` guards this and `_decoded` only
        self._loading: dict[tuple[str, ...], threading.Lock] = {}
        self._lock = threading.Lock()
        self._table_lock = threading.Lock()
        _FORK_AWARE.add(self)

    def _after_fork(self) -> None:
        self._lock = threading.Lock()
        self._table_lock = threading.Lock()
        self._loading = {}

    def _lake_namespaces(self) -> dict[tuple[str, str], str]:
        """(EXCHANGE, MARKET) -> namespace, from namespace names alone."""
        namespaces = self._namespaces
        if namespaces is None:
            namespaces = {}
            for identifier in self._files.catalog.list_namespaces():
                if len(identifier) != 1 or not is_lake_namespace(identifier[0], prefix=self._namespace_prefix):
                    continue
                namespace = identifier[0]
                qubx_names = VENUE_MAP.get(namespace.removeprefix(self._namespace_prefix))
                if qubx_names is not None:
                    namespaces[qubx_names] = namespace
            self._namespaces = namespaces
        return namespaces

    def _venues(self) -> list[tuple[str, str]]:
        """(EXCHANGE, MARKET) pairs whose namespace holds a table: an empty namespace is no venue."""
        namespaces = self._lake_namespaces()
        with ThreadPoolExecutor(max_workers=max(1, min(DISCOVERY_WORKERS, len(namespaces)))) as pool:
            listed = list(pool.map(self._list_names, namespaces.values()))
        return [venue for venue, names in zip(namespaces, listed) if names]

    def get_exchanges(self) -> list[str]:
        return sorted({exchange for exchange, _ in self._venues()})

    def get_market_types(self, exchange: str) -> list[str]:
        return sorted(market for name, market in self._venues() if name == exchange.upper())

    def get_reader(self, exchange: str, market: str) -> IcebergLakeReader:
        """Handing out a reader costs nothing: the layout is discovered on the
        reader's first request."""
        name, kind = exchange.upper(), market.upper()
        return IcebergLakeReader(
            None,
            name,
            kind,
            partial(self._tables_for, exchange, market),
            names=partial(self._table_names, exchange, market),
            load=self._load_table,
            files=self._files,
        )

    def read_venues(
        self,
        exchanges: list[str],
        market: str,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
    ) -> pd.DataFrame:
        """One frame across venues, `venue` first, exchanges in the given order.

        Cross-venue tables are reserved and never created, so a multi-venue
        request is served by reading each venue's own table and stacking them.
        """
        frames = []
        for exchange in exchanges:
            data = self[exchange, market].read(data_id, dtype, start, stop)
            frame = data.to_pd(id_in_index=True) if isinstance(data, RawMultiData) else data.to_pd()
            if frame.empty:
                continue
            frame.insert(0, "venue", exchange.upper())
            frames.append(frame)
        return pd.concat(frames) if frames else pd.DataFrame(columns=["venue"])

    def _namespace_of(self, exchange: str, market: str) -> str:
        namespace = self._lake_namespaces().get((exchange.upper(), market.upper()))
        if namespace is None:
            raise _no_tables(exchange, market)
        return namespace

    def _list_names(self, namespace: str) -> list[tuple[str, ...]]:
        """Listed on first use and refilled on a miss: a concurrent `close()` may clear the cache."""
        names = self._names.get(namespace)
        if names is None:
            names = self._names[namespace] = [tuple(t) for t in self._files.catalog.list_tables(namespace)]
        return names

    def _table_names(self, exchange: str, market: str) -> list[tuple[str, ...]]:
        names = self._list_names(self._namespace_of(exchange, market))
        if not names:
            raise _no_tables(exchange, market)
        return names

    def _load_table(self, identifier: tuple[str, ...]) -> LakeTable | None:
        """One table's decoded properties, decoded once for the life of the storage; the load is the one its
        readers read with. Loads of different tables run at once; a second thread asking for a table in load waits
        for it."""
        with self._table_lock:
            if identifier in self._decoded:
                return self._decoded[identifier]
            loading = self._loading.setdefault(identifier, threading.Lock())
        with loading:
            with self._table_lock:
                if identifier in self._decoded:
                    return self._decoded[identifier]
            properties = self._files.table(identifier).properties
            decoded = decode_table(identifier, properties, prefix=self._namespace_prefix)
            with self._table_lock:
                return self._decoded.setdefault(identifier, decoded)

    def _tables_for(self, exchange: str, market: str) -> list[LakeTable]:
        namespace = self._namespace_of(exchange, market)
        with self._lock:
            if namespace not in self._tables:
                tables = self._load_namespace(namespace)
                if not tables:
                    raise _no_tables(exchange, market)
                self._tables[namespace] = tables
            return self._tables[namespace]

    def _load_namespace(self, namespace: str) -> list[LakeTable]:
        identifiers = self._list_names(namespace)
        with ThreadPoolExecutor(max_workers=DISCOVERY_WORKERS) as pool:
            properties = list(pool.map(lambda i: self._files.table(i).properties, identifiers))
        entries = []
        for identifier, props in zip(identifiers, properties):
            decoded = decode_table(identifier, props, prefix=self._namespace_prefix)
            with self._table_lock:
                self._decoded.setdefault(identifier, decoded)
            if decoded is not None:
                entries.append((decoded, props))
        return _attach_rollups(entries)

    def close(self) -> None:
        self._namespaces = None
        self._names.clear()
        self._tables.clear()
        self._decoded.clear()
        self._files.close()


def _no_tables(exchange: str, market: str) -> ValueError:
    return ValueError(f"no lake tables for exchange {exchange!r} and market type {market!r}")


def _attach_rollups(entries: list[tuple[LakeTable, dict[str, str]]]) -> list[LakeTable]:
    """A rollup is not a table of its own to a reader — it is a coarser
    timeframe of its base, reachable through `LakeTable.rollups`."""
    bases = {t.identifier: t for t, props in entries if not props.get("dvault.rollup_of")}
    rollups: dict[tuple[str, ...], dict[str, tuple[str, ...]]] = {}
    for table, props in entries:
        base = props.get("dvault.rollup_of")
        if not base or not table.timeframe:
            continue
        rollups.setdefault(tuple(base.split(".")), {})[table.timeframe] = table.identifier
    return [replace(t, rollups=rollups.get(i, {})) for i, t in sorted(bases.items())]


def _qubx_account(account: str) -> dict[str, str]:
    """The account's fields set in QubxSettings (`~/.qubx/config.json` or `QUBX_ICEBERG__<ACCOUNT>__<FIELD>`)."""
    configured = get_settings().iceberg.get(account)
    return configured.model_dump(exclude_none=True) if configured else {}


def _namespace_prefix_from_env() -> str:
    return os.environ.get("DVAULT_ICEBERG_NAMESPACE_PREFIX") or ""


def _resolve_namespace_prefix(account: str, explicit: str) -> str:
    """Same precedence as `_resolve_config`'s per-key fallback: explicit arg,
    then `~/.qubx/config.json`, then `DVAULT_ICEBERG_NAMESPACE_PREFIX`."""
    configured = _qubx_account(account)
    return explicit or configured.get("namespace_prefix") or _namespace_prefix_from_env()


def _resolve_config(account: str, uri: str | None, warehouse: str | None, token: str | None) -> IcebergConfig:
    configured = _qubx_account(account)
    resolved, missing = {}, []
    for key, explicit in (("uri", uri), ("warehouse", warehouse), ("token", token)):
        value = explicit or configured.get(key) or os.environ.get(f"DVAULT_ICEBERG_{key.upper()}")
        if not value:
            missing.append(key)
        resolved[key] = value
    if missing:
        raise ValueError(
            f"iceberg account {account!r}: missing {', '.join(missing)} — pass it explicitly, "
            f"put it in ~/.qubx/config.json under iceberg.{account}, or set DVAULT_ICEBERG_*"
        )
    return IcebergConfig(**resolved)
