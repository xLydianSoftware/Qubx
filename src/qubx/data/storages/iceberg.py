"""Qubx `IStorage`/`IReader` over an Iceberg data lake behind a REST catalog (e.g. R2 Data Catalog).

Install with `qubx[iceberg]`. Read-only: the lake is written elsewhere.

A lake table is `<venue>_<market>.<name>`, where the name is either a canonical
raw data type or `<kernel>_<interval>`; provider and lineage are table
properties (`dvault.*`), not name segments. Namespace and properties together
decode into a Qubx `DataType` plus the exchange/market pair Qubx addresses
readers by. "All data columns" is every column of the table; a raw table's
`ts_event` (exchange time) is presented as `timestamp`, and its `ts_recv`
(receive time) is kept as a column.
"""

import bisect
import datetime as dt
import hashlib
import os
import re
import threading
import time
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
from pyiceberg.expressions import AlwaysTrue
from pyiceberg.io import FileIO, InputFile, InputStream, OutputFile
from pyiceberg.io.pyarrow import ArrowScan, _read_all_delete_files, schema_to_pyarrow
from pyiceberg.manifest import DataFile, DataFileContent
from pyiceberg.table import DataScan, FileScanTask, Table

from qubx import logger
from qubx.config import get_settings
from qubx.core.basics import DataType
from qubx.data.containers import RawData, RawMultiData
from qubx.data.registry import storage
from qubx.data.storage import IReader, IStorage, Transformable
from qubx.data.storages.utils import calculate_time_windows_for_chunking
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

# - default size of a storage's cache of lake file bytes; 0 turns it off
FILE_CACHE_MB = 512.0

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
DISCOVERY_ROLLUP = "1d"
DISCOVERY_PARTITIONS = 7
# - a day in the `_1d` rollup stands for the whole day of the minute table
DAY_END = dt.timedelta(hours=23, minutes=59)

# - load_table is latency-bound: 16 in flight beat 8 on a cold R2 enumeration
DISCOVERY_WORKERS = 16

VENUE_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("binance", "perp"): ("BINANCE.UM", "SWAP"),
    ("binance", "spot"): ("BINANCE", "SPOT"),
    ("hyperliquid", "perp"): ("HYPERLIQUID.F", "SWAP"),
    ("okx", "perp"): ("OKX.F", "SWAP"),
    ("bybit", "perp"): ("BYBIT.F", "SWAP"),
    ("gateio", "perp"): ("GATEIO.F", "SWAP"),
    ("kraken", "perp"): ("KRAKEN.F", "SWAP"),
    ("deribit", "options"): ("DERIBIT", "OPTION"),
    ("deribit", "perp"): ("DERIBIT", "SWAP"),
    ("lighter", "perp"): ("LIGHTER", "SWAP"),
    # - venue-less provider data, addressed as Qubx's QuestDB storage addresses it
    ("global", "crypto"): ("COINGECKO", "FUNDAMENTAL"),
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
    return LakeTable(tuple(identifier), kind, provider, dtype, alias, interval, aggs, {})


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


def _iso(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).isoformat()


def _bound_to_datetime64(raw: bytes) -> np.datetime64:
    """Iceberg column bounds are the type's single-value serialization: a
    timestamp is int64 microseconds, little-endian."""
    return np.datetime64(int.from_bytes(raw, "little", signed=True), "us")


def _in_list(values: list[str]) -> str:
    return f"{SYMBOL_COLUMN} in ({', '.join(repr(str(v)) for v in values)})"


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


def _task_order(task: FileScanTask, field_id: int) -> tuple[int, int]:
    """Files inside a symbol partition are time-contiguous, so a file's lower
    bound on the time column orders the stream; a file without one goes last."""
    raw = (task.file.lower_bounds or {}).get(field_id)
    return (1, 0) if raw is None else (0, int.from_bytes(raw, "little", signed=True))


def _task_batches(scan: DataScan, tasks: list[FileScanTask]) -> Iterator[pa.RecordBatch]:
    arrow = ArrowScan(scan.table_metadata, scan.io, scan.projection(), scan.row_filter, scan.case_sensitive)
    for task in tasks:
        # - pyiceberg 0.12's public to_record_batches materializes each task's batches as a list;
        #   this private generator is the only batch-lazy entry point
        deletes = _read_all_delete_files(scan.io, [task])
        yield from arrow._record_batches_from_scan_tasks_and_deletes([task], deletes)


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
    Bytes of lake files (data files and manifests) by location, the least recently used dropped first
    once `max_bytes` is reached; a file larger than that is not kept. Iceberg never rewrites a file in
    place, so a location always holds the same bytes.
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


class _CachingInputFile(InputFile):
    def __init__(
        self, inner: InputFile, cache: FileBytesCache, small_only: bool = False, disk: "DiskChunkStore | None" = None
    ) -> None:
        super().__init__(inner.location)
        self._inner = inner
        self._cache = cache
        self._small_only = small_only
        self._disk = disk

    def __len__(self) -> int:
        return len(self._inner)

    def exists(self) -> bool:
        return self._inner.exists()

    def open(self, seekable: bool = True) -> InputStream:
        if self._small_only and self.location.endswith(".parquet"):
            return self._inner.open(seekable=seekable)
        data = self._cache.get(self.location)
        if data is None:
            stored = self._disk.get(self.location, "file") if self._disk is not None else None
            if stored is None:
                with self._inner.open(seekable=False) as f:
                    stored = f.read()
                STATS.add(requests=1, bytes_fetched=len(stored))
                if self._disk is not None:
                    self._disk.put(self.location, "file", stored)
            else:
                STATS.add(chunk_hits_disk=1, bytes_from_cache=len(stored))
            data = pa.py_buffer(stored)
            self._cache.put(self.location, data)
        return pa.BufferReader(data)


class _CachingFileIO(FileIO):
    """
    A table's FileIO whose reads go through a FileBytesCache.
    """

    def __init__(
        self, inner: FileIO, cache: FileBytesCache, small_only: bool = False, disk: "DiskChunkStore | None" = None
    ) -> None:
        super().__init__(inner.properties)
        self._inner = inner
        self._cache = cache
        self._small_only = small_only
        self._disk = disk

    def new_input(self, location: str) -> InputFile:
        return _CachingInputFile(self._inner.new_input(location), self._cache, self._small_only, self._disk)

    def new_output(self, location: str) -> OutputFile:
        return self._inner.new_output(location)

    def delete(self, location: str | InputFile | OutputFile) -> None:
        self._inner.delete(location)


class ReadStats:
    """Process-wide counters of what the readers fetched; `snapshot()` is a plain dict."""

    FIELDS = (
        "requests",
        "bytes_fetched",
        "chunk_hits_mem",
        "chunk_hits_disk",
        "bytes_from_cache",
        "footers_fetched",
        "files_read",
        "row_groups_read",
        "row_groups_total",
        "plans",
        "manifests_decoded",
        "table_loads",
        "stray_reads",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._n = dict.fromkeys(self.FIELDS, 0)
        self._t = {"plan_s": 0.0, "fetch_s": 0.0, "decode_s": 0.0}

    def add(self, **counts: float) -> None:
        with self._lock:
            for key, value in counts.items():
                if key in self._n:
                    self._n[key] += int(value)
                else:
                    self._t[key] += value

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return {**self._n, **{k: round(v, 4) for k, v in self._t.items()}}


STATS = ReadStats()

# - aggregations whose result over an interval equals the same aggregation over its sub-intervals' results
COMPOSABLE_AGGS = frozenset({"sum", "min", "max", "first", "last"})
# - default cap of a storage's on-disk chunk cache
DISK_CACHE_MB = 4096.0
# - a Parquet footer of a lake file is tens of KB; one request of this size reads it with its length
FOOTER_READ_BYTES = 256 * 1024
# - column chunks closer than this are fetched in one request; a request is cut at RANGE_MAX_BYTES
RANGE_HOLE_BYTES = 512 * 1024
RANGE_MAX_BYTES = 16 * 2**20


class DiskChunkStore:
    """Byte ranges of lake files kept on local disk across processes, by file location and offset, at most
    `max_bytes` of them: past that the least recently read are deleted. A lake file is never rewritten in place,
    so a stored range stays valid; the ranges of a file the lake has replaced are simply never read again and
    age out. A read stamps the range's mtime, which is what "recently read" is measured by."""

    # - an eviction brings the store down to this share of `max_bytes`, so it does not run on every write
    EVICT_TO = 0.8

    def __init__(self, root: str, max_bytes: int) -> None:
        self._root = root
        self.max_bytes = max_bytes
        self.evicted = 0
        self._lock = threading.Lock()
        self._size = sum(size for _, size, _ in self._walk())

    def _walk(self) -> Iterator[tuple[str, int, float]]:
        for folder, _, names in os.walk(self._root):
            for name in names:
                path = os.path.join(folder, name)
                try:
                    stat = os.stat(path)
                except FileNotFoundError:
                    continue
                yield path, stat.st_size, stat.st_mtime

    def _path(self, location: str, name: str) -> str:
        digest = hashlib.sha1(location.encode()).hexdigest()
        return os.path.join(self._root, digest[:2], digest, name)

    def get(self, location: str, name: str) -> bytes | None:
        path = self._path(location, name)
        try:
            with open(path, "rb") as f:
                data = f.read()
            os.utime(path)
        except FileNotFoundError:
            return None
        return data

    def put(self, location: str, name: str, data: bytes) -> None:
        if len(data) > self.max_bytes:
            return
        path = self._path(location, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        with self._lock:
            self._size += len(data)
            if self._size > self.max_bytes:
                self._evict()

    def _evict(self) -> None:
        """Delete the least recently read ranges. The walk also recounts the store, which other processes
        write to and evict from."""
        files = sorted(self._walk(), key=lambda f: f[2])
        size = sum(f[1] for f in files)
        for path, file_size, _ in files:
            if size <= self.max_bytes * self.EVICT_TO:
                break
            try:
                os.remove(path)
            except FileNotFoundError:
                continue
            size -= file_size
            self.evicted += 1
        self._size = size


class _SparseFile:
    """A file object over the fetched ranges of a remote file. A read outside them is fetched on demand
    and counted as stray: the ranges are computed from the footer, so there should be none."""

    def __init__(self, size: int, segments: dict[int, bytes], fetch: Callable[[int, int], bytes]) -> None:
        self._size = size
        self._starts = sorted(segments)
        self._segments = segments
        self._fetch = fetch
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

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self._size - self._pos
        pos, self._pos = self._pos, self._pos + n
        i = bisect.bisect_right(self._starts, pos) - 1
        if i >= 0:
            start = self._starts[i]
            segment = self._segments[start]
            if pos + n <= start + len(segment):
                return segment[pos - start : pos - start + n]
        STATS.add(stray_reads=1)
        return self._fetch(pos, n)

    def close(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class _FileEntry:
    data_file: DataFile
    time_low: int | None
    time_high: int | None
    symbol_low: str | None
    symbol_high: str | None


class LakeFiles:
    """What the readers of one storage share when they read data files themselves: the live data files of each
    table snapshot (decoded from the manifests once), Parquet footers, and fetched column chunks in memory
    and, with `disk_dir`, on disk."""

    def __init__(
        self, memory: FileBytesCache | None, disk_dir: str | None, disk_max_bytes: int, fetch_workers: int
    ) -> None:
        self._memory = memory
        self._disk = self.disk = DiskChunkStore(disk_dir, disk_max_bytes) if disk_dir else None
        self._entries: dict[tuple[tuple[str, ...], int], list[_FileEntry]] = {}
        self._footers: dict[str, pq.FileMetaData] = {}
        self._handles: dict[tuple[int, str], pa.NativeFile] = {}
        self._lock = threading.Lock()
        self._io_pool = ThreadPoolExecutor(max_workers=fetch_workers, thread_name_prefix="lake-io")
        self._file_pool = ThreadPoolExecutor(max_workers=fetch_workers, thread_name_prefix="lake-file")

    def entries(self, table: Table, time_field_id: int, symbol_field_id: int | None) -> list[_FileEntry] | None:
        """The live data files of the table's current snapshot with their time and symbol bounds;
        None when the snapshot carries delete files, which this reader does not apply."""
        snapshot = table.current_snapshot()
        if snapshot is None:
            return []
        key = (table.name(), snapshot.snapshot_id)
        with self._lock:
            hit = self._entries.get(key)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        manifests = snapshot.manifests(table.io)
        decoded = list(self._io_pool.map(lambda m: m.fetch_manifest_entry(table.io, discard_deleted=True), manifests))
        found: list[_FileEntry] = []
        for entry in (e for part in decoded for e in part):
            data_file = entry.data_file
            if data_file.content != DataFileContent.DATA:
                return None
            lows, highs = data_file.lower_bounds or {}, data_file.upper_bounds or {}
            found.append(
                _FileEntry(
                    data_file,
                    _int_bound(lows.get(time_field_id)),
                    _int_bound(highs.get(time_field_id)),
                    _str_bound(lows.get(symbol_field_id)),
                    _str_bound(highs.get(symbol_field_id)),
                )
            )
        STATS.add(manifests_decoded=len(manifests), plan_s=time.perf_counter() - t0)
        with self._lock:
            # - one snapshot per table is enough: a new snapshot replaces the old
            for old in [k for k in self._entries if k[0] == key[0]]:
                del self._entries[old]
            self._entries[key] = found
        return found

    def _handle(self, io: FileIO, location: str) -> pa.NativeFile:
        key = (id(io), location)
        with self._lock:
            handle = self._handles.get(key)
        if handle is None:
            handle = io.new_input(location).open(seekable=True)
            STATS.add(requests=1)
            with self._lock:
                self._handles[key] = handle
        return handle

    def forget_io(self, io: FileIO) -> None:
        with self._lock:
            for key in [k for k in self._handles if k[0] == id(io)]:
                del self._handles[key]

    def _get(self, io: FileIO, location: str, offset: int, length: int) -> bytes:
        t0 = time.perf_counter()
        data = self._handle(io, location).read_at(length, offset)
        STATS.add(requests=1, bytes_fetched=len(data), fetch_s=time.perf_counter() - t0)
        return data

    def _cached(self, location: str, name: str) -> bytes | None:
        key = f"{location}#{name}"
        if self._memory is not None and (hit := self._memory.get(key)) is not None:
            STATS.add(chunk_hits_mem=1, bytes_from_cache=hit.size)
            return hit.to_pybytes()
        if self._disk is not None and (data := self._disk.get(location, name)) is not None:
            STATS.add(chunk_hits_disk=1, bytes_from_cache=len(data))
            if self._memory is not None:
                self._memory.put(key, pa.py_buffer(data))
            return data
        return None

    def _store(self, location: str, name: str, data: bytes) -> None:
        if self._memory is not None:
            self._memory.put(f"{location}#{name}", pa.py_buffer(data))
        if self._disk is not None:
            self._disk.put(location, name, data)

    def footer(self, io: FileIO, location: str, size: int) -> pq.FileMetaData:
        with self._lock:
            hit = self._footers.get(location)
        if hit is not None:
            return hit
        tail = self._cached(location, "footer")
        if tail is None:
            n = min(size, FOOTER_READ_BYTES)
            tail = self._get(io, location, size - n, n)
            footer_bytes = int.from_bytes(tail[-8:-4], "little") + 8
            if footer_bytes > len(tail):
                tail = self._get(io, location, size - footer_bytes, footer_bytes)
            # - Arrow opens a file by reading its last 64 KB
            tail = tail[-max(footer_bytes, 65536) :]
            STATS.add(footers_fetched=1)
            self._store(location, "footer", tail)
        offset = size - len(tail)
        sparse = _SparseFile(size, {offset: tail}, partial(self._get, io, location))
        metadata = pq.ParquetFile(sparse).metadata
        with self._lock:
            self._footers[location] = metadata
        return metadata

    def chunks(self, io: FileIO, location: str, wanted: list[tuple[int, int]]) -> dict[int, bytes]:
        """The bytes of the column chunks `(offset, length)`, from the caches or fetched in as few requests
        as their layout allows."""
        have: dict[int, bytes] = {}
        missing: list[tuple[int, int]] = []
        for offset, length in wanted:
            data = self._cached(location, f"{offset}-{length}")
            if data is None:
                missing.append((offset, length))
            else:
                have[offset] = data
        requests: list[list[tuple[int, int]]] = []
        for offset, length in sorted(missing):
            last = requests[-1] if requests else None
            if (
                last is not None
                and offset - (last[-1][0] + last[-1][1]) <= RANGE_HOLE_BYTES
                and offset + length - last[0][0] <= RANGE_MAX_BYTES
            ):
                last.append((offset, length))
            else:
                requests.append([(offset, length)])

        def fetch(group: list[tuple[int, int]]) -> None:
            start = group[0][0]
            data = self._get(io, location, start, group[-1][0] + group[-1][1] - start)
            for offset, length in group:
                part = data[offset - start : offset - start + length]
                have[offset] = part
                self._store(location, f"{offset}-{length}", part)

        list(self._io_pool.map(fetch, requests))
        return have

    def read_file(
        self,
        io: FileIO,
        entry: _FileEntry,
        columns: list[str],
        time_column: str,
        start: int | None,
        stop: int | None,
        symbols: list[str] | None,
    ) -> pa.Table:
        """The rows of one data file inside `[start, stop)` (microseconds) for `symbols`: only the row groups
        whose statistics admit them are fetched."""
        location, size = entry.data_file.file_path, entry.data_file.file_size_in_bytes
        metadata = self.footer(io, location, size)
        names = metadata.schema.names
        time_index, symbol_index = names.index(time_column), names.index(SYMBOL_COLUMN)
        column_indices = [names.index(c) for c in columns]
        groups, wanted = [], []
        for g in range(metadata.num_row_groups):
            group = metadata.row_group(g)
            if not _group_admits(group, time_index, symbol_index, start, stop, symbols):
                continue
            groups.append(g)
            for c in column_indices:
                chunk = group.column(c)
                first = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
                wanted.append((first, chunk.total_compressed_size))
        STATS.add(files_read=1, row_groups_total=metadata.num_row_groups, row_groups_read=len(groups))
        if not groups:
            return metadata.schema.to_arrow_schema().empty_table().select(columns)
        segments = self.chunks(io, location, wanted)
        t0 = time.perf_counter()
        sparse = _SparseFile(size, segments, partial(self._get, io, location))
        data = pq.ParquetFile(sparse, metadata=metadata, pre_buffer=False).read_row_groups(
            groups, columns=columns, use_threads=False
        )
        times = data.column(time_column).cast(pa.int64())
        mask = None
        if start is not None:
            mask = pc.greater_equal(times, start)
        if stop is not None:
            below = pc.less(times, stop)
            mask = below if mask is None else pc.and_(mask, below)
        if symbols:
            among = pc.is_in(data.column(SYMBOL_COLUMN), value_set=pa.array(symbols, type=pa.string()))
            mask = among if mask is None else pc.and_(mask, among)
        if mask is not None:
            data = data.filter(mask)
        STATS.add(decode_s=time.perf_counter() - t0)
        return data

    def read_files(self, io: FileIO, entries: list[_FileEntry], *args) -> list[pa.Table]:
        return list(self._file_pool.map(lambda e: self.read_file(io, e, *args), entries))

    def close(self) -> None:
        with self._lock:
            self._entries.clear()
            self._footers.clear()
            self._handles.clear()


def _int_bound(raw: bytes | None) -> int | None:
    return None if raw is None else int.from_bytes(raw, "little", signed=True)


def _str_bound(raw: bytes | None) -> str | None:
    return None if raw is None else raw.decode("utf-8")


def _group_admits(group, time_index: int, symbol_index: int, start, stop, symbols: list[str] | None) -> bool:
    """Whether a row group's min/max statistics allow a row in `[start, stop)` for one of `symbols`;
    a column without statistics admits everything."""
    stats = group.column(time_index).statistics
    if stats is not None and stats.has_min_max:
        low, high = _micros(stats.min), _micros(stats.max)
        if (stop is not None and low >= stop) or (start is not None and high < start):
            return False
    stats = group.column(symbol_index).statistics
    if symbols and stats is not None and stats.has_min_max:
        if not any(stats.min <= s <= stats.max for s in symbols):
            return False
    return True


def _micros(value) -> int:
    if isinstance(value, dt.datetime):
        return (
            int(pd.Timestamp(value).tz_localize(None).value // 1000)
            if value.tzinfo is None
            else int(pd.Timestamp(value).tz_convert(None).value // 1000)
        )
    return int(value)


def _ts_micros(value) -> int | None:
    return None if value is None else int(pd.Timestamp(value).value // 1000)


def _entry_admits(entry: _FileEntry, start: int | None, stop: int | None, symbols: list[str] | None) -> bool:
    """File-level pruning by the manifest's column bounds. An upper string bound may be a truncated prefix
    rounded up, a lower one a truncated prefix: both stay bounds, so a file is never dropped wrongly."""
    if entry.data_file.record_count == 0:
        return False
    if stop is not None and entry.time_low is not None and entry.time_low >= stop:
        return False
    if start is not None and entry.time_high is not None and entry.time_high < start:
        return False
    if symbols and entry.symbol_low is not None and entry.symbol_high is not None:
        return any(entry.symbol_low <= s <= entry.symbol_high for s in symbols)
    return True


def _floor_to(value: pd.Timestamp, interval: str) -> pd.Timestamp:
    return value.floor(pd.Timedelta(interval))


def _ceil_to(value: pd.Timestamp, interval: str) -> pd.Timestamp:
    return value.ceil(pd.Timedelta(interval))


def source_windows(start: pd.Timestamp, stop: pd.Timestamp, source: str, target: str, chunksize: int):
    """Windows of about `chunksize` rows per symbol of the `source` timeframe, cut on the `target` bar grid so
    no bar is split between two windows."""
    step = max(pd.Timedelta(target), (pd.Timedelta(source) * chunksize).floor(pd.Timedelta(target)))
    windows, low = [], start
    while low < stop:
        high = min(_floor_to(low, target) + step, stop)
        windows.append((low, high))
        low = high
    return windows


class IcebergLakeReader(IReader):
    """Reads one (exchange, market) slice of the lake."""

    # - every loaded Table brings its own FileIO (an S3 client with threads and eventfds); loading one per
    # - read accumulates them faster than they are collected, so a table is reused for this many seconds
    TABLE_TTL_SECONDS = 600.0

    def __init__(
        self,
        catalog: Catalog,
        exchange: str,
        market: str,
        tables: list[LakeTable] | Callable[[], list[LakeTable]],
        names: Callable[[], list[tuple[str, ...]]] | None = None,
        load: Callable[[tuple[str, ...]], LakeTable | None] | None = None,
        file_cache: FileBytesCache | None = None,
        files: "LakeFiles | None" = None,
        options: "ReadOptions | None" = None,
    ) -> None:
        """`tables` enumerates the slice; `names` and `load` let a single request
        resolve from table names and load only what it reads. Without them the
        enumeration stands in for both. `file_cache` keeps the bytes of the files
        read, shared with the other readers of the same storage."""
        self.exchange = exchange
        self.market = market
        self._catalog = catalog
        self._source = tables
        self._names = names or (lambda: [t.identifier for t in self.tables])
        self._load = load or (lambda identifier: {t.identifier: t for t in self.tables}.get(identifier))
        self._resolved: list[LakeTable] | None = None
        self._symbols: dict[tuple[str, ...], list[str]] = {}
        self._days: dict[tuple[str, ...], dict[str, tuple[np.datetime64, np.datetime64]]] = {}
        self._loaded: dict[tuple[str, ...], tuple[Table, float]] = {}
        self._loaded_lock = threading.Lock()
        self._file_cache = file_cache
        self._files = files
        self._options = options or ReadOptions()

    def _table(self, identifier: tuple[str, ...]) -> Table:
        """The loaded table, reloaded once it is older than `TABLE_TTL_SECONDS` so a long-lived reader
        still sees new snapshots."""
        now = time.monotonic()
        with self._loaded_lock:
            hit = self._loaded.get(identifier)
            if hit is not None and now - hit[1] < self.TABLE_TTL_SECONDS:
                return hit[0]
        table = self._catalog.load_table(identifier)
        STATS.add(table_loads=1)
        if self._file_cache is not None:
            table.io = _CachingFileIO(
                table.io,
                self._file_cache,
                small_only=self._files is not None,
                disk=self._files.disk if self._files is not None else None,
            )
        with self._loaded_lock:
            if hit is not None and self._files is not None:
                self._files.forget_io(hit[0].io)
            self._loaded[identifier] = (table, now)
        return table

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
            # - a resample aggregates the finest-grained truth it can: a base table, never another rollup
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
        table, _ = self._resolve(dtype)
        source = schema_to_pyarrow(self._table(table.identifier).schema(), include_field_ids=False)
        return _shape(source.empty_table(), table.time_column).drop_columns([SYMBOL_COLUMN]).schema

    def aggregations(self, dtype: DataType | str) -> dict[str, str]:
        """The aggregation of each data column (`first`, `last`, `sum`, `avg`, `min`, `max`) that `dtype`'s table
        family is resampled and rolled up with."""
        table, _ = self._resolve(dtype)
        return self._aggs_for(table, [n for n in self.schema(dtype).names if n != TIME_COLUMN])

    def _plan(
        self, table: LakeTable, symbols: list[str] | None, start, stop, columns: list[str] | None = None
    ) -> tuple[Table, DataScan]:
        source = self._table(table.identifier)
        time_column = table.time_column
        names = source.schema().column_names
        if columns is None:
            projection = tuple(names)
        else:
            missing = sorted(set(columns) - set(names))
            if missing:
                raise ValueError(f"{'.'.join(table.identifier)} has no column(s) {missing}")
            keep = {time_column, SYMBOL_COLUMN, *columns}
            projection = tuple(n for n in names if n in keep)

        predicates = []
        if start is not None:
            predicates.append(f"{time_column} >= '{_iso(start)}'")
        if stop is not None:
            predicates.append(f"{time_column} < '{_iso(stop)}'")
        if symbols:
            predicates.append(_in_list(symbols))

        scan = source.scan(
            row_filter=" and ".join(predicates) if predicates else AlwaysTrue(),
            selected_fields=projection,
        )
        return source, scan

    def _scan(
        self, table: LakeTable, symbols: list[str] | None, start, stop, columns: list[str] | None = None
    ) -> pa.Table:
        if self._files is not None:
            data = self._scan_files(table, symbols, start, stop, columns)
            if data is not None:
                return data
        _, scan = self._plan(table, symbols, start, stop, columns)
        return _shape(scan.to_arrow(), table.time_column)

    def _scan_files(
        self, table: LakeTable, symbols: list[str] | None, start, stop, columns: list[str] | None
    ) -> pa.Table | None:
        """The scan read file by file with row-group pruning and the shared chunk cache; None for a table
        with delete files, which goes through pyiceberg."""
        source = self._table(table.identifier)
        schema = source.schema()
        time_column = table.time_column
        names = schema.column_names
        if columns is None:
            projection = list(names)
        else:
            missing = sorted(set(columns) - set(names))
            if missing:
                raise ValueError(f"{'.'.join(table.identifier)} has no column(s) {missing}")
            keep = {time_column, SYMBOL_COLUMN, *columns}
            projection = [n for n in names if n in keep]
        t0 = time.perf_counter()
        entries = self._files.entries(
            source, schema.find_field(time_column).field_id, schema.find_field(SYMBOL_COLUMN).field_id
        )
        if entries is None:
            return None
        low, high = _ts_micros(start), _ts_micros(stop)
        chosen = [e for e in entries if _entry_admits(e, low, high, symbols)]
        chosen.sort(key=lambda e: (e.time_low is None, e.time_low or 0))
        STATS.add(plans=1, plan_s=time.perf_counter() - t0)
        target = schema_to_pyarrow(schema.select(*projection), include_field_ids=False)
        parts = self._files.read_files(source.io, chosen, projection, time_column, low, high, symbols)
        parts = [p.select(target.names).cast(target) for p in parts if p.num_rows]
        data = pa.concat_tables(parts) if parts else target.empty_table()
        return _shape(data, time_column)

    def _time_span(self, table: LakeTable) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """First and last timestamp any file of the table holds, from the manifests' column bounds."""
        source = self._table(table.identifier)
        schema = source.schema()
        entries = self._files.entries(
            source, schema.find_field(table.time_column).field_id, schema.find_field(SYMBOL_COLUMN).field_id
        )
        bounds = [(e.time_low, e.time_high) for e in entries or [] if e.data_file.record_count]
        if not bounds or any(lo is None or hi is None for lo, hi in bounds):
            return None
        return (
            pd.Timestamp(min(lo for lo, _ in bounds), unit="us"),
            pd.Timestamp(max(hi for _, hi in bounds), unit="us"),
        )

    def _rollup_for(self, table: LakeTable, resample: str, columns: list[str] | None) -> str | None:
        """The coarsest rollup interval a resample to `resample` can aggregate instead of the base table: it
        divides the target and every requested column's aggregation composes. With `ohlc_drop_averages` a
        whole-table request leaves the averaging columns out instead of giving the rollup up."""
        if not self._options.rollup_resample or self._files is None:
            return None
        return next(
            (
                i
                for i in sorted(table.rollups, key=_seconds, reverse=True)
                if _seconds(i) < _seconds(resample) and _seconds(resample) % _seconds(i) == 0
            ),
            None,
        )

    def _resample_columns(self, table: LakeTable, columns: list[str] | None) -> tuple[list[str], bool]:
        """The data columns a resample answers with, and whether all of their aggregations compose."""
        names = [
            n
            for n in self._table(table.identifier).schema().column_names
            if n not in (table.time_column, SYMBOL_COLUMN)
        ]
        if columns is not None:
            names = [n for n in names if n in columns]
        aggs = self._aggs_for(table, names)
        if columns is None and self._options.ohlc_drop_averages and table.dtype == DataType.OHLC:
            names = [n for n in names if aggs[n] in COMPOSABLE_AGGS]
        return names, all(aggs[n] in COMPOSABLE_AGGS for n in names)

    def _resample_from_rollup(
        self, table: LakeTable, rollup: str, resample: str, symbols: list[str] | None, start, stop, names: list[str]
    ) -> pa.Table:
        """Rows to aggregate to `resample`: the rollup's rows for the whole `rollup` intervals inside
        `[start, stop)` that the rollup table covers, and the base table's rows for the rest (a partial
        interval at either end, and anything after the rollup's last row). No row at or after `stop` and
        none before `start` is read from either table."""
        coarse = replace(table, identifier=table.rollups[rollup], timeframe=rollup, rollups={})
        span = self._time_span(coarse)
        if span is None:
            return self._scan(table, symbols, start, stop, names)
        step = pd.Timedelta(rollup)
        covered = span[1] + step
        whole_from = span[0] if start is None else max(_ceil_to(start, rollup), span[0])
        whole_to = covered if stop is None else min(_floor_to(stop, rollup), covered)
        if whole_from >= whole_to:
            return self._scan(table, symbols, start, stop, names)
        jobs = [(coarse, whole_from, whole_to)]
        if start is None or start < whole_from:
            jobs.append((table, start, whole_from))
        if stop is None or whole_to < stop:
            jobs.append((table, whole_to, stop))
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            parts = list(pool.map(lambda j: self._scan(j[0], symbols, j[1], j[2], names), jobs))
        return pa.concat_tables(parts, promote_options="permissive")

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
        source = replace(table, identifier=rollup, timeframe=resample) if rollup else table
        via = self._rollup_for(table, resample, columns) if resample and rollup is None else None
        if via is not None:
            names, composable = self._resample_columns(table, columns)
            if composable:
                data = self._resample_from_rollup(table, via, resample, symbols, start, stop, names)
                return _containers(aggregate(data, self._aggs_for(table, names), resample), dtype, data_id)
        data = self._scan(source, symbols, start, stop, columns)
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
        counts rows: plan once, then read the files one at a time, oldest first."""
        source, scan = self._plan(table, symbols, start, stop, columns)
        field_id = source.schema().find_field(table.time_column).field_id
        tasks = sorted(scan.plan_files(), key=partial(_task_order, field_id=field_id))
        batches = _task_batches(scan, tasks)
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
        if isinstance(data_id, str):
            symbols = [data_id]
        else:
            symbols = list(data_id) or None

        start_ts, stop_ts = handle_start_stop(start, stop, convert=pd.Timestamp)
        if chunksize <= 0:
            return self._block(table, resample, dtype, data_id, symbols, start_ts, stop_ts, columns)

        timeframe = resample or table.timeframe or ""
        if not timeframe:
            return self._stream(table, dtype, data_id, symbols, start_ts, stop_ts, chunksize, columns)
        # - an open-ended range has no windows to cut: read it as one block
        if resample and self._options.source_windows and start_ts is not None and stop_ts is not None:
            via = self._rollup_for(table, resample, columns)
            if via is not None and not self._resample_columns(table, columns)[1]:
                via = None
            windows = source_windows(start_ts, stop_ts, via or table.timeframe or resample, resample, chunksize)
        else:
            windows = calculate_time_windows_for_chunking(start_ts, stop_ts, timeframe, chunksize) or [
                (start_ts, stop_ts)
            ]
        return (self._block(table, resample, dtype, data_id, symbols, w0, w1, columns) for w0, w1 in windows)

    def _discovery_table(self, table: LakeTable) -> tuple[str, ...] | None:
        """The `_1d` rollup a feature family is discovered through: its symbols
        and their spans, one small file per year, instead of the minute table's
        whole history. A `_1d` table is its own; a raw table has neither."""
        rollup = table.rollups.get(DISCOVERY_ROLLUP)
        if rollup is not None:
            return rollup
        return table.identifier if table.timeframe == DISCOVERY_ROLLUP else None

    def _day_index(
        self, identifier: tuple[str, ...], table: LakeTable
    ) -> dict[str, tuple[np.datetime64, np.datetime64]]:
        """First and last day of every symbol in a `_1d` table, cached for the
        life of the reader: one projected scan answers every later call."""
        cached = self._days.get(identifier)
        if cached is not None:
            return cached
        if self._files is not None:
            data = self._scan(
                replace(table, identifier=identifier, timeframe=DISCOVERY_ROLLUP, rollups={}), None, None, None, []
            )
        else:
            data = self._table(identifier).scan(selected_fields=(SYMBOL_COLUMN, TIME_COLUMN)).to_arrow()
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
            return sorted(self._day_index(discovery, table))
        cached = self._symbols.get(table.identifier)
        if cached is not None:
            return cached
        source = self._table(table.identifier)
        partitions = [f.name for f in source.spec().fields]
        values = source.inspect.partitions().column("partition").to_pylist()
        if SYMBOL_COLUMN in partitions:
            found = sorted({v[SYMBOL_COLUMN] for v in values if v.get(SYMBOL_COLUMN)})
        else:
            found = sorted(self._scan_symbols(source, table, partitions, values))
        self._symbols[table.identifier] = found
        return found

    def _scan_symbols(self, source: Table, table: LakeTable, partitions: list[str], values: list[dict]) -> list[str]:
        """Fallback for a family with no `_1d` rollup. Feature tables partition
        by time, so symbols only exist in the data: read the column out of the
        most recent partitions rather than all of them."""
        days = sorted(v[partitions[0]] for v in values) if partitions else []
        days = [d for d in days if isinstance(d, dt.date)]
        row_filter = AlwaysTrue()
        if days:
            since = dt.datetime.combine(days[-DISCOVERY_PARTITIONS:][0], dt.time())
            row_filter = f"{table.time_column} >= '{since.isoformat()}'"
        if self._files is not None and not days:
            data = self._scan(replace(table, rollups={}), None, None, None, [])
        else:
            data = source.scan(row_filter=row_filter, selected_fields=(SYMBOL_COLUMN,)).to_arrow()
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
            span = self._day_index(discovery, table).get(data_id)
            if span is None:
                raise ValueError(f"{'.'.join(discovery)} has no data for {data_id}")
            return span

        source = self._table(table.identifier)
        if SYMBOL_COLUMN in [f.name for f in source.spec().fields]:
            return self._range_from_files(source, table, data_id)
        return self._range_from_scan(source, table, data_id)

    @staticmethod
    def _range_from_scan(source: Table, table: LakeTable, data_id: str) -> tuple[np.datetime64, np.datetime64]:
        """Fallback for a family with no `_1d` rollup: only the data itself says
        how far a symbol runs."""
        data = source.scan(
            row_filter=f"{SYMBOL_COLUMN} == '{data_id}'", selected_fields=(table.time_column,)
        ).to_arrow()
        if data.num_rows == 0:
            raise ValueError(f"{'.'.join(table.identifier)} has no data for {data_id}")
        column = data.column(table.time_column)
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
        **options,
    ) -> None:
        """`file_cache_mb` caps the bytes of lake files kept in memory and shared by the readers; 0 turns it off.
        `options` are the fields of `ReadOptions`."""
        prefix = _resolve_namespace_prefix(account, namespace_prefix)
        catalog = build_catalog(_resolve_config(account, uri, warehouse, token), name=account)
        self._setup(catalog, namespace_prefix=prefix, file_cache_mb=file_cache_mb, options=ReadOptions(**options))

    @classmethod
    def from_catalog(
        cls, catalog: Catalog, *, namespace_prefix: str | None = None, file_cache_mb: float = FILE_CACHE_MB, **options
    ) -> "IcebergLakeStorage":
        """`namespace_prefix` omitted (`None`) falls back to
        `DVAULT_ICEBERG_NAMESPACE_PREFIX`, same as `__init__`; there is no
        `account` here, so `~/.qubx/config.json`'s per-account prefix does not
        apply. An explicit value -- including `""` -- always wins."""
        instance = cls.__new__(cls)
        prefix = namespace_prefix if namespace_prefix is not None else _namespace_prefix_from_env()
        instance._setup(catalog, namespace_prefix=prefix, file_cache_mb=file_cache_mb, options=ReadOptions(**options))
        return instance

    def _setup(
        self,
        catalog: Catalog,
        *,
        namespace_prefix: str = "",
        file_cache_mb: float = FILE_CACHE_MB,
        options: "ReadOptions | None" = None,
    ) -> None:
        self._catalog = catalog
        self._file_cache = FileBytesCache(int(file_cache_mb * 2**20)) if file_cache_mb > 0 else None
        self._options = options or ReadOptions()
        self._files = (
            LakeFiles(
                self._file_cache,
                self._options.disk_cache_dir,
                int(self._options.disk_cache_mb * 2**20),
                self._options.fetch_workers,
            )
            if self._options.range_reads
            else None
        )
        self._readers: dict[tuple[str, str], IcebergLakeReader] = {}
        self._namespace_prefix = namespace_prefix
        self._namespaces: dict[tuple[str, str], str] | None = None
        self._names: dict[str, list[tuple[str, ...]]] = {}
        self._tables: dict[str, list[LakeTable]] = {}
        self._decoded: dict[tuple[str, ...], LakeTable | None] = {}
        self._lock = threading.Lock()
        self._table_lock = threading.Lock()

    def _lake_namespaces(self) -> dict[tuple[str, str], str]:
        """(EXCHANGE, MARKET) -> namespace, from namespace names alone."""
        namespaces = self._namespaces
        if namespaces is None:
            namespaces = {}
            for identifier in self._catalog.list_namespaces():
                if len(identifier) != 1 or not is_lake_namespace(identifier[0], prefix=self._namespace_prefix):
                    continue
                namespace = identifier[0]
                venue, _, market = namespace.removeprefix(self._namespace_prefix).rpartition("_")
                qubx_names = VENUE_MAP.get((venue, market))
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
        if self._options.share_tables and (name, kind) in self._readers:
            return self._readers[name, kind]
        reader = IcebergLakeReader(
            self._catalog,
            name,
            kind,
            partial(self._tables_for, exchange, market),
            names=partial(self._table_names, exchange, market),
            load=self._load_table,
            file_cache=self._file_cache,
            files=self._files,
            options=self._options,
        )
        self._readers[name, kind] = reader
        return reader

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

    def _venue_of(self, namespace: str) -> tuple[str, str]:
        return next(venue for venue, name in self._lake_namespaces().items() if name == namespace)

    def _list_names(self, namespace: str) -> list[tuple[str, ...]]:
        """Listed on first use and refilled on a miss: a concurrent `close()` may clear the cache."""
        names = self._names.get(namespace)
        if names is None:
            names = self._names[namespace] = [tuple(t) for t in self._catalog.list_tables(namespace)]
        return names

    def _table_names(self, exchange: str, market: str) -> list[tuple[str, ...]]:
        names = self._list_names(self._namespace_of(exchange, market))
        if not names:
            raise _no_tables(exchange, market)
        return names

    def _load_table(self, identifier: tuple[str, ...]) -> LakeTable | None:
        """One table's decoded properties, loaded once for the life of the storage.
        The lock is held across the load: a lazy read needs one or two tables."""
        with self._table_lock:
            if identifier not in self._decoded:
                if self._options.share_tables:
                    # - the reader that scans the table keeps this load
                    exchange, market = self._venue_of(identifier[0])
                    properties = self.get_reader(exchange, market)._table(identifier).properties
                else:
                    properties = self._catalog.load_table(identifier).properties
                    STATS.add(table_loads=1)
                self._decoded[identifier] = decode_table(identifier, properties, prefix=self._namespace_prefix)
            return self._decoded[identifier]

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
            properties = list(pool.map(lambda i: self._catalog.load_table(i).properties, identifiers))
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
        if self._file_cache is not None:
            self._file_cache.clear()
        if self._files is not None:
            self._files.close()
        self._readers.clear()


@dataclass(frozen=True)
class ReadOptions:
    """How a storage reads data files. `range_reads`: the reader fetches footers and the column chunks of the
    row groups a read needs, kept in the file cache (and in `disk_cache_dir` across processes, at most
    `disk_cache_mb`, the least recently read deleted first), and plans from
    manifests decoded once per snapshot. `rollup_resample`: a resample aggregates the coarsest rollup that
    composes, with partial intervals from the base table. `source_windows`: chunk windows are sized by the
    table read, not by the requested timeframe."""

    range_reads: bool = False
    disk_cache_dir: str | None = None
    disk_cache_mb: float = DISK_CACHE_MB
    fetch_workers: int = 16
    rollup_resample: bool = False
    ohlc_drop_averages: bool = False
    source_windows: bool = False
    share_tables: bool = False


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
